from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import c3b_live_validate as live
from c3_vision_client import BACKEND, SCHEMA, engine_digest
from ops.c3.rebase_scene_xml import rebase


ROOT = Path(live.__file__).parent
SCRIPT = ROOT / "ops/c3/run_same_node.sh"


class SameNodeTests(unittest.TestCase):
    def test_defaults_and_overrides_in_fresh_process(self):
        keys = ("C3_SCENE_XML", "C3_OUTPUT_ROOT", "C3_ARCHIVE_ROOT", "C3_PUBLIC_ROOT", "C3_ARCHIVE_LOGS")
        env = {k: v for k, v in os.environ.items() if k not in keys}
        code = """import json, c3b_live_validate as v, c3_audit as a
from c3_mujoco import CALIBRATION
print(json.dumps([p.as_posix() for p in (v.SCENE,v.DESTINATION,v.ARCHIVE,v.PUBLIC,a.LOGS,CALIBRATION)]))"""
        def paths():
            return json.loads(subprocess.check_output([sys.executable, "-B", "-c", code], cwd=ROOT,
                                                      env=env, timeout=12))
        archive = "D:/Logs/HRI-Eval/milestone_c"
        self.assertEqual(paths(), [archive+"/c1_latest/private/scene.xml", archive+"3", archive,
                                   archive+"/c2_latest/public",
                                   (ROOT.parent/".codex-orchestrator/c2c_r2_remote_logs").as_posix(),
                                   archive+"/c1_latest/private/execution.json"])
        values = ["/run/private/scene_linux.xml", "/run/out", "/run/history", "/run/public", "/run/logs"]
        env.update(zip(keys, values))
        self.assertEqual(paths(), values + ["/run/private/execution.json"])

    def test_destination_mount_and_reserve(self):
        with TemporaryDirectory(dir=ROOT) as tmp, patch.object(live.shutil, "disk_usage") as usage:
            mount = Path(tmp).resolve()
            usage.return_value.free = 11*2**30
            live.check_storage(mount/"new"/"output")
            usage.assert_called_once_with(mount)
            usage.return_value.free = 10*2**30
            with self.assertRaisesRegex(ValueError, "reserve"):
                live.check_storage(mount)
            with self.assertRaises(ValueError):
                live.Artifacts("../escape")

    def test_rebase_all_assets_or_write_nothing(self):
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp).resolve()
            source, output = root/"scene.xml", root/"scene_linux.xml"
            prefix = "D:\\HRI benchmark\\runtime_b\\reference"
            data = (f'<asset><mesh file="{prefix}/a.STL"/><texture file="{prefix}\\b.png"/></asset>')
            source.write_text(data)
            for asset in ("a.STL", "b.png"):
                with self.assertRaises(FileNotFoundError):
                    rebase(source, root, output)
                self.assertFalse(output.exists())
                (root/asset).touch()
            rebase(source, root, output)
            for asset in ("a.STL", "b.png"):
                self.assertIn((root/asset).as_posix(), output.read_text())
            with self.assertRaises(FileExistsError):
                rebase(source, root, source)
            self.assertEqual(source.read_text(), data)

    def test_runner_boundaries(self):
        for file in (SCRIPT, SCRIPT.with_name("serve.sh"), SCRIPT.with_name("rebase_scene_xml.py")):
            self.assertNotIn(b"\r", file.read_bytes())
        text = SCRIPT.read_text()
        server = text.split("exec env -i", 1)[1].split("server=$!", 1)[0]
        namespace = server.split("<<'NS'\n", 1)[1].split("\nNS\n", 1)[0]
        launch = namespace.split("bash -euc '", 1)[1].split("' bash ", 1)[0]
        # Never invoke the Windows WSL launcher.
        bash = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else shutil.which("bash")
        if bash and Path(bash).is_file():
            subprocess.run([bash, "--noprofile", "--norc", "-n", SCRIPT.name], cwd=SCRIPT.parent,
                           check=True, timeout=5)
            # The outer parser treats heredocs and quoted commands as data.
            for script in (namespace, launch):
                subprocess.run([bash, "--noprofile", "--norc", "-n"], input=script.encode(),
                               check=True, timeout=5)
            token = text[text.index('[[ -f $ram/token'):text.index('unset BASH_REMATCH')]
            with TemporaryDirectory(dir=ROOT) as tmp:
                path = Path(tmp)/"token"
                for digit, rc in (("a", 0), ("x", 1)):
                    path.write_bytes(digit.encode()*64)
                    result = subprocess.run([bash, "--noprofile", "--norc", "-euc", "ram=.\n"+token],
                                            cwd=tmp, capture_output=True, timeout=5)
                    self.assertEqual((result.returncode, result.stdout, result.stderr), (rc, b"", b""))
                    self.assertFalse(path.exists())
            gate = text.split("PREFLIGHT_RC=RUNNING", 1)[1]
            stub = 'run_id=test\nrun_client() { echo "$1"; return "$rc"; }\n'
            for rc, calls in ((7, ["--smoke"]), (0, ["--smoke", "--run-id"])):
                result = subprocess.run([bash, "--noprofile", "--norc", "-c", f"rc={rc}\n"+stub+gate],
                                        capture_output=True, text=True, timeout=5)
                self.assertEqual((result.returncode, result.stdout.splitlines()), (rc, calls))
        for guard in ('--time=00:30:00', '--no-requeue', 'trap cleanup EXIT', 'wait "$server"',
                      'kill -TERM -- "-$server"', 'kill -KILL -- "-$server"', 'umask 077', 'ulimit -c 0',
                      'SECONDS+180', 'MUJOCO_EGL_DEVICE_ID=0', 'MUJOCO_GL=egl', 'cuGLGetDevices',
                      '! "$worker" -ef "$client"', 'command -v unshare >/dev/null', 'set +x +a',
                      '[[ $(stat -f -c %T /dev/shm) == tmpfs ]]', 'mktemp -d /dev/shm/',
                      'IFS= read -r -N 64 secret < "$ram/token"\nrm -- "$ram/token"'):
            self.assertIn(guard, text)
        self.assertNotIn('bwrap', text)
        self.assertNotIn('/proc/swaps', text)
        self.assertIn('setsid unshare --user --map-root-user --mount --pid --fork --ipc --mount-proc', server)
        self.assertIn('bash -euo pipefail -s -- "$worker" "$client" "$ram" "$shared" "$hand" "$port" "${files[@]}"', server)
        steps = ('mount --make-rprivate /', 'mount -t tmpfs', 'mkdir -p "$root$client"',
                 'mount --bind "$root$client" "$client"', '"$client" -ef "$root$client"',
                 'mount --bind "$1" "$2"', 'mount -o "remount,bind,$flags,ro"', '== *,ro,*',
                 'mount --bind /proc "$root/proc"', 'mount --bind "$ram" "$root$worker"',
                 'for item in "$@" public', 'bind_ro "$worker/$item" "$root$worker/$item"',
                 'mount --bind "$t" "$root$t"', 'mount --bind "$t" "$root/tmp"',
                 'exec /usr/sbin/chroot "$root" /usr/bin/setpriv --no-new-privs --bounding-set=-all',
                 'cd "$1"', 'realpath -e -- "${2%/bin/python}"', 'export LD_LIBRARY_PATH=',
                 'timeout --foreground -k 2 30', 'ctypes.CDLL("libtorch_cpu.so")',
                 'ops/c2/verify_remote_env.py --gpu-smoke', 'c3_vision_server.py')
        positions = [namespace.index(step) for step in steps]
        self.assertEqual(positions, sorted(positions))
        self.assertNotIn('$client', namespace.split('bind_ro()')[1])
        for private in ("C3_", "scene", "--bind / ", "--bind \"$client\"", "--bind \"$worker\""):
            self.assertNotIn(private, server)
        # Pin raw bytes as well as the engine's LF-normalized identity.
        files = text.split('files=(', 1)[1].split(')', 1)[0].split()
        hashes = {f: sha256((ROOT/f).read_bytes()).hexdigest() for f in files}
        self.assertEqual(len(files), 8)
        self.assertEqual(sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
                         'bbd86f2d935b984f4e0f4319fa74c747809d65bb7007d5b5e16b1edabe8410fa')
        self.assertEqual(engine_digest('31eef55e479bee8b5735be8eb67fd9b8a608bfb8319547eaef96b5d6d35b6613'),
                         '864143b27708be71120ea2998166ea776f4453d9101626b34e51660fcc962059')
        self.assertEqual(text.count('C3_VISION_TOKEN='), 1)
        self.assertNotRegex(text, r"(?m)^.*(?:echo|printf|tee|set -x).*(?:secret|token|TOKEN)")
        self.assertLess(text.index("run_client --smoke"), text.index("(( PREFLIGHT_RC == 0 ))"))
        self.assertLess(text.index("(( PREFLIGHT_RC == 0 ))"), text.index("run_client --run-id"))

    def test_torch_loader_and_smoke_fail_closed(self):
        bash = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else shutil.which("bash")
        if not bash or not Path(bash).is_file():
            self.skipTest("Bash is required for the chroot launch test")
        launch = SCRIPT.read_text().split("bash -euc '", 1)[1].split("' bash ", 1)[0]
        for case, expected in (("healthy", ["cpu", "gpu", "server"]), ("smoke", ["cpu"]),
                               ("missing", []), ("missing_library", []), ("duplicate", []),
                               ("escape", [])):
            with self.subTest(case=case), TemporaryDirectory(dir=ROOT) as tmp:
                root = Path(tmp)
                python = root/"venv/bin/python"
                python.parent.mkdir(parents=True)
                python.write_bytes(b'''#!/usr/bin/env bash
set -eu
[[ $LD_LIBRARY_PATH == "$(realpath venv)"/lib/python3.10/site-packages/torch/lib ]]
[[ $OMP_NUM_THREADS == 1 && $MKL_NUM_THREADS == 1 ]]
case "$3" in
    -) grep -q 'torch.backends.mkl.is_available()'; echo cpu; [[ $CASE != smoke ]] ;;
    ops/c2/verify_remote_env.py) echo gpu ;;
    c3_vision_server.py) echo server ;;
    *) exit 90 ;;
esac
''')
                python.chmod(0o700)
                lib = root/"venv/lib/python3.10/site-packages/torch/lib"
                if case == "escape":
                    outside = root/"outside"
                    outside.mkdir()
                    (outside/"libtorch_cpu.so").touch()
                    lib.parent.mkdir(parents=True)
                    if os.name == "nt":
                        import _winapi
                        _winapi.CreateJunction(str(outside), str(lib))
                    else:
                        lib.symlink_to(outside, target_is_directory=True)
                elif case != "missing":
                    lib.mkdir(parents=True)
                    if case != "missing_library":
                        (lib/"libtorch_cpu.so").touch()
                if case == "duplicate":
                    (root/"venv/lib/python3.11/site-packages/torch/lib").mkdir(parents=True)
                launch_env = dict(os.environ, OMP_NUM_THREADS="1", CASE=case, LD_LIBRARY_PATH="/inherited")
                result = subprocess.run([bash, "--noprofile", "--norc", "-euc", launch,
                                         "bash", ".", "./venv/bin/python", "18763"], cwd=root,
                                        env=launch_env, capture_output=True, text=True, timeout=5)
                self.assertEqual(result.stdout.splitlines(), expected, result.stderr)
                self.assertEqual(result.returncode == 0, case == "healthy", result.stderr)

    def test_ready_identity_fail_closed(self):
        # Exercise the exact embedded Python check without Slurm, GPU or real credentials.
        checks = SCRIPT.read_text().split("<<'PY'\n")[1:]
        precheck, ready, egl = [compile(block.split("\nPY\n")[0], SCRIPT.name, "exec") for block in checks]
        with TemporaryDirectory(dir=ROOT) as tmp:
            path = Path(tmp)/"ready.json"
            record = dict(engine_digest="a"*64, inventory_digest="b"*64, port=18763,
                          stereo_scale=.5, backend=BACKEND, schema=SCHEMA)
            with patch.object(sys, "argv", ["-", str(path), "a"*64, "b"*64, "18763"]):
                path.write_text(json.dumps(record))
                exec(ready, {})
                for field in record:
                    path.write_text(json.dumps(dict(record, **{field: "wrong"})))
                    with self.assertRaisesRegex(ValueError, "identity"):
                        exec(ready, {})
            path.rename(path.with_name("scene.xml"))
            with (patch.object(sys, "argv", ["-", tmp, "b"*64, "a"*64]),
                  patch("c3_audit.source_digest", return_value="pin"),
                  patch.object(Path, "read_text", return_value="pin"),
                  patch("c3_vision_client.engine_digest", return_value="a"*64),
                  self.assertRaisesRegex(ValueError, "worker input")):
                exec(precheck, {})
