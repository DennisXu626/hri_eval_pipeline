"""Offline coverage for the Phase A launcher and pulled evidence contract."""

from contextlib import chdir
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import c3_audit
from c3b_live_validate import SCORING
from c3_mujoco import CALIBRATION, SCENE
from c3_vision_client import BACKEND, SCHEMA
from ops.c3 import verify_attestation_bundle as bundle
from perception import encode, sha256

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT/"ops/c3/run_same_node_v2.sh"
VERIFIER = ROOT/"ops/c3/verify_attestation_bundle.py"
BASH = Path("C:/Program Files/Git/bin/bash.exe") if os.name == "nt" else shutil.which("bash")


class LauncherTests(unittest.TestCase):
    def test_lf_pair_slurm_and_isolation_steps(self):
        raw = SCRIPT.read_bytes()
        self.assertNotIn(b"\r", raw)
        script = raw.decode()
        for directive in ("--export=NONE", "--cpus-per-task=4", "--time=00:30:00", "--no-requeue"):
            self.assertIn(f"#SBATCH {directive}\n", script)
        self.assertNotRegex(script, r"--nodelist|\bsalloc\b|\bsrun\b|--export=ALL|^#SBATCH -[wp]")
        for guard in ("set +x +a", "set -euo pipefail", "umask 077", "ulimit -c 0", "trap cleanup EXIT",
                      'kill -KILL -- "-$server"', 'wait "$server"', 'SLURM_JOB_GPUS:-} == "$gpu"',
                      'cmp -s -- "$launcher" ops/c3/run_same_node_v2.sh',
                      'stat -f -c %T /dev/shm', "mktemp -d /dev/shm/", "cuGLGetDevices_v2",
                      "SECONDS+180", "SECONDS < 1740", "320*1024**2", "992*1024**2",
                      "500*1024**2", "11*1024**3", "10*1024**3", "head -c 15728640"):
            self.assertIn(guard, script)
        steps = ('exec env -i', 'setsid unshare --user --map-root-user --mount --pid --fork --ipc --mount-proc --kill-child',
                 'mount --make-rprivate /', 'mount -t tmpfs', 'mount --bind "$root$client" "$client"',
                 '"$client" -ef "$root$client"', 'mount -o "remount,bind,$flags,ro"', '== *,ro,*',
                 'mount --bind /proc "$root/proc"', 'mount --bind "$ram" "$root$worker"',
                 'for item in "$@" public', 'bind_ro "$worker/$item" "$root$worker/$item"',
                 'mount --bind "$t" "$root/tmp"',
                 'exec /usr/sbin/chroot "$root" /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all',
                 '$$ == 1', 'NoNewPrivs', 'CapEff CapPrm CapBnd CapInh CapAmb',
                 'readlink "/proc/self/ns/$ns"', 'ctypes.CDLL("libtorch_cpu.so")',
                 'ops/c2/verify_remote_env.py --gpu-smoke', 'c3_vision_server.py')
        coordinates = [script.index(step, script.index("exec env -i")) for step in steps]
        self.assertEqual(coordinates, sorted(coordinates))
        server = script.split("exec env -i", 1)[1].split("server=$!", 1)[0]
        for forbidden in ("C3_", "scene", 'mount --bind "$worker"', 'mount --bind "$client"'):
            self.assertNotIn(forbidden, server)

    def test_cuda_device_names_and_fail_closed_before_bind(self):
        script = SCRIPT.read_text()
        self.assertIn(
            'for dev in /dev/nvidiactl /dev/nvidia-uvm \\\n'
            '           "/dev/nvidia$SLURM_JOB_GPUS"; do\n'
            '    [[ -c $dev ]] || {\n'
            "        printf 'Missing required CUDA device: %s\\n' \"$dev\" >&2\n"
            '        exit 76\n'
            '    }\n'
            'done\n'
            'for dev in /dev/{null,zero,full,random,urandom} '
            '/dev/nvidia{ctl,-uvm,-uvm-tools,-modeset,"$SLURM_JOB_GPUS"}; do\n',
            script,
        )

    def test_secret_handling_and_smoke_order(self):
        script = SCRIPT.read_text()
        self.assertNotRegex(script, r"(?im)^.*(?:\becho\b|\bprintf\b|\btee\b|set -x).*(?:secret|token)")
        self.assertEqual(script.count("C3_VISION_TOKEN="), 1)
        self.assertIn('IFS= read -r -N 64 secret < "$ram/token"\nrm -- "$ram/token"', script)
        steps = ["run_client --smoke", "(( PREFLIGHT_RC == 0 ))", "run_client --run-id"]
        self.assertEqual([script.index(s) for s in steps], sorted(script.index(s) for s in steps))

    def test_source_pin_inventory_engine_and_raw_worker_gates(self):
        script = SCRIPT.read_text()
        self.assertNotIn("32f141fe2c775d44080f8b826a67e6e152e0e00d", script)
        files = script.split("files=(", 1)[1].split(")", 1)[0].split()
        self.assertEqual(set(files), {"c2_worker.py", "c3_vision_client.py", "c3_vision_server.py",
                                      "c3_contracts.py", "hardware_contracts.py", "perception.py",
                                      "perception_assets.py", "ops/c2/verify_remote_env.py"})
        self.assertEqual(len(files), 8)
        precheck = compile(script.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0], SCRIPT.name, "exec")
        with TemporaryDirectory(dir=ROOT) as tmp:
            root = Path(tmp)
            worker = root/"worker"
            for name in files:
                for target in (root/name, worker/name):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(ROOT/name, target)
            (worker/"public").mkdir()
            (worker/"public/transfer_manifest.json").write_bytes(b"public")
            (root/"source.sha256").write_bytes(b"a"*64+b"\n")
            config = root/"inventory.json"
            config.write_bytes(b"inventory")
            args = ["-", str(worker), str(config), bundle.INVENTORY, bundle.ENGINE, *files]

            def digest(raw):
                return bundle.INVENTORY if raw == b"inventory" else sha256(raw)

            with (chdir(root), patch.object(sys, "argv", args),
                  patch.object(c3_audit, "source_digest", return_value="a"*64),
                  patch.object(c3_audit, "PINS", (sha256(b"public"),)),
                  patch("perception.verify_public", return_value=[None]*52),
                  patch("perception.sha256", side_effect=digest),
                  patch("builtins.print") as printed):
                exec(precheck, {})
                printed.assert_called_once_with("a"*64)
                for index, expected in ((3, "Inventory mismatch"), (4, "Engine mismatch")):
                    original = args[index]
                    args[index] = "b"*64
                    with self.assertRaisesRegex(ValueError, expected):
                        exec(precheck, {})
                    args[index] = original
                (root/"source.sha256").write_bytes(b"b"*64+b"\n")
                with self.assertRaisesRegex(ValueError, "Client build mismatch"):
                    exec(precheck, {})
                (root/"source.sha256").write_bytes(b"a"*64+b"\n")
                name = files[0]
                changed = (worker/name).read_bytes() + b"\n"
                (worker/name).write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "Different worker bytes"):
                    exec(precheck, {})
                (root/name).write_bytes(changed)
                with self.assertRaisesRegex(ValueError, "Frozen worker mismatch"):
                    exec(precheck, {})
                (worker/"private.xml").touch()
                with self.assertRaisesRegex(ValueError, "Unexpected worker input"):
                    exec(precheck, {})

    def test_bash_syntax_and_fail_closed_torch_loader(self):
        if not BASH or not Path(BASH).is_file():
            self.skipTest("Git Bash or native Bash is required")
        script = SCRIPT.read_text()
        namespace = script.split("<<'NS'\n", 1)[1].split("\nNS\n", 1)[0]
        launch = namespace.split("bash -euc '", 1)[1].split("' bash ", 1)[0]
        command = [BASH, "--noprofile", "--norc"]
        subprocess.run([*command, "-n", SCRIPT.name], cwd=SCRIPT.parent, check=True, timeout=8)
        for body in (namespace, launch):
            subprocess.run([*command, "-n"], input=body.encode(), check=True, timeout=8)
        # Exercise the exact loader without creating a real namespace or contacting a GPU.
        torch = launch[launch.index("        [[ ! -L ${2%/bin/python} ]]"):]
        fake = b"""#!/usr/bin/env bash
set -eu
[[ $LD_LIBRARY_PATH == "$(realpath venv)"/lib/python3.10/site-packages/torch/lib ]]
[[ $MKL_NUM_THREADS == 1 ]]
case "$3" in
  -) grep -q 'torch.backends.mkl.is_available()'; echo cpu; [[ $CASE != smoke ]] ;;
  ops/c2/verify_remote_env.py) echo gpu; [[ $CASE != gpu ]] ;;
  c3_vision_server.py) echo server ;;
  *) exit 90 ;;
esac
"""
        cases = {"healthy": ["cpu", "gpu", "server"], "smoke": ["cpu"], "gpu": ["cpu", "gpu"],
                 "missing": [], "missing_library": [], "duplicate": [], "escape": []}
        for case, calls in cases.items():
            with self.subTest(case=case), TemporaryDirectory(dir=ROOT) as tmp:
                path = Path(tmp)
                python = path/"venv/bin/python"
                python.parent.mkdir(parents=True)
                python.write_bytes(fake)
                python.chmod(0o700)
                lib = path/"venv/lib/python3.10/site-packages/torch/lib"
                if case == "escape":
                    outside = path/"outside"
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
                    (path/"venv/lib/python3.11/site-packages/torch/lib").mkdir(parents=True)
                result = subprocess.run([*command, "-euc", torch, "bash", ".", "./venv/bin/python", "18763"],
                                        cwd=path, env=dict(os.environ, CASE=case, LD_LIBRARY_PATH="/inherited"),
                                        capture_output=True, text=True, timeout=8)
                self.assertEqual(result.stdout.splitlines(), calls, result.stderr)
                self.assertEqual(result.returncode == 0, case == "healthy", result.stderr)


class VerifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = TemporaryDirectory(dir=ROOT)
        cls.addClassCleanup(tmp.cleanup)
        cls.template = Path(tmp.name)/"template"
        root = cls.template
        for name in ("worker", "provenance/calibration", "validation"):
            (root/name).mkdir(parents=True)
        identity = dict(schema=SCHEMA, backend=BACKEND, engine_digest=bundle.ENGINE, stereo_scale=.5)
        report = c3_audit.evidence(bundle.INVENTORY, SCENE.read_bytes(), SCORING)
        isolation = dict(host={n: f"{n}:[100]" for n in bundle.NAMESPACES},
                         worker={n: f"{n}:[101]" for n in bundle.NAMESPACES},
                         checks=dict.fromkeys(bundle.ISOLATION_FLAGS, True))
        latency = dict(seconds=[1.]*12, p50_s=1., p95_s=1., statuses=["VALID"]*12, stale=0, passed=True,
                       rpc=[dict(path="infer", cache_only=False, timestamp_s=i*.2) for i in range(12)])
        checks = dict(anchors=True, handovers=True, latency=True, propagation=True, recovery=True,
                      false_propagations=0)
        public = c3_audit.ARCHIVE/"c2_latest/public"
        half = c3_audit.ARCHIVE/"c2c_r2_results/predictions_c2c_r2_half"
        tasks = json.loads((public/"manifest.json").read_bytes())["tasks"]
        rows = []
        for index in (*range(12), *range(44, 52)):
            task = tasks[index]
            packet = (public/task).read_bytes()
            baseline = json.loads((half/Path(task).name).read_bytes())
            error = dict(mm=2., deg=3.)
            row = dict(asset=json.loads(packet)["asset_id"], packet=sha256(packet),
                       rgbd=baseline["quality"]["status"], encoder_fk="VALID", palm=True, wrist=False,
                       error=error, flip=False,
                       rpc=[dict(path="session/reset"), dict(path="infer", cache_only=False, quality="VALID"),
                            dict(path="session/close")])
            if baseline.get("estimated_object"):
                row["exclusion_delta"] = error
            if index in (0, 45):
                row["worker_replay"] = "VALID" if index == 0 else "NO_DETECTION"
                if index == 0 and baseline.get("estimated_object"):
                    row["worker_delta"] = error
            rows.append(row)
        checks.update(valid_reset_and_mixed=20, direction_flips=0, worker_status_match=False)
        trials = [dict(anchor=True, handover=i < 3, stop="withdrawn" if i < 3 else "stopped",
                       physical=dict(passed=i < 3), false_propagation=0,
                       propagated=[dict(mm=2., deg=3.)] if i < 3 else [], recovery=i < 3)
                  for i in range(10)]
        runtime = dict(run_id="synthetic-dev", source_commit=report["source_commit"],
                       source_digest=report["source_digest"], health=identity, anchors=10, nominal_successes=3,
                       checks=checks, trials=trials, propagation_p50_p95=dict(mm=[2., 2.], deg=[3., 3.]),
                       latency=latency, comparison_rpc=[row["rpc"] for row in rows], anti_leak_verified=False)
        runtime_raw = encode(runtime)
        report["runtime_sha256"] = sha256(runtime_raw)
        ready = dict(identity, inventory_digest=bundle.INVENTORY, port=18763)
        artifacts = {
            "worker/ready.json": encode(ready), "worker/application_exit": b"0\n", "worker/worker.log": b"fixture\n",
            bundle.SCENE: SCENE.read_bytes(), bundle.CALIBRATION: CALIBRATION.read_bytes(),
            "provenance/source.sha256": (report["source_digest"]+"\n").encode(),
            "provenance/isolation.json": encode(isolation),
            "validation/report.json": runtime_raw, "validation/audit.json": c3_audit.attest(report),
            "validation/consistency.json": encode(rows), "validation/latency.json": encode(latency),
            **{name: encode(dict(summary=t)) for name, t in zip(bundle.TRIALS, trials, strict=True)},
        }
        for name, raw in artifacts.items():
            (root/name).write_bytes(raw)
        execution = dict(schema=bundle.SCHEMA_VERSION, run_id=runtime["run_id"], job=123, hostname="lyg0318",
                         physical_gpu=4, CUDA_VISIBLE_DEVICES="0", port=18763, source_commit=report["source_commit"],
                         source_digest=report["source_digest"], inventory_digest=bundle.INVENTORY,
                         engine_digest=bundle.ENGINE, worker_raw_sha256=bundle.WORKER_RAW_SHA256,
                         scene_sha256=sha256(artifacts[bundle.SCENE]), calibration_sha256=sha256(artifacts[bundle.CALIBRATION]),
                         isolation=isolation, PREFLIGHT_RC=0, VALIDATE_RC=0, EXIT=0,
                         anti_leak_verified=False, official_ranking_eligible=False,
                         artifacts_sha256={name: sha256(raw) for name, raw in artifacts.items()})
        cls.write_execution(root, execution)

    @staticmethod
    def write_execution(root, record):
        raw = encode(record)
        (root/bundle.EXECUTION).write_bytes(raw)
        (root/bundle.EXECUTION.with_suffix(".sha256")).write_bytes((sha256(raw)+"\n").encode())

    def setUp(self):
        tmp = TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)/"bundle"
        shutil.copytree(self.template, self.root)

    def cli(self, *args):
        return subprocess.run([sys.executable, "-B", VERIFIER, "--bundle-dir", self.root, *args],
                              cwd=ROOT, capture_output=True, text=True, timeout=90)

    def edit_execution(self, **changes):
        prior = json.loads((self.root/bundle.EXECUTION).read_bytes())
        self.write_execution(self.root, dict(prior, **changes))

    def test_valid_bundle_invokes_real_audit_without_approval(self):
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Scientific acceptance: PASS", result.stdout)
        self.assertIn("anti_leak_verified=false (awaiting independent external reviewer approval pin)", result.stdout)
        self.assertIn("official_ranking_eligible=false", result.stdout)

    def test_required_files_and_tamper_detection(self):
        for label in ("worker/ready.json", "validation/audit.json", str(bundle.EXECUTION)):
            with self.subTest(artifact=label):
                original = (self.root/label).read_bytes()
                (self.root/label).write_bytes(original+b" ")
                result = self.cli()
                self.assertEqual(result.returncode, 1)
                self.assertIn("SHA-256 mismatch", result.stderr)
                (self.root/label).write_bytes(original)
        (self.root/"worker/application_exit").unlink()
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("application_exit", result.stderr)

    def test_rehashed_execution_cannot_replace_frozen_engine(self):
        self.edit_execution(engine_digest="0"*64)
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Frozen inventory or engine mismatch", result.stderr)

    def test_rehashed_ready_cannot_replace_worker_identity(self):
        path = "worker/ready.json"
        ready = json.loads((self.root/path).read_bytes())
        raw = encode(dict(ready, port=18764))
        (self.root/path).write_bytes(raw)
        record = json.loads((self.root/bundle.EXECUTION).read_bytes())
        record["artifacts_sha256"][path] = sha256(raw)
        self.write_execution(self.root, record)
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Worker readiness identity mismatch", result.stderr)

    def test_rehashed_audit_still_has_to_match_real_audit(self):
        name = "validation/audit.json"
        audit = json.loads((self.root/name).read_bytes())
        audit["report"]["runtime_checks"]["causality"] = "FAIL"
        raw = encode(audit)
        (self.root/name).write_bytes(raw)
        record = json.loads((self.root/bundle.EXECUTION).read_bytes())
        record["artifacts_sha256"][name] = sha256(raw)
        self.write_execution(self.root, record)
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Attestation mismatch", result.stderr)

    def test_rehashed_runtime_and_execution_cannot_contradict_audit_source(self):
        report_path = "validation/report.json"
        audit_path = "validation/audit.json"
        source_path = "provenance/source.sha256"
        runtime = json.loads((self.root/report_path).read_bytes())
        audit = json.loads((self.root/audit_path).read_bytes())
        execution = json.loads((self.root/bundle.EXECUTION).read_bytes())

        conflicting_source = dict(source_commit="0"*40, source_digest="0"*64)
        runtime.update(conflicting_source)
        execution.update(conflicting_source)
        runtime_raw = encode(runtime)
        # Keep the real audit source identity, but bind the updated runtime bytes.
        audit["report"]["runtime_sha256"] = sha256(runtime_raw)
        for name, raw in {report_path: runtime_raw, audit_path: c3_audit.attest(audit["report"]),
                          source_path: b"0"*64+b"\n"}.items():
            (self.root/name).write_bytes(raw)
            execution["artifacts_sha256"][name] = sha256(raw)
        self.write_execution(self.root, execution)

        result = self.cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Audit source identity mismatch", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_rehashed_invalid_consistency_json_is_rejected(self):
        name = "validation/consistency.json"
        raw = b"{not valid JSON}\n"
        (self.root/name).write_bytes(raw)
        execution = json.loads((self.root/bundle.EXECUTION).read_bytes())
        execution["artifacts_sha256"][name] = sha256(raw)
        self.write_execution(self.root, execution)

        result = self.cli()
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Invalid consistency.json", result.stderr)
        self.assertEqual(result.stdout, "")

    def test_consistency_requires_expected_rows_telemetry_and_metrics(self):
        path = self.root/"validation/consistency.json"
        raw = path.read_bytes()
        runtime = json.loads((self.root/"validation/report.json").read_bytes())
        rows = json.loads(raw)
        # These edits preserve valid JSON, so each must fail a semantic check.
        altered_rpc = [dict(rows[0]["rpc"][0], request_bytes=20), *rows[0]["rpc"][1:]]
        for changed, error in (
                (raw+b" ", "Noncanonical consistency.json"),
                (encode(rows[:-1]), "Expected 20 consistency rows"),
                (encode([rows[1], rows[0], *rows[2:]]), "Invalid consistency row"),
                (encode([dict(rows[0], rpc=altered_rpc), *rows[1:]]), "Comparison telemetry mismatch"),
                (encode([dict(rows[0], flip=True), *rows[1:]]), "Comparison metrics mismatch")):
            with self.subTest(error=error):
                path.write_bytes(changed)
                with self.assertRaisesRegex(ValueError, error):
                    bundle.check_consistency(self.root, runtime)

    def test_isolation_record_cannot_report_shared_host_namespace(self):
        name = "provenance/isolation.json"
        record = json.loads((self.root/bundle.EXECUTION).read_bytes())
        isolation = record["isolation"]
        isolation["worker"]["mnt"] = isolation["host"]["mnt"]
        raw = encode(isolation)
        (self.root/name).write_bytes(raw)
        record["artifacts_sha256"][name] = sha256(raw)
        self.write_execution(self.root, record)
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Namespace not isolated: mnt", result.stderr)

    def test_scene_override_requires_exact_bytes(self):
        (self.root/bundle.SCENE).unlink()
        result = self.cli("--scene-xml", SCENE)
        self.assertEqual(result.returncode, 0, result.stderr)
        override = self.root/"wrong.xml"
        override.write_bytes(SCENE.read_bytes()+b" ")
        result = self.cli("--scene-xml", override)
        self.assertEqual(result.returncode, 1)
        self.assertIn("SHA-256 mismatch for provenance/scene_linux.xml", result.stderr)

    def test_scientific_gates_require_distinct_captures_and_no_false_propagation(self):
        runtime = json.loads((self.root/"validation/report.json").read_bytes())
        latency = runtime["latency"]
        latency["rpc"][-1]["timestamp_s"] = latency["rpc"][0]["timestamp_s"]
        (self.root/"validation/latency.json").write_bytes(encode(latency))
        runtime["trials"][0]["false_propagation"] = 1
        runtime["checks"]["false_propagations"] = 1
        name = self.root/bundle.TRIALS[0]
        trial = json.loads(name.read_bytes())
        trial["summary"]["false_propagation"] = 1
        name.write_bytes(encode(trial))
        science = bundle.scientific_gates(self.root, runtime)
        self.assertEqual(science["sparse_captures"], 11)
        self.assertEqual(science["false_propagations"], 1)
        self.assertEqual(science["gates"], dict(anchors=True, handovers=True, latency=False,
                                                propagation=False, recovery=True))

    def test_independent_artifacts_require_all_args_and_a_trusted_pin(self):
        (self.root/"approved.json").write_bytes(b"{}\n")
        (self.root/"reviewer.json").write_bytes(b"{}\n")
        args = ("--approved-attestation", self.root/"approved.json", "--execution-evidence", self.root/"reviewer.json")
        for pin in ((), ("--trusted-approval-sha256", "invalid")):
            with self.subTest(pin=pin):
                result = self.cli(*args, *pin)
                self.assertEqual(result.returncode, 2)
                self.assertIn("all three approval arguments", result.stderr)
                self.assertNotIn("anti_leak_verified=true", result.stdout)

    def test_well_formed_but_untrusted_external_pin_is_rejected(self):
        raw = (self.root/bundle.EXECUTION).read_bytes()
        ready = json.loads((self.root/"worker/ready.json").read_bytes())
        audit = json.loads((self.root/"validation/audit.json").read_bytes())
        approval = self.root/"approved.json"
        approval.write_bytes(encode(dict(audit, approval=dict(reviewer="synthetic untrusted fixture"))))
        reviewer = self.root/"reviewer.json"
        reviewer.write_bytes(encode(dict(bundle_execution_sha256=sha256(raw), job=123, ready=ready,
                                         scheduler="physical=4 device=cuda:0 job=123")))
        result = self.cli("--approved-attestation", approval, "--execution-evidence", reviewer,
                          "--trusted-approval-sha256", "0"*64)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Independent approval mismatch", result.stderr)
        self.assertNotIn("anti_leak_verified=true", result.stdout)

    def test_development_audit_cannot_claim_external_approval(self):
        name = "validation/audit.json"
        audit = json.loads((self.root/name).read_bytes())
        raw = encode(dict(audit, approval=dict(reviewer="synthetic"), anti_leak_verified=True))
        (self.root/name).write_bytes(raw)
        record = json.loads((self.root/bundle.EXECUTION).read_bytes())
        record["artifacts_sha256"][name] = sha256(raw)
        self.write_execution(self.root, record)
        result = self.cli()
        self.assertEqual(result.returncode, 1)
        self.assertIn("Expected unapproved Phase A development audit", result.stderr)
        self.assertNotIn("anti_leak_verified=true", result.stdout)


if __name__ == "__main__":
    unittest.main()
