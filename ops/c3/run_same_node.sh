#!/bin/bash
#SBATCH --export=NONE
#SBATCH --job-name=hri_c3b
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# Submit once with --nodelist=<node> --gres=gpu:<Index> and a separate Slurm log.
set +x +a
set -euo pipefail
umask 077
ulimit -c 0
export PATH=/usr/local/bin:/usr/bin:/bin
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
unset PYTHONHOME PYTHONPATH C3_VISION_TOKEN secret
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

[[ $# == 7 && $(hostname -s) =~ ^(lyg0383|lyg0318)$ && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]
worker=$1 client=$2 port=$3 gpu=$4 run_id=$5 inventory=$6 engine=$7
base=/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline
shared=$base/shared_c2
hand=/mnt/ceph3/lsj/GeoRT/hand_landmarker.task
python=$base/shared_c3_client/venv/bin/python
[[ $gpu =~ ^[0-7]$ && ${SLURM_JOB_GPUS:-} == "$gpu" && ${SLURM_CPUS_PER_TASK:-} == 4 ]]
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-7]$ && $port =~ ^[1-9][0-9]{3,4}$ && $port -ge 1024 && $port -lt 65536 ]]
[[ $run_id =~ ^[A-Za-z0-9_-]{1,64}$ && $inventory =~ ^[a-f0-9]{64}$ && $engine =~ ^[a-f0-9]{64}$ ]]
for dir in "$worker" "$client"; do
    [[ $dir =~ ^$base/milestone_c3/[A-Za-z0-9_-]+$ && $(realpath -e "$dir") == "$dir" ]]
done
[[ ! "$worker" -ef "$client" && -x $python && -x $shared/venv/bin/python && -f $hand ]]
[[ -f $shared/c2b_models_config.json && -c /dev/nvidia$gpu ]]
command -v unshare >/dev/null
# The frozen server creates "token" in its cwd. Keep it off Ceph even on
# hosts with swap enabled. The parent unlinks it immediately after reading.
[[ $(stat -f -c %T /dev/shm) == tmpfs ]]
cd "$client"
export C3_ARCHIVE_ROOT="$client/archive" C3_OUTPUT_ROOT="$client/output"
export C3_ARCHIVE_LOGS="$client/archive/c2c_r2_remote_logs"
export C3_PUBLIC_ROOT="$client/archive/c2_latest/public"
export C3_SCENE_XML="$client/archive/c1_latest/private/scene_linux.xml"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl EGL_DEVICE_ID=0 MUJOCO_EGL_DEVICE_ID=0
[[ -f $C3_SCENE_XML && -d .git && ! -e output && ! -L output ]]
[[ $(git rev-parse HEAD) == 32f141fe2c775d44080f8b826a67e6e152e0e00d ]]
files=(c2_worker.py c3_vision_client.py c3_vision_server.py c3_contracts.py
       hardware_contracts.py perception.py perception_assets.py ops/c2/verify_remote_env.py)
"$python" -B - "$worker" "$inventory" "$engine" "${files[@]}" <<'PY'
from pathlib import Path
import sys
from c3_audit import PINS, source_digest
from c3_vision_client import engine_digest
from perception import regular, require, sha256, verify_public

root, inventory, engine, *files = sys.argv[1:]
root = Path(root)
require(source_digest() == Path("source.sha256").read_text().strip(), "Client build mismatch")
require(engine_digest(inventory) == engine, "Engine mismatch")
allowed = {*files, "ops", "ops/c2", "public"}
for path in root.rglob("*"):
    regular(path)
    require(path.relative_to(root).as_posix() in allowed or path.is_relative_to(root/"public"),
            "Unexpected worker input")
for name in files:
    require((root/name).read_bytes() == Path(name).read_bytes(), "Different worker bytes")
require(len(verify_public(root/"public")) == 52 and
        sha256((root/"public/transfer_manifest.json").read_bytes()) == PINS[0], "Wrong public bundle")
PY

bytes() { du --apparent-size -sb -- "$1" | cut -f1; }
free_bytes() { df -B1 --output=avail "$1" | tail -1; }
(( $(bytes "$worker") <= 368*1024**2 && $(free_bytes "$worker") >= 11*1024**3 ))
(( $(free_bytes "$client") >= 11*1024**3 ))
mkdir "$worker/tmp" output output/tmp
ram=$(mktemp -d /dev/shm/c3b.XXXXXXXX)
PREFLIGHT_RC=SKIPPED VALIDATE_RC=SKIPPED
server= active=
cleanup() {
    local rc=$?
    trap - EXIT
    trap '' TERM INT HUP
    unset secret
    if [[ -n $server ]]; then kill -TERM -- "-$server" 2>/dev/null || true; fi
    if [[ -n $active ]]; then kill -TERM "$active" 2>/dev/null || true; fi
    sleep 2
    if [[ -n $server ]]; then
        kill -KILL -- "-$server" 2>/dev/null || true
        wait "$server" || true
    fi
    if [[ -n $active ]]; then
        kill -KILL "$active" 2>/dev/null || true
        wait "$active" || true
    fi
    rm -rf -- "${ram:?}"
    printf 'PREFLIGHT_RC=%s VALIDATE_RC=%s EXIT=%s\n' "$PREFLIGHT_RC" "$VALIDATE_RC" "$rc"
    printf '%s\n' "$rc" > "$worker/application_exit"
    exit "$rc"
}
trap cleanup EXIT
trap 'exit 143' TERM INT HUP
within_limits() {
    (( SECONDS < 1740 && $(bytes "$worker/tmp") <= 320*1024**2 &&
       $(bytes "$worker") <= 992*1024**2 && $(bytes output) <= 500*1024**2 &&
       $(free_bytes "$worker") >= 10*1024**3 && $(free_bytes output) >= 10*1024**3 ))
}

# A fresh mount tree and PID namespace hide the client and host /proc.
# Retain the node network namespace for the server's loopback-only socket.
printf 'physical=%s device=cuda:0 job=%s\n' "$gpu" "$SLURM_JOB_ID"
deadline=$((SECONDS+180))
(
    cd /
    t=$worker/tmp
    exec env -i PATH="$PATH" SLURM_JOB_ID="$SLURM_JOB_ID" SLURM_JOB_GPUS="$gpu" \
        CUDA_VISIBLE_DEVICES="$CUDA_VISIBLE_DEVICES" HOME="$t" TMPDIR="$t" TEMP="$t" TMP="$t" \
        XDG_CACHE_HOME="$t/cache" HF_HOME="$t/hf" TORCH_HOME="$t/torch" TORCH_EXTENSIONS_DIR="$t/extensions" \
        MPLCONFIGDIR="$t/mpl" TRITON_CACHE_DIR="$t/triton" CUDA_CACHE_PATH="$t/cuda" \
        WARP_CACHE_PATH="$t/warp" NUMBA_CACHE_DIR="$t/numba" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 \
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 \
        TOKENIZERS_PARALLELISM=false XFORMERS_DISABLED=1 HF_HUB_DISABLE_XET=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        setsid unshare --user --map-root-user --mount --pid --fork --ipc --mount-proc --kill-child \
        bash -euo pipefail -s -- "$worker" "$client" "$ram" "$shared" "$hand" "$port" "${files[@]}" <<'NS'
worker=$1 client=$2 ram=$3 shared=$4 hand=$5 port=$6
shift 6
mount --make-rprivate /
# Assemble a fresh root so even the original Ceph archives stay out of view.
root=/tmp
mount -t tmpfs -o mode=0700,nosuid,nodev tmpfs "$root"
mkdir -p "$root$client" "$root$worker" "$root/tmp" "$root/proc" "$root/dev/shm"
mount --bind "$root$client" "$client"
[[ "$client" -ef "$root$client" && ! -e "$client/archive" && ! -e "$client/output" ]]

bind_ro() {
    local flags
    if [[ -d $1 ]]; then
        mkdir -p "$2"
    else
        mkdir -p "${2%/*}"
        touch "$2"
    fi
    mount --bind "$1" "$2"
    # Preserve locked VFS flags (including nosuid/nodev/noexec and atime).
    flags=$(findmnt -n -o VFS-OPTIONS --mountpoint "$2")
    mount -o "remount,bind,$flags,ro" "$1" "$2"
    [[ ,$(findmnt -n -o VFS-OPTIONS --mountpoint "$2"), == *,ro,* ]]
}
for item in /usr /bin /lib /lib64 /etc /sys/{bus,class,dev,devices,module} "$shared" "$hand"; do
    bind_ro "$item" "$root$item"
done
mount --bind /proc "$root/proc"
for dev in /dev/{null,zero,full,random,urandom} /dev/nvidia{ctl,uvm,uvm-tools,modeset,"$SLURM_JOB_GPUS"}; do
    if [[ -c $dev ]]; then
        touch "$root$dev"
        mount --bind "$dev" "$root$dev"
    fi
done
ln -s /proc/self/fd "$root/dev/fd"

# Keep the original worker available as a source until chroot. Only the
# tmpfs layer (ready.json and token) and the guarded scratch are writable.
mount --bind "$ram" "$root$worker"
for item in "$@" public; do
    bind_ro "$worker/$item" "$root$worker/$item"
done
t=$worker/tmp
mkdir "$root$t"
mount --bind "$t" "$root$t"
mount --bind "$t" "$root/tmp"
exec /usr/sbin/chroot "$root" /usr/bin/setpriv --no-new-privs --bounding-set=-all --inh-caps=-all \
    bash -euc '
        cd "$1"
        # Resolve only the read-only worker venv. The interpreter itself may
        # be a symlink to the system Python, so start from its containing venv.
        [[ ! -L ${2%/bin/python} ]]
        venv=$(realpath -e -- "${2%/bin/python}")
        shopt -s nullglob
        libs=("$venv"/lib/python*/site-packages/torch/lib)
        if (( ${#libs[@]} != 1 )); then
            echo "Expected one worker torch/lib directory" >&2
            exit 1
        fi
        lib=$(realpath -e -- "${libs[0]}")
        cpu=$(realpath -e -- "$lib/libtorch_cpu.so")
        [[ -d $lib && $lib == "$venv"/* && $lib != *:* &&
           -f $cpu && -r $cpu && $cpu == "$lib"/* ]]
        export LD_LIBRARY_PATH="$lib" MKL_NUM_THREADS=1
        timeout --foreground -k 2 30 "$2" -B -u - <<TORCH_CPU_SMOKE
import ctypes
from pathlib import Path
import os
import torch

lib = Path(os.environ["LD_LIBRARY_PATH"])
if Path(torch.__file__).resolve().parent != lib.parent:
    raise SystemExit("Torch import does not match the worker library directory")
ctypes.CDLL("libtorch_cpu.so")
x = torch.tensor([[1., 2.], [3., 4.]], device="cpu")
if not torch.backends.mkl.is_available() or not torch.equal(x @ x, torch.tensor([[7., 10.], [15., 22.]])):
    raise SystemExit("Worker Torch CPU/MKL smoke failed")
print("Worker Torch CPU/MKL smoke passed")
TORCH_CPU_SMOKE
        "$2" -B -u ops/c2/verify_remote_env.py --gpu-smoke --public-dir "$PWD/public"
        exec "$2" -B -u c3_vision_server.py --port "$3" --stereo-scale 0.5
    ' bash "$worker" "$shared/venv/bin/python" "$port" </dev/null
NS
) </dev/null > >(head -c 15728640 > "$worker/worker.log") 2>&1 &
server=$!
until [[ -f $ram/ready.json ]]; do
    kill -0 "$server" && within_limits || exit 75
    (( SECONDS < deadline )) || exit 124
    sleep 1
done
(( SECONDS <= deadline )) || exit 124
"$python" -B - "$ram/ready.json" "$engine" "$inventory" "$port" <<'PY'
from pathlib import Path
import sys
from c3_vision_client import BACKEND, SCHEMA, strict_json
from perception import require

path, engine, inventory, port = sys.argv[1:]
ready = strict_json(Path(path).read_bytes())
expected = dict(engine_digest=engine, inventory_digest=inventory, port=int(port),
                stereo_scale=.5, backend=BACKEND, schema=SCHEMA)
require(all(ready.get(k) == v for k, v in expected.items()), "Wrong server identity")
PY
cp "$ram/ready.json" "$worker/ready.json"
[[ -f $ram/token && ! -L $ram/token && $(stat -c %s "$ram/token") == 64 ]]
IFS= read -r -N 64 secret < "$ram/token"
rm -- "$ram/token"
[[ $secret =~ ^[a-f0-9]{64}$ ]]
unset BASH_REMATCH

export TMPDIR="$client/output/tmp" TMP="$client/output/tmp" TEMP="$client/output/tmp"
export HOME="$TMPDIR" XDG_CACHE_HOME="$TMPDIR/cache" CUDA_CACHE_PATH="$TMPDIR/cuda"
# EGL enumeration need not follow CUDA_VISIBLE_DEVICES. Require the actual
# current OpenGL context to interoperate with the only visible CUDA device.
"$python" -B - <<'PY'
import ctypes as c
import mujoco

ctx = mujoco.GLContext(1, 1)
ctx.make_current()
cuda = c.CDLL("libcuda.so.1")
count, device = c.c_uint(), c.c_int(-1)
if (cuda.cuInit(0) or cuda.cuDeviceGetCount(c.byref(count)) or count.value != 1 or
        cuda.cuGLGetDevices_v2(c.byref(count), c.byref(device), 1, 1) or
        count.value != 1 or device.value != 0):
    raise SystemExit("EGL device 0 does not match cuda:0")
ctx.free()
PY

run_client() {
    local rc=0
    ( export C3_VISION_TOKEN="$secret"
      exec "$python" -B "$client/c3b_live_validate.py" --port "$port" --inventory-digest "$inventory" "$@"
    ) > >(head -c 15728640 > "output/${1#--}.log") 2>&1 &
    active=$!
    while kill -0 "$active" 2>/dev/null; do
        kill -0 "$server" && within_limits || exit 75
        sleep 2
    done
    wait "$active" || rc=$?
    active=
    kill -0 "$server" && within_limits || exit 75
    return "$rc"
}
PREFLIGHT_RC=RUNNING
if run_client --smoke; then PREFLIGHT_RC=0; else PREFLIGHT_RC=$?; fi
(( PREFLIGHT_RC == 0 )) || exit "$PREFLIGHT_RC"
VALIDATE_RC=RUNNING
if run_client --run-id "$run_id"; then VALIDATE_RC=0; else VALIDATE_RC=$?; fi
exit "$VALIDATE_RC"
