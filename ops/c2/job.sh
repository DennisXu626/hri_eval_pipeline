#!/bin/bash
#SBATCH --export=NONE
#SBATCH --job-name=hri_c2
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# C2b default. Override with sbatch --export=C2_DUAL_SCALE=1 for C2c.
# After approval, fresh Monica admission (<=60 s, >=32 GiB,
# shard available), host/quota/extension checks and verified upload:
# /opt/slurm/bin/sbatch --export=NONE --gres=gpu:<physical_index> \
#   --output=<run>/slurm-%j.log <run>/job.sh <run>
# Prebuilt extensions only. Warp kernel cache stays inside the run.
set -euo pipefail
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin
[[ $# == 1 && $(hostname -s) =~ ^(lyg0318|lyg0383)$ && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]
[[ ${SLURM_JOB_GPUS:-} =~ ^[0-7]$ && ${SLURM_CPUS_PER_TASK:-0} == 4 ]]
root=$1
shared=/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/shared_c2
python=$shared/venv/bin/python
config=$shared/c2b_models_config.json
[[ $root =~ ^/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/milestone_c/[a-zA-Z0-9_-]+$ ]]
[[ $(realpath -e "$root") == "$root" && -x $python && $python == /* && $config == /* && -f $config ]]
cd "$root"
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
[[ -f public/transfer_manifest.json && ! -e predictions && ! -e predictions_sgbm && ! -e tmp ]]
export C2_DUAL_SCALE=${C2_DUAL_SCALE:-0}
[[ $C2_DUAL_SCALE =~ ^[01]$ && ! -e predictions_gpu && ! -e predictions_gpu_half ]]
free_bytes() { df -B1 --output=avail . | tail -1; }
bytes() { du --apparent-size -sb -- "$1" | cut -f1; }
(( $(free_bytes) >= 11*1024**3 && $(bytes .) <= 368*1024**2 ))
mkdir tmp
export TMPDIR="$root/tmp" TMP="$root/tmp" TEMP="$root/tmp" HOME="$root/tmp"
export XDG_CACHE_HOME="$TMPDIR/cache" HF_HOME="$TMPDIR/hf" TORCH_HOME="$TMPDIR/torch"
export TORCH_EXTENSIONS_DIR="$TMPDIR/extensions" XFORMERS_DISABLED=1 HF_HUB_DISABLE_XET=1
export MPLCONFIGDIR="$TMPDIR/mpl" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
export WARP_CACHE_PATH="$TMPDIR/warp" NUMBA_CACHE_DIR="$TMPDIR/numba" PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
# At most 15 MiB of application log. A full pipe fails closed.
printf 'physical=%s device=cuda:0 job=%s\n' "$SLURM_JOB_GPUS" "$SLURM_JOB_ID"
export root python config
setsid timeout -k 5 1740 bash -eu -c '
    timeout --foreground -k 5 180 "$python" -B -u ops/c2/verify_remote_env.py --gpu-smoke --public-dir "$root/public"
    comparison=--compare-sgbm
    if [[ $C2_DUAL_SCALE == 1 ]]; then comparison=--compare-half; fi
    exec "$python" -B -u c2_worker.py --backend gpu --public-dir "$root/public" \
        --output-dir "$root" --config "$config" --stereo foundation_stereo --stereo-scale 1.0 "$comparison"
' > >(head -c 15728640 > worker.log) 2>&1 &
worker=$!
stop_worker() {
    kill -TERM -- "-$worker" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$worker" 2>/dev/null || true
}
trap 'stop_worker; exit 143' TERM INT
within_limits() {
    local scratch total free
    scratch=$(bytes tmp) && total=$(bytes .) && free=$(free_bytes) &&
        (( scratch <= 320*1024**2 && total <= 992*1024**2 && free >= 10*1024**3 ))
}
while kill -0 "$worker" 2>/dev/null; do
    if ! within_limits; then
        stop_worker
        echo 75 > application_exit
        echo 'Storage guard tripped' >&2
        exit 75
    fi
    sleep 2
done
status=0
wait "$worker" || status=$?
trap - TERM INT
if ! within_limits; then status=75; fi
if [[ $status == 0 ]]; then
    "$python" -B - <<'PY' || status=$?
import json
from pathlib import Path
import os
passes = (("predictions_gpu", "foundation_stereo", 1.), ("predictions_gpu_half", "foundation_stereo", .5)) \
    if os.environ["C2_DUAL_SCALE"] == "1" else (("predictions", "foundation_stereo", 1.), ("predictions_sgbm", "stereo_sgbm", 1.))
for folder, stereo, scale in passes:
    if not (Path(folder)/"manifest.json").is_file():
        raise ValueError("Missing prediction manifest")
    runtime = json.loads((Path(folder)/"runtime.json").read_bytes())
    if runtime["updates"] != 52 or runtime["sequences"] != 25:
        raise ValueError("Incomplete comparison")
    if runtime["stereo"] != stereo or runtime["stereo_scale"] != scale:
        raise ValueError("Wrong comparison")
    print(runtime["stereo"], "scale", scale, "updates", runtime["updates"], "valid",
          sum(t["status"] == "VALID" for t in runtime["timings_ms"]),
          "peak allocated GiB", round(runtime["peak_allocated_gpu_gib"], 3),
          "peak RSS GiB", round(runtime["peak_rss_gib"], 3))
PY
fi
printf '%s\n' "$status" > application_exit
exit "$status"
