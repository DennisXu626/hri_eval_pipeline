#!/bin/bash
#SBATCH --export=NONE
#SBATCH --job-name=hri_c2
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# C2b only. After approval, fresh Monica admission (<=60 s, >=32 GiB,
# shard available), host/quota/extension checks and verified upload:
# /opt/slurm/bin/sbatch --export=NONE --gres=gpu:<physical_index> \
#   --output=<run>/slurm-%j.log <run>/job.sh <run> <python> <config> [stereo_sgbm|foundation_stereo]
# No installation, network retrieval, compilation or retries.
set -euo pipefail
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin
[[ $# -ge 3 && $# -le 4 && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]
[[ ${SLURM_JOB_GPUS:-} =~ ^[0-7]$ && ${SLURM_CPUS_PER_TASK:-0} == 4 ]]
root=$1
python=$2
config=$3
stereo=${4:-stereo_sgbm}
[[ $root =~ ^/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/milestone_c/[a-zA-Z0-9_-]+$ ]]
[[ $(realpath -e "$root") == "$root" && -x $python && $python == /* && $config == /* && -f $config ]]
cd "$root"
[[ -f public/transfer_manifest.json && ! -e predictions && ! -e tmp ]]
free_bytes() { df -B1 --output=avail . | tail -1; }
bytes() { du --apparent-size -sb -- "$1" | cut -f1; }
(( $(free_bytes) >= 11*1024**3 && $(bytes .) <= 368*1024**2 ))
mkdir tmp
export TMPDIR="$root/tmp" TMP="$root/tmp" TEMP="$root/tmp" HOME="$root/tmp"
export XDG_CACHE_HOME="$TMPDIR/cache" HF_HOME="$TMPDIR/hf" TORCH_HOME="$TMPDIR/torch"
export MPLCONFIGDIR="$TMPDIR/mpl" TRITON_CACHE_DIR="$TMPDIR/triton" CUDA_CACHE_PATH="$TMPDIR/cuda"
export WARP_CACHE_PATH="$TMPDIR/warp" NUMBA_CACHE_DIR="$TMPDIR/numba" PYTHONNOUSERSITE=1
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
ulimit -c 0
# At most 15 MiB of application log. A full pipe fails closed.
printf 'physical=%s device=cuda:0 job=%s\n' "$SLURM_JOB_GPUS" "$SLURM_JOB_ID"
setsid timeout -k 5 1740 "$python" -B -u c2_worker.py --backend gpu --public-dir "$root/public" \
  --output-dir "$root" --config "$config" --stereo "$stereo" \
  > >(head -c 15728640 > worker.log) 2>&1 &
worker=$!
stop_worker() {
    kill -TERM -- "-$worker" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$worker" 2>/dev/null || true
}
trap 'stop_worker; exit 143' TERM INT
within_limits() {
    (( $(bytes tmp) <= 320*1024**2 && $(bytes .) <= 992*1024**2 && $(free_bytes) >= 10*1024**3 ))
}
while kill -0 "$worker" 2>/dev/null; do
    if ! within_limits; then
        stop_worker
        echo 'Storage guard tripped' >&2
        exit 75
    fi
    sleep 2
done
status=0
wait "$worker" || status=$?
trap - TERM INT
printf '%s\n' "$status" > application_exit
within_limits
[[ $status == 0 && -f predictions/manifest.json ]]
