#!/bin/bash
#SBATCH --export=NONE
#SBATCH --job-name=hri_c3
#SBATCH --cpus-per-task=4
#SBATCH --time=00:30:00
#SBATCH --no-requeue
# Approved submit host only, after a fresh Monica Index and shard check.
# /opt/slurm/bin/sbatch --export=NONE --gres=gpu:<INDEX> --output=<run>/slurm-%j.log <run>/ops/c3/serve.sh <run> <port> <INDEX>
# Prebuilt extensions only. Warp kernel cache stays inside the run.
set -euo pipefail
umask 077
export PATH=/usr/local/bin:/usr/bin:/bin
[[ $# == 3 && $(hostname -s) =~ ^(lyg0318|lyg0383)$ && ${SLURM_JOB_ID:-} =~ ^[0-9]+$ ]]
[[ ${SLURM_JOB_GPUS:-} =~ ^[0-7]$ && ${SLURM_CPUS_PER_TASK:-0} == 4 ]]
root=$1
shared=/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/shared_c2
python=$shared/venv/bin/python
config=$shared/c2b_models_config.json
[[ $root =~ ^/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/milestone_c3/[a-zA-Z0-9_-]+$ ]]
[[ $(realpath -e "$root") == "$root" && -x $python && $python == /* && $config == /* && -f $config ]]
cd "$root"
unset PYTHONHOME PYTHONPATH TRANSFORMERS_CACHE HUGGINGFACE_HUB_CACHE
port=$2
[[ $port =~ ^[1-9][0-9]{3,4}$ && $port -lt 65536 && $SLURM_JOB_GPUS == "$3" ]]
[[ ${CUDA_VISIBLE_DEVICES:-} =~ ^[0-7]$ ]]
[[ -f public/transfer_manifest.json && -f c3_vision_server.py && ! -e tmp ]]
for dest in token ready.json ready.partial worker.log application_exit tmp; do
    [[ ! -e $dest && ! -L $dest ]]
done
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
export root python port
setsid timeout --foreground -k 5 1740 bash -eu -c '
    timeout --foreground -k 5 180 "$python" -B -u ops/c2/verify_remote_env.py --gpu-smoke --public-dir "$root/public"
    exec "$python" -B -u c3_vision_server.py --port "$port" --stereo-scale 0.5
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
printf '%s\n' "$status" > application_exit
exit "$status"
