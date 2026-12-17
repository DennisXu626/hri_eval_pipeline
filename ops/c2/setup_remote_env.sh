#!/bin/bash
# Run on lyg0318 after approval from a verified upload. No GPU access required.
# A repeat verifies a frozen setup instead of refreshing or overwriting it.
set -euo pipefail
umask 077
ulimit -c 0
root=/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/shared_c2
base=/mnt/ceph/envs/ms3/bin/python
src=/mnt/ceph3/lsj/nvdiffrast
bundle=$(cd "$(dirname "$0")/../.." && pwd -P)
cache=$root/tmp_cache
python=$root/venv/bin/python
repos=$root/repos
weights=$root/weights
export PATH=/usr/local/bin:/usr/bin:/bin
[[ $(hostname -s) == lyg0318 && -x $base && -r /mnt/ceph3/lsj/GeoRT/hand_landmarker.task ]]
[[ -f $bundle/public/transfer_manifest.json && -f $bundle/c2_worker.py ]]
[[ $(realpath -m "$root") == "$root" && $(realpath -m "$cache") == "$cache" ]]
free_ok() { (( $(df -B1 --output=avail /mnt/ceph2 | tail -1) >= 20*1024**3 )); }
size() { du --apparent-size -sb -- "$1" | cut -f1; }
within_limits() {
    local scratch total
    scratch=$(size "$cache") && total=$(size "$root") && free_ok &&
        (( scratch <= 8*1024**3 && total <= 18*1024**3 ))
}
free_ok
mkdir -p "$cache"
[[ $(realpath -e "$root") == "$root" && $(stat -c %d "$root") == "$(stat -c %d /mnt/ceph2)" ]]
for dir in "$root/venv" "$repos" "$weights" "$root/setup.lock" "$cache/setup.log" \
           "$cache/setup.previous.log" "$cache/nvdiffrast" "$repos/nvdiffrast" \
           "$weights"/{grounding_dino_tiny,sam2_1_small,foundationpose,foundationstereo}; do
    [[ $(realpath -m "$dir") == "$dir" ]]
done
export HOME="$cache" TMPDIR="$cache" TMP="$cache" TEMP="$cache" XDG_CACHE_HOME="$cache/xdg"
export HF_HOME="$cache/hf" HF_HUB_CACHE="$cache/hf/hub" TORCH_HOME="$cache/torch"
export TORCH_EXTENSIONS_DIR="$cache/extensions" MPLCONFIGDIR="$cache/mpl" CUDA_CACHE_PATH="$cache/cuda"
export TRITON_CACHE_DIR="$cache/triton" WARP_CACHE_PATH="$cache/warp" NUMBA_CACHE_DIR="$cache/numba"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PIP_NO_CACHE_DIR=1 PIP_CONFIG_FILE=/dev/null
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_RETRIES=5 PIP_DEFAULT_TIMEOUT=600 GIT_TERMINAL_PROMPT=0
export PIP_INDEX_URL=${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com} HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
export HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=20 XFORMERS_DISABLED=1
export TORCH_CUDA_ARCH_LIST="8.0" MAX_JOBS=2 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset PYTHONPATH PYTHONHOME PIP_TARGET PIP_PREFIX PIP_USER PIP_CONSTRAINT TRANSFORMERS_CACHE
unset HUGGINGFACE_HUB_CACHE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE PYTHONOPTIMIZE GIT_DIR GIT_WORK_TREE
cd "$bundle"

# Keep interrupted builds and the last two bounded logs. No automatic restarts.
if [[ $# == 0 ]]; then
    exec 9>>"$root/setup.lock"
    flock -n 9
    within_limits
    if [[ -f $cache/setup.log ]]; then mv -f "$cache/setup.log" "$cache/setup.previous.log"; fi
    setsid timeout -k 10 5400 bash "$bundle/ops/c2/setup_remote_env.sh" --build \
        > >(head -c 8388608 > "$cache/setup.log") 2>&1 &
    pid=$!
    stop_build() {
        kill -TERM -- "-$pid" 2>/dev/null || true
        sleep 2
        kill -KILL -- "-$pid" 2>/dev/null || true
    }
    trap 'stop_build; exit 143' TERM INT HUP
    while kill -0 "$pid" 2>/dev/null; do
        if ! within_limits; then
            stop_build
            echo 'Setup storage limit' >&2
            exit 75
        fi
        sleep 3
    done
    status=0
    wait "$pid" || status=$?
    trap - TERM INT HUP
    within_limits
    printf 'setup exit=%s bytes=%s log=%s/setup.log\n' "$status" "$(size "$root")" "$cache"
    exit "$status"
fi
[[ $# == 1 && $1 == --build && $(readlink /proc/$$/fd/9) == "$root/setup.lock" ]] && flock -n 9 || exit 64
export PATH="$root/venv/bin:$PATH"
verify=( "$python" -B ops/c2/verify_remote_env.py --public-dir "$bundle/public" )
if [[ -f $root/c2b_models_config.json ]]; then
    "${verify[@]}"
    exit 0
fi
for tool in git gcc g++ curl; do command -v "$tool"; done
for cuda in /usr/local/cuda /usr/local/cuda-12.4; do
    if [[ -x $cuda/bin/nvcc ]]; then export CUDA_HOME="$cuda"; break; fi
done
[[ -x ${CUDA_HOME:?Missing CUDA toolkit}/bin/nvcc ]]
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
mkdir -p "$repos" "$weights"/{grounding_dino_tiny,sam2_1_small,foundationpose,foundationstereo}
if [[ ! -x $python || ! -x $root/venv/bin/pip ]]; then
    "$base" -B -m venv --system-site-packages "$root/venv"
fi
"$python" -B - "$root/venv" <<'PY'
from pathlib import Path
import sys, sysconfig
venv = Path(sys.argv[1])
assert Path(sys.prefix) == venv and sys.prefix != sys.base_prefix
assert Path(sysconfig.get_path("purelib")).resolve().is_relative_to(venv)
assert "include-system-site-packages = true" in (venv/"pyvenv.cfg").read_text()
PY
install_private() { "$python" -m pip install --require-virtualenv --no-cache-dir --retries 5 --timeout 600 "$@"; }
cat > "$cache/constraints.txt" <<'PINS'
numpy==2.2.5
transformers==4.53.3
scipy==1.15.3
huggingface-hub>=0.34,<1
PINS
install_private -c "$cache/constraints.txt" 'setuptools>=70,<81' wheel 'pybind11>=2.12' ninja \
    'mediapipe==0.10.32' omegaconf hydra-core 'gdown==6.0.0' huggingface_hub \
    imageio scikit-image 'open3d>=0.19' 'warp-lang>=1.6,<1.9' packaging kornia_rs \
    transformations ruamel.yaml h5py iopath fvcore joblib pandas matplotlib \
    scikit-learn psutil tqdm safetensors einops
install_private --no-deps 'timm>=1.0,<1.1' kornia
"$python" -B - <<'PY'
import torch, torchvision, timm, kornia
assert torch.__version__ == "2.7.1+cu126", torch.__version__
assert torchvision.__version__ == "0.22.1+cu126", torchvision.__version__
PY

# Fetch only on first installation. A failed initial fetch can resume in place.
checkout() {
    local url="https://github.com/$1.git" dst="$repos/${1##*/}"
    [[ $(realpath -m "$dst") == "$dst" ]]
    if [[ ! -d $dst/.git ]]; then git init -q "$dst"; fi
    if ! git -C "$dst" remote get-url origin >/dev/null 2>&1; then
        git -C "$dst" remote add origin "$url"
    fi
    [[ $(git -C "$dst" remote get-url origin) == "$url" ]]
    if ! git -C "$dst" rev-parse --verify HEAD >/dev/null 2>&1; then
        local attempt
        for attempt in 1 2 3; do
            if git -C "$dst" -c http.version=HTTP/1.1 -c http.postBuffer=524288000 \
                    -c http.lowSpeedLimit=256 -c http.lowSpeedTime=120 fetch --depth=1 origin HEAD; then
                break
            fi
            [[ $attempt -lt 3 ]] || return 128
            sleep 5
        done
        git -C "$dst" checkout --detach FETCH_HEAD
    fi
    git -C "$dst" diff --quiet HEAD --
    git -C "$dst" rev-parse HEAD
}
checkout NVlabs/FoundationPose
checkout NVlabs/FoundationStereo
checkout facebookresearch/dinov2
checkout facebookresearch/sam2
checkout facebookresearch/pytorch3d
# Old nvdiffrast releases JIT-compile on first GPU use. Require the AOT extension.
if [[ ! -d $repos/nvdiffrast && -r $src/setup.py && -d $src/.git ]] &&
        grep -q CUDAExtension "$src/setup.py" && git -C "$src" rev-parse --verify HEAD >/dev/null 2>&1; then
    mkdir -p "$cache/nvdiffrast"
    # Export tracked files only. Never run pip against a shared checkout or its build links.
    git -C "$src" archive HEAD | tar -x -C "$cache/nvdiffrast"
    [[ -z $(find "$cache/nvdiffrast" -type l -print -quit) ]]
    mv "$cache/nvdiffrast" "$repos/nvdiffrast"
fi
if [[ ! -f $repos/nvdiffrast/setup.py ]]; then checkout NVlabs/nvdiffrast; fi
export FORCE_CUDA=1 SAM2_BUILD_CUDA=0
for pkg in nvdiffrast pytorch3d sam2; do
    if [[ ! -f $root/venv/.$pkg-built ]]; then
        install_private --no-build-isolation --no-deps "$repos/$pkg"
        touch "$root/venv/.$pkg-built"
    fi
done
# The worker supplies the torch cluster_poses fallback when mycpp is unavailable.
"$python" -B - <<'PY'
from pathlib import Path
import os
import shutil
import gdown
from huggingface_hub import snapshot_download
from ops.c2.verify_remote_env import DINO, REFINER, SCORER, layout

cfg, _ = layout()
dino_dir = Path(cfg["dino_dir"])
if not all((dino_dir / name).is_file() and (dino_dir / name).stat().st_size > 0 for name in DINO):
    last_err = None
    for attempt in range(1, 7):
        if attempt >= 4:
            os.environ["HF_ENDPOINT"] = "https://huggingface.co"
        try:
            snapshot = Path(snapshot_download("IDEA-Research/grounding-dino-tiny",
                                              local_dir=Path(os.environ["TMPDIR"])/"dino_snapshot",
                                              allow_patterns=list(DINO), max_workers=1))
            for filename in DINO:
                dest = dino_dir / filename
                assert not dest.is_symlink()
                shutil.copyfile(snapshot / filename, dest)
            last_err = None
            break
        except Exception as exc:
            last_err = exc
            import time
            time.sleep(5)
    if last_err is not None:
        raise last_err

def drive(folder, targets):
    import time
    pending = {name: dest for name, dest in targets.items() if not dest.is_file()}
    if not pending:
        return
    entries = None
    for attempt in range(1, 5):
        try:
            entries = gdown.download_folder(id=folder, skip_download=True, use_cookies=False, quiet=True)
            break
        except Exception:
            if attempt == 4:
                raise
            time.sleep(5)
    for name, dest in pending.items():
        assert dest.resolve() == dest
        matches = [entry.id for entry in entries if entry.path == name]
        if len(matches) != 1:
            raise RuntimeError(f"Missing or ambiguous official file {name}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        ok = False
        for attempt in range(1, 5):
            try:
                if gdown.download(id=matches[0], output=str(dest), quiet=True, resume=True, use_cookies=False):
                    ok = True
                    break
            except Exception:
                if attempt == 4:
                    raise
            time.sleep(5)
        if not ok:
            raise RuntimeError(name)

fp = Path(cfg["fp_refiner"]).parents[1]
drive("1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i",
      {f"{run}/{file}": fp/run/file for run in (REFINER, SCORER) for file in ("config.yml", "model_best.pth")})
drive("1VhPebc_mMxWKccrv7pdQLTvXYVcLYpsf",
      {"23-51-11/"+Path(cfg[k]).name: Path(cfg[k]) for k in ("stereo_checkpoint", "stereo_config")})
for run in (REFINER, SCORER):
    link = Path(cfg["fp_root"])/"weights"/run
    link.parent.mkdir(exist_ok=True)
    if not link.is_symlink():
        link.symlink_to(fp/run, target_is_directory=True)
    assert link.resolve(strict=True) == fp/run
PY
sam=$weights/sam2_1_small/sam2.1_hiera_small.pt
if [[ ! -s $sam ]]; then
    for attempt in 1 2 3 4 5 6; do
        url="https://hf-mirror.com/facebook/sam2.1-hiera-small/resolve/main/${sam##*/}"
        if [[ $attempt -gt 3 ]]; then
            url="https://huggingface.co/facebook/sam2.1-hiera-small/resolve/main/${sam##*/}"
        fi
        if curl -fLsS --http1.1 --connect-timeout 30 --max-time 600 --retry 5 --retry-delay 5 --retry-all-errors -C - -o "$sam.part" "$url"; then
            mv "$sam.part" "$sam"
            break
        fi
        echo "sam2 curl attempt $attempt failed, retrying..."
        sleep 5
    done
    [[ -s $sam ]]
fi
"${verify[@]}" --freeze
