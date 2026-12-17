"""Freeze Option A only after an offline CPU check. CUDA smoke requires Pair Slurm."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from perception import require, verify_public

ROOT = Path("/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/shared_c2")
HAND = Path("/mnt/ceph3/lsj/GeoRT/hand_landmarker.task")
CONFIG = ROOT / "c2b_models_config.json"
SAM = "configs/sam2.1/sam2.1_hiera_s.yaml"
DINO = ("config.json", "model.safetensors", "preprocessor_config.json", "tokenizer.json",
        "tokenizer_config.json", "vocab.txt", "special_tokens_map.json", "added_tokens.json")
REFINER, SCORER = "2023-10-28-18-33-37", "2024-01-11-20-02-45"


def layout():
    repos, weights = ROOT / "repos", ROOT / "weights"
    stereo = weights / "foundationstereo/pretrained_models/23-51-11"
    pose = weights / "foundationpose"
    paths = dict(fp_root=repos / "FoundationPose", stereo_root=repos / "FoundationStereo",
                 dinov2_root=repos / "dinov2", sam_root=repos / "sam2",
                 dino_dir=weights / "grounding_dino_tiny", hand_task=HAND,
                 sam_checkpoint=weights / "sam2_1_small/sam2.1_hiera_small.pt",
                 fp_refiner=pose / REFINER / "model_best.pth", fp_scorer=pose / SCORER / "model_best.pth",
                 stereo_checkpoint=stereo / "model_best_bp2.pth", stereo_config=stereo / "cfg.yaml")
    files = {p for k, p in paths.items() if not k.endswith(("_dir", "_root"))}
    files.update(paths["dino_dir"] / name for name in DINO)
    files.update(pose / run / "config.yml" for run in (REFINER, SCORER))
    files.update([paths["fp_root"] / "estimater.py", paths["fp_root"] / "Utils.py",
                  paths["stereo_root"] / "core/foundation_stereo.py", paths["stereo_root"] / "Utils.py",
                  paths["dinov2_root"] / "hubconf.py", paths["sam_root"] / "sam2" / SAM])
    return dict(schema="hri.c2b.v1", sam_config=SAM, **{key: str(p) for key, p in paths.items()}), files


def fingerprint(path):
    require(path.resolve(strict=True) == path and path.is_file() and path.stat().st_size > 0,
            f"Missing, empty or redirected file {path}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return dict(bytes=path.stat().st_size, sha256=digest.hexdigest())


def validate_config(config):
    expected, files = layout()
    require(isinstance(config, dict) and set(config) == set(expected) | {"files"} and
            all(config[k] == value for k, value in expected.items()), "Invalid C2b model paths or schema")
    inventory = config["files"]
    require(isinstance(inventory, dict) and set(inventory) == {str(p) for p in files}, "Incomplete inventory")
    for path in files:
        meta = inventory[str(path)]
        require(isinstance(meta, dict) and type(meta.get("bytes")) is int and meta["bytes"] > 0
                and re.fullmatch("[0-9a-f]{64}", str(meta.get("sha256"))) and meta == fingerprint(path),
                f"Model integrity failure {path}")
    for key in ("fp_refiner", "fp_scorer"):
        target = Path(config[key]).parent
        link = Path(config["fp_root"]) / "weights" / target.name
        require(link.resolve(strict=True) == target, "FoundationPose weight path mismatch")


def require_slurm():
    require(os.environ.get("SLURM_JOB_ID", "").isdigit() and
            re.fullmatch("[0-7]", os.environ.get("SLURM_JOB_GPUS", "")), "Slurm allocation required")


def verify(config, public, gpu):
    import torch
    import torchvision
    import numpy as np
    import cv2
    import gdown, huggingface_hub, imageio, skimage, pybind11, ninja, open3d, trimesh, transformers
    import timm, kornia, warp, h5py, transformations, pytorch3d._C
    import nvdiffrast.torch as dr
    import mediapipe as mp
    from omegaconf import OmegaConf
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    from c2_worker import (legacy_numpy, pose_api, run, stereo_api, stereo_model, stereo_sgbm,
                           trusted_pose_load)

    require(Path(sys.prefix) == ROOT / "venv" and sys.prefix != sys.base_prefix and
            torch.__version__ == "2.7.1+cu126" and torchvision.__version__ == "0.22.1+cu126" and
            np.__version__ == "2.2.5" and transformers.__version__ == "4.53.3", "Unexpected private environment")
    tasks = verify_public(public)
    frames = {json.loads((public / name).read_bytes())["robot_head_left"] for name in tasks}
    require(len(tasks) == 52 and len(frames) == 48, "Expected frozen C2 public bundle")
    with legacy_numpy():
        with stereo_api(config):
            OmegaConf.load(config["stereo_config"])
        _, _, _, erode, bilateral = pose_api(config)
        for key in ("fp_refiner", "fp_scorer"):
            OmegaConf.load(Path(config[key]).with_name("config.yml"))
        if gpu:
            require(torch.cuda.device_count() == 1 and torch.cuda.get_device_capability(0) == (8, 0),
                    "Expected one bound A100")
            ctx = dr.RasterizeCudaContext(device="cuda:0")
            depth = bilateral(erode(np.ones((32, 32), np.float32), device="cuda:0"), device="cuda:0")
            require(np.isfinite(depth).all() and depth[16, 16] > 0 and ctx is not None, "CUDA filter smoke")
            torch.cuda.synchronize()
            require(torch.cuda.mem_get_info()[0] >= 4*2**30, "CUDA reserve")
            return

        # Build on CPU to catch missing local text/vision encoders and checkpoint mismatches.
        AutoProcessor.from_pretrained(config["dino_dir"], local_files_only=True)
        AutoModelForZeroShotObjectDetection.from_pretrained(config["dino_dir"], local_files_only=True).eval()
        SAM2ImagePredictor(build_sam2(SAM, config["sam_checkpoint"], device="cpu"))
        stereo_model(config)
        with trusted_pose_load(torch, config):
            for key in ("fp_refiner", "fp_scorer"):
                require(isinstance(torch.load(config[key], map_location="cpu"), dict), "Pose checkpoint")
        image = np.zeros((256, 320, 3), np.uint8)
        require(stereo_sgbm(image, image).shape == image.shape[:2], "SGBM shape")
        vision = mp.tasks.vision
        opts = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=config["hand_task"]),
                                           running_mode=vision.RunningMode.IMAGE)
        with vision.HandLandmarker.create_from_options(opts) as detector:
            detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=image))
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        smoke = run(public, tmp)
        require(smoke["updates"] == 52 and smoke["sequences"] == 25, "CPU dry run")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-dir", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--freeze", action="store_true")
    mode.add_argument("--gpu-smoke", action="store_true")
    args = parser.parse_args()
    if args.gpu_smoke:
        require_slurm()
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[key] = "1"
    if args.freeze:
        require(not CONFIG.exists(), "Refusing to replace frozen inventory")
        config, paths = layout()
        config["files"] = {str(path): fingerprint(path) for path in paths}
    else:
        config = json.loads(CONFIG.read_bytes())
    validate_config(config)
    verify(config, args.public_dir.absolute(), args.gpu_smoke)
    if args.freeze:
        partial = CONFIG.with_suffix(".partial")
        require(not partial.is_symlink(), "Redirected config")
        partial.write_text(json.dumps(config, indent=2, sort_keys=True)+"\n", encoding="utf-8")
        partial.replace(CONFIG)
    print("C2b verified", "cuda:0" if args.gpu_smoke else "CPU", len(config["files"]), "files")


if __name__ == "__main__":
    main()
