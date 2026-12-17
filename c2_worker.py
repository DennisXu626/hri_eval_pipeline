"""Offline-only public inference runner. Python 3.10+, no simulator dependencies.

GPU runs require the frozen Option A inventory from ops/c2/verify_remote_env.py.
"""
import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import inspect
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from hardware_contracts import DIGITS, HEAD, HEIGHT, WIDTH, EstimatedPose
from perception import (Budget, SyntheticPerceptionBackend, VisionPacket, canonical_pose,
                        depth_from_disparity, depth_supported, encode, invalid, png,
                        pose_matrix, pose_state, require, rigid, transform_points,
                        triangulate, verify_public)
from perception_assets import sha256


def read_packet(root, name):
    packet = VisionPacket(**json.loads((root / name).read_bytes()))
    rgb = {}
    for eye in HEAD:
        with Image.open(root / getattr(packet, eye)) as im:
            require(im.format == "PNG" and im.mode == "RGB" and im.size == (WIDTH, HEIGHT), "RGB8 expected")
            rgb[eye] = np.asarray(im)
    return replace(packet, **rgb)


def stereo_sgbm(left, right):
    import cv2
    cv2.setNumThreads(1)
    matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=160, blockSize=5,
                                   P1=8*3*25, P2=32*3*25, uniquenessRatio=8, disp12MaxDiff=1)
    return matcher.compute(left, right).astype(np.float32)/16


def native_disparity(disparity, width=WIDTH, height=HEIGHT):
    """Unpadded working pixels -> native horizontal pixels, including rounded sizes."""
    d = np.asarray(disparity, dtype=np.float32)
    require(d.ndim == 2 and min(d.shape) > 0, "Invalid disparity")
    if d.shape == (height, width):
        return d
    resized = Image.fromarray(d).resize((width, height), Image.Resampling.BILINEAR)
    return np.asarray(resized) * (width / d.shape[1])


class FoundationStereo:
    def __init__(self, model, padder, iterations=32, scale=1.):
        require(0 < scale <= 1, "Invalid stereo scale")
        self.model, self.padder, self.iterations = model, padder, iterations
        self.size = (round(WIDTH*scale), round(HEIGHT*scale))

    def __call__(self, left, right):
        import torch

        def tensor(rgb):
            if self.size != (WIDTH, HEIGHT):
                rgb = np.asarray(Image.fromarray(rgb).resize(self.size, Image.Resampling.BILINEAR))
            # The network normalizes RGB internally, with input range [0, 255].
            return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to("cuda:0")

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            a, b = tensor(left), tensor(right)
            padder = self.padder(a.shape, divis_by=32, force_square=False)
            disp = self.model.forward(*padder.pad(a, b), iters=self.iterations, test_mode=True)
            grid = padder.unpad(disp.float()).cpu().numpy().squeeze()
        require(grid.shape == self.size[::-1], "Unexpected stereo output grid")
        return native_disparity(grid)


def stereo_depth(matcher, left, right):
    forward = matcher(left, right)
    reverse = matcher(right[:, ::-1].copy(), left[:, ::-1].copy())[:, ::-1]
    return depth_from_disparity(forward, reverse)


def grounded_boxes(processor, outputs, input_ids, size):
    post = processor.post_process_grounded_object_detection
    params = inspect.signature(post).parameters
    key = "threshold" if "threshold" in params else "box_threshold"
    require(key in params, "Unsupported Grounding DINO processor")
    return post(outputs, input_ids=input_ids, text_threshold=.25, target_sizes=[size], **{key: .3})[0]


class GroundedSAM2:
    """Detector returns [(xyxy, score)]. Only per-eye current-image SAM state."""
    def __init__(self, detect, predictor):
        self.detect, self.predictor = detect, predictor
        self.reset()

    def reset(self):
        self.boxes = {}
        self.scores = {}

    def reproject(self, p, base_pose, vertices):
        camera_pose = np.linalg.inv(p.T_base_from_left) @ base_pose
        for index, eye in enumerate(HEAD):
            uv = project(vertices, camera_pose, p.K, index*p.baseline_m)
            box = np.clip([uv.min(0), uv.max(0)], 0, [WIDTH-1, HEIGHT-1])
            if (box[1] <= box[0]).any():
                self.reset()
                return
            self.boxes[eye] = box.flatten()

    def update(self, p, timed):
        masks, scores = [], []
        for eye in HEAD:
            rgb = getattr(p, eye)
            if eye not in self.boxes or p.frame_index % 5 == 0:
                boxes = timed("dino", self.detect, rgb, p.object_prompt)
                if len(boxes) != 1:
                    return None, 0., "AMBIGUOUS_IDENTITY" if boxes else "NO_DETECTION"
                self.boxes[eye], self.scores[eye] = boxes[0]

            def segment():
                self.predictor.set_image(rgb)
                return self.predictor.predict(box=np.asarray(self.boxes[eye]), multimask_output=False)

            masks_out, conf, _ = timed("sam2", segment)
            mask = np.asarray(masks_out).reshape(HEIGHT, WIDTH).astype(bool)
            y, x = np.where(mask)
            score = min(float(np.ravel(conf)[0]), float(self.scores[eye]))
            if not x.size or not .3 <= score <= 1:
                return None, 0., "TRACK_LOST"
            self.boxes[eye] = [x.min(), y.min(), x.max(), y.max()]
            masks.append(mask)
            scores.append(score)
        l, r = [np.mean(np.where(m), axis=1) for m in masks]
        if l[1] <= r[1] or abs(l[0]-r[0]) > 25:
            return None, 0., "AMBIGUOUS_IDENTITY"
        return masks, min(scores), "VALID"


class FoundationPose:
    """Native outputs are canonical. pose_last is tracker-owned and centered."""
    def __init__(self, estimator, center, filter_depth=None, torch_module=None):
        self.estimator, self.center, self.filter = estimator, center, filter_depth
        self.torch = torch_module
        self.reset()

    def reset(self):
        self.tracking = False
        self.estimator.pose_last = None

    def update(self, packet, depth, mask):
        filtered = self.filter(depth) if self.filter is not None else None
        if not depth_supported(depth, mask, filtered):
            self.reset()
            return None
        k, rgb = np.array(packet.K), packet.robot_head_left
        if self.torch is not None:
            original_type = self.torch.empty(0).type()
        try:
            if self.tracking:
                result = self.estimator.track_one(rgb, depth, k, iteration=2)
            else:
                result = self.estimator.register(k, rgb, depth, mask, iteration=5)
        finally:
            # Upstream refinement changes the global default tensor type to CUDA.
            if self.torch is not None:
                self.torch.set_default_tensor_type(original_type)
        # A translation-only early return does not initialize native tracking.
        internal = self.estimator.pose_last
        if internal is None:
            return None
        if hasattr(internal, "detach"):
            internal = internal.detach().cpu().numpy()
        candidate = rigid(result)
        require(np.allclose(canonical_pose(np.asarray(internal).reshape(4, 4), self.center),
                            candidate, atol=1e-4), "Inconsistent centered tracker state")
        require(candidate[2, 3] > 0, "Behind camera")
        return candidate


def mediapipe_stereo(p, detect, previous=None):
    """Match a unique receiving left hand. Ignore monocular Z entirely."""
    left, right = (detect(getattr(p, eye)) for eye in HEAD)
    # The active W01 is right-handed. Also veto any left candidate whose
    # wrist overlaps a competing right-hand detection in either image.
    def receiver(detections):
        for label, score, points in detections:
            if label != "Left" or not .5 <= score <= 1 or len(points) != 21:
                continue
            wrist = np.asarray(points[0][:2])
            radius = np.linalg.norm(wrist - points[9][:2])
            if any(side == "Right" and prob >= .5 and np.linalg.norm(wrist - pts[0][:2]) <= radius
                   for side, prob, pts in detections if len(pts)):
                continue
            yield score, points

    matches = []
    for score, a in receiver(left):
        for confidence, b in receiver(right):
            names = {"wrist": 0, **{d+"_base": i*4+1 for i, d in enumerate(DIGITS)},
                     **{d+"_tip": i*4+4 for i, d in enumerate(DIGITS)}}
            points = {}
            for name, i in names.items():
                try:
                    points[name] = triangulate(p, a[i][:2], b[i][:2])
                except ValueError:
                    continue
            if "wrist" not in points or sum(d+"_base" in points for d in DIGITS) < 2:
                continue
            if previous is not None and np.linalg.norm(points["wrist"]-previous) > .12:
                continue
            if all(d+"_base" in points for d in DIGITS[1:]):
                points["palm"] = np.mean([points[d+"_base"] for d in DIGITS[1:]], axis=0)
            matches.append((points, float(min(score, confidence))))
    if len(matches) != 1:
        return {}, None
    points, score = matches[0]
    pose = None
    if "palm" in points:
        from scipy.spatial.transform import Rotation
        x = points["index_base"] - points["pinky_base"]
        z = np.cross(x, points["palm"]-points["wrist"])
        if np.linalg.norm(z) > 1e-7:
            x, z = x/np.linalg.norm(x), z/np.linalg.norm(z)
            q = Rotation.from_matrix(np.column_stack([x, np.cross(z, x), z])).as_quat()
            pose = EstimatedPose(p.timestamp_s, tuple(map(float, points["palm"])),
                                 tuple(map(float, np.roll(q, 1))), score, True)
    return {k: dict(valid=True, confidence=score, position_m=v.tolist()) for k, v in points.items()}, pose


def mesh_data(path):
    vertices, faces = [], []
    for line in path.read_text(encoding="ascii").splitlines():
        kind, *values = line.split()
        if kind == "v":
            vertices.append(list(map(float, values)))
        elif kind == "f":
            faces.append([int(v)-1 for v in values])
    return np.array(vertices), faces


def project(xyz, pose, k, baseline=0.):
    camera = xyz @ pose[:3, :3].T + pose[:3, 3] - [baseline, 0, 0]
    require(np.all(camera[:, 2] > 0), "Nonpositive CAD depth")
    uvz = camera @ np.asarray(k).T
    return uvz[:, :2] / uvz[:, 2:]


def consistency(packet, candidate, mesh, masks, depth):
    vertices, faces = mesh
    ratios = []
    for i, mask in enumerate(masks):
        uv = project(vertices, candidate, packet.K, i*packet.baseline_m)
        image = Image.new("1", (WIDTH, HEIGHT))
        draw = ImageDraw.Draw(image)
        for face in faces:
            draw.polygon(uv[face].ravel().tolist(), fill=1)
        projected = np.asarray(image)
        if i == 0:
            # Conservatively label foreground only in front of the nearest CAD point.
            nearest = (vertices @ candidate[2, :3] + candidate[2, 3]).min()
            hidden = projected & (depth > 0) & (depth < nearest-.005)
            ratio = float(hidden.sum()/max(1, projected.sum()))
            projected = projected & ~hidden
        ratios.append(float((projected & mask).sum()/max(1, (projected | mask).sum())))
    return min(ratios), ratio


class Engine(SyntheticPerceptionBackend):
    def __init__(self, stereo, segmenter, poses, hand_detector, meshes, sync, hawor=None):
        self.stereo, self.segmenter, self.poses = stereo, segmenter, poses
        self.hand_detector, self.meshes, self.sync = hand_detector, meshes, sync
        self.hawor = hawor  # Optional separately validated, causal stereo adapter.

    def reset(self, asset_config):
        super().reset(asset_config)
        self.tracker = self.poses[asset_config["asset_id"]]
        self.tracker.reset()
        self.segmenter.reset()
        self.last = self.wrist = None
        if self.hawor:
            self.hawor.reset()

    def timed(self, name, fn, *args):
        self.sync()
        start = time.perf_counter()
        result = fn(*args)
        self.sync()
        self.timings[name] = self.timings.get(name, 0.) + (time.perf_counter()-start)*1000
        return result

    def update(self, p):
        self.timings = dict.fromkeys(("stereo", "dino", "sam2", "foundationpose", "hand"), 0.)
        self.hand, self.masks, self.depth = {}, None, None
        self.mode = "tracking" if self.tracker.tracking else "registration"
        hand_pose = None

        def lost(status, ratio=None):
            self.tracker.reset()
            self.segmenter.reset()
            self.last = None
            return replace(invalid(p, status, ratio), estimated_receiver_hand=hand_pose)

        if not self.begin(p):
            return lost("STALE")
        self.hand, hand_pose = self.timed("hand", mediapipe_stereo, p, self.hand_detector, self.wrist)
        if not self.hand and self.hawor:
            self.hand, hand_pose = self.timed("hand", self.hawor.update, p)
        self.wrist = self.hand.get("wrist", {}).get("position_m")
        self.depth = self.timed("stereo", stereo_depth, self.stereo, p.robot_head_left, p.robot_head_right)
        if self.last is not None and isinstance(self.segmenter, GroundedSAM2):
            self.segmenter.reproject(p, self.last, self.meshes[p.asset_id][0])
        self.masks, score, status = self.segmenter.update(p, self.timed)
        if self.masks is None:
            return lost(status)
        try:
            candidate = self.timed("foundationpose", self.tracker.update, p, self.depth, self.masks[0])
            if candidate is None:
                return lost("INSUFFICIENT_DEPTH")
            overlap, ratio = consistency(p, candidate, self.meshes[p.asset_id], self.masks, self.depth)
            t = rigid(np.asarray(p.T_base_from_left) @ candidate)
        except ValueError:
            return lost("POSE_INCONSISTENT")
        if ratio > .85:
            return lost("OCCLUDED", ratio)
        if overlap < .15:
            return lost("POSE_INCONSISTENT", ratio)
        if self.last is not None:
            delta = self.last[:3, :3].T @ t[:3, :3]
            if np.linalg.norm(self.last[:3, 3]-t[:3, 3]) > .12 or np.trace(delta) < 2:
                return lost("TRACK_LOST", ratio)
        self.last, self.tracker.tracking = t, True
        return pose_state(p, t, min(score, overlap), self.asset["symmetry"], ratio, hand_pose)


@contextmanager
def legacy_numpy():
    # Single-threaded worker only. Restore NumPy even if an upstream call fails.
    missing = {k: v for k, v in (("float", float), ("int", int)) if k not in vars(np)}
    try:
        vars(np).update(missing)
        yield
    finally:
        for key in missing:
            delattr(np, key)


@contextmanager
def stereo_api(config):
    """Both NVIDIA repositories use an unrelated top-level module named Utils."""
    path = sys.path[:]
    previous = sys.modules.pop("Utils", None)
    try:
        sys.path.insert(0, config["stereo_root"])
        import Utils  # Also needed when the other stereo imports are already cached.
        from core.foundation_stereo import FoundationStereo as StereoModel
        from core.utils.utils import InputPadder
        from depth_anything.dpt import DepthAnything
        require(Path(Utils.__file__).parent == Path(config["stereo_root"]),
                "Wrong FoundationStereo Utils")
        yield StereoModel, InputPadder
    finally:
        sys.path[:] = path
        sys.modules.pop("Utils", None)
        if previous is not None:
            sys.modules["Utils"] = previous


def stereo_model(config):
    import torch
    import timm
    from omegaconf import OmegaConf
    cfg = OmegaConf.load(config["stereo_config"])
    cfg.setdefault("vit_size", "vitl")
    cfg.setdefault("mixed_precision", True)
    hub_load, create = torch.hub.load, timm.create_model

    def local_hub(repo, model, **kwargs):
        require(repo == "facebookresearch/dinov2" and not kwargs.get("pretrained"),
                "Unexpected backbone download")
        return hub_load(config["dinov2_root"], model, source="local", pretrained=False)

    def offline_timm(name, **kwargs):
        kwargs["pretrained"] = False
        return create(name, **kwargs)

    # The complete checkpoint contains both encoders. Never fetch initialization weights.
    with stereo_api(config) as (StereoModel, padder), patch.object(torch.hub, "load", local_hub), \
            patch.object(timm, "create_model", offline_timm):
        model = StereoModel(cfg)
    checkpoint = torch.load(config["stereo_checkpoint"], map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    return model.eval(), padder


class TorchClusters:
    """CPU equivalent of mycpp.cluster_poses for the small initial rotation grid."""
    @staticmethod
    def cluster_poses(angle_diff, dist_diff, poses_in, symmetry_tfs):
        import torch
        poses = torch.as_tensor(poses_in, dtype=torch.float32, device="cpu")
        symmetry = torch.as_tensor(symmetry_tfs, dtype=torch.float32, device="cpu")
        keep = [0]
        for i in range(1, len(poses)):
            prior = poses[keep]
            near = (prior[:, :3, 3]-poses[i, :3, 3]).norm(dim=1) < dist_diff
            variants = (poses[i] @ symmetry)[:, :3, :3]
            traces = torch.einsum("aij,bij->ab", prior[near, :3, :3], variants)
            if not (traces > 1 + 2*np.cos(np.deg2rad(angle_diff))).any():
                keep.append(i)
        return poses[keep].numpy()


def pose_api(config):
    root = Path(config["fp_root"])
    sys.path[:0] = [str(root), str(root / "learning/models")]
    import estimater
    from estimater import FoundationPose as NativePose, ScorePredictor, PoseRefinePredictor
    from Utils import erode_depth, bilateral_filter_depth
    require(Path(estimater.__file__).parent == root and Path(sys.modules["Utils"].__file__).parent == root,
            "Wrong FoundationPose imports")
    if not hasattr(estimater.mycpp, "cluster_poses"):
        estimater.mycpp = TorchClusters
    return NativePose, ScorePredictor, PoseRefinePredictor, erode_depth, bilateral_filter_depth


@contextmanager
def trusted_pose_load(torch, config):
    # Scope the PyTorch 2.6+ compatibility exception to the two verified local files.
    original = torch.load
    allowed = {Path(config[key]).resolve() for key in ("fp_refiner", "fp_scorer")}

    def load(path, *args, **kwargs):
        if isinstance(path, (str, os.PathLike)) and Path(path).resolve() in allowed:
            kwargs.setdefault("weights_only", False)
        return original(path, *args, **kwargs)

    with patch.object(torch, "load", load):
        yield


def load_engine(root, config, stereo):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"
    import torch
    import trimesh
    import mediapipe as mp
    import nvdiffrast.torch as dr
    from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor

    def local(key):
        path = Path(config[key])
        require(path.is_absolute() and path.exists(), "Missing local "+key)
        return str(path)

    device = "cuda:0"
    require(torch.cuda.device_count() == 1, "Expected one bound GPU")
    torch.cuda.set_per_process_memory_fraction(min(1., 24*2**30/torch.cuda.get_device_properties(0).total_memory))
    processor = AutoProcessor.from_pretrained(local("dino_dir"), local_files_only=True)
    dino = AutoModelForZeroShotObjectDetection.from_pretrained(
        local("dino_dir"), local_files_only=True).eval().to(device)

    def detect(rgb, prompt):
        inputs = processor(images=Image.fromarray(rgb), text=prompt, return_tensors="pt").to(device)
        out = grounded_boxes(processor, dino(**inputs), inputs.input_ids, rgb.shape[:2])
        return [(box.cpu().numpy(), score.item()) for box, score in zip(out["boxes"], out["scores"])
                if score.item() >= .3]

    predictor = SAM2ImagePredictor(build_sam2(config["sam_config"], local("sam_checkpoint"), device=device))
    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(base_options=mp.tasks.BaseOptions(
        model_asset_path=local("hand_task")), num_hands=4, running_mode=vision.RunningMode.IMAGE)
    landmarker = vision.HandLandmarker.create_from_options(options)

    def hands(rgb):
        # MediaPipe handedness assumes mirrored input. Undo horizontal flip for stereo.
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb[:, ::-1].copy()))
        return [(side[0].category_name, side[0].score, [((1-lm.x)*WIDTH, lm.y*HEIGHT) for lm in points])
                for side, points in zip(result.handedness, result.hand_landmarks)]

    matcher = stereo_sgbm
    if stereo == "foundation_stereo":
        model, padder = stereo_model(config)
        matcher = FoundationStereo(model.to(device), padder)

    NativePose, ScorePredictor, PoseRefinePredictor, erode, bilateral = pose_api(config)
    with trusted_pose_load(torch, config):
        scorer, refiner = ScorePredictor(), PoseRefinePredictor()
    context = dr.RasterizeCudaContext(device=device)

    def filtered(depth):
        eroded = erode(depth, radius=2, device=device)
        result = bilateral(eroded, radius=2, device=device)
        return np.where((eroded >= .001) & (result >= .001), result, 0.)

    # Native reset_object exports an auxiliary /tmp/<uuid>.obj even at debug=0.
    export = trimesh.Trimesh.export

    def local_export(mesh, path, *args, **kwargs):
        return export(mesh, str(Path(os.environ["TMPDIR"]) / Path(path).name), *args, **kwargs)

    trackers, meshes = {}, {}
    for asset in sorted((root / "assets").iterdir()):
        path = asset / "mesh.obj"
        meshes[asset.name] = mesh_data(path)
        mesh = trimesh.load(str(path), force="mesh")
        with patch.object(trimesh.Trimesh, "export", local_export):
            native = NativePose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                                mesh=mesh, scorer=scorer, refiner=refiner, glctx=context, debug=0,
                                debug_dir=os.environ["TMPDIR"])
        if native.mesh_path:
            native.mesh_path = str(Path(os.environ["TMPDIR"]) / Path(native.mesh_path).name)
        center = json.loads((asset / "asset.json").read_bytes())["bbox_center_m"]
        trackers[asset.name] = FoundationPose(native, center, filtered, torch)
    return Engine(matcher, GroundedSAM2(detect, predictor), trackers, hands, meshes, torch.cuda.synchronize)


def run(public_dir, output_dir, backend="dry_run", config=None, stereo="stereo_sgbm", engine=None,
        compare_sgbm=False):
    """The reader alone sees the manifest. Only the current packet reaches update()."""
    root = Path(os.path.abspath(public_dir))
    tasks = verify_public(root)
    out = Budget(output_dir, predictions_only=True)
    start = time.perf_counter()
    require(backend in ("dry_run", "gpu"), "Unknown backend")
    require(not compare_sgbm or (backend == "gpu" and stereo == "foundation_stereo"), "Comparison requires FoundationStereo")
    inference = nullcontext()
    if backend == "gpu":
        import torch
        from ops.c2.verify_remote_env import require_slurm, validate_config
        require_slurm()
        validate_config(config)
        torch.cuda.reset_peak_memory_stats()
        with legacy_numpy():
            engine = load_engine(root, config, stereo)
        inference = torch.inference_mode()
        torch.cuda.synchronize()
    elif engine is None:
        engine = SyntheticPerceptionBackend()
    init_ms = (time.perf_counter()-start)*1000
    with inference, (legacy_numpy() if backend == "gpu" else nullcontext()):
        primary = predict(root, tasks, out, backend, engine, stereo, "predictions", init_ms)
        if compare_sgbm:
            # Sequential passes share parameters, not temporal state. reset() also runs
            # before the first packet of the second pass, even for identical sequence IDs.
            engine.stereo = stereo_sgbm
            primary["reference"] = predict(root, tasks, out, backend, engine, "stereo_sgbm",
                                           "predictions_sgbm", 0.)
        return primary


def predict(root, tasks, out, backend, engine, stereo, folder, init_ms):
    peak = allocated = free = rss = None
    if backend == "gpu":
        import torch
        import resource
    sequences, files, timings = set(), {}, []
    current = None

    def save(name, data):
        files[name] = sha256(data)
        out.write(folder+"/"+name, data)

    for name in tasks:
        p = read_packet(root, name)
        task = Path(name).stem
        if current != p.sequence_id:
            require(p.sequence_id not in sequences, "Interleaved sequences")
            current = p.sequence_id
            sequences.add(current)
            asset = json.loads((root / "assets" / p.asset_id / "asset.json").read_bytes())
            engine.reset(asset)
        if backend == "gpu":
            engine.sync()
        start = time.perf_counter()
        state = engine.update(p)
        if backend == "gpu":
            engine.sync()
        before_save = time.perf_counter()
        record = state.to_public_dict()
        require(state.asset_id == p.asset_id and state.quality.timestamp_s == p.timestamp_s,
                "Stale or mismatched prediction")
        record["landmarks"] = getattr(engine, "hand", {})
        if state.quality.valid:
            t = pose_matrix(record["estimated_object"])
            record["functional_keypoints"] = transform_points(t, asset["keypoints"])
        record["keypoint_validity"] = dict.fromkeys(asset["keypoints"], state.quality.valid)
        masks, depth = getattr(engine, "masks", None), getattr(engine, "depth", None)
        if backend == "dry_run" and not isinstance(engine, Engine):
            # Synthetic CAD silhouette at the test pose. No appearance heuristic.
            masks = []
            for eye in range(2):
                image = Image.new("1", (WIDTH, HEIGHT))
                if state.quality.valid:
                    vertices, faces = mesh_data(root / "assets" / p.asset_id / "mesh.obj")
                    camera_pose = np.linalg.inv(p.T_base_from_left) @ t
                    uv = project(vertices, camera_pose, p.K, eye*p.baseline_m)
                    draw = ImageDraw.Draw(image)
                    for face in faces:
                        draw.polygon(uv[face].ravel().tolist(), fill=1)
                masks.append(np.asarray(image))
            depth = np.where(masks[0], .65, 0.)
        if masks is None:
            masks = [np.zeros((HEIGHT, WIDTH), bool)]*2
        if depth is None:
            depth = np.zeros((HEIGHT, WIDTH))
        for eye, mask in zip(HEAD, masks):
            save(task+"_"+eye+".png", png(mask.astype(bool)))
        mm = np.where(np.isfinite(depth) & (depth > 0) & (depth < 65.535), np.rint(depth*1000), 0)
        save(task+"_mm.png", png(mm.astype(np.uint16)))
        save(task+".json", encode(record))
        now = time.perf_counter()
        timings.append(dict(task=task, status=state.quality.status, confidence=state.quality.confidence,
                            mode=getattr(engine, "mode", "synthetic"),
                            total=(now-start)*1000, serialization=(now-before_save)*1000,
                            **getattr(engine, "timings", {})))
        if backend == "gpu":
            allocated = torch.cuda.max_memory_allocated()/2**30
            peak = torch.cuda.max_memory_reserved()/2**30
            free = min(free if free is not None else float("inf"), torch.cuda.mem_get_info()[0]/2**30)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
            require(peak <= 24 and rss <= 24 and free >= 4, "Resource guard")
    summary = dict(backend=backend, stereo=stereo if backend == "gpu" else None, updates=len(tasks),
                   sequences=len(sequences), initialization_ms=init_ms, timings_ms=timings,
                   peak_gpu_gib=peak, peak_allocated_gpu_gib=allocated, min_free_gpu_gib=free,
                   peak_rss_gib=rss, retries=0, downloads=0,
                   input_sha256=sha256((root / "transfer_manifest.json").read_bytes()))
    save("runtime.json", encode(summary))
    out.json(folder+"/manifest.json", files)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("dry_run", "gpu"), default="dry_run")
    parser.add_argument("--stereo", choices=("stereo_sgbm", "foundation_stereo"), default="stereo_sgbm")
    parser.add_argument("--compare-sgbm", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes()) if args.config else {}
    report = run(args.public_dir, args.output_dir, args.backend, config, args.stereo,
                 compare_sgbm=args.compare_sgbm)
    for branch in (report, report.get("reference")):
        if branch:
            print(json.dumps({k: v for k, v in branch.items() if k not in ("timings_ms", "reference")}))
