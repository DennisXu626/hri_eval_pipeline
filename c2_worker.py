"""Offline-only public inference runner. Python 3.10+, no simulator dependencies.

GPU configuration is a local JSON file. Use absolute paths for dino_dir (HF
snapshot), sam_checkpoint, hand_task, fp_root (preinstalled weights), and
optionally stereo_checkpoint + stereo_config. sam_config is the installed
SAM2 config name. All upstream code and extensions must already be installed.
"""
import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import time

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


class FoundationStereo:
    def __init__(self, model, iterations=32):
        self.model, self.iterations = model, iterations

    def __call__(self, left, right):
        import torch
        # C1 width and height are both multiples of 32. No padding/rescaling.
        def tensor(rgb):
            return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to("cuda:0")

        with torch.inference_mode():
            disp = self.model.forward(tensor(left), tensor(right), iters=self.iterations, test_mode=True)
        return disp.float().cpu().numpy().reshape(HEIGHT, WIDTH)


def stereo_depth(matcher, left, right):
    forward = matcher(left, right)
    reverse = matcher(right[:, ::-1].copy(), left[:, ::-1].copy())[:, ::-1]
    return depth_from_disparity(forward, reverse)


class GroundedSAM2:
    """Detector returns [(xyxy, score)]. Only per-eye current-image SAM state."""
    def __init__(self, detect, predictor):
        self.detect, self.predictor = detect, predictor
        self.reset()

    def reset(self):
        self.boxes = {}
        self.scores = {}

    def update(self, p, timed):
        masks, scores = [], []
        for eye in HEAD:
            rgb = getattr(p, eye)
            if eye not in self.boxes or p.frame_index % 5 == 0:
                boxes = timed("detection", self.detect, rgb, p.object_prompt)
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
    def __init__(self, estimator, center, filter_depth=None):
        self.estimator, self.center, self.filter = estimator, center, filter_depth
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
        if self.tracking:
            result = self.estimator.track_one(rgb, depth, k, iteration=2)
        else:
            result = self.estimator.register(k, rgb, depth, mask, iteration=5)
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
    matches = []
    for label, score, a in left:
        for other, confidence, b in right:
            if label != "Left" or other != label or min(score, confidence) < .5:
                continue
            names = {"wrist": 0, **{d+"_base": i*4+1 for i, d in enumerate(DIGITS)},
                     **{d+"_tip": i*4+4 for i, d in enumerate(DIGITS)}}
            points = {}
            for name, i in names.items():
                try:
                    points[name] = triangulate(p, a[i][:2], b[i][:2])
                except ValueError:
                    continue
            if "wrist" not in points:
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
        self.timings = {}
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


def load_engine(root, config, stereo):
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"):
        os.environ[name] = "1"
    import torch
    import trimesh
    import mediapipe as mp
    import sys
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
        out = processor.post_process_grounded_object_detection(
            dino(**inputs), inputs.input_ids, target_sizes=[rgb.shape[:2]])[0]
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
        from core.foundation_stereo import FoundationStereo as StereoModel
        from omegaconf import OmegaConf
        model = StereoModel(OmegaConf.load(local("stereo_config")))
        model.load_state_dict(torch.load(local("stereo_checkpoint"), map_location="cpu",
                                         weights_only=True)["model"])
        matcher = FoundationStereo(model.eval().to(device))

    sys.path.insert(0, local("fp_root"))
    from estimater import FoundationPose as NativePose, ScorePredictor, PoseRefinePredictor
    from Utils import erode_depth, bilateral_filter_depth
    scorer, refiner = ScorePredictor(), PoseRefinePredictor()

    def filtered(depth):
        eroded = erode_depth(depth, radius=2, device=device)
        result = bilateral_filter_depth(eroded, radius=2, device=device)
        return result.cpu().numpy() if hasattr(result, "cpu") else result

    trackers, meshes = {}, {}
    for asset in sorted((root / "assets").iterdir()):
        path = asset / "mesh.obj"
        meshes[asset.name] = mesh_data(path)
        mesh = trimesh.load(str(path), force="mesh")
        native = NativePose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals,
                            mesh=mesh, scorer=scorer, refiner=refiner, glctx=None, debug=0,
                            debug_dir=os.environ["TMPDIR"])
        center = json.loads((asset / "asset.json").read_bytes())["bbox_center_m"]
        trackers[asset.name] = FoundationPose(native, center, filtered)
    return Engine(matcher, GroundedSAM2(detect, predictor), trackers, hands, meshes, torch.cuda.synchronize)


def run(public_dir, output_dir, backend="dry_run", config=None, stereo="stereo_sgbm", engine=None):
    """The reader alone sees the manifest. Only the current packet reaches update()."""
    from contextlib import nullcontext
    root = Path(os.path.abspath(public_dir))
    tasks = verify_public(root)
    out = Budget(output_dir, predictions_only=True)
    start = time.perf_counter()
    require(backend in ("dry_run", "gpu"), "Unknown backend")
    inference = nullcontext()
    peak = free = rss = None
    if backend == "gpu":
        import torch
        import resource
        engine = load_engine(root, config, stereo)
        inference = torch.inference_mode()
        torch.cuda.synchronize()
    elif engine is None:
        engine = SyntheticPerceptionBackend()
    init_ms = (time.perf_counter()-start)*1000
    sequences, files, timings = set(), {}, []
    current = None

    def save(name, data):
        files[name] = sha256(data)
        out.write("predictions/"+name, data)

    with inference:
        for name in tasks:
            p = read_packet(root, name)
            task = Path(name).stem
            if current != p.sequence_id:
                require(p.sequence_id not in sequences, "Interleaved sequences")
                current = p.sequence_id
                sequences.add(current)
                asset = json.loads((root / "assets" / p.asset_id / "asset.json").read_bytes())
                engine.reset(asset)
            start = time.perf_counter()
            state = engine.update(p)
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
            timings.append(dict(task=task, mode=getattr(engine, "mode", "synthetic"),
                                total=(now-start)*1000, serialization=(now-before_save)*1000,
                                **getattr(engine, "timings", {})))
            if backend == "gpu":
                peak = torch.cuda.max_memory_reserved()/2**30
                free = min(free if free is not None else float("inf"), torch.cuda.mem_get_info()[0]/2**30)
                rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
                require(peak <= 24 and rss <= 24 and free >= 4, "Resource guard")
    summary = dict(backend=backend, stereo=stereo if backend == "gpu" else None, updates=len(tasks),
                   sequences=len(sequences), initialization_ms=init_ms, timings_ms=timings,
                   peak_gpu_gib=peak, min_free_gpu_gib=free, peak_rss_gib=rss, retries=0, downloads=0,
                   input_sha256=sha256((root / "transfer_manifest.json").read_bytes()))
    save("runtime.json", encode(summary))
    out.json("predictions/manifest.json", files)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--public-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--backend", choices=("dry_run", "gpu"), default="dry_run")
    parser.add_argument("--stereo", choices=("stereo_sgbm", "foundation_stereo"), default="stereo_sgbm")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes()) if args.config else {}
    report = run(args.public_dir, args.output_dir, args.backend, config, args.stereo)
    print(report["backend"], report["updates"], "updates")
