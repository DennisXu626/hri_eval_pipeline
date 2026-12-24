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

from hardware_contracts import BASELINE, DIGITS, HEAD, HEIGHT, WIDTH, EstimatedPose
from perception import (Budget, K, SyntheticPerceptionBackend, VisionPacket, backproject, canonical_pose,
                        depth_from_disparity, depth_supported, encode, invalid, png,
                        pose_matrix, pose_state, require, rigid, robot_links, robot_masks, transform_points,
                        triangulate, verify_public)
from perception_assets import sha256

HAND_MIN_SCORE = .40
HELD_MIN_SCORE = .38
FK_OBJECT_MIN_SUPPORT = .40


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


def stereo_scale(value):
    scale = float(value)
    require(.25 < scale <= 1, "Stereo scale must be in (0.25, 1]")
    return scale


class FoundationStereo:
    def __init__(self, model, padder, iterations=32, scale=1.):
        self.scale = scale = stereo_scale(scale)
        self.model, self.padder, self.iterations = model, padder, iterations
        self.size = (round(WIDTH*scale), round(HEIGHT*scale))
        # The network takes RGB only. Map its horizontal pixels back before
        # native-grid LR consistency and triangulation with the original K.
        sx, sy = self.size[0]/WIDTH, self.size[1]/HEIGHT
        # Pillow scales pixel centers as (coordinate + 0.5) * scale - 0.5.
        self.K = np.array([
            [sx, 0., (sx - 1.) / 2],
            [0., sy, (sy - 1.) / 2],
            [0., 0., 1.],
        ]) @ K

    def resize(self, rgb):
        if self.size == (WIDTH, HEIGHT):
            return rgb
        return np.asarray(Image.fromarray(rgb).resize(self.size, Image.Resampling.BILINEAR))

    def __call__(self, left, right):
        grid = self.disparity(self.resize(left), self.resize(right))
        return native_disparity(grid)

    def disparity(self, left, right):
        import torch

        def tensor(rgb):
            # The network normalizes RGB internally, with input range [0, 255].
            return torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float().to("cuda:0")

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            a, b = tensor(left), tensor(right)
            padder = self.padder(a.shape, divis_by=32, force_square=False)
            disp = self.model.forward(*padder.pad(a, b), iters=self.iterations, test_mode=True)
            grid = padder.unpad(disp.float()).cpu().numpy().squeeze()
        require(grid.shape == left.shape[:2], "Unexpected stereo output grid")
        return grid

    def crop_depth(self, p, masks):
        """Resolve both silhouettes at native resolution on a common rectified crop."""
        lo_x, lo_y, hi_x, hi_y = mask_box(masks[0] | masks[1])
        width = min(self.size[0], hi_x-lo_x+129)
        height = min(self.size[1], hi_y-lo_y+97)
        if self.scale == 1. or width < hi_x-lo_x+1 or height < hi_y-lo_y+1:
            return None
        x = int(np.clip((lo_x+hi_x-width+1)//2, 0, WIDTH-width))
        y = int(np.clip((lo_y+hi_y-height+1)//2, 0, HEIGHT-height))
        region = np.s_[y:y+height, x:x+width]
        return region, stereo_depth(self.disparity, p.robot_head_left[region],
                                    p.robot_head_right[region], p.K, p.baseline_m)


def stereo_depth(matcher, left, right, k=K, baseline=BASELINE):
    forward = matcher(left, right)
    reverse = matcher(right[:, ::-1].copy(), left[:, ::-1].copy())[:, ::-1]
    return depth_from_disparity(forward, reverse, fx=k[0][0], baseline=baseline)


def grounded_boxes(processor, outputs, input_ids, size):
    post = processor.post_process_grounded_object_detection
    params = inspect.signature(post).parameters
    key = "threshold" if "threshold" in params else "box_threshold"
    require(key in params, "Unsupported Grounding DINO processor")
    return post(outputs, input_ids=input_ids, text_threshold=.25, target_sizes=[size], **{key: .3})[0]


def mask_box(mask):
    y, x = np.where(mask)
    return np.array([x.min(), y.min(), x.max(), y.max()])


def stereo_pixels(p, mask, depth):
    """One disparity per measured pixel, preserving the rectified row."""
    y, x = np.where(mask & np.isfinite(depth) & (depth > 0))
    u = np.rint(x - p.K[0][0]*p.baseline_m/depth[y, x]).astype(int)
    keep = (u >= 0) & (u < x)
    return y[keep], x[keep], u[keep]


def cloud_inliers(p, depth, y, x):
    z = depth[y, x]
    median = np.median(z)
    good = np.abs(z-median) <= max(.008, 4.5*np.median(abs(z-median)))
    return backproject(p, y[good], x[good], z[good])


def metric_match(cloud, vertices):
    """Rank visible extent softly. Occlusion can shorten any principal axis."""
    centered = cloud - cloud.mean(0)
    axes = np.linalg.eigh(centered.T @ centered)[1][:, ::-1]
    lo, inner_lo, inner_hi, hi = np.percentile(centered @ axes, [5, 10, 90, 95], axis=0)
    size = np.sort(np.ptp(vertices, axis=0))[::-1]
    # Only veto gross oversize, never a noisy minor axis or a short fragment.
    if np.linalg.norm(hi-lo) > 3*np.linalg.norm(size):
        return None
    lengths = inner_hi-inner_lo
    # Occlusion can hide extent but cannot explain excess extent. Keep both
    # penalties soft so stereo noise on a thin edge cannot veto a match.
    log_ratio = np.log((lengths[:2]+.005)/(size[:2]+.005))
    penalty = np.where(log_ratio > 0, 2*log_ratio, -.5*log_ratio)
    return float(np.exp(-penalty.mean()))


def associate(p, depth, left, right, vertices=None, diagnostic=None):
    """Pair distinct SAM masks by measured epipolar support, size and model scores."""
    ranked = []
    # Hand pairing and legacy packets retain their original association rules.
    fk_object = vertices is not None and p.robot_state is not None
    min_support = FK_OBJECT_MIN_SUPPORT if fk_object else .35
    stereo_supported = False
    if diagnostic is not None:
        # No pair yet. Preserve the largest available area in each eye.
        diagnostic.update(mask_px=[max((int(mask.sum()) for mask, _ in eye), default=0)
                                   for eye in (left, right)], association_support=None)
    for a, sa in left:
        y, x, u = stereo_pixels(p, a, depth)
        if len(y) < max(100, .25*a.sum()):
            continue
        for b, sb in right:
            match = b[y, u]
            count = match.sum()
            support = min(count/len(y), count/b.sum()) if b.any() else 0.
            if diagnostic is not None and (diagnostic["association_support"] is None or
                                           support > diagnostic["association_support"]):
                diagnostic.update(mask_px=[int(a.sum()), int(b.sum())], association_support=float(support))
            if count < 100 or support < min_support:
                continue
            stereo_supported = True
            fit = 1.
            if vertices is not None:
                cloud = cloud_inliers(p, depth, y[match], x[match])
                fit = metric_match(cloud, vertices)
                if fit is None:
                    continue
            score = min(sa, sb)
            rank = .4*support + .35*fit + .25*score
            ranked.append((rank, [a, b], score, support))
    if not ranked:
        # A supported pair rejected on metric size is still inconsistent.
        missing = not left or not right or (fk_object and not stereo_supported)
        return None, 0., "NO_DETECTION" if missing else "POSE_INCONSISTENT"
    ranked.sort(key=lambda row: row[0], reverse=True)
    best, masks, score, support = ranked[0]
    if diagnostic is not None:
        diagnostic.update(mask_px=[int(mask.sum()) for mask in masks],
                          association_support=float(support), detection_score=float(score))
    for rank, other, _, _ in ranked[1:]:
        if best-rank < .045 and any((a & b).sum() < .7*(a | b).sum() for a, b in zip(masks, other)):
            return None, 0., "AMBIGUOUS_IDENTITY"
    return masks, score, "VALID"


def weak_stereo_pair(p, depth, objects, silhouettes):
    """Select a bilateral, FK-overlapping prompt from weak measured correspondences."""
    candidates = [[mask for mask, score in eye if score >= HELD_MIN_SCORE and (mask & link).any()]
                  for eye, link in zip(objects, silhouettes)]
    pairs = []
    for a in candidates[0]:
        y, x, u = stereo_pixels(p, a, depth)
        if len(y) < max(100, .25*a.sum()):
            continue
        for b in candidates[1]:
            count = b[y, u].sum()
            support = count/max(len(y), b.sum())
            if count >= 100 and .20 <= support < FK_OBJECT_MIN_SUPPORT:
                pairs.append((support, (a, b)))
    if not pairs:
        return None
    pairs.sort(key=lambda row: row[0], reverse=True)
    best, pair = pairs[0]
    # One crop cannot resolve a near-tied identity outside its field of view.
    for support, other in pairs[1:]:
        if best-support < .045 and any((a & b).sum() < .7*(a | b).sum() for a, b in zip(pair, other)):
            return None
    return pair


def fk_silhouette(p, eye, shape, margin=0.):
    """Project the same FK capsules independently of holes in stereo depth."""
    import cv2
    image = np.zeros(shape, np.uint8)
    camera = np.linalg.inv(p.T_base_from_left)
    camera[0, 3] -= eye*p.baseline_m
    angles = np.arange(32)*(2*np.pi/32)
    for a, b, radius in robot_links(p.robot_state):
        radius += margin
        ends = np.array([a, b]) @ camera[:3, :3].T + camera[:3, 3]
        if ends[:, 2].min() <= radius:
            continue
        # A capsule is the convex hull of two spheres. Project their tangent
        # circles, not a bounding rectangle that could include nearby objects.
        distance = np.linalg.norm(ends, axis=1, keepdims=True)
        axis = ends/distance
        u = np.cross(axis, [1., 0., 0.])
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        v = np.cross(axis, u)
        ring = u[:, None]*np.cos(angles)[:, None] + v[:, None]*np.sin(angles)[:, None]
        slope = radius/np.sqrt(distance**2-radius**2)
        rays = axis[:, None] + slope[:, None]*ring
        uvz = rays.reshape(-1, 3) @ np.asarray(p.K).T
        points = np.rint(uvz[:, :2]/uvz[:, 2:]).astype(np.int32)
        cv2.fillConvexPoly(image, cv2.convexHull(points), 1)
    return image.astype(bool)


class GroundedSAM2:
    """Bounded current-frame proposals. The only history is a verified CAD box."""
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

    def update(self, p, timed, depth=None, mesh=None, *, retry=False, recover_depth=None):
        retry_depth_changed = retry and self.object_depth is not depth
        self.object_depth = depth
        def tiled_proposals(rgb, prompt, focus=None):
            h, w = rgb.shape[:2]
            origins = [(x, y) for y in (0, h//3) for x in (0, w//3)]
            if focus is not None:
                # Use only the tile nearest the weak hand box's center.
                x0, y0, x1, y1 = focus
                origins = [(w//3 if x0+x1 >= w else 0, h//3 if y0+y1 >= h else 0)]
            boxes = []
            for x, y in origins:
                tile = rgb[y:y+h-h//3, x:x+w-w//3]
                for box, score in timed("dino", self.detect, tile, prompt):
                    boxes.append((np.asarray(box)+[x, y, x, y], score))
            return sorted(boxes, key=lambda item: -item[1])[:5]

        def proposals(rgb, prompt, tiles=False):
            boxes = list(timed("dino", self.detect, rgb, prompt))
            if tiles and not any(score >= .25 for _, score in boxes):
                boxes.extend(tiled_proposals(rgb, prompt))
            return sorted(boxes, key=lambda item: -item[1])[:5]

        if depth is None:
            boxes = proposals(p.robot_head_left, p.object_prompt)
            return None, 0., "AMBIGUOUS_IDENTITY" if len(boxes) > 1 else "INSUFFICIENT_DEPTH"

        def segment(boxes, exclude=None, crop=False, min_score=.3):
            result = []
            for box, prob in boxes:
                if prob < min_score:
                    continue
                def predict():
                    return self.predictor.predict(box=np.asarray(box), multimask_output=False)

                masks, conf, _ = timed("sam2", predict)
                mask = np.asarray(masks).reshape(depth.shape).astype(bool)
                score = min(float(np.ravel(conf)[0]), float(prob))
                if crop:
                    # A SAM hand mask can extend up the forearm.
                    x, y, u, v = np.maximum(0, np.rint(box).astype(int))
                    mask[:y] = mask[v+1:] = False
                    mask[:, :x] = mask[:, u+1:] = False
                if exclude is not None:
                    mask &= ~exclude
                if min_score <= score <= 1 and mask.sum() >= 100:
                    result.append((mask, score))
            return result

        # A retry can reuse FK masks only with the depth that produced them.
        if not retry or (p.robot_state is not None and retry_depth_changed):
            self.robot = list(robot_masks(p, depth)) if p.robot_state is not None else []
        if not retry:
            self.mask_rejections = []
        rejected = [0, 0]
        silhouettes = {}
        supported = {}

        def measured_pixels(eye):
            if eye not in supported:
                valid = np.isfinite(depth) & (depth > 0)
                if eye:
                    y, _, u = stereo_pixels(p, valid, depth)
                    valid.fill(False)
                    valid[y, u] = True
                supported[eye] = valid
            return supported[eye]

        def silhouette(eye, margin):
            if (eye, margin) not in silhouettes:
                silhouettes[eye, margin] = fk_silhouette(p, eye, depth.shape, margin)
            return silhouettes[eye, margin]

        def robot_self(mask, eye):
            area = int(mask.sum())
            measured = int(np.count_nonzero(mask & self.robot[eye]))
            # A projected silhouette alone cannot veto an object in front of a link.
            if measured < .5*area:
                return False
            remaining = area-measured
            if remaining >= 100 or remaining > .1*area:
                # Do not explain away a substantial measured non-robot surface
                # just because it lies inside the projected silhouette.
                valid = mask & measured_pixels(eye)
                count = np.count_nonzero(valid)
                if count < 100 or np.count_nonzero(valid & self.robot[eye]) < .9*count:
                    return False
                residual = mask & ~self.robot[eye] & ~silhouette(eye, 0.)
                if np.count_nonzero(residual) > .1*area:
                    return False
                # Allow the 8 mm visibility tolerance only at the boundary.
                residual &= ~silhouette(eye, .008)
                remaining = int(np.count_nonzero(residual))
                if remaining >= 100:
                    # On a nearly fully measured link, scattered edge pixels
                    # need not form an object. Keep any connected 100 px patch.
                    if measured < .95*area:
                        return False
                    import cv2
                    _, _, stats, _ = cv2.connectedComponentsWithStats(residual.astype(np.uint8))
                    if stats[1:, cv2.CC_STAT_AREA].max() >= 100:
                        return False
            rejected[eye] = max(rejected[eye], area)
            self.mask_rejections.append(dict(reason="ROBOT_SELF_MASK", eye=HEAD[eye],
                                             mask_px=area, measured_px=measured, remaining_px=remaining))
            return True

        def object_candidates(boxes, eye):
            candidates = segment(boxes)
            if p.robot_state is None:
                return candidates
            return [(mask, score) for mask, score in candidates if not robot_self(mask, eye)]

        objects, hands = [], []
        for i, eye in enumerate(HEAD):
            rgb = getattr(p, eye)
            timed("sam2", self.predictor.set_image, rgb)
            if not retry and p.robot_state is None:
                # Legacy RGB-only packets: never infer encoder angles from a frame ID.
                robot = np.zeros_like(depth, bool)
                for mask, score in segment(proposals(rgb, "a robotic arm. a robotic gripper.")):
                    if score >= .4:
                        robot |= mask
                self.robot.append(robot)
            if not retry:
                prompt = "a human hand."
                boxes = proposals(rgb, prompt)
                hand = segment(boxes, self.robot[i], crop=True, min_score=HAND_MIN_SCORE)
                if not hand:
                    boxes = tiled_proposals(rgb, prompt, boxes[0][0] if boxes else None)
                    hand = segment(boxes, self.robot[i], crop=True, min_score=HAND_MIN_SCORE)
                hands.append(hand)
            if eye in self.boxes and p.frame_index % 5:
                boxes = [(self.boxes[eye], self.scores[eye])]
            else:
                boxes = proposals(rgb, p.object_prompt, tiles=True)
            objects.append(object_candidates(boxes, i))

        if not retry:
            # Receiver geometry still uses coarse depth if the object crop succeeds.
            self.coarse_robot = self.robot
            self.hand_pair = associate(p, depth, *hands)
        self.association = {}
        result = associate(p, depth, *objects, mesh[0], self.association)
        original = [list(eye) for eye in objects]
        if result[0] is None and (objects[0] or objects[1]):
            # One bounded cross-eye rescue. A projected box is only a prompt:
            # require fresh SAM evidence and repeat all geometric checks.
            y, x, u = stereo_pixels(p, np.ones_like(depth, bool), depth)
            for i in (0, 1):
                seeds = []
                for mask, score in original[1-i][:3]:
                    # Rescue inherits its seed score. A sub-floor seed cannot
                    # verify a grasp, even if prompted SAM redraws it perfectly.
                    if p.robot_state is not None and score < HELD_MIN_SCORE:
                        continue
                    keep = mask[y, u if i == 0 else x]
                    if keep.sum() >= 100:
                        target = np.zeros_like(mask)
                        target[y[keep], (x if i == 0 else u)[keep]] = True
                        seeds.append((mask_box(target), score))
                if seeds:
                    timed("sam2", self.predictor.set_image, getattr(p, HEAD[i]))
                    objects[i].extend(object_candidates(seeds, i))
            result = associate(p, depth, *objects, mesh[0], self.association)
        if (p.robot_state is not None and recover_depth is not None and result[2] == "NO_DETECTION"
                and all(original) and .20 <= (self.association["association_support"] or 0.) < FK_OBJECT_MIN_SUPPORT):
            pair = weak_stereo_pair(p, depth, original, [silhouette(i, .008) for i in (0, 1)])
            refined = recover_depth(pair) if pair is not None else None
            if refined is not None:
                region, measured = refined
                previous_depth, previous_robot = depth, self.robot
                depth = depth.copy()
                # Zeroes in the new crop stay zero. Do not fill holes or crop the SAM masks.
                depth[region] = measured
                self.robot = list(robot_masks(p, depth))
                supported.clear()
                candidates = [[(mask, score) for mask, score in eye if not robot_self(mask, i)]
                              for i, eye in enumerate(original)]
                checks = {}
                recovered = associate(p, depth, *candidates, mesh[0], checks)
                if recovered[2] != "NO_DETECTION":
                    self.association, result = checks, recovered
                if recovered[0] is not None:
                    self.object_depth = depth
                else:
                    depth, self.robot = previous_depth, previous_robot
        if p.robot_state is not None and result[2] == "NO_DETECTION":
            if not any(objects):
                self.association.update(mask_px=rejected)
            for eye, link in zip(HEAD, self.robot):
                if eye in self.boxes:
                    x, y, u, v = self.boxes[eye].astype(int)
                    if link[y:v+1, x:u+1].any():
                        return None, 0., "OCCLUDED"
        masks, score, _ = result
        if masks is not None:
            self.scores = dict.fromkeys(HEAD, score)
        return result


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


def receiving_hand(p, depth, pair, robot, detector=None, previous=None):
    """Estimate the receiver only from bilateral, non-robot, measured pixels.

    The broad part of the cloud supports the palm. A wrist needs evidence
    of a continuing forearm beyond the mask, not an arbitrary PCA sign.
    """
    from scipy.spatial.transform import Rotation
    masks, score, _ = pair
    if masks is None or score < HAND_MIN_SCORE:
        return {}, None
    left, right = (mask & ~blocked for mask, blocked in zip(masks, robot))
    y, x, u = stereo_pixels(p, left, depth)
    keep = right[y, u]
    if keep.sum() < max(150, .4*masks[0].sum()):
        return {}, None
    cloud = cloud_inliers(p, depth, y[keep], x[keep])
    if len(cloud) < max(120, .6*keep.sum()):
        return {}, None
    center = np.median(cloud, axis=0)
    axes = np.linalg.eigh(np.cov(cloud.T))[1][:, ::-1]
    local = (cloud-center) @ axes
    lo, hi = np.percentile(local, [2, 98], axis=0)
    length, width, thickness = hi-lo
    if not (.055 <= length <= .255 and .033 <= width <= .145 and thickness <= .11):
        return {}, None

    # Look for connected depth just beyond each end, within a wrist-width cylinder.
    x0, y0, x1, y1 = mask_box(left)
    pad = int(np.ceil(.05*p.K[0][0]/center[2]))
    roi = np.s_[max(0, y0-pad):y1+pad+1, max(0, x0-pad):x1+pad+1]
    yy, xx = np.where(~left[roi] & ~robot[0][roi] & (depth[roi] > 0))
    yy, xx = yy + roi[0].start, xx + roi[1].start
    outside = (backproject(p, yy, xx, depth[yy, xx])-center) @ axes
    axial = outside[np.linalg.norm(outside[:, 1:], axis=1) < min(.04, width/2), 0]
    ends = [np.count_nonzero((axial < lo[0]) & (axial > lo[0]-.04)),
            np.count_nonzero((axial > hi[0]) & (axial < hi[0]+.04))]
    wrist = None
    forward = axes[:, 0]
    if max(ends) > max(.035*len(cloud), 2*min(ends)):
        side = int(np.argmax(ends))
        edge = (lo if side == 0 else hi)[0]
        forward = forward * (1-2*side)
        band = cloud[abs(local[:, 0]-edge) < .01]
        if len(band) >= 10:
            wrist = np.median(band, axis=0)
            # MCP region is distal to the wrist, before the fingers taper.
            distance = (cloud-wrist) @ forward
            palm = cloud[abs(distance-min(.082, .55*length)) < .015]
            if len(palm) >= 20:
                center = np.median(palm, axis=0)
    transform = np.asarray(p.T_base_from_left)
    r, t = transform[:3, :3], transform[:3, 3]
    palm_base = r @ center + t
    if previous is not None and np.linalg.norm(palm_base-previous) > .15:
        return {}, None

    def landmark(point):
        return dict(valid=True, confidence=float(score), position_m=point.tolist())

    points = {"palm": landmark(palm_base)}
    if wrist is not None:
        points["wrist"] = landmark(r @ wrist + t)
    if detector is not None:
        refined, pose = mediapipe_stereo(p, detector)
        if pose and np.linalg.norm(palm_base-pose.position_m) < .035:
            # Require measured non-robot support for each optional landmark.
            from scipy.spatial import cKDTree
            tree = cKDTree(cloud @ r.T + t)
            supported = {k: v for k, v in refined.items() if tree.query(v["position_m"])[0] < .03}
            if "palm" in supported and "wrist" in supported:
                return {**points, **supported}, pose
    # A geometric palm frame: visible normal faces the camera. When no
    # wrist is observable, choose the image-up sign for the long axis.
    if wrist is None and forward[1] > 0:
        forward = -forward
    normal = axes[:, 2]
    if normal @ center > 0:
        normal = -normal
    basis = np.column_stack((np.cross(forward, normal), forward, normal))
    quat = Rotation.from_matrix(r @ basis).as_quat()
    return points, EstimatedPose(p.timestamp_s, tuple(map(float, palm_base)),
                                 tuple(map(float, np.roll(quat, 1))), float(score), True)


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


def cad_depth(mesh, pose, k, baseline, shape):
    """Triangle z-buffer in optical metres, with perspective-correct interpolation."""
    vertices, faces = mesh
    uv = project(vertices, pose, k, baseline)
    z = vertices @ pose[2, :3] + pose[2, 3]
    result = np.full(shape, np.inf, np.float32)
    for face in faces:
        a, b, c = uv[face]
        x0, y0 = np.maximum(0, np.ceil(uv[face].min(0))).astype(int)
        x1, y1 = np.minimum(shape[::-1], np.floor(uv[face].max(0))+1).astype(int)
        if x0 >= x1 or y0 >= y1:
            continue
        bx, by = b-a
        cx, cy = c-a
        det = bx*cy-by*cx
        if abs(det) < 1e-9:
            continue
        y, x = np.ogrid[y0:y1, x0:x1]
        v = ((x-a[0])*cy-(y-a[1])*cx)/det
        w = ((y-a[1])*bx-(x-a[0])*by)/det
        u = 1.-v-w
        inside = (u >= -1e-7) & (v >= -1e-7) & (w >= -1e-7)
        za, zb, zc = z[face]
        patch = result[y0:y1, x0:x1]
        patch[inside] = np.minimum(patch[inside], 1./(u[inside]/za+v[inside]/zb+w[inside]/zc))
    return result


def reprojection(p, pose, mesh, masks, depth, robot, diagnostic=None):
    overlaps = []
    for i, observed in enumerate(masks):
        predicted = cad_depth(mesh, pose, p.K, i*p.baseline_m, depth.shape)
        projected = np.isfinite(predicted)
        if i == 0:
            measured = np.isfinite(depth) & (depth > 0)
            nearer = measured & ~observed & (depth < predicted-.008)
            hidden = projected & (robot[0] | nearer)
            ratio = float(hidden.sum()/max(1, projected.sum()))
            # Project measured foreground to the right, never copy left pixel coordinates.
            # FK already has its own right-eye projection. Reproject only
            # measured foreground, not dilated left capsule boundaries.
            y, x, u = stereo_pixels(p, projected & nearer, depth)
            foreground = robot[1].copy()
            foreground[y, u] = True
            supported = observed & measured & projected & ~hidden
            residual = abs(depth[supported]-predicted[supported])
            fit = float(np.mean(residual <= .012)) if len(residual) >= 80 else 0.
        else:
            hidden = foreground
        visible = projected & ~hidden
        overlaps.append(float((visible & observed).sum()/max(1, (visible | observed).sum())))
    if diagnostic is not None:
        diagnostic.update(iou=overlaps, depth_px=len(residual), depth_fit=fit, hidden_ratio=ratio)
    return min(overlaps), fit, ratio


def consistency(packet, candidate, mesh, masks, depth, robot=None, symmetry="identity", diagnostic=None):
    """Reject a weak or indistinguishable direction, never commit a speculative flip."""
    if robot is None:
        robot = np.zeros((2, *depth.shape), bool)
    overlap, fit, ratio = reprojection(packet, candidate, mesh, masks, depth, robot, diagnostic)
    if ratio > .85 or min(overlap, fit) < .5:
        if diagnostic is not None:
            diagnostic["reason"] = ("OCCLUDED" if ratio > .85 else "IOU" if overlap < .5
                                    else "DEPTH_SUPPORT" if diagnostic["depth_px"] < 80 else "DEPTH_FIT")
        return 0., ratio
    vertices = mesh[0]
    # Rotate about the oriented box centre, not the asset origin. Metadata
    # defines equivalent rotations, which must not compete as distinct poses.
    axes = np.linalg.eigh(np.cov(vertices.T))[1]
    local = vertices @ axes
    center = axes @ ((local.min(0)+local.max(0))/2)
    for axis in axes.T:
        if ((symmetry == "roll_x_180" and abs(axis[0]) > .9999) or
                (symmetry == "axial_z" and abs(axis[2]) > .9999)):
            continue
        flip = np.eye(4)
        flip[:3, :3] = 2*np.outer(axis, axis)-np.eye(3)
        flip[:3, 3] = center-flip[:3, :3] @ center
        alternative = candidate @ flip
        if np.min(vertices @ alternative[2, :3] + alternative[2, 3]) <= 0:
            continue
        other, support, hidden = reprojection(packet, alternative, mesh, masks, depth, robot)
        margin = .7*(overlap-other) + .3*(fit-support)
        if hidden <= .85 and diagnostic is not None:
            previous = diagnostic["reversal_margin"]
            diagnostic["reversal_margin"] = margin if previous is None else min(previous, margin)
        if hidden <= .85 and margin < .035:
            if diagnostic is not None:
                diagnostic["reason"] = "REVERSAL_MARGIN"
            return 0., ratio
    return min(overlap, fit), ratio


def object_visibility(packet, segmenter, masks):
    """Only hardware FK can explain occlusion or corroborate a grasp."""
    if packet.robot_state is None or not isinstance(segmenter, GroundedSAM2) or segmenter.robot is None:
        return None, False
    # The capsules are conservative. Exclude missing silhouette pixels but
    # preserve SAM evidence at the pinch. A fully covered target is not a pinch.
    robot = segmenter.robot
    covered = np.count_nonzero(robot[0] & masks[0])
    if covered > .85 * np.count_nonzero(masks[0]):
        return robot, False
    return [link & ~mask for link, mask in zip(robot, masks)], covered > 0


def verified_confidence(score, agreement, diagnostic, held):
    """A borderline box needs independent, directional stereo evidence at the grasp."""
    iou = diagnostic["iou"]
    bilateral = min(iou) if iou and len(iou) == 2 else 0.
    required_support = FK_OBJECT_MIN_SUPPORT if bilateral >= .70 else .75
    if (held and HELD_MIN_SCORE <= score < .5 and agreement >= .5
            and bilateral >= .5
            and (diagnostic["depth_fit"] or 0.) >= .85
            and (diagnostic["association_support"] or 0.) >= required_support
            and (diagnostic["reversal_margin"] or 0.) >= .035):
        # Sparse matches on a thin object gate pairing. Once both views
        # verify the CAD pose, use the weaker of bilateral IoU and depth fit.
        return agreement
    return min(score, agreement)


def refine_pinch(p, candidate, mesh, masks, depth, robot, symmetry, diagnostic):
    """Fit translation only. The refined pose must pass the full direction check."""
    if (p.robot_state is None or diagnostic.get("reason") != "IOU"
            or (diagnostic["detection_score"] or 0.) < HELD_MIN_SCORE
            or (diagnostic["association_support"] or 0.) < .75
            or (diagnostic["depth_fit"] or 0.) < .85 or (diagnostic["depth_px"] or 0) < 80):
        return None
    best = candidate
    objective = (min(diagnostic["iou"]), diagnostic["depth_fit"])
    for step in (.0015, .00075):
        start = best
        for delta in np.concatenate((np.eye(3), -np.eye(3)))*step:
            trial = start.copy()
            trial[:3, 3] += delta
            if np.linalg.norm(trial[:3, 3]-candidate[:3, 3]) > .003:
                continue
            check = {}
            overlap, fit, hidden = reprojection(p, trial, mesh, masks, depth, robot, check)
            if (hidden <= .85 and fit >= diagnostic["depth_fit"]
                    and check["depth_px"] >= max(80, .9*diagnostic["depth_px"])
                    and (overlap, fit) > objective):
                best, objective = trial, (overlap, fit)
    if objective[0] <= min(diagnostic["iou"]) or objective[0] < .5:
        return None
    check = dict(diagnostic, reversal_margin=None)
    check.pop("reason")
    agreement, hidden = consistency(p, best, mesh, masks, depth, robot, symmetry, check)
    confidence = verified_confidence(check["detection_score"], agreement, check, True)
    return (best, confidence, hidden) if confidence >= .5 else None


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
        self.last = self.palm = None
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
        # Evaluator side channel only. Never attach candidates or metrics to PerceptionState.
        self.rejections = []
        self.hand, self.masks, self.depth = {}, None, None
        self.mode = "tracking" if self.tracker.tracking else "registration"
        hand_pose = None
        first_status = None
        crop_attempted = False
        crop = None

        def lost(status):
            # A fresh registration can recover a warm failure. A missing or
            # self-only retry must not make a rejected pose propagatable.
            contradictory = first_status == "POSE_INCONSISTENT" or (crop_attempted and
                                                                    first_status == "AMBIGUOUS_IDENTITY")
            if contradictory and status in ("NO_DETECTION", "OCCLUDED", "INSUFFICIENT_DEPTH"):
                status = first_status
            if first_status == "OCCLUDED" and status == "NO_DETECTION":
                status = first_status
            self.tracker.reset()
            self.segmenter.reset()
            self.last = None
            return replace(invalid(p, status), estimated_receiver_hand=hand_pose)

        if not self.begin(p):
            self.palm = None
            return lost("STALE")
        self.depth = self.timed("stereo", stereo_depth, self.stereo, p.robot_head_left, p.robot_head_right,
                                 p.K, p.baseline_m)
        mesh = self.meshes[p.asset_id]
        grounded = isinstance(self.segmenter, GroundedSAM2)

        def recover_depth(masks):
            nonlocal crop_attempted, crop
            if not crop_attempted:
                crop_attempted = True
                crop = self.timed("stereo", self.stereo.crop_depth, p, masks)
            if crop is not None:
                (ys, xs), _ = crop
                lo_x, lo_y, hi_x, hi_y = mask_box(masks[0] | masks[1])
                if xs.start <= lo_x <= hi_x < xs.stop and ys.start <= lo_y <= hi_y < ys.stop:
                    return crop

        if grounded and self.last is not None:
            try:
                self.segmenter.reproject(p, self.last, mesh[0])
            except ValueError:
                self.segmenter.reset()
        # At most one same-frame re-registration after a failed warm update.
        # Even a fresh registration must be continuous with the last accepted pose.
        for attempt in range(2 if self.tracker.tracking else 1):
            pose_depth = self.depth
            refined_pose = False
            diagnostic = dict(mask_px=[0, 0], association_support=None, detection_score=None,
                              confidence=None, iou=None, depth_px=None, depth_fit=None,
                              hidden_ratio=None, reversal_margin=None)
            self.rejections.append(diagnostic)
            if attempt:
                if grounded and p.robot_state is not None:
                    first_status = status
                self.mode = "registration"
                self.tracker.reset()
                self.segmenter.reset()
            if grounded:
                self.masks, score, status = self.segmenter.update(
                    p, self.timed, self.depth, mesh, retry=bool(attempt),
                    recover_depth=recover_depth if isinstance(self.stereo, FoundationStereo) else None)
                if crop_attempted:
                    pose_depth = self.segmenter.object_depth
                diagnostic.update(self.segmenter.association)
                if not attempt:
                    hand_robot = (self.segmenter.robot if pose_depth is self.depth
                                  else self.segmenter.coarse_robot)
                    self.hand, hand_pose = self.timed("hand", receiving_hand, p, self.depth,
                                                      self.segmenter.hand_pair, hand_robot,
                                                      self.hand_detector, self.palm)
                    self.palm = self.hand.get("palm", {}).get("position_m")
            else:
                self.masks, score, status = self.segmenter.update(p, self.timed)
            if self.masks is None:
                diagnostic["reason"] = "ASSOCIATION" if status == "POSE_INCONSISTENT" else status
                continue
            diagnostic.update(mask_px=[int(mask.sum()) for mask in self.masks], detection_score=float(score))
            try:
                candidate = self.timed("foundationpose", self.tracker.update, p, pose_depth, self.masks[0])
                if candidate is None:
                    status = "INSUFFICIENT_DEPTH"
                    diagnostic["reason"] = status
                    continue
                robot, held = object_visibility(p, self.segmenter, self.masks)
                overlap, ratio = self.timed("foundationpose", consistency, p, candidate, mesh,
                                            self.masks, pose_depth, robot, self.asset["symmetry"], diagnostic)
                confidence = verified_confidence(score, overlap, diagnostic, held)
                if held and diagnostic.get("reason") == "IOU":
                    refined = self.timed("foundationpose", refine_pinch, p, candidate, mesh,
                                         self.masks, pose_depth, robot, self.asset["symmetry"], diagnostic)
                    if refined is not None:
                        candidate, confidence, ratio = refined
                        refined_pose = True
                diagnostic["confidence"] = float(confidence)
                t = rigid(np.asarray(p.T_base_from_left) @ candidate)
            except ValueError:
                status = "POSE_INCONSISTENT"
                diagnostic["reason"] = "INVALID_CANDIDATE"
                continue
            if ratio > .85:
                diagnostic["reason"] = "OCCLUDED"
                return lost("OCCLUDED")
            # Evaluate every supported pair, but never commit a weak detection or pose.
            if confidence < .5:
                status = "POSE_INCONSISTENT"
                diagnostic.setdefault("reason", "CONFIDENCE")
                continue
            if self.last is not None:
                delta = self.last[:3, :3].T @ t[:3, :3]
                # Compare the closest symmetry-equivalent rotation against cos(60°).
                cosine = (np.trace(delta)-1)/2
                if self.asset["symmetry"] == "axial_z":
                    cosine = delta[2, 2]
                elif self.asset["symmetry"] == "roll_x_180":
                    rolled = delta @ np.diag([1, -1, -1])
                    cosine = max(cosine, (np.trace(rolled)-1)/2)
                if np.linalg.norm(self.last[:3, 3]-t[:3, 3]) > .12 or cosine < .5:
                    status = "TRACK_LOST"
                    diagnostic["reason"] = status
                    continue
            self.rejections.clear()
            self.last = t
            if refined_pose:
                # Native pose_last is centered and still contains the old translation.
                self.tracker.reset()
            else:
                self.tracker.tracking = True
            return pose_state(p, t, confidence, self.asset["symmetry"], ratio, hand_pose)
        return lost(status)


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


def load_engine(root, config, stereo, scale=1.):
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
        matcher = FoundationStereo(model.to(device), padder, scale=scale)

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
        compare_sgbm=False, stereo_scale=1., compare_half=False):
    """The reader alone sees the manifest. Only the current packet reaches update()."""
    require(.25 < stereo_scale <= 1 and (stereo_scale == 1 or stereo == "foundation_stereo"),
            "Invalid FoundationStereo scale")
    require(not compare_half or (backend == "gpu" and stereo == "foundation_stereo"
                                 and stereo_scale == 1 and not compare_sgbm), "Invalid dual scale comparison")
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
            engine = load_engine(root, config, stereo, stereo_scale)
        inference = torch.inference_mode()
        torch.cuda.synchronize()
    elif engine is None:
        engine = SyntheticPerceptionBackend()
    init_ms = (time.perf_counter()-start)*1000
    with inference, (legacy_numpy() if backend == "gpu" else nullcontext()):
        folder = "predictions_gpu" if compare_half else "predictions"
        primary = predict(root, tasks, out, backend, engine, stereo, folder, init_ms, stereo_scale)
        if compare_half:
            full = engine.stereo
            engine.stereo = FoundationStereo(full.model, full.padder, full.iterations, scale=.5)
            primary["reference"] = predict(root, tasks, out, backend, engine, stereo,
                                           "predictions_gpu_half", 0., .5)
        if compare_sgbm:
            # Sequential passes share parameters, not temporal state. reset() also runs
            # before the first packet of the second pass, even for identical sequence IDs.
            engine.stereo = stereo_sgbm
            primary["reference"] = predict(root, tasks, out, backend, engine, "stereo_sgbm",
                                           "predictions_sgbm", 0.)
        return primary


def predict(root, tasks, out, backend, engine, stereo, folder, init_ms, scale=1.):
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
        exclusion = "encoder_fk" if p.robot_state is not None else "rgbd"
        timings.append(dict(task=task, robot_exclusion=exclusion if backend == "gpu" else None,
                            status=state.quality.status, confidence=state.quality.confidence,
                            mode=getattr(engine, "mode", "synthetic"),
                            total=(now-start)*1000, serialization=(now-before_save)*1000,
                            **getattr(engine, "timings", {})))
        if backend == "gpu":
            allocated = torch.cuda.max_memory_allocated()/2**30
            peak = torch.cuda.max_memory_reserved()/2**30
            free = min(free if free is not None else float("inf"), torch.cuda.mem_get_info()[0]/2**30)
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20
            require(peak <= 24 and rss <= 24 and free >= 4, "Resource guard")
    summary = dict(backend=backend, stereo_scale=scale, stereo=stereo if backend == "gpu" else None, updates=len(tasks),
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
    parser.add_argument("--stereo-scale", type=stereo_scale, default=1.)
    parser.add_argument("--compare-half", action="store_true")
    parser.add_argument("--compare-sgbm", action="store_true")
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_bytes()) if args.config else {}
    report = run(args.public_dir, args.output_dir, args.backend, config, args.stereo,
                 compare_sgbm=args.compare_sgbm, stereo_scale=args.stereo_scale, compare_half=args.compare_half)
    for branch in (report, report.get("reference")):
        if branch:
            print(json.dumps({k: v for k, v in branch.items() if k not in ("timings_ms", "reference")}))
