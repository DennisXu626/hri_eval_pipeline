"""C2 vision-only boundary, metric geometry and bounded artifact I/O (Python 3.10+)."""
from dataclasses import dataclass, fields, replace
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Protocol

import numpy as np
from PIL import Image, ImageFilter

from hardware_contracts import (BASELINE, HEAD, HEIGHT, JOINTS, WIDTH, EstimatedPose, HardwareObservation,
                                Matrix, PerceptionQuality, PerceptionState)
from perception_assets import PROMPTS, sha256, verified_assets

FOCAL = HEIGHT / (2 * math.tan(math.radians(75)/2))
K = ((FOCAL, 0., 639.5), (0., FOCAL, 479.5), (0., 0., 1.))
MIB = 2**20
RESERVE = 10 * 2**30
LIMITS = dict(public=352, private=160, predictions=288, diagnostics=96, tmp=64)
SCHEMA = "hri.stereo.v1"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":"))+"\n").encode()


def png(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG", compress_level=2)
    return buffer.getvalue()


def regular(path):
    stat = path.lstat()
    require(not path.is_symlink() and not getattr(stat, "st_file_attributes", 0) & 1024
            and path.resolve(strict=True) == path.absolute(), "Redirected path")
    require(path.is_dir() or (path.is_file() and stat.st_nlink == 1), "Unexpected link or special file")
    return stat.st_size if path.is_file() else 0


class Budget:
    """One writer. Charge each file before exclusive creation, including partial writes."""
    def __init__(self, root, fresh=False, predictions_only=False):
        self.root = Path(os.path.abspath(root))
        require(self.root.resolve() == self.root, "Physical output path required")
        if os.name == "nt":
            require(self.root.drive.upper() == "D:", "Physical D: required")
        self.root.mkdir(parents=True, exist_ok=True)
        regular(self.root)
        require(not fresh or not any(self.root.iterdir()), "Expected empty capture directory")
        self.used = dict.fromkeys(LIMITS, 0)
        if predictions_only:
            require(not (self.root / "predictions").exists(), "Fresh predictions required")
            self.reserve(288*MIB)
            return
        for file in self.root.rglob("*"):
            self.charge(file.relative_to(self.root), regular(file))
        self.reserve(1024*MIB if fresh else 0)

    def reserve(self, n):
        if shutil.disk_usage(self.root).free < RESERVE + n:
            raise OSError("10 GiB reserve")

    def charge(self, path, n):
        category = path.parts[0]
        if category in ("predictions_sgbm", "predictions_gpu", "predictions_gpu_half"):
            category = "predictions"
        require(category in LIMITS and ".." not in path.parts, "Unexpected output")
        self.used[category] += n
        if self.used[category] > LIMITS[category]*MIB or sum(self.used.values()) > 1024*MIB:
            raise OSError("C2 storage limit")

    def write(self, name, data):
        path = self.root / name
        require(path.resolve() == path and path.is_relative_to(self.root), "Unsafe destination")
        self.charge(path.relative_to(self.root), len(data))
        self.reserve(len(data)+65536)
        path.parent.mkdir(parents=True, exist_ok=True)
        regular(path.parent)
        with path.open("xb") as stream:
            stream.write(data)
        return path

    def json(self, name, value):
        return self.write(name, encode(value))

    def summary(self, directory, name, value):
        if directory is None:
            return
        dest = Path(os.path.abspath(directory))
        require(dest == dest.resolve() and not dest.is_relative_to(self.root), "Separate physical summary path")
        require(os.name != "nt" or dest.drive.upper() == "D:", "D: required")
        dest.mkdir(parents=True, exist_ok=True)
        regular(dest)
        path = dest / name
        if path.exists() or path.is_symlink():
            regular(path)
        data = encode(value)
        require(len(data) <= MIB, "Summary too large")
        self.reserve(len(data)+65536)
        path.write_bytes(data)


def rigid(t):
    a = np.asarray(t, dtype=float)
    require(a.shape == (4, 4) and np.isfinite(a).all() and np.allclose(a[3], [0, 0, 0, 1])
            and np.allclose(a[:3, :3].T @ a[:3, :3], np.eye(3), atol=1e-5)
            and np.linalg.det(a[:3, :3]) > 0, "Invalid rigid pose")
    return a


def matrix(rows, size):
    require(type(rows) in (tuple, list) and len(rows) == size and all(
        type(row) in (tuple, list) and len(row) == size and all(
            type(x) in (int, float) and math.isfinite(x) for x in row) for row in rows), "Invalid calibration")
    return tuple(tuple(row) for row in rows)


@dataclass(frozen=True, slots=True)
class VisionPacket:
    robot_head_left: str | np.ndarray
    robot_head_right: str | np.ndarray
    K: Matrix
    baseline_m: float
    T_base_from_left: Matrix
    object_prompt: str
    asset_id: str
    timestamp_s: float
    sequence_id: str
    frame_index: int
    robot_state: tuple[float, ...] | None = None  # position_rad only, fixed JOINTS order

    def __post_init__(self):
        require(type(self.asset_id) is str and self.asset_id in PROMPTS and
                type(self.object_prompt) is str and self.object_prompt == PROMPTS[self.asset_id], "Target")
        require(type(self.sequence_id) is str and re.fullmatch("[0-9a-f]{16}", self.sequence_id)
                and type(self.frame_index) is int and 0 <= self.frame_index < 8, "Opaque identifiers")
        require(type(self.timestamp_s) in (int, float) and math.isfinite(self.timestamp_s)
                and self.timestamp_s >= 0, "Capture clock")
        object.__setattr__(self, "K", matrix(self.K, 3))
        object.__setattr__(self, "T_base_from_left", matrix(self.T_base_from_left, 4))
        rigid(self.T_base_from_left)
        require(type(self.baseline_m) is float and self.baseline_m == BASELINE and
                np.allclose(self.K, K, atol=1e-8, rtol=0), "C1 calibration required")
        if self.robot_state is not None:
            q = self.robot_state
            require(type(q) in (list, tuple) and len(q) == len(JOINTS) and
                    all(type(v) in (float, int) and math.isfinite(v) for v in q), "Invalid encoders")
            object.__setattr__(self, "robot_state", tuple(q))
        stem = None
        for eye in HEAD:
            value = getattr(self, eye)
            if type(self.robot_head_left) is str:
                require(type(value) is str and re.fullmatch(r"frames/[0-9a-f]{16}_" + eye + r"\.png", value)
                        and stem in (None, value[:23]), "Head stereo paths only")
                stem = value[:23]
            else:
                require(type(value) is np.ndarray and value.dtype == np.uint8 and
                        value.shape == (HEIGHT, WIDTH, 3), "RGB8 required")
                object.__setattr__(self, eye, np.frombuffer(value.tobytes(), np.uint8).reshape(value.shape))

    def wire(self):
        require(type(self.robot_head_left) is str, "Save RGB separately")
        return {field.name: getattr(self, field.name) for field in fields(self)
                if getattr(self, field.name) is not None}

    @classmethod
    def from_observation(cls, obs, asset_id, sequence_id, index):
        require(type(obs) is HardwareObservation and tuple(c.name for c in obs.cameras[:2]) == HEAD,
                "C1 head pair required")
        l, r = obs.cameras[:2]
        relative = np.linalg.inv(rigid(l.T_base_from_cam)) @ rigid(r.T_base_from_cam)
        expected = np.eye(4)
        expected[0, 3] = BASELINE
        require(l.K == r.K and np.allclose(relative, expected, atol=1e-9, rtol=0), "Unrectified stereo")
        rgb = [np.frombuffer(b, np.uint8).reshape(HEIGHT, WIDTH, 3) for b in obs.rgb[:2]]
        return cls(*rgb, l.K, BASELINE, l.T_base_from_cam, PROMPTS[asset_id], asset_id,
                   obs.timestamp_s, sequence_id, index)


class BasePerceptionBackend(Protocol):
    def reset(self, asset_config: dict) -> None: ...
    def update(self, vision_packet: VisionPacket) -> PerceptionState: ...


class OnlinePerceptionBackend:
    def __init__(self, engine):
        self.engine = engine

    def reset(self, asset_config, sequence_id):
        self.asset, self.sequence_id, self.index = asset_config["asset_id"], sequence_id, 0
        self.engine.reset(asset_config)

    def update(self, obs):
        packet = VisionPacket.from_observation(obs, self.asset, self.sequence_id, self.index)
        result = self.engine.update(replace(packet, robot_state=obs.joints.position_rad))
        self.index += 1
        return result


def depth_from_disparity(left, right, fx=FOCAL, baseline=BASELINE, scale=1.):
    """Positive disparity magnitudes on both grids. scale = working / native width."""
    require(left.shape == right.shape and left.ndim == 2 and scale > 0, "Stereo grid")
    y, x = np.indices(left.shape)
    match = np.rint(x - np.where(np.isfinite(left), left, 0))
    valid = (match >= 0) & (match < left.shape[1]) & (left > 0) & np.isfinite(left)
    other = right[y, np.clip(match, 0, left.shape[1]-1).astype(int)]
    valid &= (other > 0) & np.isfinite(other) & (abs(other-left) <= scale)
    return np.divide(fx*scale*baseline, left, out=np.zeros(left.shape, np.float32), where=valid)


def robot_links(positions):
    """G1 and W01 fixed joint mounts in metres, encoder order from JOINTS.

    Return base_link line segments with conservative link radii. Joint axes
    are local. Both wrists carry the same +45 mm, +90 degree Y adapter.
    """
    from scipy.spatial.transform import Rotation

    def step(frame, offset, axis, angle, quat=None):
        r, t = frame
        origin = t + r @ offset
        if quat is not None:
            r = r @ Rotation.from_quat(np.roll(quat, -1)).as_matrix()
        return r @ Rotation.from_euler(axis, angle).as_matrix(), origin

    q = dict(zip(JOINTS, positions, strict=True))
    zero = (0., 0., 0.)
    torso = step((np.eye(3), np.zeros(3)), zero, "z", q["waist_yaw_joint"])
    torso = step(torso, (-.0039635, 0, .044), "x", q["waist_roll_joint"])
    torso = step(torso, zero, "y", q["waist_pitch_joint"])
    for side, s in (("left", 1), ("right", -1)):
        frame = torso
        arm = (
            ("shoulder_pitch", (.0039563, .10022 if s == 1 else -.10021, .24778), "y",
             (.990264, s*.139201, .0000138722, -s*.0000986868)),
            ("shoulder_roll", (0, s*.038, -.013831), "x", (.990268, -s*.139172, 0, 0)),
            ("shoulder_yaw", (0, s*.00624, -.1032), "z", None),
            ("elbow", (.015783, 0, -.080518), "y", None),
            ("wrist_roll", (.1, s*.00188791, -.01), "x", None),
            ("wrist_pitch", (.038, 0, 0), "y", None),
            ("wrist_yaw", (.046, 0, 0), "z", None))
        for i, (joint, offset, axis, mount) in enumerate(arm):
            start = frame[1]
            frame = step(frame, offset, axis, q[f"{side}_{joint}_joint"], mount)
            if i:
                yield start, frame[1], .041 if i < 5 else .032
        palm = step(frame, (.045, 0, 0), "y", np.pi/2)
        yield frame[1], palm[1], .032
        yield palm[1], palm[1] + palm[0][:, 2]*.08, .039
        # W01 local Z hinges. Quaternions below use scalar first.
        bend = (.707105, s*.707108, 0, 0)
        extend = (.707105, -s*.707108, 0, 0)
        thumb = [
            ("CMC_FE", (.01, -s*.026, .0214), (.707105, 0, 0, -.707108) if s == 1
             else (-.00000259734, .707105, .707108, -.00000259735)),
            ("CMC_AA", (0, -.005, 0), (.65328, s*.653282, -s*.270598, .270599)),
            ("MCP_FE", (.065, -.006, -s*.010392), (.965926, -s*.25882, 0, 0)),
            ("MCP_AA", zero, bend), ("IP", (.039, 0, 0), extend)]
        fingers = {"thumb": thumb}
        for digit, offset in (("index", (.001, -s*.0303, .0959)), ("middle", (0, -s*.01, .0989)),
                              ("ring", (.0015, s*.0103, .0929)), ("pinky", (.00836, .0048, 0))):
            chain = []
            mount = (.499998, -.500002, -.5, -.5)
            if digit == "pinky":
                chain.append(("CMC", (.01136, s*.0263, .0869), (0, 0, -1, 0) if s == 1 else (0, 0, 0, 1)))
                mount = (.499998, -s*.5, s*.5, .500002)
            fingers[digit] = chain + [("MCP_FE", offset, mount), ("MCP_AA", zero, bend),
                                      ("PIP", (.047, 0, 0), extend), ("DIP", (.0315, 0, 0), None)]
        for digit, chain in fingers.items():
            frame = palm
            for joint, offset, mount in chain:
                start = frame[1]
                frame = step(frame, offset, "z", q[f"{side}_{digit}_{joint}"], mount)
                if offset != zero:
                    yield start, frame[1], .012
            yield frame[1], frame[1] + frame[0][:, 0]*.026, .011


def backproject(p, y, x, z):
    k = np.asarray(p.K)
    return np.column_stack(((x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z))


def robot_masks(p, depth):
    """Test measured left-eye points against FK capsules, then project to both eyes."""
    from scipy.ndimage import binary_dilation
    left, right = np.zeros((2, *depth.shape), bool)
    camera = np.linalg.inv(p.T_base_from_left)
    k = np.asarray(p.K)
    for a, b, radius in robot_links(p.robot_state):
        ends = np.array([a, b]) @ camera[:3, :3].T + camera[:3, 3]
        if ends[:, 2].max() <= radius:
            continue
        # Project a bounding box first. Apply the metric test only inside it.
        corners = ends[:, None] + radius*np.array([[i, j, l] for i in (-1, 1)
                                                   for j in (-1, 1) for l in (-1, 1)])
        corners = corners.reshape(-1, 3)
        corners[:, 2] = np.maximum(corners[:, 2], .001)
        uv = (corners @ k.T)[:, :2]/corners[:, 2:]
        x0, y0 = np.maximum(0, np.floor(uv.min(0))).astype(int)
        x1, y1 = np.minimum(depth.shape[::-1], np.ceil(uv.max(0))+1).astype(int)
        if x1 <= x0 or y1 <= y0:
            continue
        z = depth[y0:y1, x0:x1]
        y, x = np.where((z > 0) & (z >= ends[:, 2].min()-radius) & (z <= ends[:, 2].max()+radius))
        delta = backproject(p, y+y0, x+x0, z[y, x]) - ends[0]
        axis = ends[1]-ends[0]
        along = np.clip((delta @ axis)/max(axis @ axis, 1e-12), 0., 1.)
        inside = np.linalg.norm(delta-along[:, None]*axis, axis=1) <= radius
        left[y[inside]+y0, x[inside]+x0] = True
    y, x = np.where(left)
    u = np.rint(x-k[0, 0]*p.baseline_m/depth[y, x]).astype(int)
    right[y[u >= 0], u[u >= 0]] = True
    return binary_dilation(left), binary_dilation(right)


def triangulate(packet, left, right):
    u, v = left
    x, y = right
    require(np.isfinite([u, v, x, y]).all() and u > x and abs(y-v) <= 2
            and 0 <= x < u < WIDTH and 0 <= y < HEIGHT and 0 <= v < HEIGHT, "Bad correspondence")
    k = np.asarray(packet.K)
    z = k[0, 0]*packet.baseline_m/(u-x)
    return (np.asarray(packet.T_base_from_left) @ [*(np.linalg.solve(k, [u, v, 1])*z), 1])[:3]


def canonical_pose(centered, bbox_center_m):
    """T_camera_from_centered -> T_camera_from_asset. Never apply to native API returns."""
    t = rigid(centered).copy()
    t[:3, 3] -= t[:3, :3] @ bbox_center_m
    return t


def transform_points(t, points):
    return {name: (t[:3, :3] @ xyz + t[:3, 3]).tolist() for name, xyz in points.items()}


def interior(mask):
    return np.asarray(Image.fromarray(mask.astype(np.uint8)).filter(ImageFilter.MinFilter(3))) > 0


def depth_supported(depth, mask, filtered=None):
    good = np.isfinite(depth) & (depth > 0)
    n = np.count_nonzero(mask & good)
    if n < max(100, .15*np.count_nonzero(mask)):
        return False
    kept = interior(good) if filtered is None else np.isfinite(filtered) & (filtered > 0)
    return np.count_nonzero(kept & good & mask) >= 4


def invalid(packet, status, occlusion=None):
    """Accept the legacy occlusion argument without exposing rejected measurements."""
    q = PerceptionQuality(False, 0., status, packet.timestamp_s)
    return PerceptionState(asset_id=packet.asset_id, quality=q)


class SyntheticPerceptionBackend:
    """Public-input test double. A fixed camera-frame proxy exercises the pose path."""
    def reset(self, asset_config):
        self.asset = asset_config
        self.count = 0
        self.sequence = None
        self.previous = None

    def begin(self, p):
        require(p.asset_id == self.asset["asset_id"] and p.frame_index == self.count
                and self.sequence in (None, p.sequence_id), "Reset required")
        self.sequence = p.sequence_id
        self.count += 1
        prior, self.previous = self.previous, p.timestamp_s
        return prior is None or 0 < p.timestamp_s-prior <= .120000001

    def update(self, p):
        if not self.begin(p):
            return invalid(p, "STALE")
        if not p.robot_head_left.any() or not p.robot_head_right.any():
            return invalid(p, "NO_DETECTION")
        t = np.array(p.T_base_from_left)
        t[:3, 3] += .65*t[:3, 2]
        return pose_state(p, t, .01, self.asset["symmetry"])


def pose_state(packet, t, confidence, ambiguity, occlusion=None, hand=None):
    from scipy.spatial.transform import Rotation
    r = Rotation.from_matrix(rigid(t)[:3, :3])
    pose = EstimatedPose(packet.timestamp_s, tuple(map(float, t[:3, 3])),
                         tuple(map(float, np.roll(r.as_quat(), 1))), float(confidence), True)
    quality = PerceptionQuality(True, pose.confidence, "VALID", packet.timestamp_s, occlusion, (ambiguity,))
    return PerceptionState(estimated_receiver_hand=hand, estimated_object=pose,
                           asset_id=packet.asset_id, quality=quality)


def pose_matrix(pose):
    from scipy.spatial.transform import Rotation
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(np.roll(pose["quaternion_wxyz"], -1)).as_matrix()
    t[:3, 3] = pose["position_m"]
    return rigid(t)


def public_manifest(root):
    """Derive the complete allowlist from a closed schema. Reject all additional files."""
    regular(root)
    names = {"manifest.json"}
    dirs = {"frames", "packets", "assets", *("assets/"+a for a in PROMPTS)}
    for path in root.rglob("*"):
        regular(path)
        if path.is_dir():
            require(path.relative_to(root).as_posix() in dirs, "Unexpected public folder")
    for name, _ in verified_assets(root / "assets"):
        names.add(name)
    raw = (root / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    require(encode(manifest) == raw, "Noncanonical manifest")
    require(set(manifest) == {"schema", "tasks"} and manifest["schema"] == SCHEMA
            and 0 < len(manifest["tasks"]) <= 52, "Bad manifest")
    for name in manifest["tasks"]:
        require(re.fullmatch(r"packets/[0-9a-f]{16}\.json", name) and name not in names, "Invalid task")
        wire = (root / name).read_bytes()
        packet = VisionPacket(**json.loads(wire))
        require(encode(packet.wire()) == wire, "Noncanonical packet")
        names.update((name, packet.robot_head_left, packet.robot_head_right))
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    require(actual - {"transfer_manifest.json"} == names, "Unapproved transferable content")
    result = {}
    for name in sorted(names):
        data = (root / name).read_bytes()
        if name.startswith("frames/"):
            # Disallow metadata, trailing payloads and non-RGB data on the wire.
            with Image.open(BytesIO(data)) as image:
                require(image.mode == "RGB" and image.size == (WIDTH, HEIGHT)
                        and image.format == "PNG" and not image.info, "RGB8 PNG only")
                image.verify()
            require(data.endswith(bytes.fromhex("0000000049454e44ae426082")), "Trailing frame data")
        result[name] = sha256(data)
    return result


def verify_public(root):
    calculated = public_manifest(root)
    require((root / "transfer_manifest.json").read_bytes() == encode(calculated), "SHA-256 mismatch")
    return json.loads((root / "manifest.json").read_bytes())["tasks"]
