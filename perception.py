"""C2 vision-only boundary, metric geometry and bounded artifact I/O (Python 3.10+)."""
from dataclasses import dataclass, fields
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

from hardware_contracts import (BASELINE, HEAD, HEIGHT, WIDTH, EstimatedPose, HardwareObservation,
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
        return {field.name: getattr(self, field.name) for field in fields(self)}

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
        result = self.engine.update(packet)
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
    q = PerceptionQuality(False, 0., status, packet.timestamp_s, occlusion)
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
