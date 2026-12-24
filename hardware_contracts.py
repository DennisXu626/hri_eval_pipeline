"""Public, immutable C1 wire types. No simulator handles or extensible metadata."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal, Protocol

BASE = "base_link"  # pelvis-relative on anchored G1, never a simulator root pose
HEAD = ("robot_head_left", "robot_head_right")
WRISTS = ("left_wrist", "right_wrist")
SIDES = ("left", "right")
DIGITS = ("thumb", "index", "middle", "ring", "pinky")
PADS = tuple(f"{s}_{d}_elastomer" for s in SIDES for d in DIGITS)
WIDTH, HEIGHT = 1280, 960
BASELINE = 0.050
REGIME = "hardware_stereo_only"


def _limbs(parts):
    return tuple(f"{s}_{p}_joint" for s in SIDES for p in parts.split())


LEGS = _limbs("hip_pitch hip_roll hip_yaw knee ankle_pitch ankle_roll")
WAIST = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARMS = _limbs("shoulder_pitch shoulder_roll shoulder_yaw elbow wrist_roll wrist_pitch wrist_yaw")
HANDS = tuple(f"{s}_{d}_{p}" for s in SIDES for d in DIGITS for p in (
    ("CMC_FE", "CMC_AA", "MCP_FE", "MCP_AA", "IP") if d == "thumb" else
    (("CMC",) if d == "pinky" else ()) + ("MCP_FE", "MCP_AA", "PIP", "DIP")
))
JOINTS = LEGS + WAIST + ARMS + HANDS
Vector = tuple[float, ...]
Matrix = tuple[Vector, ...]


def _require(valid):
    if not valid:
        raise ValueError("Invalid hardware packet")


def _number(value):
    _require(type(value) in (int, float) and isfinite(value))
    return float(value)


def _vector(values, size):
    _require(type(values) is tuple and len(values) == size)
    return [_number(x) for x in values]


def _matrix(rows, size):
    _require(type(rows) is tuple and len(rows) == size)
    return [_vector(row, size) for row in rows]


def validate_cameras(names):
    _require(type(names) is tuple and names[:2] == HEAD and len(set(names)) == len(names))
    _require(all(type(n) is str and n in HEAD + WRISTS for n in names))
    return names


@dataclass(frozen=True, slots=True)
class RobotCapabilities:
    base_type: Literal["fixed", "differential", "omnidirectional"] = "fixed"
    base_frame: str = BASE
    camera_names: tuple[str, ...] = HEAD
    arm_joint_names: tuple[str, ...] = ARMS
    hand_joint_names: tuple[str, ...] = HANDS
    tactile_channels: tuple[str, ...] = PADS

    def validate_base_velocity(self, vx, vy, yaw_rate):
        if self.base_type == "fixed" and any((vx, vy, yaw_rate)):
            raise ValueError("Fixed base cannot move")
        if self.base_type == "differential" and vy:
            raise ValueError("Differential base cannot strafe")


@dataclass(frozen=True, slots=True)
class CameraCalibration:
    name: str
    K: Matrix
    T_base_from_cam: Matrix  # OpenCV optical frame, x right, y down, z forward

    def to_public_dict(self):
        _require(type(self.name) is str and self.name in HEAD + WRISTS)
        return dict(name=self.name, width=WIDTH, height=HEIGHT, encoding="RGB8",
                    K=_matrix(self.K, 3), T_base_from_cam=_matrix(self.T_base_from_cam, 4))


@dataclass(frozen=True, slots=True)
class RobotJointState:
    position_rad: Vector
    velocity_rad_s: Vector
    torque_nm: Vector
    names: tuple[str, ...] = JOINTS

    def to_public_dict(self):
        _require(type(self.names) is tuple and self.names == JOINTS)
        n = len(JOINTS)
        return dict(names=list(JOINTS), position_rad=_vector(self.position_rad, n),
                    velocity_rad_s=_vector(self.velocity_rad_s, n), torque_nm=_vector(self.torque_nm, n))


@dataclass(frozen=True, slots=True)
class FingertipWrench:
    pad: str
    timestamp_s: float
    force_n: Vector
    torque_nm: Vector
    saturated: bool = False

    def to_public_dict(self):
        _require(type(self.pad) is str and self.pad in PADS and type(self.saturated) is bool)
        return dict(pad=self.pad, timestamp_s=_number(self.timestamp_s), saturated=self.saturated,
                    force_n=_vector(self.force_n, 3), torque_nm=_vector(self.torque_nm, 3))


@dataclass(frozen=True, slots=True)
class HardwareObservation:
    task_id: str
    instruction: str
    timestamp_s: float
    cameras: tuple[CameraCalibration, ...]
    rgb: tuple[bytes, ...]  # tightly packed RGB8, same order and timestamp as cameras
    joints: RobotJointState
    fingertips: tuple[FingertipWrench, ...]  # empty during sensor latency at reset
    feedback: Literal["hold"] = "hold"

    def __post_init__(self):
        self.to_public_dict()

    def to_public_dict(self):
        """Images travel separately. Never serialize arbitrary maps or plugin objects."""
        _require(type(self.task_id) is str and type(self.instruction) is str)
        _require(type(self.feedback) is str and self.feedback == "hold")
        _require(type(self.cameras) is tuple and all(type(c) is CameraCalibration for c in self.cameras))
        validate_cameras(tuple(c.name for c in self.cameras))
        _require(type(self.rgb) is tuple and len(self.rgb) == len(self.cameras))
        _require(all(type(b) is bytes and len(b) == WIDTH * HEIGHT * 3 for b in self.rgb))
        _require(type(self.joints) is RobotJointState and type(self.fingertips) is tuple)
        _require(all(type(w) is FingertipWrench for w in self.fingertips))
        _require(tuple(w.pad for w in self.fingertips) in ((), PADS))
        return dict(task_id=self.task_id, instruction=self.instruction, timestamp_s=_number(self.timestamp_s),
                    frame_id=BASE, baseline_m=BASELINE, cameras=[c.to_public_dict() for c in self.cameras],
                    joints=self.joints.to_public_dict(), fingertips=[w.to_public_dict() for w in self.fingertips],
                    feedback="hold")


@dataclass(frozen=True, slots=True)
class EstimatedPose:
    timestamp_s: float
    position_m: Vector
    quaternion_wxyz: Vector
    confidence: float
    valid: bool

    def to_public_dict(self):
        _require(type(self.valid) is bool and 0 <= _number(self.confidence) <= 1)
        return dict(frame_id=BASE, timestamp_s=_number(self.timestamp_s), valid=self.valid,
                    confidence=_number(self.confidence), position_m=_vector(self.position_m, 3),
                    quaternion_wxyz=_vector(self.quaternion_wxyz, 4))


@dataclass(frozen=True, slots=True)
class PerceptionQuality:
    valid: bool
    confidence: float
    status: str
    timestamp_s: float
    occlusion_ratio: float | None = None
    ambiguity_flags: tuple[str, ...] = ()

    def to_public_dict(self):
        _require(type(self.status) is str and self.status in (
            "VALID", "NO_DETECTION", "AMBIGUOUS_IDENTITY", "INSUFFICIENT_DEPTH",
            "OCCLUDED", "POSE_INCONSISTENT", "TRACK_LOST", "STALE"))
        _require(type(self.valid) is bool and self.valid == (self.status == "VALID"))
        _require(0 <= _number(self.confidence) <= 1)
        _require(self.occlusion_ratio is None or 0 <= _number(self.occlusion_ratio) <= 1)
        _require(type(self.ambiguity_flags) is tuple and all(
            type(flag) is str and flag in ("roll_x_180", "axial_z", "identity")
            for flag in self.ambiguity_flags))
        return dict(valid=self.valid, confidence=self.confidence, status=self.status,
                    timestamp_s=_number(self.timestamp_s), frame_id=BASE,
                    occlusion_ratio=self.occlusion_ratio if self.valid else None,
                    ambiguity_flags=list(self.ambiguity_flags))


@dataclass(frozen=True, slots=True)
class PerceptionState:
    estimated_fork: EstimatedPose | None = None
    estimated_receiver_hand: EstimatedPose | None = None
    estimated_object: EstimatedPose | None = None
    asset_id: str | None = None
    quality: PerceptionQuality | None = None

    def __post_init__(self):
        if self.asset_id is not None:
            _require(type(self.asset_id) is str and self.asset_id.isidentifier())
            if self.asset_id == "fork_v1":
                pose = self.estimated_object or self.estimated_fork
                _require(self.estimated_fork in (None, pose))
                object.__setattr__(self, "estimated_object", pose)
                object.__setattr__(self, "estimated_fork", pose)
            else:
                _require(self.estimated_fork is None)
        else:
            _require(self.estimated_object is None and self.quality is None)
        if self.quality is not None:
            _require(type(self.quality) is PerceptionQuality)
            self.quality.to_public_dict()
            _require(self.quality.valid == (self.estimated_object is not None))
            if self.quality.valid:
                pose = self.estimated_object
                _require(type(pose) is EstimatedPose and pose.valid and
                         pose.timestamp_s == self.quality.timestamp_s and
                         pose.confidence == self.quality.confidence)

    def to_public_dict(self):
        result = {}
        if self.asset_id is not None:
            result["asset_id"] = self.asset_id
        if self.quality is not None:
            result["quality"] = self.quality.to_public_dict()
        for name in ("estimated_fork", "estimated_receiver_hand", "estimated_object"):
            pose = getattr(self, name)
            if pose is not None:
                _require(type(pose) is EstimatedPose)
                result[name] = pose.to_public_dict()
        return result


class BasePerceptionBackend(Protocol):
    def update(self, obs: HardwareObservation) -> PerceptionState: ...
