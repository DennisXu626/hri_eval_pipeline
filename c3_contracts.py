"""C3 Layer 0/1 wire types and the canonical closed tool schemas."""

from dataclasses import dataclass
import json
from math import hypot, isfinite
from typing import Literal, Protocol, TypeAlias, TypedDict

from hardware_contracts import (
    BASE, HEIGHT, WIDTH, FingertipWrench, HardwareObservation,
    RobotCapabilities as HardwareCapabilities, RobotJointState,
)
from perception_assets import PROMPTS

SCHEMA = "hri.atomic.v1"
Arm = Literal["left", "right"]
Frame = Literal["base_link", "ee"]
HandPreset = Literal["open", "relaxed", "pregrasp", "pinch", "tripod", "power"]
HandCommand = HandPreset | tuple[float, ...]
Pose6D = tuple[float, float, float, float, float, float, float]
Status = Literal["ok", "partial", "not_found", "occluded", "stale", "timeout",
                 "rejected", "unsupported", "unavailable", "budget_exhausted"]
ErrorCode = Literal["INVALID_CALL", "BASE_FIXED", "BASE_UNAVAILABLE", "IK_UNREACHABLE",
                    "WORKSPACE", "HAND_LIMIT", "MECHANICAL_STOP", "TRACKING_RESIDUAL",
                    "PHYSICS_FAULT", "NO_DETECTION", "VISION_UNAVAILABLE", "TIMEOUT",
                    "TOOL_BUDGET", "CLOCK_BUDGET", "PERCEPTION_BUDGET", "PERCEPTION_INFRA_FAILURE"]
PRESETS = ("open", "relaxed", "pregrasp", "pinch", "tripod", "power")


def _object(**properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _enum(*values):
    return {"type": "string", "enum": list(values)}


def _array(size):
    return {"type": "array", "items": {"type": "number"}, "minItems": size, "maxItems": size}


_NUMBER = {"type": "number"}
_ARM = _enum("left", "right")
_TOOL_SCHEMAS = {
    "observe_rgbd": _object(),
    "locate_object": _object(prompt={"type": "string", "maxLength": 128}, asset=_enum(*PROMPTS)),
    "locate_human_hand": _object(),
    "get_robot_state": _object(),
    "move_ee": _object(arm=_ARM, pose_6d=_array(7), frame=_enum("base_link", "ee")),
    "set_hand": _object(arm=_ARM, command={"anyOf": [_enum(*PRESETS), _array(22)]}),
    "wait_for_contact_or_release": _object(
        arm=_ARM, event=_enum("contact", "release", "either", "timeout"),
        timeout_s={"type": "number", "minimum": .04, "maximum": 2.}),
    "move_base": _object(x=_NUMBER, y=_NUMBER, yaw=_NUMBER),
}
MAX_ARGUMENT_BYTES = 2048


class NoArguments(TypedDict):
    """observe_rgbd, locate_human_hand, and get_robot_state."""


class LocateObjectArguments(TypedDict):
    prompt: str
    asset: Literal["fork_v1", "cup_v1"]


class MoveEEArguments(TypedDict):
    arm: Arm
    pose_6d: Pose6D
    frame: Frame


class SetHandArguments(TypedDict):
    arm: Arm
    command: HandCommand


class WaitArguments(TypedDict):
    arm: Arm
    event: Literal["contact", "release", "either", "timeout"]
    timeout_s: float


class MoveBaseArguments(TypedDict):
    x: float
    y: float
    yaw: float


ToolArguments: TypeAlias = (NoArguments | LocateObjectArguments | MoveEEArguments
                            | SetHandArguments | WaitArguments | MoveBaseArguments)


def tool_schemas():
    """Return detached provider schemas. Transport adapters use these same arguments."""
    return json.loads(json.dumps(_TOOL_SCHEMAS))


def _number(value):
    if type(value) not in (int, float):
        return False
    try:
        return isfinite(value)
    except OverflowError:
        return False


def _matches(value, schema):
    if "anyOf" in schema:
        return any(_matches(value, variant) for variant in schema["anyOf"])
    kind = schema["type"]
    if kind == "number":
        return _number(value) and schema.get("minimum", -float("inf")) <= value <= schema.get("maximum", float("inf"))
    if kind == "string":
        return (type(value) is str and len(value) <= schema.get("maxLength", 128)
                and ("enum" not in schema or value in schema["enum"]))
    if kind == "array":
        return (type(value) is list and schema["minItems"] <= len(value) <= schema["maxItems"]
                and all(_matches(item, schema["items"]) for item in value))
    props = schema["properties"]
    return type(value) is dict and value.keys() == props.keys() and all(
        _matches(value[key], subschema) for key, subschema in props.items())


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _reject_constant(_):
    raise ValueError("Nonfinite JSON number")


@dataclass(frozen=True, slots=True)
class AtomicCall:
    call_id: str
    tool: str
    arguments_json: str

    def arguments(self):
        if (type(self.call_id) is not str or not 1 <= len(self.call_id) <= 64
                or not self.call_id.isascii() or not self.call_id.isprintable()
                or type(self.tool) is not str or self.tool not in _TOOL_SCHEMAS
                or type(self.arguments_json) is not str or len(self.arguments_json) > MAX_ARGUMENT_BYTES
                or len(self.arguments_json.encode("utf8")) > MAX_ARGUMENT_BYTES):
            raise ValueError("Invalid atomic call")
        try:
            args = json.loads(self.arguments_json, object_pairs_hook=_unique, parse_constant=_reject_constant)
        except RecursionError as exc:
            raise ValueError("Arguments nested too deeply") from exc
        if not _matches(args, _TOOL_SCHEMAS[self.tool]):
            raise ValueError("Arguments violate schema")
        if self.tool == "move_ee" and abs(hypot(*args["pose_6d"][3:]) - 1) > .001:
            raise ValueError("Invalid quaternion norm")
        if self.tool == "locate_object" and PROMPTS[args["asset"]] != args["prompt"]:
            raise ValueError("Unregistered prompt/asset pair")
        return {key: tuple(value) if type(value) is list else value for key, value in args.items()}


@dataclass(frozen=True, slots=True)
class RobotCapabilities(HardwareCapabilities):
    @property
    def supports_base_motion(self) -> bool:
        return self.base_type != "fixed"

    def __post_init__(self):
        if self.base_type not in ("fixed", "differential", "omnidirectional") or self.base_frame != BASE:
            raise ValueError("Invalid C3 platform")


@dataclass(frozen=True, slots=True)
class Pose:
    position_m: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]
    frame_id: Literal["base_link"] = BASE


@dataclass(frozen=True, slots=True)
class VisualEstimate:
    pose: Pose | None
    confidence: float
    capture_s: float
    quality: Literal["VALID", "NO_DETECTION", "OCCLUDED", "STALE", "UNAVAILABLE",
                     "AMBIGUOUS_IDENTITY", "INSUFFICIENT_DEPTH", "TRACK_LOST", "POSE_INCONSISTENT"]
    source: Literal["vision"] = "vision"


@dataclass(frozen=True, slots=True)
class PropagatedEstimate:
    """An inferred pose is never a fresh visual fix."""

    pose: Pose
    anchor_capture_s: float
    propagated_s: float
    arm: Arm
    source: Literal["fk_propagated"] = "fk_propagated"
    age_s: float = 0.
    confidence: float = 0.
    visual_valid: Literal[False] = False
    requires_visual_reconfirmation: Literal[True] = True


@dataclass(frozen=True, slots=True)
class RGBDResult:
    frame_id: str
    capture_s: float
    left_rgb: bytes
    right_rgb: bytes
    depth_mm: bytes | None  # little-endian uint16, aligned to the left image
    validity_mask: bytes | None  # uint8, 0 or 1
    K: tuple[tuple[float, ...], ...]
    baseline_m: float
    T_base_from_left: tuple[tuple[float, ...], ...]
    depth_source: Literal["ci_mock", "ci_sgbm", "foundation_stereo"] | None

    def __post_init__(self):
        pixels = WIDTH * HEIGHT
        if (len(self.left_rgb) != 3 * pixels or len(self.right_rgb) != 3 * pixels
                or ((self.depth_mm is None) != (self.validity_mask is None))
                or (self.depth_mm is not None and (len(self.depth_mm) != 2 * pixels
                                                  or len(self.validity_mask) != pixels))):
            raise ValueError("Invalid RGB-D attachment dimensions")


@dataclass(frozen=True, slots=True)
class ObjectResult:
    asset_id: str
    visual_valid: bool
    pose: Pose | None
    source: Literal["vision", "fk_propagated"] | None
    confidence: float
    age_s: float | None
    symmetry: Literal["roll_x_180", "axial_z"]
    keypoints: tuple[tuple[str, tuple[float, float, float]], ...]
    quality: str
    propagated: PropagatedEstimate | None = None
    requires_visual_reconfirmation: bool = False
    # True only for a visual fix that established the current in-hand anchor.
    grasp_anchored: bool = False


@dataclass(frozen=True, slots=True)
class HumanHandResult:
    palm: Pose | None
    wrist: Pose | None
    landmarks: tuple[tuple[str, tuple[float, float, float]], ...]
    confidence: float
    age_s: float | None
    orientation_quality: Literal["valid", "unavailable"]


@dataclass(frozen=True, slots=True)
class WrenchSummary:
    active_pads: tuple[str, ...]
    peak_force_n: float
    saturated: bool


@dataclass(frozen=True, slots=True)
class RobotStateResult:
    joints: RobotJointState
    wrist_poses: tuple[Pose, Pose]
    palm_poses: tuple[Pose, Pose]
    pad_wrenches: tuple[FingertipWrench, ...]
    pad_sample_s: float | None
    recent_wrench_summary: WrenchSummary | None
    capabilities: RobotCapabilities


@dataclass(frozen=True, slots=True)
class MotionResult:
    requested_pose: Pose
    achieved_pose: Pose
    position_error_m: float
    rotation_error_rad: float
    duration_s: float
    stop_code: str | None


@dataclass(frozen=True, slots=True)
class HandResult:
    requested_command: HandCommand
    achieved_joint_rad: tuple[float, ...]
    duration_s: float
    stop_code: str | None


@dataclass(frozen=True, slots=True)
class WaitResult:
    event: Literal["contact", "release", "timeout"]
    event_s: float | None
    elapsed_s: float
    active_pads: tuple[str, ...]
    recent_wrench_summary: WrenchSummary | None


@dataclass(frozen=True, slots=True)
class BaseMotionResult:
    base_type: Literal["fixed", "differential", "omnidirectional"]
    executed: bool
    achieved_delta: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class AtomicError:
    code: ErrorCode
    recoverable: bool


ResultData: TypeAlias = (RGBDResult | ObjectResult | HumanHandResult | RobotStateResult
                         | MotionResult | HandResult | WaitResult | BaseMotionResult)


@dataclass(frozen=True, slots=True)
class AtomicResult:
    call_id: str
    status: Status
    timestamp_s: float
    elapsed_sim_s: float
    data: ResultData | None = None
    error: AtomicError | None = None
    schema: Literal["hri.atomic.v1"] = SCHEMA


class AtomicDispatcher(Protocol):
    """Shared call boundary for Level 1 and a future isolated Level-2 RPC client."""

    def dispatch(self, call: AtomicCall) -> AtomicResult: ...


class VisionBackend(Protocol):
    name: str
    evaluation_allowed: bool

    def depth(self, observation: HardwareObservation) -> tuple[bytes | None, bytes | None]: ...
    def object(self, observation: HardwareObservation, asset: str) -> VisualEstimate: ...
    def hand(self, observation: HardwareObservation) -> HumanHandResult: ...
