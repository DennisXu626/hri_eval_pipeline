"""Client-side tool results and diagnostics over the frozen C3 wire types."""

from dataclasses import dataclass
from typing import Literal

from c3_contracts import AtomicError, Pose, ResultData, SCHEMA, Status


@dataclass(frozen=True, slots=True)
class IKDiagnostics:
    """Planning diagnostics from robot calibration, encoders and the requested target."""

    reason_code: Literal["REQUEST_RANGE", "PATH_LENGTH", "PALM_ENVELOPE", "OTHER_PALM_CLEARANCE",
                         "JOINT_LIMIT_CONSTRAINED", "POSITION_RESIDUAL", "ORIENTATION_RESIDUAL",
                         "POSITION_AND_ORIENTATION_RESIDUAL", "SOLVER_INPUT"]
    executed: Literal[False] = False
    failed_waypoint_index: int | None = None  # one-based, before any motion
    requested_waypoint_count: int | None = None
    solver_position_residual_m: float | None = None
    solver_rotation_residual_rad: float | None = None
    limiting_joints: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ClientMotionResult:
    requested_pose: Pose | None
    achieved_pose: Pose
    position_error_m: float | None
    rotation_error_rad: float | None
    duration_s: float
    stop_code: str | None
    ik_diagnostics: IKDiagnostics | None = None


@dataclass(frozen=True, slots=True)
class VisionCapture:
    frame_id: str
    capture_s: float
    cached_same_tick: bool


@dataclass(frozen=True, slots=True)
class ToolAllowance:
    tool_calls: int
    vision_updates: int
    sim_s: float


@dataclass(frozen=True, slots=True)
class ClientAtomicResult:
    call_id: str
    status: Status
    timestamp_s: float
    elapsed_sim_s: float
    data: ResultData | ClientMotionResult | None = None
    error: AtomicError | None = None
    schema: Literal["hri.atomic.v1"] = SCHEMA
    vision_capture: VisionCapture | None = None
    remaining: ToolAllowance | None = None
