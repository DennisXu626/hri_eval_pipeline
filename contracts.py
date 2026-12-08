"""Public observations and the robot skill interface."""

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Literal, Protocol

VALID_SKILLS = ("pickup", "present_handle", "wait", "robot_release", "retreat")
StepStatus = Literal["executed", "rejected", "failed"]


class ActionFormatError(ValueError):
    """A decision did not match the action contract."""


@dataclass(frozen=True)
class BodyPose:
    """Position in world metres, Z-up, with a scalar-first quaternion."""

    position: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float]


@dataclass(frozen=True)
class TransferState:
    robot_holds: bool
    human_supports: bool
    human_retains: bool
    human_handle_contacts_only: bool
    handle_points_to_receiver: bool
    human_upward_support_n: float
    object_weight_n: float
    shared_support_s: float


@dataclass(frozen=True)
class ActionResult:
    skill: str
    status: StepStatus
    reason: str


@dataclass(frozen=True)
class Observation:
    task_id: str
    instruction: str
    sim_time_s: float
    rgb: dict[str, bytes]
    bodies: dict[str, BodyPose]
    transfer: TransferState
    human_utterance: str | None = None
    last_result: ActionResult | None = None

    def public_state_dict(self) -> dict:
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "sim_time_s": self.sim_time_s,
            "bodies": {name: asdict(pose) for name, pose in self.bodies.items()},
            "transfer": asdict(self.transfer),
            "human_utterance": self.human_utterance,
            "last_result": asdict(self.last_result) if self.last_result else None,
        }

    def public_text(self) -> str:
        return json.dumps(self.public_state_dict(), ensure_ascii=False)


@dataclass(frozen=True)
class Action:
    skill: str
    say: str | None = None
    cue: str | None = None

    def __post_init__(self) -> None:
        if self.skill not in VALID_SKILLS:
            raise ActionFormatError("Action requires a supported skill.")
        if any(value is not None and not isinstance(value, str)
               for value in (self.say, self.cue)):
            raise ActionFormatError("Action say and cue must be strings when present.")

    @classmethod
    def from_json(cls, raw_text: str) -> "Action":
        if not isinstance(raw_text, str):
            raise ActionFormatError("Expected a JSON action as text.")
        text = raw_text.strip()
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)

        def unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
            fields = dict(pairs)
            if len(fields) != len(pairs):
                raise ValueError("Action contains duplicate fields.")
            return fields

        try:
            data = json.loads(fence[1] if fence else text, object_pairs_hook=unique_fields)
        except (ValueError, RecursionError):
            raise ActionFormatError("Expected one valid JSON action object.") from None
        if not isinstance(data, dict) or "skill" not in data:
            raise ActionFormatError("Action must be an object with a skill field.")
        if data.keys() - {"skill", "say", "cue"}:
            raise ActionFormatError("Action contains unsupported fields.")
        if any(not isinstance(data[name], str) for name in ("say", "cue") if name in data):
            raise ActionFormatError("Action say and cue must be strings when present.")
        return cls(**data)


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    status: StepStatus
    reason: str
    done: bool = False
    info: dict = field(default_factory=dict)


class BaseAgent(Protocol):
    def act(self, observation: Observation) -> Action: ...


class BaseHRIEnv(Protocol):
    def reset(self, seed: int = 0) -> Observation: ...
    def step(self, action: Action) -> StepResult: ...
    def close(self) -> None: ...
