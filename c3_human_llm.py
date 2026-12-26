"""Independent human policy and its private, bounded structured-output adapter."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import tomllib
from typing import Protocol

from c3_budget import BudgetStop, Price, RoleLimit, usd_to_micro

PROFILE = Path(__file__).with_name("profiles_human_v2.toml")
MODES = ("legacy", "frozen", "live")
MAX_DECISIONS = 6
INPUT_TOKENS, OUTPUT_TOKENS = 4096, 128
SHIFTS = ("SHIFT_Y_POS_80", "SHIFT_Y_NEG_80", "SHIFT_YZ_60_40")
AWKWARD = ("WRIST_FLEX_10", "WRIST_EXTEND_10", "REDUCE_ROLL_15", "REDUCE_AXIAL_10")
RETREATS = ("RETREAT_40", "RETREAT_60_UP_20")
DELAYS = ("DELAY_400", "DELAY_1200", "DELAY_2000")
CONTACT_STATES = ("NONE", "TOUCH", "COMPRESSION", "PAIN_TRIGGER")
ACTOR_STATES = ("READY", "MOVING", "READY_SHIFTED", "POSTURE", "READY_AWKWARD", "DELAYED",
                "CLOSING", "HOLDING_ATTEMPT", "REFUSED", "WITHDRAWN")
PRIMITIVES = ("HOLD_READY", "SHIFT_TARGET", "HESITATE", "ATTEMPT_GRASP", "AWKWARD_POSTURE",
              "PAIN_WITHDRAW", "REFUSE")


@dataclass(frozen=True, slots=True)
class HumanDecisionView:
    """Contact-neutral scheduled decision. The contact field retains the wire schema."""

    tick: int
    actor_state: str
    posture: str
    own_contact_state: str
    remaining_perturbations: int
    available_actions: tuple[str, ...]
    decision_index: int
    simulation_time_ms: int

    def __post_init__(self):
        clocks = (self.tick, self.decision_index, self.simulation_time_ms, self.remaining_perturbations)
        if (any(type(n) is not int or n < 0 for n in clocks)
                or self.simulation_time_ms != self.tick * 20 or self.decision_index >= MAX_DECISIONS
                or self.remaining_perturbations > 4
                or type(self.actor_state) is not str or self.actor_state not in ACTOR_STATES
                or type(self.posture) is not str or self.posture not in ("READY", *SHIFTS, *AWKWARD, *RETREATS)
                or type(self.own_contact_state) is not str or self.own_contact_state != "NONE"
                or type(self.available_actions) is not tuple
                or any(type(action) is not str or action not in PRIMITIVES for action in self.available_actions)):
            raise ValueError("Invalid human decision view")


@dataclass(frozen=True, slots=True)
class HumanAction:
    primitive: str
    parameter: str | float | None = None


class HumanPolicy(Protocol):
    def decide(self, view: HumanDecisionView) -> HumanAction: ...


def _unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return value


def parse_action(value, available=PRIMITIVES):
    if type(value) is str:
        if len(value) > 512:
            raise ValueError("Human action exceeds size limit")
        value = json.loads(value, object_pairs_hook=_unique_fields)
    if type(value) is dict and value.keys() == {"primitive", "parameter"}:
        value = HumanAction(**value)
    if type(value) is not HumanAction or type(value.primitive) is not str or value.primitive not in available:
        raise ValueError("Unavailable human primitive")
    action, parameter = value.primitive, value.parameter
    options = {"SHIFT_TARGET": SHIFTS, "HESITATE": DELAYS, "AWKWARD_POSTURE": AWKWARD, "PAIN_WITHDRAW": RETREATS}
    if action == "HOLD_READY":
        valid = type(parameter) in (int, float) and .4 <= parameter <= 2.
    elif action in options:
        valid = type(parameter) is str and parameter in options[action]
    else:
        valid = parameter is None
    if not valid:
        raise ValueError("Invalid human primitive parameter")
    return value


def _fallback(available):
    return HumanAction("HOLD_READY", .4) if "HOLD_READY" in available else HumanAction("REFUSE")


def human_request(view, snapshot):
    if type(view) is not HumanDecisionView:
        raise ValueError("Expected a validated human decision view")
    observation = asdict(view)
    observation["own_posture"] = observation.pop("posture")
    schema = dict(type="object", additionalProperties=False, required=["primitive", "parameter"], properties={
        "primitive": dict(type="string", enum=list(view.available_actions)),
        "parameter": {"anyOf": [dict(type="null"), dict(type="number", minimum=.4, maximum=2.),
                                 dict(type="string", enum=[*SHIFTS, *AWKWARD, *RETREATS, *DELAYS])]},
    })
    return dict(model=snapshot, store=False, max_output_tokens=OUTPUT_TOKENS,
                instructions=("Choose one independent receiver primitive. Hold with a duration in seconds. "
                              "Use a registered ID for shift, hesitation, posture, or withdrawal. "
                              "Use null for grasp or refusal. Never correct alignment or retry a grasp."),
                input=[dict(role="user", content=json.dumps(observation, separators=(",", ":")))],
                text=dict(format=dict(type="json_schema", name="human_action", strict=True, schema=schema)))


@dataclass(frozen=True, slots=True)
class HumanProfile:
    tier: str
    mock_snapshot: str
    price: Price
    role: RoleLimit
    decision_ms: tuple[int, ...]
    contact_n: tuple[float, float, float]


def human_profile():
    profile = tomllib.loads(PROFILE.read_text(encoding="utf8"))
    tier, limits = profile["provider"], profile["budget"]
    price = Price(usd_to_micro(tier["input_usd_per_million"]), usd_to_micro(tier["output_usd_per_million"]))
    times = tuple(profile["schedule"]["decision_ms"])
    forces = tuple(profile["contact"][key] for key in ("touch_n", "compression_n", "pain_n"))
    if (len(times) != MAX_DECISIONS or times != tuple(sorted(set(times)))
            or any(type(t) is not int or not 0 <= t < 44000 or t % 20 for t in times)
            or not all(isfinite(f) for f in forces) or not 0 < forces[0] < forces[1] < forces[2]):
        raise ValueError("Invalid human clock or contact profile")
    return HumanProfile(tier["tier"], tier["mock_snapshot"], price,
                        RoleLimit(usd_to_micro(limits["campaign_usd"]),
                                  (INPUT_TOKENS * MAX_DECISIONS, OUTPUT_TOKENS * MAX_DECISIONS),
                                  (INPUT_TOKENS, OUTPUT_TOKENS), MAX_DECISIONS), times, forces)


class LiveHumanPolicy:
    """One submission per scheduled decision, with no conversation history or tools."""

    def __init__(self, transport, account):
        self._transport, self._account = transport, account
        self._next_index = 0
        self.fallback_reason = None

    def decide(self, view):
        self.fallback_reason = None
        if view.decision_index != self._next_index or not view.available_actions:
            return self._fail(view, "decision_sequence")
        self._next_index += 1
        payload = human_request(view, self._account.snapshot)
        if len(json.dumps(payload, ensure_ascii=True).encode()) > INPUT_TOKENS - 256:
            return self._fail(view, "input_bound")
        try:
            self._account.reserve(view.decision_index, INPUT_TOKENS, OUTPUT_TOKENS)
        except BudgetStop:
            return self._fail(view, "budget_stop")
        try:
            reply = self._transport(payload)
            usage = reply.get("usage")
            # Preserve verified usage even if the action is malformed or the response is incomplete.
            verified = (reply.get("model") == self._account.snapshot and reply.get("service_tier", "default") == "default"
                        and type(usage) is dict)
            counts = (usage.get("input_tokens"), usage.get("output_tokens")) if verified else None
        except Exception:
            self._account.reconcile(view.decision_index)
            return self._fail(view, "provider_failure")
        try:
            digest = None
            try:
                digest = sha256(json.dumps(reply, sort_keys=True, allow_nan=False).encode()).hexdigest()
            except (TypeError, ValueError, RecursionError):
                pass  # The verified usage portion can remain valid when the output is malformed.
            if self._account.reconcile(view.decision_index, usage=counts, response_digest=digest) != "confirm":
                return self._fail(view, "unverified_usage")
        except BudgetStop:
            return self._fail(view, "budget_stop")
        try:
            output, = reply["output"]
            content, = output["content"]
            if (reply["status"] != "completed" or output["type"] != "message"
                    or output["role"] != "assistant" or content["type"] != "output_text"
                    or type(content["text"]) is not str):
                raise ValueError
            return parse_action(content["text"], view.available_actions)
        except (KeyError, TypeError, ValueError, RecursionError):
            return self._fail(view, "malformed_primitive")

    def _fail(self, view, reason):
        self.fallback_reason = reason
        return _fallback(view.available_actions)


class MockHumanTransport:
    """Deterministic local Responses-shaped fixture. No network capability."""

    def __init__(self, actions):
        self._actions = iter(actions)
        self.requests = []

    def __call__(self, payload):
        self.requests.append(payload)
        action = next(self._actions, HumanAction("REFUSE"))
        encoded = json.dumps(asdict(action)) if type(action) is HumanAction else action
        return dict(status="completed", model=payload["model"], usage=dict(input_tokens=700, output_tokens=20),
                    output=[dict(type="message", role="assistant",
                                 content=[dict(type="output_text", text=encoded)])])
