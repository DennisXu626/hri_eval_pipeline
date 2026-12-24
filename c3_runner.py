"""Bounded offline Level-1 runner. Binary attachments are hashed in transcripts."""

import argparse
from dataclasses import dataclass, fields, is_dataclass
from hashlib import sha256
import json
from pathlib import Path
from time import monotonic
import tomllib

from c3_contracts import AtomicCall
from c3_mujoco import C3MuJoCo
from c3_tools import CIMockVision, CISGBMVision, C3Tools
from c3_vision_client import VisionClient

WALL_LIMIT_S = 12 * 60
PROFILES = Path(__file__).with_name("profiles_c3.toml")


def _log_value(value):
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha256": sha256(value).hexdigest()}
    if is_dataclass(value):
        return {item.name: _log_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, tuple):
        return [_log_value(item) for item in value]
    return value


@dataclass(frozen=True, slots=True)
class EpisodeLog:
    backend: str
    evaluation_allowed: bool
    seed: int
    turns: tuple[tuple[dict, dict], ...]
    stop: str
    elapsed_sim_s: float

    def to_json(self):
        return json.dumps(_log_value(self), sort_keys=True, allow_nan=False, separators=(",", ":"))


class SyntheticC3Agent:
    """Fixed offline integration sequence. It has no simulator or actuator access."""

    def decide(self, turn, previous):
        steps = (
            ("get_robot_state", {}),
            ("observe_rgbd", {}),
            ("locate_object", {"asset": "fork_v1", "prompt": "a fork."}),
            ("locate_human_hand", {}),
            ("move_base", {"x": .1, "y": 0., "yaw": 0.}),
            ("set_hand", {"arm": "right", "command": "relaxed"}),
            ("wait_for_contact_or_release", {"arm": "right", "event": "timeout", "timeout_s": .10}),
            ("get_robot_state", {}),
        )
        if turn == len(steps):
            return None
        tool, args = steps[turn]
        return AtomicCall(str(turn + 1), tool, json.dumps(args, separators=(",", ":")))


def run_episode(tools, agent, *, seed=0, wall_limit_s=WALL_LIMIT_S):
    if not 0 < wall_limit_s <= WALL_LIMIT_S:
        raise ValueError("Invalid wall limit")
    deadline = monotonic() + wall_limit_s
    turns = []
    previous = None
    stop = "tool_budget"
    for turn in range(tools.tool_limit):
        if tools.platform.ticks >= tools.sim_tick_limit:
            stop = "clock_budget"
            break
        if monotonic() >= deadline:
            stop = "wall_budget"
            break
        call = agent.decide(turn, previous)
        if monotonic() >= deadline:
            stop = "wall_budget"
            break
        if call is None:
            stop = "agent_done"
            break
        result = tools.dispatch(call)
        try:
            call_log = {"tool": call.tool, "arguments": call.arguments()} if type(call) is AtomicCall else {}
        except ValueError:
            call_log = {}
        turns.append((call_log, _log_value(result)))
        previous = result
        if result.error and result.error.code == "PERCEPTION_INFRA_FAILURE":
            stop = result.error.code
            break
        if result.error and result.error.code == "PHYSICS_FAULT":
            stop = "physics_fault"
            break
    return EpisodeLog(tools.vision.name, False, seed, tuple(turns), stop, tools.platform.timestamp_s)


def load_vision(name, *, evaluation=False, connection=None):
    config = tomllib.loads(PROFILES.read_text(encoding="utf-8"))["vision"].get(name)
    if config is None:
        raise ValueError("Unknown C3 profile")
    if name == "c2c_gpu" and connection and config == dict(
            backend="foundation_stereo", stereo_scale=.5, evaluation_allowed=True, implemented=True):
        return VisionClient(**connection)
    if evaluation or config["evaluation_allowed"] or name == "c2c_gpu":
        raise ValueError("Verified GPU connection required")
    return {"ci_mock": CIMockVision, "ci_sgbm": CISGBMVision}[name]()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", choices=("ci_mock", "ci_sgbm"), default="ci_mock")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with C3MuJoCo(seed=args.seed) as platform:
        print(run_episode(C3Tools(platform, load_vision(args.vision)),
                          SyntheticC3Agent(), seed=args.seed).to_json())


if __name__ == "__main__":
    main()
