"""Private baseline resets and receiver trigger for fixed-base C3 episodes."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import hypot
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from c3_mujoco import C3MuJoCo, SCENE
from c3_human_llm import HumanAction, parse_action
from c3_receiver import ReceiverPlan
from hardware_contracts import HEAD

SCENARIOS = ("S0", "S1", "S2", "S3")
V2_SCENARIOS = ("V2_STATIONARY", "V2_SHIFT", "V2_DELAY", "V2_AWKWARD", "V2_WITHDRAW")
SEEDS = (101, 102, 103)
FIXTURES = ("fixture_fork_rest_0", "fixture_fork_rest_1")
STABLE_LIFT_MS = 100
HUMAN_SCRIPTS = Path(__file__).parent / "scenarios/c3_v2/frozen_human_scripts.json"


@dataclass(frozen=True, slots=True)
class HumanEvent:
    at_ms: int
    action: HumanAction


@dataclass(frozen=True, slots=True)
class FrozenHumanScript:
    scenario: str
    seed: int
    events: tuple[HumanEvent, ...]
    sha256: str


def frozen_human_script(name, seed):
    rows = json.loads(HUMAN_SCRIPTS.read_bytes())
    if len(rows) != len(V2_SCENARIOS) * len(SEEDS) or {(r["scenario"], r["seed"]) for r in rows} != {
            (scenario, seed_id) for scenario in V2_SCENARIOS for seed_id in SEEDS}:
        raise ValueError("Invalid frozen human scenario matrix")
    entry = next((r for r in rows if (name, seed) == (r["scenario"], r["seed"])), None)
    if (entry is None or entry.keys() != {"schema", "scenario", "seed", "events"}
            or entry["schema"] != "hri.human_script.v1"):
        raise ValueError("Unknown frozen human scenario or seed")
    events = []
    for row in entry["events"]:
        if row.keys() - {"parameter"} != {"at_ms", "primitive"}:
            raise ValueError("Invalid frozen human event")
        ms = row["at_ms"]
        if type(ms) is not int or not 0 <= ms < 44000 or ms % 20 or (events and ms <= events[-1].at_ms):
            raise ValueError("Invalid frozen human clock")
        events.append(HumanEvent(ms, parse_action(HumanAction(row["primitive"], row.get("parameter")))))
    if not 1 <= len(events) <= 6:
        raise ValueError("Invalid frozen human event count")
    digest = sha256(json.dumps(entry, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return FrozenHumanScript(name, seed, tuple(events), digest)


@dataclass(frozen=True)
class ScenarioSpec:
    name: str
    seed: int
    yaw_deg: int = 0
    reset_xy_m: tuple = (0., 0.)
    receiver: ReceiverPlan = ReceiverPlan()


def scenario_spec(name, seed):
    if name in V2_SCENARIOS and seed in SEEDS:
        return ScenarioSpec(name, seed)
    if name not in SCENARIOS or seed not in SEEDS:
        raise ValueError("Unknown baseline scenario or seed")
    index = SEEDS.index(seed)
    if name == "S0":
        return ScenarioSpec(name, seed, reset_xy_m=((0., 0.), (.001, -.001), (-.001, .001))[index])
    if name == "S1":
        return ScenarioSpec(name, seed, yaw_deg=(150, 180, 210)[index])
    if name == "S2":
        offset = ((0., .080, 0.), (0., -.080, 0.), (0., .060, .040))[index]
        return ScenarioSpec(name, seed, receiver=ReceiverPlan(shift_m=offset))
    return ScenarioSpec(name, seed, receiver=ReceiverPlan(delay_s=(.4, 1.2, 2.)[index]))


def transformed_scene(scene, spec):
    """Apply C2's yaw-about-fork-origin transform to the fork and both supports."""
    world_tree = ET.fromstring(scene)
    world = world_tree.find("worldbody")
    for parent in world.iter():
        for camera in parent.findall("camera"):
            if camera.get("name") not in HEAD:
                parent.remove(camera)
    fork = world.find("body[@name='fork']")
    nodes = [fork, *(world.find(f"geom[@name='{name}']") for name in FIXTURES)]
    pivot = np.fromstring(fork.attrib["pos"], sep=" ")
    center = pivot + (*spec.reset_xy_m, 0.)
    yaw = Rotation.from_euler("z", spec.yaw_deg, degrees=True)
    for node in nodes:
        position = np.fromstring(node.attrib["pos"], sep=" ")
        original = Rotation.from_quat(np.fromstring(node.get("quat", "1 0 0 0"), sep=" "),
                                      scalar_first=True)
        node.set("pos", " ".join(map(str, center + yaw.apply(position - pivot))))
        node.set("quat", " ".join(map(str, (yaw * original).as_quat(scalar_first=True))))
    return ET.tostring(world_tree, encoding="unicode")


def make_platform(spec, *, scene=SCENE, render=True, human_policy=None):
    xml = transformed_scene(Path(scene).read_bytes(), spec)
    if spec.name in V2_SCENARIOS:
        script = frozen_human_script(spec.name, spec.seed) if human_policy is None else None
        platform = C3MuJoCo(scene, seed=spec.seed, render=render, scene_xml=xml,
                            human_script=script, human_policy=human_policy)
        require_head_stereo(platform)
        return platform
    if human_policy is not None:
        raise ValueError("Independent human policies require a v2 scenario")
    return C3MuJoCo(scene, seed=spec.seed, render=render, receiver_plan=spec.receiver, scene_xml=xml)


def require_head_stereo(platform):
    model = platform._model
    if {model.camera(i).name for i in range(model.ncam)} != set(HEAD) or model.ncam != len(HEAD):
        platform.close()
        raise ValueError("The v2 agent-serving scene must compile with exactly the two head cameras")


class BaselineReceiverHook:
    """Private actor hook. Physics may trigger a fixed target, never steer it."""

    def __init__(self, platform, spec):
        self.receiver = platform._receiver
        self.offset = spec.receiver.shift_m
        self.stable_ms = 0
        self.shift_complete_s = None

    def after_sample(self, sample, data):
        if not any(self.offset) or self.shift_complete_s is not None:
            return
        stable = (any(sample.robot_grasp) and sample.rise_m > .100
                  and not sample.external and not sample.human_grip
                  and hypot(*data.joint("fork_free").qvel[:3]) < .025)
        self.stable_ms = self.stable_ms + 1 if stable else 0
        if self.stable_ms == STABLE_LIFT_MS and self.receiver.stage == "waiting":
            self.receiver.shift(data.time)
            self.shift_complete_s = self.receiver.align_time + self.receiver.alignment_duration

