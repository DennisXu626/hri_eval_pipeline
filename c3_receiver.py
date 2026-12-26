"""Private C3 receiver. Only the human's articulated mocap bones are driven."""
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from c3_human_llm import AWKWARD, RETREATS, SHIFTS, HumanAction, HumanDecisionView, parse_action
from hri_benchmark.human_arm import AnatomicalArm, move_receiver, receiver_coordinates


@dataclass(frozen=True)
class ReceiverPlan:
    # Scenario parameters only. A later S2 trigger can call shift() once.
    shift_m: tuple[float, float, float] = (0., 0., 0.)
    delay_s: float = .4


# Calibrated against the bind-pose MakeHuman collision hulls, in radians.
# Shoulder (3), elbow, forearm roll, wrist (2). The open index is below
# the handle slot. Thumb and middle finger straddle it longitudinally above.
READY = np.array([.7550873, .73846768, 1.25911095, .98540784, 1.39615323, -.07932473, -.34029447])
# Thumb XYZ + two hinges, index flex/abduct/PIP/DIP, middle three flexions + abduction.
OPEN = np.array([-.311708, -.393006, 1.145388, .384165, .768784,
                 .419719, .4, -.04716, 1.18882, .378491, .959803, .614988, .041857])
GRIP = np.array([-.043856, -.474767, 1.01614, .354754, .538458,
                 .538954, .131875, -.048023, 1.366743, .527854, .444385, .649386, .399353])
# Damped inverse fingertip Jacobians at GRIP along each closing normal
# (rad/mm). Feedback changes only bounded finger flexion, never the wrist target.
SQUEEZE = np.array([.01827, -.003212, -.015403, -.004545, -.021247,
                    .000613, -.031857, .00697, .011876, .014023, -.049126, .021083, .018312])
SLOT = np.array([.523, -.315, 1.052])
LIFT_M = .0025


def smooth(u):
    u = min(1., max(0., u))
    return u**3*(10-15*u+6*u*u)


class AnatomicalActuation:
    """Shared skeleton and finger calibration, with no prop or robot access."""

    def __init__(self, model, calibration):
        # Read only the anatomical fit. Do not instantiate the legacy controller.
        spec = json.loads(calibration.read_bytes())["receiver"]
        fit = spec["fit"]
        self.axes = {k: np.array(v) for k, v in fit["finger_axes"].items()}
        self.normal = np.array(fit["palm_normal_local"])
        self.x = OPEN.copy()
        self.hand = {}
        for i in range(4, 6):
            for k, u in enumerate(spec["other_finger_flexion"][str(i)], 1):
                name = f"finger{i}-{k}.L"
                self.hand[name] = Rotation.from_rotvec(self.axes[name]*u).as_matrix()
        # The XML already includes the source skeleton in bind pose.
        self.head = {model.body(i).name[6:]: model.body_pos[i].copy() for i in range(model.nbody)
                     if model.body(i).name.startswith("human_")}
        self.ids = {n: int(model.body("human_"+n).mocapid[0]) for n in self.head}
        rig = SimpleNamespace(head=self.head, body_yaw=0., origin=np.zeros(3))
        self.arm_model = AnatomicalArm(rig)
        self.align_time = None
        self.arm_q = self.arm_model.validate(READY.copy())
        self.wrist, self.orientation = self.arm_model.forward(self.arm_q)

    def pose(self, x, q):
        upper, lower, twist, bend = self.arm_model.matrices(q)
        shoulder = self.head["upperarm01.L"]
        poses = {"upperarm01.L": (shoulder, upper)}

        def child(name, parent, turn):
            p, r = poses[parent]
            poses[name] = p + r @ (self.head[name]-self.head[parent]), r @ turn

        child("upperarm02.L", "upperarm01.L", np.eye(3))
        child("lowerarm01.L", "upperarm02.L", lower)
        child("lowerarm02.L", "lowerarm01.L", twist)
        child("wrist.L", "lowerarm02.L", bend)
        rotations = self.hand.copy()
        rotations["finger1-1.L"] = Rotation.from_euler("xyz", x[:3]).as_matrix()
        for name, value in zip(("finger1-2.L", "finger1-3.L", "finger2-1.L", "finger2-2.L", "finger2-3.L"),
                               x[[3, 4, 5, 7, 8]]):
            rotations[name] = Rotation.from_rotvec(self.axes[name]*value).as_matrix()
        rotations["finger2-1.L"] = Rotation.from_rotvec(self.normal*x[6]).as_matrix() @ rotations["finger2-1.L"]
        for i, u in enumerate(x[9:12], 1):
            name = f"finger3-{i}.L"
            rotations[name] = Rotation.from_rotvec(self.axes[name]*u).as_matrix()
        rotations["finger3-1.L"] = Rotation.from_rotvec(self.normal*x[12]).as_matrix() @ rotations["finger3-1.L"]
        for i in range(1, 6):
            parent = "wrist.L"
            for k in range(1, 4):
                name = f"finger{i}-{k}.L"
                child(name, parent, rotations[name])
                parent = name
        return poses

    def apply(self, data, x, time):
        poses = self.pose(x, receiver_coordinates(self, time))
        self.apply_poses(data, poses)

    def apply_poses(self, data, poses):
        ids = [self.ids[n] for n in poses]
        p, r = zip(*poses.values())
        data.mocap_pos[ids] = p
        data.mocap_quat[ids] = Rotation.from_matrix(r).as_quat(scalar_first=True)


class Receiver(AnatomicalActuation):
    def __init__(self, model, calibration, plan):
        self.plan = plan
        if not (.4 <= plan.delay_s <= 2. and np.linalg.norm(plan.shift_m) <= .08):
            raise ValueError("Receiver motion outside the scenario envelope")
        super().__init__(model, calibration)
        self.center = SLOT.copy()
        self.stage = "waiting"
        self.ready_since = self.started = None
        self.travel = np.zeros(3)
        self.shifted = False
        self.fork = model.body("fork").id
        self.pads = [model.geom(f"right_{digit}_elastomer").id for digit in ("thumb", "index")]
        self.tips = [model.geom(f"human_finger{i}-3.L_collision").id for i in (1, 2, 3)]

    def shift(self, time):
        """Optional scenario trigger. Neither the destination nor the path reads a prop."""
        if self.shifted or self.stage != "waiting":
            raise ValueError("Unexpected receiver shift")
        offset = np.asarray(self.plan.shift_m)
        move_receiver(self, self.wrist+offset, self.orientation, time, .8)
        self.shifted = True
        self.wrist += offset
        self.center += offset
        self.ready_since = None

    def _forces(self, model, data):
        loads = np.zeros(5)
        wrench = np.empty(6)
        for i, c in enumerate(data.contact):
            a, b = model.geom_bodyid[c.geom]
            if self.fork not in (a, b):
                continue
            other = c.geom2 if a == self.fork else c.geom1
            mj.mj_contactForce(model, data, i, wrench)
            if other in self.pads:
                loads[self.pads.index(other)] += wrench[0]
            elif other in self.tips:
                loads[2+self.tips.index(other)] += wrench[0]
            elif wrench[0] > 0.:
                return None
        return loads[2:] if min(loads[:2]) > .05 else None

    def _presented(self, p, rotation):
        axis = rotation[:, 0]
        delta = p + .105*axis - self.center
        toward = self.wrist - p
        return (np.all(np.abs(delta) < [.014, .009, .007])
                and axis @ toward >= .866025404*np.linalg.norm(toward)
                and axis[0] > .96 and abs(rotation[2, 2]) > .9)

    def command(self, model, data):
        """One causal 20 ms command. A lost offer cannot trigger a later rescue."""
        t = data.time
        if self.stage in ("retained", "refused"):
            return
        if self.align_time is not None and t < self.align_time+self.alignment_duration:
            return
        if self.stage == "lifting":
            self.stage = "retained"
            return
        inside = self._presented(data.xpos[self.fork], data.xmat[self.fork].reshape(3, 3))
        loads = self._forces(model, data) if inside else None
        velocity = data.joint("fork_free").qvel
        if self.stage == "waiting":
            if loads is None or np.linalg.norm(velocity[:3]) > .01 or np.linalg.norm(velocity[3:]) > .25:
                self.ready_since = None
                return
            if self.ready_since is None:
                self.ready_since = t
            if t-self.ready_since < self.plan.delay_s-1e-9:
                return
            self.stage = "closing"
            self.started = t
        if loads is None:
            self.stage = "refused"
            return
        age = t - self.started
        if age >= 1.30-1e-9:
            if min(loads) < .15:
                self.stage = "refused"
                return
            # Once grasped, execute one predeclared anatomical elevation.
            move_receiver(self, self.wrist+[0., 0., LIFT_M], self.orientation, t, .8)
            self.stage = "lifting"
            return
        if age >= .80-1e-9:
            speed = np.clip(.65*([1., 6., 3.5]-loads), -4., 8.)
            self.travel = np.clip(self.travel+.02*speed, -1., 1.5)
        self.before = self.x
        self.x = OPEN + (GRIP-OPEN)*smooth((age+.02)/.8)
        self.x += SQUEEZE*np.repeat(self.travel, [5, 4, 4])
        self.x[[6, 12]] = self.x[[6, 12]].clip(-.4, .4)

    def step(self, data, substep):
        moving = self.align_time is not None and data.time < self.align_time+self.alignment_duration+.001
        if self.stage == "closing":
            self.apply(data, self.before+(self.x-self.before)*smooth(substep/20), data.time)
        elif moving:
            self.apply(data, self.x, data.time)


POSTURES = Path(__file__).parent / "scenarios/c3_v2/anatomical_postures.json"
BRAKE_S = .4


def anatomy_signature(model, calibration):
    """Bind paths to their vetted anatomy and fixtures, independently of movable bodies."""
    digest = sha256(calibration.read_bytes())
    for i in range(model.ngeom):
        geom = model.geom(i)
        body = model.body(int(geom.bodyid[0]))
        if not (body.name.startswith("human_") or body.id == 0 and geom.contype[0]):
            continue
        digest.update(f"{body.name}/{geom.name}\n".encode())
        for values in (body.pos, body.quat, geom.pos, geom.quat, geom.type, geom.size):
            digest.update(np.round(np.asarray(values, dtype="<f8"), 12).tobytes())
        if geom.type[0] == mj.mjtGeom.mjGEOM_MESH:
            mesh = model.mesh(int(geom.dataid[0]))
            start, count = int(mesh.vertadr[0]), int(mesh.vertnum[0])
            face, faces = int(mesh.faceadr[0]), int(mesh.facenum[0])
            digest.update(np.asarray(model.mesh_vert[start:start+count], dtype="<f4").tobytes())
            digest.update(np.asarray(model.mesh_face[face:face+faces], dtype="<i4").tobytes())
    return digest.hexdigest()


@dataclass(frozen=True)
class PosturePath:
    duration_s: float
    spline: PchipInterpolator

    def coordinates(self, elapsed):
        return self.spline(smooth(elapsed / self.duration_s))


@lru_cache(maxsize=1)
def _catalog(raw):
    document = json.loads(raw)
    if document["schema"] != "hri.anatomical_postures.v1":
        raise ValueError("Unknown anatomical catalog schema")
    paths = {(row["from"], row["primitive_id"]): PosturePath(
        row["duration_s"], PchipInterpolator(np.linspace(0, 1, 41), row["coordinates_rad"], axis=0))
        for row in document["paths"]}
    return document["anatomy_sha256"], paths


class AnatomicalReceiverV2:
    """A primitive-only state machine over vetted open-loop anatomical trajectories."""

    def __init__(self, actuation, signature):
        self._actuation = actuation
        # The private biomechanics trace uses the same arm model as actuation.
        self.arm_model = actuation.arm_model
        vetted_signature, self._paths = _catalog(POSTURES.read_bytes())
        if signature != vetted_signature:
            raise ValueError("Human posture catalog does not match the scene anatomy and fixtures")
        self.stage = self.posture = "READY"
        self._path = self._brake = self._finger = None
        self._arm_start = self._wait_until = 0.
        self._finger_target = OPEN
        self._used = set()
        self.shift_complete_s = None

    def _elapsed(self, time_s):
        if self._brake is None or time_s <= self._brake:
            return time_s - self._arm_start
        u = np.clip((time_s - self._brake) / BRAKE_S, 0., 1.)
        # Integrate 1 - smooth(u) to decelerate along the vetted path with continuous velocity.
        return self._brake - self._arm_start + BRAKE_S * (u - 2.5*u**4 + 3*u**5 - u**6)

    def arm_at(self, time_s):
        return READY.copy() if self._path is None else self._path.coordinates(self._elapsed(time_s))

    def fingers_at(self, time_s):
        if self._finger is None:
            return self._finger_target.copy()
        start, previous = self._finger
        if time_s + 1e-9 >= start + .8:
            return self._finger_target.copy()
        return previous + (self._finger_target - previous) * smooth((time_s - start) / .8)

    def pose_at(self, time_s):
        return self._actuation.pose(self.fingers_at(time_s), self.arm_at(time_s))

    def moving_pose(self, time_s):
        return (self._path is not None and self._elapsed(time_s) < self._path.duration_s
                and (self._brake is None or time_s < self._brake + BRAKE_S)
                or self._finger is not None and time_s < self._finger[0] + .8)

    def advance(self, time_s):
        if self.stage in ("MOVING", "POSTURE") and time_s + 1e-9 >= self._arm_start + self._path.duration_s:
            self.posture = self._destination
            if self.stage == "MOVING":
                self.shift_complete_s = self._arm_start + self._path.duration_s
                self.stage = "READY_SHIFTED"
            else:
                self.stage = "READY_AWKWARD"
        elif self.stage == "DELAYED" and time_s + 1e-9 >= self._wait_until:
            self.stage = self._before_delay
        elif self.stage == "CLOSING" and time_s + 1e-9 >= self._finger[0] + .8:
            self.stage = "HOLDING_ATTEMPT"
        elif self.stage == "WITHDRAWN" and self._brake is None and self._path is not None and (
                time_s + 1e-9 >= self._arm_start + self._path.duration_s):
            self.posture = self._destination

    def available(self, time_s):
        self.advance(time_s)
        if self.stage in ("REFUSED", "WITHDRAWN"):
            return ()
        retreat = ("PAIN_WITHDRAW",) if any((self.posture, target) in self._paths for target in RETREATS) else ()
        if self.stage == "CLOSING":
            return retreat
        if self.stage in ("MOVING", "POSTURE", "DELAYED") or time_s + 1e-9 < self._wait_until:
            return ()
        if self.stage == "HOLDING_ATTEMPT":
            return ("HOLD_READY", *retreat)
        actions = ["HOLD_READY", "REFUSE", "ATTEMPT_GRASP"]
        for action, ids in (("SHIFT_TARGET", SHIFTS), ("AWKWARD_POSTURE", AWKWARD)):
            if action not in self._used and any((self.posture, target) in self._paths for target in ids):
                actions.append(action)
        if "HESITATE" not in self._used:
            actions.append("HESITATE")
        return (*actions, *retreat)

    def view(self, tick, decision):
        actions = self.available(tick * .020)
        remaining = (int("SHIFT_TARGET" in actions or "AWKWARD_POSTURE" in actions)
                     + int("HESITATE" in actions) + int("PAIN_WITHDRAW" in actions))
        return HumanDecisionView(tick, self.stage, self.posture, "NONE", remaining, actions, decision, tick * 20)

    def _arm_move(self, path, destination, time_s):
        self._path, self._destination, self._arm_start = path, destination, time_s

    def withdraw(self, time_s, target=RETREATS[0]):
        self.advance(time_s)
        if self.stage in ("REFUSED", "WITHDRAWN"):
            return None
        self._finger = time_s, self.fingers_at(time_s)
        self._finger_target = OPEN
        path = self._paths.get((self.posture, target))
        if self.stage in ("MOVING", "POSTURE"):
            self._brake = time_s
            target = None
        elif path is not None:
            self._arm_move(path, target, time_s)
        else:
            target = None
        self.stage = "WITHDRAWN"
        return target or "UNLOAD"

    def command(self, action, time_s):
        available = self.available(time_s)
        if not available:
            return None, "unavailable"
        reason = None
        try:
            action = parse_action(action, available)
            if (action.primitive in ("SHIFT_TARGET", "AWKWARD_POSTURE", "PAIN_WITHDRAW")
                    and (self.posture, action.parameter) not in self._paths):
                raise ValueError("Unregistered posture transition")
        except ValueError:
            action = HumanAction("HOLD_READY", .4) if "HOLD_READY" in available else HumanAction("REFUSE")
            reason = "invalid_primitive"
        primitive, parameter = action.primitive, action.parameter
        if primitive == "HOLD_READY":
            self._wait_until = time_s + parameter
        elif primitive == "HESITATE":
            self._before_delay, self.stage = self.stage, "DELAYED"
            self._wait_until = time_s + int(parameter.removeprefix("DELAY_")) / 1000
        elif primitive in ("SHIFT_TARGET", "AWKWARD_POSTURE"):
            self._arm_move(self._paths[self.posture, parameter], parameter, time_s)
            self.stage = "MOVING" if primitive == "SHIFT_TARGET" else "POSTURE"
        elif primitive == "ATTEMPT_GRASP":
            self._finger = time_s, self.fingers_at(time_s)
            self._finger_target = GRIP
            self.stage = "CLOSING"
        elif primitive == "PAIN_WITHDRAW":
            self.withdraw(time_s, parameter)
        elif primitive == "REFUSE":
            self._finger = time_s, self.fingers_at(time_s)
            self._finger_target = OPEN
            self.stage = "REFUSED"
        self._used.add(primitive)
        return action, reason
