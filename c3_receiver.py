"""Private C3 receiver. Only the human's articulated mocap bones are driven."""
from dataclasses import dataclass
import json
from types import SimpleNamespace

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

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


class Receiver:
    def __init__(self, model, calibration, plan):
        self.plan = plan
        if not (.4 <= plan.delay_s <= 2. and np.linalg.norm(plan.shift_m) <= .08):
            raise ValueError("Receiver motion outside the scenario envelope")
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
        ids = [self.ids[n] for n in poses]
        p, r = zip(*poses.values())
        data.mocap_pos[ids] = p
        data.mocap_quat[ids] = Rotation.from_matrix(r).as_quat(scalar_first=True)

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
