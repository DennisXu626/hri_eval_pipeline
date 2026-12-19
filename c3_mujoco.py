"""Private fixed-base simulator. Public reads carry hardware measurements only."""

from math import ceil
from pathlib import Path

import mujoco as mj
import numpy as np
from c3_robot import C3HandController

from c3_contracts import RobotCapabilities
from c3_robot import RobotKinematics
from hardware_contracts import HANDS, HEAD, HEIGHT, JOINTS, SIDES, WIDTH, HardwareObservation
from mujoco_sensors import PadSampler, RobotSensors, overlay_xml, render_view

CONTROL_S = .020
SUBSTEPS = 20
ARM_RATE_RAD_S = .85
HAND_RATE_RAD_S = 1.25
ARM_MAX_TICKS = 200
HAND_MAX_TICKS = 100
SCENE = Path("D:/Logs/HRI-Eval/milestone_c/c1_latest/private/scene.xml")
NEUTRAL_ARM = ((-.8, .30, 0., 1., 0., 0., 0.), (-.8, -.30, 0., 1., 0., 0., 0.))
_WARNINGS = (mj.mjtWarning.mjWARN_BADQACC, mj.mjtWarning.mjWARN_BADQVEL, mj.mjtWarning.mjWARN_BADQPOS)


class C3MuJoCo:
    capabilities = RobotCapabilities()

    def __init__(self, scene=SCENE, *, seed=0, render=True):
        self._model = model = mj.MjModel.from_xml_path(str(scene))
        has_head = tuple(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name) >= 0 for name in HEAD)
        if has_head == (False, False):
            overlay = overlay_xml(Path(scene).read_bytes()).decode("utf8")
            self._model = model = mj.MjModel.from_xml_string(overlay)
        if (model.opt.timestep != .001 or model.body("pelvis").jntnum[0]
                or any(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, n) < 0 for n in HEAD)):
            raise ValueError("Expected anchored G1 and 1 ms physics with calibrated stereo")
        self._sensors = RobotSensors(model)
        self.kinematics = RobotKinematics.from_model(model)
        self._renderer = None
        self._render = render
        self._options = mj.MjvOption()
        self._options.geomgroup[4] = 0
        self._options.sitegroup[4] = 0
        self._reset(seed)

    def _reset(self, seed):
        # C3a has one deterministic nominal scene. The seed is reserved for
        # private scenario variations. No robot control reads object state.
        self.seed = seed
        model = self._model
        self._data = data = mj.MjData(model)
        self._hand = {side: C3HandController(model, side, vmax=HAND_RATE_RAD_S, amax=4., smooth=True)
                      for side in SIDES}
        self._pads = PadSampler(model)
        self._arm_actuators = {}
        self._hand_targets = {}
        for side, arm in zip(SIDES, NEUTRAL_ARM):
            indices = self.kinematics.arm_indices(side)
            data.qpos[self._sensors.qa[indices]] = arm
            self._arm_actuators[side] = np.array(self._sensors.aids)[indices]
            hand = self._hand[side]
            self._hand_targets[side] = hand.preset("open")
            data.qpos[hand.qa] = self._hand_targets[side]
            hand.command = self._hand_targets[side].copy()
        data.ctrl[self._sensors.aids] = data.qpos[self._sensors.qa]
        # The nominal receiver uses the stationary mocap pose in the scene.
        # No receiver clock, object chase, contact monitor, or load yielding.
        mj.mj_forward(model, data)
        self._ticks = 0
        self._fault = False
        self._overload_steps = 0
        self._capture = None

    @property
    def ticks(self):
        return self._ticks

    @property
    def timestamp_s(self):
        return self._ticks * CONTROL_S

    def joints(self):
        return self._sensors.read(self._data)

    def pads(self):
        return self._pads.latest(self.timestamp_s)

    def pad_samples_after(self, sample_s):
        return tuple(w for t, w in self._pads.queue if sample_s < t <= self.timestamp_s - self._pads.latency + 1e-10)

    def capture(self):
        if self._capture is not None:
            return self._capture
        if not self._render:
            return None
        if self._renderer is None:
            self._renderer = mj.Renderer(self._model, height=HEIGHT, width=WIDTH)
        joints = self.joints()
        self._capture = HardwareObservation(
            "C3", "", self.timestamp_s, self._sensors.calibration(joints),
            tuple(render_view(self._renderer, self._data, self._options, n) for n in HEAD),
            joints, self.pads())
        return self._capture

    def hand_target(self, side, command):
        hand = self._hand[side]
        if isinstance(command, str):
            return hand.preset(command)
        q = np.asarray(command, dtype=float)
        if not np.allclose(hand.clip(q), q, rtol=0, atol=1e-10):
            raise ValueError("Hand limit")
        return q

    def hand_joints(self, side):
        first = len(JOINTS) - len(HANDS) + SIDES.index(side) * 22
        return self.joints().position_rad[first:first + 22]

    def _advance_tick(self, side=None, arm_target=None):
        model, data = self._model, self._data
        if self._fault:
            return "PHYSICS_FAULT"
        self._capture = None
        overloaded = False
        aids = self._sensors.aids
        limits = np.max(np.abs(model.actuator_forcerange[aids]), axis=1)
        for i in range(SUBSTEPS):
            if arm_target is not None:
                arm_aids = self._arm_actuators[side]
                data.ctrl[arm_aids] += np.clip(arm_target - data.ctrl[arm_aids],
                                          -ARM_RATE_RAD_S * .001, ARM_RATE_RAD_S * .001)
            for hand_side, hand in self._hand.items():
                hand.update(data, self._hand_targets[hand_side], .001,
                            contact_guard=False, return_contacts=False)
            ms = self._ticks * SUBSTEPS + i
            mj.mj_step(model, data)
            self._pads.sample(model, data, ms * .001)
            if abs(data.time - (ms + 1) * .001) > 1e-8 or any(data.warning[w].number for w in _WARNINGS):
                self._fault = True
                return "PHYSICS_FAULT"
            force = np.abs(data.actuator_force[aids])
            # The model bounds every motor. Detect sustained saturation using
            # measured effort, independent of what caused the load.
            saturated = (limits > 0) & (force >= .999 * limits)
            self._overload_steps = self._overload_steps + 1 if saturated.any() else 0
            overloaded |= self._overload_steps >= 100
        self._ticks += 1
        mj.mj_forward(model, data)
        return "MECHANICAL_STOP" if overloaded or any(w.saturated for w in self.pads()) else None

    def _stop_motion(self):
        for side in SIDES:
            indices = self.kinematics.arm_indices(side)
            self._data.ctrl[self._arm_actuators[side]] = np.clip(
                self._data.qpos[self._sensors.qa[indices]], *self.kinematics.limits[indices].T)
            hand = self._hand[side]
            self._hand_targets[side] = hand.clip(self.hand_joints(side))
            hand.command = self._hand_targets[side].copy()
            hand.velocity[:] = 0.

    def run_arm(self, side, path, ticks):
        command = self._data.ctrl[self._arm_actuators[side]].copy()
        points = np.array([command, *path])
        distances = np.r_[0., np.cumsum(np.max(np.abs(np.diff(points, axis=0)), axis=1))]
        drive_ticks = ceil(distances[-1] / (ARM_RATE_RAD_S * CONTROL_S))
        settle_ticks = min(50, ARM_MAX_TICKS - drive_ticks)
        if drive_ticks > ARM_MAX_TICKS - 15 or drive_ticks + settle_ticks > ticks:
            return "CLOCK_BUDGET"
        for i in range(1, drive_ticks + settle_ticks + 1):
            progress = min(i * ARM_RATE_RAD_S * CONTROL_S, distances[-1])
            target = np.array([np.interp(progress, distances, column) for column in points.T])
            stop = self._advance_tick(side, target)
            if stop:
                self._stop_motion()
                return stop
        return None

    def run_hand(self, side, target, ticks):
        if ticks < HAND_MAX_TICKS:
            return "CLOCK_BUDGET"
        self._hand_targets[side] = target
        opening = np.array_equal(target, self._hand[side].preset("open"))
        for _ in range(HAND_MAX_TICKS):
            stop = self._advance_tick()
            # An opening command can unload a saturated pad, independent of
            # human/object support. Physics faults always stop the command.
            if stop == "PHYSICS_FAULT" or (stop and not opening):
                self._stop_motion()
                return stop
        return None

    def wait_tick(self):
        stop = self._advance_tick()
        if stop:
            self._stop_motion()
        return stop

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
