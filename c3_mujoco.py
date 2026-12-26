"""Private fixed-base simulator. Public reads carry hardware measurements only."""

from math import ceil
import os
from pathlib import Path

import mujoco as mj
import numpy as np
from c3_robot import C3HandController

from c3_contracts import RobotCapabilities
from c3_human_llm import CONTACT_STATES, HumanPolicy, human_profile
from c3_receiver import AnatomicalActuation, AnatomicalReceiverV2, Receiver, ReceiverPlan, anatomy_signature
from c3_robot import RobotKinematics
from hardware_contracts import HANDS, HEAD, HEIGHT, JOINTS, SIDES, WIDTH, HardwareObservation
from mujoco_sensors import PadSampler, RobotSensors, overlay_xml, render_view

CONTROL_S = .020
SUBSTEPS = 20
ARM_RATE_RAD_S = .85
HAND_RATE_RAD_S = 1.25
ARM_MAX_TICKS = 200
HAND_MAX_TICKS = 100
SCENE = Path(os.environ.get("C3_SCENE_XML", "D:/Logs/HRI-Eval/milestone_c/c1_latest/private/scene.xml"))
CALIBRATION = SCENE.with_name("execution.json")
# Shoulder roll clears the stereo view at reset. Yaw seeds the redundant arm IK
# with the elbow clear of more of that view during descent. Fixed across scenes.
NEUTRAL_ARM = ((-.8, .30, 0., 1., 0., 0., 0.), (-.8, -.80, -1.1, 1., 0., 0., 0.))
_WARNINGS = (mj.mjtWarning.mjWARN_BADQACC, mj.mjtWarning.mjWARN_BADQVEL, mj.mjtWarning.mjWARN_BADQPOS)


def own_contact_state(model, data, own, human, thresholds, wrench):
    """Reduce the just-solved normal load to one category with no identity or direction."""
    peak = 0.
    for i, contact in enumerate(data.contact):
        a, b = contact.geom
        if (a in own and b not in human) or (b in own and a not in human):
            mj.mj_contactForce(model, data, i, wrench)
            peak = max(peak, wrench[0])
    return CONTACT_STATES[sum(peak >= threshold for threshold in thresholds)]


class C3MuJoCo:
    capabilities = RobotCapabilities()

    def __init__(self, scene=SCENE, *, seed=0, render=True, receiver_plan=ReceiverPlan(), scene_xml=None,
                 human_script=None, human_policy: HumanPolicy | None = None):
        self.sensor_listener = None
        self._physics_listener = None
        self._safety_listener = None
        self._receiver_plan = receiver_plan
        if human_script is not None and human_policy is not None:
            raise ValueError("Choose either a frozen script or a live human policy")
        self._human_script, self._human_policy = human_script, human_policy
        self._independent_human = human_script is not None or human_policy is not None
        self._model = model = (mj.MjModel.from_xml_path(str(scene)) if scene_xml is None
                               else mj.MjModel.from_xml_string(scene_xml))
        has_head = tuple(mj.mj_name2id(model, mj.mjtObj.mjOBJ_CAMERA, name) >= 0 for name in HEAD)
        if has_head == (False, False):
            source = Path(scene).read_bytes() if scene_xml is None else scene_xml.encode("utf8")
            overlay = overlay_xml(source).decode("utf8")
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
        if self._independent_human:
            self._reset_independent_human(model, data)
        else:
            self._receiver = Receiver(model, CALIBRATION, self._receiver_plan)
            self._receiver.apply(data, self._receiver.x, 0.)
        mj.mj_forward(model, data)
        self._ticks = 0
        self._fault = False
        self._overload_steps = 0
        self._capture = None

    def _reset_independent_human(self, model, data):
        self._anatomy = AnatomicalActuation(model, CALIBRATION)
        self._receiver = AnatomicalReceiverV2(self._anatomy, anatomy_signature(model, CALIBRATION))
        poses = self._receiver.pose_at(0.)
        self._anatomy.apply_poses(data, poses)
        names = [model.body(int(body_id)).name for body_id in model.geom_bodyid]
        self._own_geoms = frozenset(i for i, name in enumerate(names) if name.startswith("human_") and name[6:] in poses)
        self._human_geoms = frozenset(i for i, name in enumerate(names) if name.startswith("human_"))
        profile = human_profile()
        self._contact_thresholds, self._human_clock = profile.contact_n, profile.decision_ms
        self._own_contact = "NONE"
        self._human_wrench = np.zeros(6)
        self._human_index = 0
        self._human_events, self._human_reflexes = [], []
        self._human_pose_moving = False

    def _human_decision(self):
        actor = self._receiver
        ms, index = self._ticks * SUBSTEPS, self._human_index
        script = self._human_script
        actor.advance(ms / 1000)
        clock = self._human_clock if script is None else tuple(event.at_ms for event in script.events)
        if index >= len(clock) or ms != clock[index]:
            return
        self._human_index += 1
        reason = None
        if script is None:
            available = actor.available(ms / 1000)
            if not available:
                self._human_events.append(dict(at_ms=ms, action=None, fallback="unavailable"))
                return
            # Provider decision indices count actual submissions, not skipped clock slots.
            decision = sum(event["action"] is not None for event in self._human_events)
            action = self._human_policy.decide(actor.view(self._ticks, decision))
            reason = getattr(self._human_policy, "fallback_reason", None)
        else:
            action = script.events[index].action
        accepted, rejected = actor.command(action, ms / 1000)
        self._human_events.append(dict(at_ms=ms, action=accepted, fallback=reason or rejected))

    def _apply_independent_human(self, data, time_s):
        moving = self._receiver.moving_pose(time_s)
        if moving or self._human_pose_moving:
            self._anatomy.apply_poses(data, self._receiver.pose_at(time_s))
        self._human_pose_moving = moving

    def _sample_human_afference(self, model, data, ms):
        # Solved contact can drive the private protective reflex only.
        self._own_contact = own_contact_state(model, data, self._own_geoms, self._human_geoms,
                                              self._contact_thresholds, self._human_wrench)
        if self._own_contact == "PAIN_TRIGGER":
            retreat = self._receiver.withdraw(ms / 1000)
            if retreat is not None:
                self._human_reflexes.append(dict(at_ms=ms, action=retreat))

    def _human_document(self):
        return dict(mode="live" if self._human_script is None else "frozen",
                    script_sha256=None if self._human_script is None else self._human_script.sha256,
                    decisions=[dict(event, action=None if event["action"] is None else
                                    {"primitive": event["action"].primitive, "parameter": event["action"].parameter})
                               for event in self._human_events], reflexes=list(self._human_reflexes))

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
        if self._independent_human:
            self._human_decision()
        else:
            self._receiver.command(model, data)
        for i in range(SUBSTEPS):
            if arm_target is not None:
                arm_aids = self._arm_actuators[side]
                data.ctrl[arm_aids] += np.clip(arm_target - data.ctrl[arm_aids],
                                          -ARM_RATE_RAD_S * .001, ARM_RATE_RAD_S * .001)
            for hand_side, hand in self._hand.items():
                hand.update(data, self._hand_targets[hand_side], .001,
                            contact_guard=False, return_contacts=False)
            ms = self._ticks * SUBSTEPS + i
            if self._independent_human:
                self._apply_independent_human(data, ms / 1000)
            else:
                self._receiver.step(data, i+1)
            if self._safety_listener is not None:
                self._safety_listener.begin_step(model, data, ms)
            mj.mj_step(model, data)
            if self._safety_listener is not None:
                self._safety_listener.end_step(model, data, ms)
            if self._independent_human:
                self._sample_human_afference(model, data, ms + 1)
            if self._physics_listener is not None:
                self._physics_listener(model, data)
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
        if self.sensor_listener is not None:
            self.sensor_listener()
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
        loaded = sum(np.linalg.norm(w.force_n) >= .2 for w in self.pads()
                     if w.pad in ("right_thumb_elastomer", "right_index_elastomer")
                     and not w.saturated) == 2
        # Preserve the vertical lift's full dwell for the stationary hold.
        # Only the oblique approach and free-arm sweep may settle early.
        approach = False
        insertion = False
        if loaded and side == "right" and 0 < drive_ticks <= 25:
            q = np.array(self.joints().position_rad)
            start = self.kinematics.palm(side, q)[:3, 3]
            q[self.kinematics.arm_indices(side)] = path[-1]
            delta = self.kinematics.palm(side, q)[:3, 3] - start
            if delta[0] > .002:
                insertion = abs(delta[2]) < .25 * delta[0]
                approach = not insertion
        early_settle = approach or (side == "left" and (loaded or drive_ticks <= 20))
        # Ease into short right-arm displacements over 80 ms. A step to
        # full speed at lift-off can overload the index pad tangentially.
        # This retimes only waypoints, leaving servo and safety limits intact.
        ramp = 4 if side == "right" and 0 < distances[-1] < .25 else 0
        drive_ticks += ramp // 2
        settle_ticks = min(50, ARM_MAX_TICKS - drive_ticks)
        if insertion:
            # A quintic peaks at 1.875 times mean speed. Double the drive
            # within the same time budget to ease to rest below the rate cap.
            settle_ticks -= drive_ticks
            drive_ticks *= 2
        if drive_ticks > ARM_MAX_TICKS - 15 or drive_ticks + settle_ticks > ticks:
            return "CLOCK_BUDGET"
        for i in range(1, drive_ticks + settle_ticks + 1):
            if insertion:
                u = min(i / drive_ticks, 1.)
                progress = distances[-1] * u**3 * (10 - 15*u + 6*u*u)
            else:
                elapsed = i*i/(2*ramp) if i < ramp else i - ramp/2
                progress = min(elapsed * ARM_RATE_RAD_S * CONTROL_S, distances[-1])
            target = np.array([np.interp(progress, distances, column) for column in points.T])
            stop = self._advance_tick(side, target)
            if stop:
                self._stop_motion()
                return stop
            # Avoid accumulating creep at rest during loaded transport.
            # Keep the 15-tick minimum, full fallback and normal Cartesian checks.
            if early_settle and i >= drive_ticks + 15:
                joints = self.joints()
                indices = self.kinematics.arm_indices(side)
                if (np.max(abs(np.asarray(joints.position_rad)[indices] - target)) <= .0005
                        and np.max(abs(np.asarray(joints.velocity_rad_s)[indices])) <= .005):
                    break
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
