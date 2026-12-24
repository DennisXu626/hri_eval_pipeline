from dataclasses import replace
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from c3_contracts import AtomicCall, HumanHandResult, Pose, VisualEstimate
from c3_operator import attempt
from c3_tools import C3Tools, CIMockVision
from c3_robot import pose_from_matrix
from c3_tracking import InHandTracker, difference
from c3_vision_client import VisionClient
from hardware_contracts import HEIGHT, PADS, WIDTH, FingertipWrench, RobotJointState


class Rig:
    def __init__(self):
        self.wrist = np.eye(4)

    def _frame(self, name, q):
        frame = self.wrist.copy()
        if name in PADS:
            frame[:3, 3] += [.005, .012 if "thumb" in name else -.012, 0]
        return frame


class OfferFixture(Rig, CIMockVision):
    """Ideal public sensor fixture with rigid transport and optional brief occlusion."""
    def __init__(self, retry, receiver_x):
        Rig.__init__(self)
        self.kinematics = self
        self.capabilities = None
        self.retry = retry
        self.receiver = Pose((receiver_x, -.4731, .232), (1., 0., 0., 0.))
        self.ticks = 0
        self.wrist[:3, 3] = [.32, -.30, .087]
        self.palms = dict(left=np.eye(4), right=np.eye(4))
        self.gripped = False
        self.load = 1.
        self.offers = []

    @property
    def timestamp_s(self):
        return self.ticks*.02

    def capture(self):
        return SimpleNamespace(timestamp_s=self.timestamp_s)

    def object(self, observation, asset):
        if self.retry and len(self.offers) == 1:
            self.retry = False
            return VisualEstimate(None, 0., observation.timestamp_s, "OCCLUDED")
        return VisualEstimate(pose_from_matrix(self.wrist), .9, observation.timestamp_s, "VALID")

    def hand(self, observation):
        return HumanHandResult(self.receiver, None, (), .9, 0., "unavailable")

    def joints(self):
        q = np.zeros(73)
        q[51], q[58] = 1.5, .8
        return RobotJointState(tuple(q), (0.,)*73, (0.,)*73)

    def forward(self, joints):
        poses = tuple(map(pose_from_matrix, self.palms.values()))
        return SimpleNamespace(wrists=poses, palms=poses)

    def pads(self):
        return tuple(FingertipWrench(p, self.timestamp_s, (self.load if i in (5, 6) else 0., 0., 0.),
                                     (0.,)*3) for i, p in enumerate(PADS))

    def pad_samples_after(self, cursor):
        return [self.pads()] if self.timestamp_s > cursor else []

    def wait_tick(self):
        self.ticks += 1
        self.sensor_listener()

    def palm(self, arm, positions):
        return self.palms[arm]

    def cartesian_path(self, arm, start, target, joints):
        return None, target

    def run_arm(self, arm, target, budget):
        if self.gripped:
            delta = target[:3, 3]-self.palms[arm][:3, 3]
            self.wrist[:3, 3] += delta
            if abs(delta[0]) > .001:
                self.offers.append(np.linalg.norm(delta))
                if len(self.offers) == 4:
                    self.load = .5
        self.palms[arm] = target
        self.wait_tick()

    def hand_target(self, arm, command):
        return command

    def run_hand(self, arm, target, budget):
        self.gripped = target != "open" and target[7] > .9
        for _ in range(6):
            self.wait_tick()

    def hand_joints(self, arm):
        return (0.,)*22


class OfferTests(unittest.TestCase):
    def test_same_outboard_pinch_for_transport_and_probe(self):
        traces = []
        for transport in (False, True):
            rig = OfferFixture(False, .7062)
            rig.palms["left"][:3, 3] = [.375, .202, .132]
            tools = C3Tools(rig, rig, tracker=InHandTracker())
            trace = []

            def call(tool, **args):
                trace.append((tool, args))
                return tools.dispatch(AtomicCall(str(len(trace)), tool, json.dumps(args)))

            with patch("c3_tracking.surface_distance", return_value=.02):
                self.assertEqual(attempt(call, transport), "no_grasp_anchor")
            traces.append(trace[:8])
        self.assertEqual(*traces)
        self.assertEqual(traces[0][7][0], "locate_object")
        np.testing.assert_allclose(traces[0][3][1]["pose_6d"],
                                   [.345, .287, .202, np.cos(.1), 0., -np.sin(.1), 0.])

    def test_valid_vision_without_stable_anchor_cannot_start_transport(self):
        rig = OfferFixture(False, .7062)
        tools = C3Tools(rig, rig, tracker=InHandTracker())
        calls = []

        def call(tool, **args):
            result = tools.dispatch(AtomicCall(str(tools.calls+1), tool, json.dumps(args)))
            calls.append(result)
            return result

        # Public pad loads look sufficient, but the CAD surface check fails.
        with patch("c3_tracking.surface_distance", return_value=.02):
            self.assertEqual(attempt(call, True), "no_grasp_anchor")
        self.assertTrue(calls[-2].data.visual_valid)
        self.assertFalse(calls[-2].data.grasp_anchored)
        self.assertTrue(rig.gripped)
        self.assertEqual(tools.calls, 9)

    def test_mechanical_stop_during_wait_prevents_retry_or_release(self):
        for retry, expected in ((True, "offer_lost"), (False, "support_stop"), (False, "hold_stop")):
            rig = OfferFixture(retry, .7062)
            tools = C3Tools(rig, rig, tracker=InHandTracker())
            calls = []

            def call(tool, **args):
                calls.append(tool)
                action = AtomicCall(str(len(calls)), tool, json.dumps(args))
                if tool == "wait_for_contact_or_release" and (expected == "hold_stop" or rig.offers):
                    with patch.object(rig, "wait_tick", return_value="MECHANICAL_STOP"):
                        return tools.dispatch(action)
                return tools.dispatch(action)

            self.assertEqual(attempt(call, True), expected)
            self.assertEqual(calls[-1], "wait_for_contact_or_release")
            self.assertTrue(rig.gripped)

    def test_offer_recovery_requires_live_opposition_and_consistent_visual(self):
        for fault in ("opposition", "saturation", "expired", "disagreement"):
            with self.subTest(fault=fault):
                rig = OfferFixture(True, .7062)
                tools = C3Tools(rig, rig, tracker=InHandTracker())
                read_pads, object_estimate = rig.pads, rig.object
                recovery_wait = False
                calls = []

                def pads():
                    return tuple(replace(w, force_n=(0.,)*3) if w.pad == PADS[6] and fault == "opposition"
                                 else replace(w, saturated=True) if w.pad == PADS[5] and fault == "saturation"
                                 else w for w in read_pads())

                def object_with_disagreement(observation, asset):
                    estimate = object_estimate(observation, asset)
                    if estimate.pose and recovery_wait and fault == "disagreement":
                        xyz = np.array(estimate.pose.position_m)+[.015, 0., 0.]
                        return replace(estimate, pose=replace(estimate.pose, position_m=tuple(xyz)))
                    return estimate

                def call(tool, **args):
                    nonlocal recovery_wait
                    calls.append((tool, args))
                    atomic = AtomicCall(str(len(calls)), tool, json.dumps(args))
                    if tool == "wait_for_contact_or_release" and args.get("event") == "release":
                        recovery_wait = True
                        with patch.object(rig, "pads", pads):
                            return tools.dispatch(atomic)
                    result = tools.dispatch(atomic)
                    if (fault == "expired" and tool == "locate_object" and result.data
                            and result.data.source == "fk_propagated"):
                        return replace(result, data=replace(result.data, age_s=1.49))
                    return result

                with patch.object(rig, "object", object_with_disagreement):
                    self.assertEqual(attempt(call, True), "offer_lost")
                self.assertEqual(recovery_wait, fault != "expired")
                self.assertEqual(calls[-1][0], "wait_for_contact_or_release" if fault in
                                 ("opposition", "saturation") else "locate_object")
                self.assertTrue(rig.gripped)

    def test_nominal_offer_terminal_check_and_withdrawal(self):
        for retry, x in ((False, .7062), (True, .7062), (False, .80)):
            rig = OfferFixture(retry, x)
            tools = C3Tools(rig, rig, tracker=InHandTracker())
            calls = []

            def call(tool, **args):
                calls.append((tool, args))
                result = tools.dispatch(AtomicCall(str(len(calls)), tool, json.dumps(args)))
                self.assertNotEqual(result.status, "budget_exhausted")
                return result

            outcome = attempt(call, True)
            self.assertLessEqual(tools.calls, 30)
            self.assertEqual(len(rig.offers), 3 if retry else 4, (outcome, calls))
            self.assertLessEqual(max(rig.offers), .090001)
            if x == .80 or retry:
                self.assertEqual(outcome, "offer_incomplete")
                self.assertTrue(rig.gripped)
                continue
            self.assertEqual(outcome, "withdrawn")
            self.assertEqual(calls[-2][1]["command"], "open")
            self.assertEqual(calls[-1][0], "move_ee")
            self.assertEqual((tools.calls, tools.vision_updates), (29, 10))


class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.rig = Rig()
        self.tracker = InHandTracker()
        self.tracker.select("right", "fork_v1")
        q = np.zeros(73)
        q[51], q[58] = 1.5, .8
        self.joints = RobotJointState(tuple(q), (0.,)*73, (0.,)*73)

    def sample(self, ms, *, active=(5, 6), missing=False, **change):
        t = ms/1000
        pads = [FingertipWrench(p, t, (float(i in active), 0., 0.), (0.,)*3)
                for i, p in enumerate(PADS)]
        pads[5] = replace(pads[5], **change)
        self.tracker.sample(t, self.joints, [] if missing else [pads], self.rig)

    def observe(self, pose=None, status="OCCLUDED"):
        estimate = VisualEstimate(pose_from_matrix(pose) if pose is not None else None,
                                  .9, self.tracker.now, "VALID" if pose is not None else status)
        return self.tracker.observe(estimate, self.rig)

    def anchor(self):
        for t in range(0, 101, 20):
            self.sample(t)
        self.observe(np.eye(4))
        self.assertEqual(self.tracker.state, "GRASP_ANCHORED")

    def test_fk_and_visual_recovery(self):
        self.anchor()
        self.rig.wrist[:3, 3] = [.01, -.02, .1]
        self.sample(120)
        result = self.observe()
        self.assertFalse(result.visual_valid)
        self.assertTrue(result.requires_visual_reconfirmation)
        self.assertEqual(result.source, "fk_propagated")
        self.assertAlmostEqual(result.age_s, .02)
        np.testing.assert_allclose(result.pose.position_m, self.rig.wrist[:3, 3])
        self.sample(140)
        self.assertIsNotNone(self.observe(status="NO_DETECTION"))
        rolled = self.rig.wrist @ np.diag([1, -1, -1, 1])
        self.observe(rolled)
        self.assertEqual(self.tracker.state, "GRASP_ANCHORED")
        self.assertAlmostEqual(difference(np.eye(4), np.diag([-1, -1, 1, 1]), "axial_z")[1], 0.)

    def test_invalid_anchors(self):
        self.sample(0)
        self.observe(np.eye(4))
        self.assertEqual(self.tracker.state, "VISUAL")
        for ms in range(20, 321, 20):
            self.sample(ms, active=(5,))
        for ms in range(340, 481, 20):
            self.sample(ms)
        self.assertIsNone(self.observe())
        far = np.eye(4)
        far[2, 3] = .1
        self.observe(far)
        self.assertIsNone(self.observe())

    def test_inconsistency_before_anchor(self):
        for status in ("POSE_INCONSISTENT", "OCCLUDED"):
            self.setUp()
            self.sample(20)
            self.sample(40)
            self.observe(np.eye(4))
            self.assertEqual(self.tracker.state, "VISUAL")
            self.sample(60)
            self.observe(status=status)
            for ms in (80, 100, 120):
                self.sample(ms)
            if status == "POSE_INCONSISTENT":
                self.assertIsNone(self.observe())
                self.assertIsNone(self.tracker.visual)
                self.assertIsNone(self.tracker.anchor)
                self.assertEqual(self.tracker.state, "INVALID")
            else:
                self.assertIsNotNone(self.observe())

    def test_contact_dropout_and_missing(self):
        for args in (dict(active=()), dict(missing=True)):
            self.setUp()
            self.anchor()
            self.sample(120, **args)
            self.assertIsNotNone(self.observe())
            for t in (140, 160, 180):
                self.sample(t, **args)
            self.assertIsNone(self.observe())
            self.assertEqual(self.tracker.state, "INVALID")

    def test_loss_on_restored_sample(self):
        for restored, expected in ((160, "GRASP_ANCHORED"), (180, "INVALID")):
            self.setUp()
            self.anchor()
            for ms in range(120, restored, 20):
                self.sample(ms, active=())
            self.sample(restored)
            self.assertEqual(self.tracker.state, expected)
            if restored == 180:
                self.assertIsNone(self.tracker.anchor)
                self.assertEqual(self.tracker.reason, "contact_loss")

    def platform(self):
        return SimpleNamespace(kinematics=self.rig, joints=lambda: self.joints,
                               timestamp_s=.12, ticks=6, pad_samples_after=lambda t: [])

    def test_opening_and_open_command_clear_anchor(self):
        self.anchor()
        q = list(self.joints.position_rad)
        q[58] -= .16
        self.joints = replace(self.joints, position_rad=tuple(q))
        self.sample(120)
        self.assertEqual(self.tracker.state, "UNSEEN")
        self.assertIsNone(self.tracker.anchor)
        self.setUp()
        self.anchor()
        platform = self.platform()
        platform.hand_target = lambda arm, command: (0.,)*22
        platform.run_hand = lambda arm, target, ticks: None
        platform.hand_joints = lambda arm: (0.,)*22
        tools = C3Tools(platform, CIMockVision(), tracker=self.tracker)
        result = tools.dispatch(AtomicCall("1", "set_hand", '{"arm":"right","command":"open"}'))
        self.assertEqual(result.status, "ok")
        self.assertEqual(self.tracker.state, "UNSEEN")
        self.assertIsNone(self.tracker.visual)
        self.assertIsNone(self.tracker.anchor)

    def test_grasping_index_opens_with_curled_middle_finger(self):
        q = list(self.joints.position_rad)
        q[62] = .90
        self.joints = replace(self.joints, position_rad=tuple(q))
        self.anchor()
        q[58] -= .16
        self.joints = replace(self.joints, position_rad=tuple(q))
        self.sample(120, missing=True)  # Latest tactile evidence is still from 100 ms.
        self.assertEqual(self.tracker.state, "UNSEEN")
        self.assertEqual(self.tracker.reason, "opening")
        self.assertIsNone(self.observe())

    def test_confirmed_release_event_to_unseen(self):
        self.anchor()
        platform = self.platform()
        def packet(t):
            return tuple(FingertipWrench(p, t, (float(t <= .1), 0., 0.), (0.,)*3) for p in PADS)
        def advance():
            platform.ticks += 1
            platform.timestamp_s = platform.ticks*.02
            platform.sensor_listener()
        platform.wait_tick = advance
        platform.pads = lambda: packet(platform.timestamp_s)
        platform.pad_samples_after = lambda cursor: [packet(i*.02) for i in range(platform.ticks+1)
                                                     if i*.02 > cursor]
        tools = C3Tools(platform, CIMockVision(), tracker=self.tracker)
        args = json.dumps(dict(arm="right", event="release", timeout_s=.1))
        result = tools.dispatch(AtomicCall("1", "wait_for_contact_or_release", args))
        self.assertEqual(result.data.event, "release")
        self.assertEqual(self.tracker.state, "UNSEEN")
        self.assertIsNone(self.tracker.anchor)

    def test_dispatch_rejects_disagreement_and_cached_repeats(self):
        for dx, angle in ((.011, 0), (0, 11)):
            self.setUp()
            self.anchor()
            platform = self.platform()
            platform.capture = lambda: SimpleNamespace(timestamp_s=platform.timestamp_s)
            bad = np.eye(4)
            bad[0, 3] = dx
            bad[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            vision = CIMockVision(pose_from_matrix(bad))
            tools = C3Tools(platform, vision, tracker=self.tracker)
            args = json.dumps(dict(asset="fork_v1", prompt="a fork."))
            for i in ("1", "2"):
                result = tools.dispatch(AtomicCall(i, "locate_object", args))
                self.assertEqual(result.status, "not_found")
                self.assertFalse(result.data.visual_valid)
                self.assertIsNone(result.data.pose)
                self.assertIsNone(result.data.source)
                self.assertTrue(result.data.requires_visual_reconfirmation)
                self.assertEqual(self.tracker.state, "INVALID")
            self.assertEqual(tools.vision_updates, 1)
            platform.ticks, platform.timestamp_s = 7, .14
            vision._pose_fixture = pose_from_matrix(np.eye(4))
            fresh = tools.dispatch(AtomicCall("3", "locate_object", args))
            self.assertTrue(fresh.data.visual_valid)
            self.assertEqual(self.tracker.state, "VISUAL")

    def test_shared_inference_invalidates_tracking_once_from_every_primitive(self):
        for first in ("observe_rgbd", "locate_object", "locate_human_hand"):
            for dx, angle in ((.011, 0), (0, 11)):
                with self.subTest(first=first, dx=dx, angle=angle):
                    self.setUp()
                    self.anchor()
                    platform = self.platform()
                    rgb = bytes(WIDTH*HEIGHT*3)
                    platform.capture = lambda: SimpleNamespace(
                        timestamp_s=platform.timestamp_s, rgb=(rgb, rgb),
                        cameras=(SimpleNamespace(K=(), T_base_from_cam=()),))
                    vision = VisionClient(1, "a"*64, "b"*64, asset="fork_v1")
                    tools = C3Tools(platform, vision, tracker=self.tracker)
                    bad = np.eye(4)
                    bad[0, 3] = dx
                    bad[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
                    estimates = (
                        VisualEstimate(pose_from_matrix(bad), .9, .12, "VALID"),
                        VisualEstimate(None, 0., .14, "OCCLUDED"),
                    )
                    hand = HumanHandResult(None, None, (), 0., None, "unavailable")
                    object_args = json.dumps(dict(asset="fork_v1", prompt="a fork."))

                    def dispatch(tool):
                        return tools.dispatch(AtomicCall(str(tools.calls+1), tool,
                            object_args if tool == "locate_object" else "{}"))

                    with (patch.object(vision, "infer", side_effect=[
                            ((None, None), estimate, hand) for estimate in estimates]) as infer,
                          patch.object(self.tracker, "observe", wraps=self.tracker.observe) as observe):
                        dispatch(first)
                        self.assertEqual(self.tracker.reason, "visual_disagreement")
                        self.assertEqual(self.tracker.state, "INVALID")
                        dispatch("observe_rgbd")
                        dispatch("locate_human_hand")
                        if first == "locate_object":
                            cached = dispatch("locate_object")
                            self.assertEqual(cached.status, "not_found")
                            self.assertEqual(cached.data.quality, "POSE_INCONSISTENT")
                        observe.assert_called_once_with(estimates[0], self.rig)
                        self.assertEqual(infer.call_count, 1)

                        # For the other entry points, no object primitive sees the bad frame.
                        platform.ticks, platform.timestamp_s = 7, .14
                        occluded = dispatch("locate_object")
                        self.assertEqual(occluded.status, "not_found")
                        self.assertIsNone(occluded.data.propagated)
                        self.assertIsNone(occluded.data.source)
                        self.assertTrue(occluded.data.requires_visual_reconfirmation)
                        self.assertEqual(observe.call_count, 2)
                        observe.assert_called_with(estimates[1], self.rig)
                        self.assertEqual(infer.call_count, 2)

    def test_slip_wrench_and_saturation(self):
        for args in (dict(saturated=True), dict(force_n=(1., 4., 0.)), dict(torque_nm=(0., .05, 0.)),
                     dict(active=(5, 7)), dict(force_n=(float("nan"), 0., 0.))):
            self.setUp()
            self.anchor()
            self.sample(120, **args)
            self.assertIsNone(self.observe())
            self.assertEqual(self.tracker.state, "INVALID")

    def test_expiry_and_wrist_limits(self):
        for dx, angle, end in ((.201, 0, 120), (0, 61, 120), (0, 0, 1620)):
            self.setUp()
            self.anchor()
            self.rig.wrist[0, 3] = dx
            self.rig.wrist[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            for ms in range(120, end+1, 20):
                self.sample(ms)
            self.assertIsNone(self.observe())
            self.assertEqual(self.tracker.reason, "expired")

    def test_last_legal_tick_and_expiry_at_nonzero_anchor_time(self):
        for ms in range(600, 701, 20):
            self.sample(ms)
        self.observe(np.eye(4))
        for ms in range(720, 2201, 20):
            self.sample(ms)
        self.assertEqual(self.observe().age_s, 1.5)
        self.sample(2220)
        self.assertIsNone(self.observe())
        self.assertEqual(self.tracker.reason, "expired")

    def test_visual_disagreement_and_reacquisition(self):
        for dx, angle in ((.011, 0), (0, 11)):
            self.setUp()
            self.anchor()
            self.sample(120)
            self.observe()
            visual = np.eye(4)
            visual[0, 3] = dx
            visual[:3, :3] = Rotation.from_euler("z", angle, degrees=True).as_matrix()
            self.observe(visual)
            self.assertEqual(self.tracker.reason, "visual_disagreement")
            self.assertIsNone(self.observe())
            self.sample(140)
            self.observe(np.eye(4))
            self.assertEqual(self.tracker.state, "VISUAL")

    def test_change_arm_object_or_encoder_jump(self):
        for kind in ("arm", "asset", "encoder"):
            self.setUp()
            self.anchor()
            if kind == "encoder":
                self.joints = replace(self.joints, position_rad=(0.,)*73)
                self.sample(120)
            else:
                self.tracker.select(**{kind: "left" if kind == "arm" else "cup_v1"})
            self.assertEqual(self.tracker.state, "INVALID")
            self.assertIsNone(self.observe())
