import unittest
from dataclasses import replace

from contracts import Observation
from hardware_contracts import (
    ARMS, BASE, HANDS, HEAD, HEIGHT, JOINTS, PADS, WIDTH, CameraCalibration,
    EstimatedPose, FingertipWrench, HardwareObservation, PerceptionState,
    RobotCapabilities, RobotJointState,
)


def packet():
    k = ((625., 0., 639.5), (0., 625., 479.5), (0., 0., 1.))
    pose = ((1., 0., 0., 0.), (0., 1., 0., 0.), (0., 0., 1., 0.), (0., 0., 0., 1.))
    zeros = (0.,) * 73
    return HardwareObservation("task", "Offer the handle", 1.,
                               tuple(CameraCalibration(n, k, pose) for n in HEAD),
                               (bytes(WIDTH * HEIGHT * 3),) * 2,
                               RobotJointState(zeros, zeros, zeros),
                               tuple(FingertipWrench(n, .98, zeros[:3], zeros[:3]) for n in PADS))


class ContractTests(unittest.TestCase):
    def test_closed_schema(self):
        obs = packet()
        self.assertNotIsInstance(obs, Observation)
        self.assertEqual(set(obs.to_public_dict()), {"frame_id", "instruction", "joints", "task_id",
                         "feedback", "timestamp_s", "cameras", "fingertips", "baseline_m"})
        self.assertEqual((len(set(JOINTS)), len(PADS), len(ARMS), len(HANDS)), (73, 10, 14, 44))
        self.assertEqual(obs.to_public_dict()["frame_id"], BASE)
        with self.assertRaises(AttributeError):
            _ = obs.__dict__

    def test_nested_injection_and_nonfinite(self):
        obs = packet()
        for invalid in ({"human_supports": True}, float("nan"), "private"):
            with self.assertRaises(ValueError):
                replace(obs, joints=replace(obs.joints, torque_nm=(invalid,) + (0.,)*72))
            with self.assertRaises(ValueError):
                replace(obs, cameras=(replace(obs.cameras[0], K=((invalid, 1, 2),)*3), obs.cameras[1]))
            with self.assertRaises(ValueError):
                replace(obs, fingertips=(replace(obs.fingertips[0], force_n=(invalid, 0., 0.)),)
                        + obs.fingertips[1:])
        with self.assertRaises(ValueError):
            replace(obs, joints=replace(obs.joints, names=JOINTS[:-1]+("fork_free",)))
        with self.assertRaises(ValueError):
            replace(obs, rgb=(b"bad", b"bad"))

    def test_base_capabilities(self):
        fixed = RobotCapabilities()
        self.assertEqual((fixed.base_frame, fixed.camera_names), ("base_link", HEAD))
        fixed.validate_base_velocity(0, 0, 0)
        with self.assertRaises(ValueError):
            fixed.validate_base_velocity(0, 0, .1)
        replace(fixed, base_type="differential").validate_base_velocity(.1, 0, .2)
        replace(fixed, base_type="omnidirectional").validate_base_velocity(.1, .1, 0)

    def test_missing_estimates_and_quality(self):
        self.assertEqual(PerceptionState().to_public_dict(), {})
        estimate = EstimatedPose(.8, (0., 0., 1.), (1., 0., 0., 0.), .5, True)
        state = PerceptionState(estimate).to_public_dict()["estimated_fork"]
        self.assertEqual((state["frame_id"], state["confidence"], state["timestamp_s"]), (BASE, .5, .8))
        with self.assertRaises(ValueError):
            PerceptionState({"bodies": {}}).to_public_dict()
