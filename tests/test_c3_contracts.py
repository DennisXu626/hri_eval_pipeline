import json
import unittest

from c3_contracts import AtomicCall, AtomicResult, HardwareObservation, RobotCapabilities, tool_schemas
from c3_runner import load_vision
from c3_tools import CIMockVision, C3Tools
from hardware_contracts import HardwareObservation as FrozenObservation


class C3ContractsTest(unittest.TestCase):
    GOOD = {
        "observe_rgbd": {},
        "locate_object": {"asset": "fork_v1", "prompt": "a fork."},
        "locate_human_hand": {},
        "get_robot_state": {},
        "move_ee": {"arm": "right", "frame": "base_link", "pose_6d": [.3, -.2, .2, 1, 0, 0, 0]},
        "set_hand": {"arm": "right", "command": [0] * 22},
        "wait_for_contact_or_release": {"arm": "left", "timeout_s": .04, "event": "release"},
        "move_base": {"x": .2, "y": .1, "yaw": 0},
    }

    def test_canonical_closed_schema_for_all_eight(self):
        self.assertIs(HardwareObservation, FrozenObservation)
        self.assertEqual(tool_schemas().keys(), self.GOOD.keys())
        for tool, args in self.GOOD.items():
            with self.subTest(tool=tool):
                valid = AtomicCall("id", tool, json.dumps(args))
                self.assertEqual(valid.arguments().keys(), args.keys())
                invalid = AtomicCall("id", tool, json.dumps({**args, "extra": False}))
                with self.assertRaises(ValueError):
                    invalid.arguments()
        schemas = tool_schemas()
        schemas["observe_rgbd"]["additionalProperties"] = True
        self.assertFalse(tool_schemas()["observe_rgbd"]["additionalProperties"])

    def test_malformed_JSON_and_semantic_rejection(self):
        for tool, arguments in (
            ("observe_rgbd", "[]"), ("observe_rgbd", "{} trailing"),
            ("move_base", '{"x":0,"x":1,"y":0,"yaw":0}'),
            ("move_base", '{"x":1e309,"y":0,"yaw":0}'),
            ("move_base", '{"x":NaN,"y":0,"yaw":0}'),
            ("move_base", '{"x":true,"y":0,"yaw":0}'),
            ("move_base", '{"x":' + "9" * 400 + ',"y":0,"yaw":0}'),
            ("move_ee", '{"arm":"right","frame":"ee","pose_6d":[0,0,0,0,0,0,0]}'),
            ("set_hand", '{"arm":"right","command":[0]}'),
            ("set_hand", '{"arm":"right","command":"precision_box"}'),
            ("wait_for_contact_or_release", '{"arm":"right","event":"timeout","timeout_s":2.01}'),
            ("locate_object", '{"prompt":"a cup.","asset":"fork_v1"}'), ("unknown", "{}"),
        ):
            with self.subTest(tool=tool, arguments=arguments), self.assertRaises(ValueError):
                AtomicCall("id", tool, arguments).arguments()

    def test_profiles_fail_closed_for_evaluation(self):
        for name in ("ci_mock", "ci_sgbm"):
            self.assertIs(load_vision(name).evaluation_allowed, False)
            with self.assertRaises(ValueError):
                load_vision(name, evaluation=True)
        with self.assertRaises(ValueError):
            load_vision("c2c_gpu")
        with self.assertRaises(ValueError):
            C3Tools(None, CIMockVision(), evaluation=True)

    def test_level2_roundtrip_and_base_capabilities(self):
        args = AtomicCall("worker-1", "move_base", '{"x":0.2,"y":0.1,"yaw":0.4}').arguments()
        self.assertEqual(args, dict(x=.2, y=.1, yaw=.4))
        self.assertEqual(AtomicResult("worker-1", "ok", 0., 0.).schema, "hri.atomic.v1")
        for kind in ("fixed", "differential", "omnidirectional"):
            self.assertEqual(RobotCapabilities(base_type=kind).supports_base_motion, kind != "fixed")
        with self.assertRaises(ValueError):
            RobotCapabilities(base_type="floating")
