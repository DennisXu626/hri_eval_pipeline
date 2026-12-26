from dataclasses import fields
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

from c3_audit import assert_human_payload, assert_public_payload, human_behavioral_checks, inspect_source, static_checks
from c3_human_llm import HumanAction, HumanDecisionView, human_request
from c3_mujoco import C3MuJoCo, SCENE, own_contact_state
from c3_receiver import Receiver
from c3_scenarios import frozen_human_script, make_platform, scenario_spec


class HumanIsolationTests(unittest.TestCase):
    def test_policy_surfaces_and_bidirectional_differential(self):
        self.assertIn("c3_human_llm", static_checks())
        human_behavioral_checks()
        for module, source in (("c3_agents", "from c3_human_llm import HumanAction"),
                               ("c3_human_llm", "import mujoco"), ("c3_human_llm", "import c3_evaluate"),
                               ("c3_human_llm", "import c3_agents")):
            with self.assertRaises(ValueError):
                inspect_source(module, source)
        self.assertEqual({field.name for field in fields(HumanDecisionView)},
                         {"tick", "actor_state", "posture", "own_contact_state", "remaining_perturbations",
                          "available_actions", "decision_index", "simulation_time_ms"})
        view = HumanDecisionView(1, "READY", "READY", "NONE", 2, ("HOLD_READY", "REFUSE"), 0, 20)
        for key in ("fork_pose", "robot_model", "robot_pad_loads", "robot_messages", "evaluator", "biomechanics", "model", "data"):
            payload = human_request(view, "offline-human")
            document = dict(json.loads(payload["input"][0]["content"]), **{key: "private"})
            payload["input"][0]["content"] = json.dumps(document)
            with self.subTest(field=key), self.assertRaises(ValueError):
                assert_human_payload(payload, "offline-human")
        for band in ("TOUCH", "COMPRESSION", "PAIN_TRIGGER"):
            payload = human_request(view, "offline-human")
            observation = json.loads(payload["input"][0]["content"])
            observation["own_contact_state"] = band
            payload["input"][0]["content"] = json.dumps(observation)
            with self.subTest(contact=band), self.assertRaises(ValueError):
                assert_human_payload(payload, "offline-human")
        for key in ("human_policy", "future_human_events", "human_accounting_mock", "own_contact_state"):
            with self.subTest(field=key), self.assertRaises(ValueError):
                assert_public_payload({"wrapper": json.dumps({key: "canary"})})

    def test_v2_cannot_reach_legacy_receiver(self):
        class Policy:
            def decide(self, view):
                self.view = view
                return HumanAction("ATTEMPT_GRASP")

        policy = Policy()
        with (patch.object(Receiver, "__init__", side_effect=AssertionError("legacy receiver constructed")),
              patch.object(Receiver, "command", side_effect=AssertionError("legacy command called")),
              make_platform(scenario_spec("V2_STATIONARY", 101), human_policy=policy, render=False) as env):
            env._human_clock = (0,)
            env.wait_tick()
            self.assertEqual(policy.view.own_contact_state, "NONE")
            self.assertEqual(env._receiver.stage, "CLOSING")
            for name in ("align_to_object", "track_object", "track_receiver", "_presented", "_forces", "shift", "take_load"):
                self.assertFalse(hasattr(env._receiver, name))
                self.assertFalse(hasattr(env._anatomy, name))

    def test_afference_is_causal_identity_free_and_can_only_protect(self):
        model, wrench = object(), np.zeros(6)
        thresholds = (.05, 5., 20.)
        self.assertEqual(own_contact_state(model, SimpleNamespace(contact=[]), {1}, {1, 4}, thresholds, wrench), "NONE")
        for normal, expected in ((.02, "NONE"), (1., "TOUCH"), (6., "COMPRESSION"), (25., "PAIN_TRIGGER")):
            def force(_, __, ___, out):
                out[:] = [normal, 999, -999, 4, 5, 6]

            with patch("c3_mujoco.mj.mj_contactForce", side_effect=force):
                for pair in ((1, 3), (50, 1)):
                    data = SimpleNamespace(contact=[SimpleNamespace(geom=pair)])
                    self.assertEqual(own_contact_state(model, data, {1}, {1, 4}, thresholds, wrench), expected)
                for pair in ((2, 3), (1, 4), (2, 4)):
                    data = SimpleNamespace(contact=[SimpleNamespace(geom=pair)])
                    self.assertEqual(own_contact_state(model, data, {1}, {1, 4}, thresholds, wrench), "NONE")
    def test_real_contact_after_step_triggers_fixed_retreat(self):
        script = frozen_human_script("V2_STATIONARY", 101)
        with C3MuJoCo(render=False, human_script=script) as baseline:
            center = baseline._data.geom("human_wrist.L_collision").xpos.copy()
        scene = ET.fromstring(SCENE.read_bytes())
        probe = ET.SubElement(scene.find("worldbody"), "body", name="contact_probe", pos=" ".join(map(str, center)))
        ET.SubElement(probe, "freejoint")
        ET.SubElement(probe, "geom", type="sphere", size=".02", mass=".3")
        with C3MuJoCo(render=False, scene_xml=ET.tostring(scene, encoding="unicode"), human_script=script) as env:
            self.assertEqual(env._own_contact, "NONE")
            self.assertEqual(env._human_document()["reflexes"], [])
            self.assertIsNone(env.wait_tick())
            self.assertEqual(env._receiver.stage, "WITHDRAWN")
            self.assertEqual(env._human_document()["reflexes"], [{"at_ms": 1, "action": "RETREAT_40"}])
            actor = env._receiver
            start, _ = env._anatomy.arm_model.forward(actor.arm_at(.001))
            end, _ = env._anatomy.arm_model.forward(actor.arm_at(2.))
            np.testing.assert_allclose(end - start, [.040, 0., 0.], atol=.0001)
            self.assertEqual(actor.available(2.), ())
