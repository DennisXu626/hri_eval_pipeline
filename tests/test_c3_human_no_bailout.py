import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from c3_audit import assert_human_payload
from c3_budget import BudgetLedger
from c3_human_llm import HumanAction, LiveHumanPolicy, MockHumanTransport, human_profile
from c3_mujoco import C3MuJoCo, SCENE
from c3_receiver import GRIP
from c3_scenarios import FrozenHumanScript, HumanEvent


class NoBailoutTests(unittest.TestCase):
    def test_missing_shifted_reversed_fork_no_chasing_or_retry(self):
        # Compress only the initial idle span of this trajectory exercise. The
        # anatomy, control rate, causal contacts and physics are all production code.
        script = FrozenHumanScript("counterfactual", 101, (
            HumanEvent(0, HumanAction("SHIFT_TARGET", "SHIFT_Y_POS_80")),
            HumanEvent(1000, HumanAction("ATTEMPT_GRASP")),
            HumanEvent(2000, HumanAction("ATTEMPT_GRASP")),
        ), "test-only")
        traces = {}
        states = {}
        for condition in ("nominal", "missing", "shifted", "reversed"):
            scene = ET.fromstring(SCENE.read_bytes())
            world = scene.find("worldbody")
            fork = world.find("body[@name='fork']")
            if condition == "missing":
                world.remove(fork)
            with C3MuJoCo(render=False, scene_xml=ET.tostring(scene, encoding="unicode"), human_script=script) as env:
                if condition != "missing":
                    q = env._data.joint("fork_free").qpos
                    if condition == "shifted":
                        q[:3] += [.025, .10, .01]
                    if condition == "reversed":
                        mj.mju_mulQuat(q[3:], np.array([0., 0., 0., 1.]), q[3:].copy())
                    mj.mj_forward(env._model, env._data)
                    states[condition] = q.copy()
                else:
                    self.assertEqual(mj.mj_name2id(env._model, mj.mjtObj.mjOBJ_BODY, "fork"), -1)
                ids = list(env._anatomy.ids.values())
                pose = []
                apply = env._apply_independent_human

                def capture(data, time_s):
                    apply(data, time_s)
                    pose.append(np.column_stack((data.mocap_pos[ids], data.mocap_quat[ids])))

                with patch.object(env, "_apply_independent_human", side_effect=capture):
                    for _ in range(120):
                        self.assertNotEqual(env.wait_tick(), "PHYSICS_FAULT")
                traces[condition] = np.stack(pose)
                evidence = env._human_document()
                self.assertEqual(evidence["reflexes"], [])
                self.assertEqual([row["action"]["primitive"] for row in evidence["decisions"]],
                                 ["SHIFT_TARGET", "ATTEMPT_GRASP", "HOLD_READY"])
                self.assertEqual(evidence["decisions"][-1]["fallback"], "invalid_primitive")
                self.assertEqual(env._receiver.stage, "HOLDING_ATTEMPT")
                np.testing.assert_allclose(env._receiver.fingers_at(env.timestamp_s), GRIP, atol=1e-16)
        self.assertGreater(np.linalg.norm(states["nominal"][:3] - states["shifted"][:3]), .1)
        self.assertAlmostEqual(abs(states["nominal"][3:] @ states["reversed"][3:]), 0., delta=1e-9)
        for condition in ("missing", "shifted", "reversed"):
            np.testing.assert_array_equal(traces[condition], traces["nominal"])
        print("Anti-bailout: 2400 substeps per condition, max differences 0 mm / 0 quaternion units, 1 grasp per condition")

    def test_live_fork_contact_cannot_trigger_shift(self):
        self._assert_live_contact_independence(HumanAction("SHIFT_TARGET", "SHIFT_Y_POS_80"))

    def test_live_fork_contact_cannot_trigger_grasp(self):
        self._assert_live_contact_independence(HumanAction("ATTEMPT_GRASP"))

    def _assert_live_contact_independence(self, contact_action):
        profile = human_profile()
        hold = HumanAction("HOLD_READY", .4)
        requests, traces, forces = {}, {}, {}
        for band, offset_y in (("NONE", -.09), ("TOUCH", -.05), ("COMPRESSION", -.032)):
            with self.subTest(contact=band), TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
                def transport(payload):
                    assert_human_payload(payload, profile.mock_snapshot)
                    requests[band] = payload
                    view = json.loads(payload["input"][0]["content"])
                    action = hold if view["own_contact_state"] == "NONE" else contact_action
                    return MockHumanTransport((action,))(payload)

                ledger = BudgetLedger(Path(folder) / "budget.jsonl", run_id="anti-bailout",
                                      prices={profile.tier: profile.price},
                                      roles={"robot": profile.role, "human": profile.role},
                                      bindings={"e01-human": (profile.tier, profile.mock_snapshot)})
                policy = LiveHumanPolicy(transport, ledger.account("e01-human"))
                with C3MuJoCo(render=False, human_policy=policy) as env:
                    # Skip the initial idle span, then solve one full tick before the first live decision.
                    env._ticks = profile.decision_ms[0] // 20 - 1
                    env._data.time = env.timestamp_s
                    handle = env._model.geom("fork_handle").id
                    wrist = env._data.geom("human_wrist.L_collision").xpos
                    fork = env._data.joint("fork_free").qpos
                    fork[:3] = wrist - env._model.geom_pos[handle] + [0., offset_y, 0.]
                    wrench = np.zeros(6)
                    last_force = 0.

                    def measure_handle(model, data):
                        nonlocal last_force
                        last_force = 0.
                        for i, contact in enumerate(data.contact):
                            a, b = contact.geom
                            if (a == handle and b in env._own_geoms) or (b == handle and a in env._own_geoms):
                                mj.mj_contactForce(model, data, i, wrench)
                                last_force = max(last_force, wrench[0])

                    env._physics_listener = measure_handle
                    self.assertIsNone(env.wait_tick())
                    self.assertEqual(env._own_contact, band)
                    self.assertEqual(sum(last_force >= n for n in profile.contact_n),
                                     ("NONE", "TOUCH", "COMPRESSION").index(band))
                    forces[band] = last_force
                    ids = list(env._anatomy.ids.values())
                    pose = []

                    def capture(_model, data):
                        pose.append(np.column_stack((data.mocap_pos[ids], data.mocap_quat[ids])))

                    env._physics_listener = capture
                    for _ in range(50):
                        self.assertNotEqual(env.wait_tick(), "PHYSICS_FAULT")
                    self.assertEqual(env._human_document()["decisions"], [dict(
                        at_ms=profile.decision_ms[0], action=dict(primitive="HOLD_READY", parameter=.4), fallback=None)])
                    self.assertEqual(env._human_document()["reflexes"], [])
                    self.assertEqual(env._receiver.stage, "READY")
                    trace = np.stack(pose)
                    self.assertEqual(trace.shape[0], 1000)
                    if band != "NONE":
                        self.assertEqual(requests[band], requests["NONE"])
                        np.testing.assert_array_equal(trace, traces["NONE"])
                    traces[band] = trace
        if len(traces) == 3:
            loads = ", ".join(f"{band}={force:.6f} N" for band, force in forces.items())
            print(f"Live {contact_action.primitive}: {loads}. Zero trajectory deltas over 1000 substeps per condition.")
