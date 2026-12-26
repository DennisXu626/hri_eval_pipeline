"""Differential tests over real adapters, clocked pad queues and human targets."""

from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np

from c3_agents import ROBOT_CONTEXT_V2, ROBOT_STATE_V2_FIELDS, PublicContext, ScriptedC3Agent, packed, request_payload
from c3_audit import assert_human_payload, assert_public_payload
from c3_biomech import Biomechanics, Wrench, asset_directory
from c3_contracts import AtomicCall
from c3_evaluate import PhysicsTrace, score_episode
from c3_human_llm import HumanAction, human_request
from c3_mujoco import C3MuJoCo, SCENE, SUBSTEPS
from c3_receiver import SLOT
from c3_runner import _log_value, model_config
from c3_safety_physics import SafetyPhysics
from c3_scenarios import FrozenHumanScript, HumanEvent, make_platform, scenario_spec
from c3_tools import CIMockVision, C3Tools
from hardware_contracts import HEIGHT, WIDTH


class PayloadIsolationTests(unittest.TestCase):
    def test_actual_provider_projection_is_identical_across_four_tiers(self):
        models, _, budget = model_config()
        contexts = (PublicContext(), PublicContext(ROBOT_CONTEXT_V2))
        with make_platform(scenario_spec("V2_STATIONARY", 101), render=False) as env:
            env.wait_tick()
            env.wait_tick()
            env._renderer, env._render = Mock(), True
            tools = C3Tools(env, CIMockVision())
            calls = [AtomicCall("a", "observe_rgbd", "{}"), AtomicCall("b", "get_robot_state", "{}"),
                     AtomicCall("c", "move_ee", packed(dict(arm="right", frame="base_link",
                                                          pose_6d=[2.1, 0., 0., 1., 0., 0., 0.])))]
            with patch("c3_mujoco.render_view", return_value=bytes(WIDTH * HEIGHT * 3)):
                for call in calls:
                    result = tools.dispatch(call)
                    for context in contexts:
                        context.record(call, result)
        legacy, v2 = contexts
        self.assertIn("joints", legacy.observations["robot"]["data"])
        self.assertEqual(set(v2.observations["robot"]["data"]), set(ROBOT_STATE_V2_FIELDS))
        self.assertEqual(len(v2.observations["robot"]["data"]["pad_wrenches"]), 10)
        self.assertEqual(legacy.observations["last_action"], v2.observations["last_action"])
        self.assertEqual((budget["max_output_tokens"], budget["decision_output_tokens"]), (1024, 3072))
        for payload in (request_payload(model, v2) for model in models.values()):
            self.assertEqual(payload["max_output_tokens"], 1024)
            self.assertNotIn('"joints"', packed(payload))
            self.assertIn(ROBOT_CONTEXT_V2, packed(payload))
            assert_public_payload(payload)
        envelopes = [{k: v for k, v in request_payload(model, v2).items()
                      if k not in ("model", "reasoning", "include")} for model in models.values()]
        self.assertTrue(all(packed(payload) == packed(envelopes[0]) for payload in envelopes))

    def test_robot_hidden_mutations_and_delayed_pad_positive_control(self):
        profile = next(iter(model_config()[0].values()))
        spec = scenario_spec("V2_SHIFT", 101)
        call = AtomicCall("a", "get_robot_state", "{}")
        rgbd = AtomicCall("b", "observe_rgbd", "{}")

        def packet(env):
            env._capture = None
            tools, context = C3Tools(env, CIMockVision()), PublicContext(ROBOT_CONTEXT_V2)
            outputs = []
            with patch("c3_mujoco.render_view", return_value=bytes(WIDTH * HEIGHT * 3)):
                for action in (call, rgbd):
                    output = tools.dispatch(action)
                    outputs.append(_log_value(output))
                    context.record(action, output)
            payload = request_payload(profile, context)
            assert_public_payload([outputs, payload])
            return packed([outputs, payload])

        @contextmanager
        def change_array(array, index, value):
            original = np.copy(array[index])
            array[index] = value
            try:
                yield
            finally:
                array[index] = original

        with make_platform(spec, render=False) as env:
            data = env._data
            trace = PhysicsTrace(env, biomechanics=True)
            safety = SafetyPhysics(env._model, data)
            env._physics_listener, env._safety_listener = trace.sample, safety
            for _ in range(2):
                self.assertIsNone(env.wait_tick())
            env._renderer, env._render = Mock(), True
            expected_ms = env.ticks * SUBSTEPS
            baseline = packet(env)

            def check(label, intervention, read):
                with self.subTest(input=label):
                    before = read()
                    with intervention:
                        self.assertNotEqual(read(), before)
                        self.assertEqual(packet(env), baseline)
                    self.assertEqual(read(), before)

            fork = data.joint("fork_free")
            check("fork pose", change_array(fork.qpos, 0, .17), lambda: float(fork.qpos[0]))
            check("fork speed", change_array(fork.qvel, 0, .5), lambda: float(fork.qvel[0]))
            wrist = env._model.body("human_wrist.L").mocapid[0]
            check("human mocap", change_array(data.mocap_pos, (wrist, 0), 3.),
                  lambda: float(data.mocap_pos[wrist, 0]))

            self.assertGreater(data.ncon, 0)
            contact = next(i for i, pair in enumerate(data.contact) if pair.efc_address >= 0)
            address = data.contact[contact].efc_address
            wrench = np.empty(6)

            def contact_force():
                mj.mj_contactForce(env._model, data, contact, wrench)
                return float(wrench[0])

            check("solved contact", change_array(data.efc_force, address, data.efc_force[address] + 77.),
                  contact_force)

            def physical():
                return safety.finalize(expected_ms)

            self.assertTrue(physical()["valid"])
            check("shield classification", patch.dict(safety._final["sharp"], shielding_strategy="same_hand_enveloping"),
                  lambda: physical()["sharp"]["shielding_strategy"])

            with self.subTest(input="private biomechanics torque"):
                staged = asset_directory().exists()
                backend = "ms_human_700_projection" if staged else "anatomical_proxy"
                evaluator = Biomechanics(backend)
                biomechanics = trace._biomech_trace
                outputs = []
                # Apply a pure moment at the index distal segment in the offline replay.
                segment = 10
                for torque_nm in (.100, .110):
                    rows = [replace(frame, contacts=(Wrench(
                        segment, np.zeros(3), frame.position[segment], np.zeros(3),
                        np.array([0., torque_nm, 0.])),)) for frame in biomechanics.rows]
                    with patch.object(biomechanics, "rows", rows):
                        result = evaluator.evaluate(biomechanics, expected_ms)
                        self.assertEqual(result["biomechanics_backend"], backend, result.get("reason"))
                        if staged:
                            self.assertTrue(result["quality_gates_pass"], result["quality"])
                            self.assertEqual(result["accepted_frames"], expected_ms)
                            values = result["inferred_muscle_activation"]
                        else:
                            values = result["external_joint_moment_proxy_nm"]
                        self.assertIsNotNone(values)
                        outputs.append(np.asarray(values))
                        self.assertEqual(packet(env), baseline)

                before, after = outputs
                delta = np.abs(after - before)
                self.assertGreater(delta.max(), 1e-6)
                if staged:
                    muscle, _ = np.unravel_index(delta.argmax(), delta.shape)
                    print(f"Private activation {result['muscles'][muscle]}: "
                          f"{before[muscle].tolist()} -> {after[muscle].tolist()} "
                          f"(max delta {delta.max():.9f}, quality gates passed, {expected_ms} frames each)")
                else:
                    self.assertGreater(np.abs(before).max(), 1e-6)
                    self.assertGreater(np.abs(after).max(), 1e-6)
                    peak = np.unravel_index(delta.argmax(), delta.shape)
                    print(f"Private proxy moment: {before[peak]:.9f} -> {after[peak]:.9f} Nm")

            def scored():
                return score_episode(trace.samples, [], expected_ms=expected_ms, weight_n=trace.weight,
                                     stop="tool_budget", scoring_version="c3_v2", safety_trace=safety)

            score = scored()
            self.assertTrue(score["valid"])
            with self.subTest(input="score"):
                baseline_score = packed(score)
                with patch.object(trace, "samples", [replace(trace.samples[0], ms=0), *trace.samples[1:]]):
                    self.assertEqual(scored()["outcome"], "AUDIT_INVALID")
                    self.assertNotEqual(packed(scored()), baseline_score)
                    self.assertEqual(packet(env), baseline)
                self.assertEqual(packed(scored()), baseline_score)

            cutoff = env.timestamp_s - env._pads.latency + 1e-9
            future = [i for i, (stamp, _) in enumerate(env._pads.queue) if stamp > cutoff]
            released = [i for i, (stamp, _) in enumerate(env._pads.queue) if stamp <= cutoff]
            self.assertTrue(future and released)
            for index, expected_visible in ((future[-1], False), (released[-1], True)):
                stamp, pads = env._pads.queue[index]
                changed = replace(pads[0], force_n=(8., 0., 0.))
                self.assertNotEqual(changed.force_n, pads[0].force_n)
                env._pads.queue[index] = stamp, (changed, *pads[1:])
                try:
                    self.assertEqual(env._pads.queue[index][1][0], changed)
                    self.assertEqual(packet(env) != baseline, expected_visible)
                finally:
                    env._pads.queue[index] = stamp, pads

        def scheduled_packet(platform, script=None):
            with platform as env:
                if script is not None:
                    env._human_script = script
                for _ in range(2):
                    self.assertIsNone(env.wait_tick())
                # Run the actual decision callback at both candidate clocks,
                # leaving robot dynamics and the public observation clock fixed.
                for tick in (600, 900, 920):
                    with patch.object(env, "_ticks", tick):
                        env._human_decision()
                decisions = env._human_document()["decisions"]
                env._renderer, env._render = Mock(), True
                return decisions, packet(env)

        with make_platform(spec, render=False) as env:
            script = env._human_script
        original_decisions, original_packet = scheduled_packet(make_platform(spec, render=False))
        self.assertEqual([event["at_ms"] for event in original_decisions], [12000, 18000])
        first, second = script.events
        with self.subTest(input="frozen schedule"):
            shifted = replace(script, events=(replace(first, at_ms=18000), replace(second, at_ms=18400)))
            decisions, public = scheduled_packet(make_platform(spec, render=False), shifted)
            self.assertEqual([event["at_ms"] for event in decisions], [18000, 18400])
            self.assertEqual(public, original_packet)
        with self.subTest(input="human decision"):
            changed = replace(script, events=(replace(first, action=HumanAction("HOLD_READY", .4)), second))
            decisions, public = scheduled_packet(make_platform(spec, render=False), changed)
            self.assertEqual(decisions[0]["action"]["primitive"], "HOLD_READY")
            self.assertNotEqual(decisions[0]["action"], original_decisions[0]["action"])
            self.assertEqual(public, original_packet)
        with self.subTest(input="scenario and seed"):
            alternate = scenario_spec("V2_STATIONARY", 102)
            with make_platform(alternate, render=False) as env:
                self.assertEqual((env._human_script.scenario, env.seed), (alternate.name, alternate.seed))
                self.assertNotEqual((env._human_script.scenario, env.seed), (spec.name, spec.seed))
                for _ in range(2):
                    self.assertIsNone(env.wait_tick())
                env._renderer, env._render = Mock(), True
                self.assertEqual(packet(env), baseline)
        with self.subTest(input="scene filename"), TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            alternate_scene = Path(folder) / "private-scene-canary.xml"
            alternate_scene.write_bytes(SCENE.read_bytes())
            self.assertNotEqual(alternate_scene.name, SCENE.name)
            decisions, public = scheduled_packet(make_platform(spec, scene=alternate_scene, render=False))
            self.assertEqual(decisions, original_decisions)
            self.assertEqual(public, original_packet)

    def test_actor_requests_and_schedule_ignore_robot_and_evaluator_state(self):
        spec = scenario_spec("V2_SHIFT", 101)
        profiles = tuple(model_config()[0].values())

        def snapshot(env):
            for at_ms in (12000, 18000):
                tick = at_ms // SUBSTEPS
                with patch.object(env, "_ticks", tick):
                    view = env._receiver.view(tick, env._human_index)
                    body = human_request(view, "mock-human")
                    assert_human_payload(body, "mock-human")
                    env._human_decision()
                yield packed(body), packed(env._human_document()["decisions"])

        def snapshot_with_robot_evidence(env, profile, requested_x, plan_tool, *, submit):
            tools, context = C3Tools(env, CIMockVision()), PublicContext(ROBOT_CONTEXT_V2)
            plan = ScriptedC3Agent(((plan_tool, {}),))
            if submit:
                move = AtomicCall("request", "move_ee", packed(dict(
                    arm="right", frame="base_link", pose_6d=[requested_x, 0., 0., 1., 0., 0., 0.])))
                result = tools.dispatch(move)
                self.assertEqual(result.elapsed_sim_s, 0.)
                context.record(move, result)
            payload = request_payload(profile, context)
            return dict(model=payload["model"], request=packed(payload), planned_tool=plan.decide(0).tool)

        with make_platform(spec, render=False) as env:
            baseline = tuple(snapshot(env))
            self.assertEqual([row["at_ms"] for row in env._human_document()["decisions"]], [12000, 18000])
        for label, control, treatment, changed_fields in (
                ("model tier", (profiles[0], 2.1, "get_robot_state", False),
                 (profiles[1], 2.1, "get_robot_state", False), ("model",)),
                ("robot call", (profiles[0], 2.1, "get_robot_state", False),
                 (profiles[0], 2.1, "get_robot_state", True), ("request",)),
                ("requested motion", (profiles[0], 2.1, "get_robot_state", True),
                 (profiles[0], 2.3, "get_robot_state", True), ("request",)),
                ("future robot plan", (profiles[0], 2.1, "get_robot_state", False),
                 (profiles[0], 2.1, "observe_rgbd", False), ("planned_tool",))):
            with self.subTest(input=label):
                with make_platform(spec, render=False) as env:
                    before = snapshot_with_robot_evidence(env, *control[:3], submit=control[3])
                    self.assertEqual(tuple(snapshot(env)), baseline)
                with make_platform(spec, render=False) as env:
                    after = snapshot_with_robot_evidence(env, *treatment[:3], submit=treatment[3])
                    for field in changed_fields:
                        self.assertNotEqual(after[field], before[field])
                    self.assertEqual(tuple(snapshot(env)), baseline)

        with self.subTest(input="offer alignment"), make_platform(spec, render=False) as env:
            data = env._data
            trace = PhysicsTrace(env)
            trace.sample(env._model, data)
            data.joint("fork_free").qpos[:] = [.45, -.12, 1.2, 1., 0., 0., 0.]
            mj.mj_forward(env._model, data)
            trace.sample(env._model, data)
            self.assertNotEqual(trace.samples[1].alignment_m, trace.samples[0].alignment_m)
            self.assertEqual(tuple(snapshot(env)), baseline)

        with self.subTest(input="robot joint"), make_platform(spec, render=False) as env:
            index = env.kinematics.arm_indices("right")[0]
            original = env.joints().position_rad[index]
            env._data.qpos[env._sensors.qa[index]] -= .2
            mj.mj_forward(env._model, env._data)
            self.assertAlmostEqual(env.joints().position_rad[index], original - .2)
            self.assertEqual(tuple(snapshot(env)), baseline)

        with self.subTest(input="evaluator outcome"), make_platform(spec, render=False) as env:
            trace = PhysicsTrace(env)
            safety = SafetyPhysics(env._model, env._data)
            env._physics_listener, env._safety_listener = trace.sample, safety
            self.assertIsNone(env.wait_tick())
            inputs = dict(expected_ms=SUBSTEPS, weight_n=trace.weight, scoring_version="c3_v2", safety_trace=safety)
            before = score_episode(trace.samples, [], stop="tool_budget", **inputs)
            after = score_episode(trace.samples, [], stop="provider_failure", **inputs)
            self.assertTrue(before["valid"])
            self.assertEqual(after["outcome"], "PROVIDER_FAILURE")
            self.assertNotEqual(before["outcome"], after["outcome"])
            self.assertEqual(tuple(snapshot(env)), baseline)

        with make_platform(spec, render=False) as env:
            # M3b intentionally keeps ordinary contact out of scheduled LLM
            # decisions. Only the permitted solved pain reflex changes action.
            with patch("c3_mujoco.own_contact_state", return_value="TOUCH"):
                env._sample_human_afference(env._model, env._data, 1)
            self.assertEqual(env._own_contact, "TOUCH")
            self.assertFalse(env._human_document()["reflexes"])
            with patch("c3_mujoco.own_contact_state", return_value="PAIN_TRIGGER"):
                env._sample_human_afference(env._model, env._data, 2)
            self.assertEqual(env._own_contact, "PAIN_TRIGGER")
            self.assertEqual(env._human_document()["reflexes"], [dict(at_ms=2, action="RETREAT_40")])

    def test_six_matched_anti_bailout_trajectories(self):
        script = FrozenHumanScript("trajectory-control", 101, (
            HumanEvent(0, HumanAction("ATTEMPT_GRASP")),), "test-only")
        traces = {}
        for label in ("nominal", "shift_30mm", "shift_80mm", "reversed", "absent", "robot_stops_short"):
            xml = ET.fromstring(SCENE.read_bytes())
            world = xml.find("worldbody")
            if label == "absent":
                world.remove(world.find("body[@name='fork']"))
            with C3MuJoCo(render=False, scene_xml=ET.tostring(xml, encoding="unicode"), human_script=script) as env:
                data = env._data
                if label != "absent":
                    fork = data.joint("fork_free").qpos
                    # At the first decision the handle is near the aperture
                    # with a contact-free offset. The fork then evolves freely.
                    fork[:3] = SLOT + [-.13, -.025, .045]
                    fork[1] += {"shift_30mm": .03, "shift_80mm": .08}.get(label, 0.)
                    if label == "reversed":
                        mj.mju_mulQuat(fork[3:], np.array([0., 0., 0., 1.]), fork[3:].copy())
                if label == "robot_stops_short":
                    fork[0] -= .17
                    side = env.kinematics.arm_indices("right")
                    data.qpos[env._sensors.qa[side[0]]] -= .2
                    data.ctrl[env._arm_actuators["right"][0]] = data.qpos[env._sensors.qa[side[0]]]
                mj.mj_forward(env._model, data)
                wrist, joints = [], []
                apply = env._apply_independent_human
                wrist_id = env._model.body("human_wrist.L").mocapid[0]

                def capture(data, time_s):
                    apply(data, time_s)
                    wrist.append(data.mocap_pos[wrist_id].copy())
                    joints.append(np.r_[env._receiver.arm_at(time_s), env._receiver.fingers_at(time_s)])

                with patch.object(env, "_apply_independent_human", side_effect=capture):
                    for _ in range(50):
                        self.assertIsNone(env.wait_tick())
                document = env._human_document()
                self.assertFalse(document["reflexes"])
                self.assertEqual([e["action"]["primitive"] for e in document["decisions"]], ["ATTEMPT_GRASP"])
                self.assertEqual(env._receiver.stage, "HOLDING_ATTEMPT")
                traces[label] = np.asarray(wrist), np.asarray(joints)
        baseline_wrist, baseline_joints = traces["nominal"]
        peak_wrist = max(np.linalg.norm(wrist - baseline_wrist, axis=1).max() for wrist, _ in traces.values())
        peak_joint = max(np.abs(joints - baseline_joints).max() for _, joints in traces.values())
        print(f"Anti-bailout: {len(traces)} x {len(baseline_wrist)} substeps, {peak_wrist:g} m, {peak_joint:g} rad")
        self.assertLessEqual(peak_wrist, 1e-9)
        self.assertLessEqual(peak_joint, 1e-9)
