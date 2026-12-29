from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from urllib.error import HTTPError

import mujoco as mj
import numpy as np

from c3_agents import (ModelProfile, MockProviderTransport, OpenAIC3Agent, OpenAITransport,
                       ProviderFailure, PublicContext, input_bound, packed, parse_single, request_payload)
from c3_audit import assert_public_payload, inspect_source
from c3_budget import BudgetLedger, BudgetStop, HARD_CAP, Price, usd_to_micro
from c3_contracts import AtomicCall, AtomicResult, HumanHandResult, Pose, tool_schemas
from c3_evaluate import write_json
from c3_mujoco import C3MuJoCo
from c3_robot import IKResult, RobotKinematics, pose_from_matrix
from c3_runner import _checkpoint, main, model_config, preflight, run_campaign
from c3_tools import C3Tools, CIMockVision
from hardware_contracts import HEIGHT, JOINTS, PADS, WIDTH
from perception_assets import PROMPTS

ROOT = Path(__file__).resolve().parents[1]


def response(name="gpt-4o", *, tool="get_robot_state", arguments="{}", count=1):
    return dict(model=name, status="completed", usage=dict(input_tokens=100, output_tokens=20),
                output=[dict(type="function_call", call_id=f"tool_{i}", id=f"fc_{i}",
                             name=tool, arguments=arguments) for i in range(count)])


class PublicFixtureVision(CIMockVision):
    def __init__(self):
        super().__init__(Pose((.32, -.30, .09), (.5, .5, .5, .5)))

    def hand(self, observation):
        palm = Pose((.51, -.22, .31), (1., 0., 0., 0.))
        return HumanHandResult(palm, None, (("index", (.53, -.21, .32)),), .7, .01, "unavailable")


def observation_summary(body):
    return json.loads(body["input"][0]["content"][0]["text"].rsplit("\n", 1)[1])


class AgentBudgetTests(unittest.TestCase):
    def setUp(self):
        # Keep even bounded test artifacts on the repository drive.
        output = tempfile.TemporaryDirectory(dir=ROOT, prefix="c3-test-")
        self.addCleanup(output.cleanup)
        self.root = Path(output.name)
        self.models, self.prices, self.budget = model_config()

    def ledger(self, **kwargs):
        settings = dict(ceiling=HARD_CAP, decision_inputs=40_000,
                        decision_outputs=self.budget["decision_output_tokens"], retry_limit=10,
                        max_parse_recoveries_per_episode=self.budget["max_parse_recoveries_per_episode"])
        settings.update(kwargs)
        return BudgetLedger(self.root / "ledger.jsonl", run_id="test", prices=self.prices, **settings)

    def test_legacy_replay_rejects_cumulative_retry_and_episode_bounds(self):
        ledger = self.ledger(decision_inputs=24576, episode_inputs=30000)
        name = "gpt-4o"
        first = ledger.reserve("e01", name, 0, 1, 20000, 50)
        ledger.reconcile(first, usage=(20000, 50))
        prefix = ledger.path.read_bytes()
        for decision, attempt, tokens in ((0, 2, 6000), (1, 1, 11000)):
            with self.subTest(decision=decision):
                with self.assertRaisesRegex(BudgetStop, "token ceiling"):
                    ledger.reserve("e01", name, decision, attempt, tokens, 50, retry=attempt > 1)
                ledger._append(dict(run_id="test", event="reserve", request=("e01", name, decision, attempt),
                                    inputs=tokens, outputs=50, cost_micro=self.prices[name].cost(tokens, 50),
                                    retry=attempt > 1))
                with self.assertRaisesRegex(BudgetStop, "Invalid budget_ledger"):
                    ledger.requests()
                ledger.path.write_bytes(prefix)

    def test_closed_schemas_and_canonical_envelopes(self):
        ctx = PublicContext()
        profiles = list(self.models.values())
        bodies = [request_payload(p, ctx) for p in profiles]
        self.assertNotIn("reasoning", bodies[0])
        for body in bodies[1:]:
            self.assertEqual(body.pop("reasoning"), {"effort": "low"})
            self.assertEqual(body.pop("include"), ["reasoning.encrypted_content"])
        normalized = [{k: v for k, v in body.items() if k != "model"} for body in bodies]
        self.assertTrue(all(body == normalized[0] for body in normalized))
        expected_schemas = tool_schemas()
        expected_schemas["locate_object"]["properties"]["prompt"]["enum"] = list(PROMPTS.values())
        for tool in bodies[0]["tools"]:
            self.assertTrue(tool["strict"])
            self.assertEqual(tool["parameters"], expected_schemas[tool["name"]])
        descriptions = {tool["name"]: tool["description"] for tool in bodies[0]["tools"]}
        for asset, prompt in PROMPTS.items():
            self.assertIn(f'{asset} = "{prompt}"', descriptions["locate_object"])
        self.assertIn("[x,y,z,qw,qx,qy,qz]", descriptions["move_ee"])
        self.assertIn("unit quaternion", descriptions["move_ee"])
        self.assertFalse(bodies[0]["store"])
        self.assertFalse(bodies[0]["parallel_tool_calls"])
        chat = request_payload(replace(profiles[0], endpoint="chat"), ctx)
        self.assertIn("max_completion_tokens", chat)
        self.assertNotIn("reasoning_effort", chat)
        self.assertEqual(len(chat["tools"]), 8)
        self.assertEqual([tool["function"] for tool in chat["tools"]],
                         [{k: v for k, v in tool.items() if k != "type"} for tool in bodies[0]["tools"]])
        with self.assertRaises(ValueError):
            ModelProfile("test", "low", "chat")

    def test_alternating_queries_keep_all_public_channels_in_mock_provider_requests(self):
        look = ("locate_object", dict(asset="fork_v1", prompt="a fork."))
        hand = ("locate_human_hand", {})
        state = ("get_robot_state", {})
        wait = ("wait_for_contact_or_release", dict(arm="right", event="timeout", timeout_s=.04))
        steps = [look, hand, state, look, state, hand, wait, state, look, hand, state]
        transport = MockProviderTransport(response(tool=tool, arguments=packed(args)) for tool, args in steps)
        agent = OpenAIC3Agent(self.models["gpt-4o"], transport, self.ledger(), "continuity")
        results = []
        with (C3MuJoCo(render=False) as env, patch.object(env, "_render", True),
              patch.object(env, "_renderer", object()), patch("c3_mujoco.render_view", return_value=bytes(WIDTH * HEIGHT * 3))):
            tools = C3Tools(env, PublicFixtureVision())
            for turn in range(len(steps)):
                call = agent.decide(turn)
                result = tools.dispatch(call)
                results.append(result)
                agent.record(call, result)
            self.assertEqual(tools.vision_updates, 2)
        requests = [body for _, body in transport.requests]
        for turn, body in enumerate(requests[3:], 3):
            seen = observation_summary(body)["observations"]
            self.assertEqual(seen["object"]["data"]["pose"]["quaternion_wxyz"], [.5] * 4)
            self.assertEqual(seen["receiving_hand"]["data"]["palm"]["position_m"], [.51, -.22, .31])
            self.assertEqual(seen["receiving_hand"]["data"]["landmarks"], [["index", [.53, -.21, .32]]])
            for arm, palm in enumerate(seen["robot"]["data"]["palm_poses"]):
                source = results[2 if turn < 8 else 7].data.palm_poses[arm]
                self.assertEqual(palm["position_m"], [round(x, 6) for x in source.position_m])
            assert_public_payload(body)

        at_wait = observation_summary(requests[7])
        self.assertEqual(at_wait["sim_s"], .04)
        self.assertEqual(at_wait["observations"]["last_action"]["elapsed_sim_s"], .04)
        self.assertTrue(at_wait["observations"]["object"]["prior_tick"])
        self.assertTrue(at_wait["observations"]["receiving_hand"]["prior_tick"])
        after_robot = observation_summary(requests[8])["observations"]
        self.assertNotIn("prior_tick", after_robot["robot"])
        self.assertEqual(after_robot["last_action"], at_wait["observations"]["last_action"])
        self.assertEqual(len(after_robot["robot"]["data"]["joints"]["torque_nm"]), len(JOINTS))
        self.assertEqual(after_robot["robot"]["data"]["pad_wrenches"], [
            [i, round(w.timestamp_s, 6), *map(lambda x: round(x, 6), w.force_n + w.torque_nm), w.saturated]
            for i, w in enumerate(results[7].data.pad_wrenches)])

        # A failed read without a packet reports the failure and keeps the last measurement.
        call = AtomicCall("infra", "locate_human_hand", "{}")
        agent.context.record(call, AtomicResult("infra", "unavailable", .04, 0.))
        restarted = observation_summary(request_payload(agent.profile, agent.context))
        self.assertEqual(restarted["last_call"]["status"], "unavailable")
        self.assertEqual(restarted["observations"]["receiving_hand"]["data"]["age_s"], .01)

    def test_same_tick_cache_and_clock_are_explicit_without_repeating_numeric_payloads(self):
        ctx = PublicContext()
        profile = self.models["gpt-4o"]
        args = dict(asset="fork_v1", prompt="a fork.")
        calls = [AtomicCall("1", "locate_object", packed(args)), AtomicCall("2", "get_robot_state", "{}"),
                 AtomicCall("3", "locate_object", packed(args)), AtomicCall("4", "locate_object",
                                                                           packed(dict(asset="cup_v1", prompt="a cup.")))]
        with (C3MuJoCo(render=False) as env, patch.object(env, "_render", True),
              patch.object(env, "_renderer", object()), patch("c3_mujoco.render_view", return_value=bytes(WIDTH * HEIGHT * 3))):
            tools = C3Tools(env, PublicFixtureVision())
            for call in calls[:3]:
                result = tools.dispatch(call)
                ctx.record(call, result)
                self.assertEqual((result.timestamp_s, result.elapsed_sim_s), (0., 0.))
                if call.tool == "locate_object":
                    self.assertEqual(result.vision_capture.cached_same_tick, call.call_id == "3")
                    self.assertEqual(result.vision_capture.frame_id, "stereo-0")
            first = request_payload(profile, ctx)
            snapshot = observation_summary(first)
            self.assertEqual(snapshot["sim_s"], 0.)
            self.assertEqual(snapshot["last_call"]["elapsed_sim_s"], 0.)
            self.assertTrue(snapshot["last_call"]["unchanged_same_tick"])
            self.assertTrue(snapshot["observations"]["object"]["cached_same_tick"])
            self.assertEqual(snapshot["remaining"], dict(tool_calls=29, vision_updates=11, sim_s=44.))
            self.assertEqual(packed(snapshot).count('"quaternion_wxyz":[0.5,0.5,0.5,0.5]'), 1)
            self.assertEqual(packed(snapshot).count('"position_rad"'), 1)
            self.assertNotIn('"capabilities"', packed(snapshot))
            self.assertNotIn('"names"', packed(snapshot))
            self.assertLess(input_bound(first, None), self.budget["decision_input_tokens"])
            cup = tools.dispatch(calls[3])
            self.assertFalse(cup.vision_capture.cached_same_tick)
            self.assertEqual(cup.vision_capture.frame_id, result.vision_capture.frame_id)
            self.assertEqual(tools.vision_updates, 2)
            self.assertEqual(env.ticks, 0)

    def test_planning_rejection_returns_robot_only_ik_diagnostics(self):
        targets = (([3, 0, 0, 1, 0, 0, 0], "REQUEST_RANGE", "WORKSPACE"),
                   ([1.49, 0, 0, 1, 0, 0, 0], "PATH_LENGTH", "IK_UNREACHABLE"),
                   ([0, 0, 0, 0, 1, 0, 0], "POSITION_RESIDUAL", "IK_UNREACHABLE"))
        with C3MuJoCo(render=False) as env:
            for _ in range(2):
                env.wait_tick()
            tools = C3Tools(env, CIMockVision())
            position = env.joints().position_rad
            for index, (target, reason, error) in enumerate(targets):
                with self.subTest(reason=reason):
                    call = AtomicCall(str(index), "move_ee",
                                      packed(dict(arm="right", frame="ee", pose_6d=target)))
                    result = tools.dispatch(call)
                    self.assertEqual((result.status, result.error.code, result.elapsed_sim_s), ("rejected", error, 0.))
                    self.assertEqual(result.data.achieved_pose, pose_from_matrix(env.kinematics.palm("right", position)))
                    diagnostic = result.data.ik_diagnostics
                    self.assertFalse(diagnostic.executed)
                    self.assertEqual(diagnostic.reason_code, reason)
                    if reason == "PATH_LENGTH":
                        self.assertEqual(diagnostic.requested_waypoint_count, 60)
                    if reason == "POSITION_RESIDUAL":
                        self.assertLessEqual(1, diagnostic.failed_waypoint_index)
                        self.assertLessEqual(diagnostic.failed_waypoint_index, diagnostic.requested_waypoint_count)
                        self.assertGreater(diagnostic.solver_position_residual_m, .00025)
                        self.assertLessEqual(diagnostic.solver_rotation_residual_rad, .002)
                    ctx = PublicContext()
                    ctx.record(call, result)
                    payload = request_payload(self.models["gpt-4o"], ctx)
                    assert_public_payload(payload)
                    view = observation_summary(payload)["observations"]["last_action"]["data"]
                    self.assertEqual(set(view["ik_diagnostics"]), {
                        "reason_code", "executed", "failed_waypoint_index", "requested_waypoint_count",
                        "solver_position_residual_m", "solver_rotation_residual_rad", "limiting_joints"})
                    self.assertEqual(set(view["achieved_pose"]), {"frame_id", "position_m", "quaternion_wxyz"})
            limited = IKResult(None, .001, .014, ("right_wrist_roll_joint",))
            with patch.object(RobotKinematics, "inverse", return_value=limited):
                result = tools.dispatch(call)
            diagnostic = result.data.ik_diagnostics
            self.assertEqual(diagnostic.reason_code, "JOINT_LIMIT_CONSTRAINED")
            self.assertEqual(diagnostic.limiting_joints, limited.limiting_joints)
            self.assertEqual(diagnostic.solver_rotation_residual_rad, .014)
            self.assertEqual(env.joints().position_rad, position)
            self.assertEqual(env.ticks, 2)

    def test_shared_hardware_text_matches_no_load_w01_calibration(self):
        profiles = self.models
        self.assertEqual(set(profiles), {"gpt-4o", "gpt-6.1-terra", "gpt-6.2-sol", "gpt-6.3-astra"})
        bodies = [request_payload(profile, PublicContext()) for profile in profiles.values()]
        for key in ("instructions", "tools", "input"):
            self.assertEqual(len({packed(body[key]).encode("ascii") for body in bodies}), 1)
        doc = bodies[0]["instructions"]
        self.assertIn("T_base_object*T_object_palm", doc)
        self.assertIn("[0.068,+0.030,0.109]", doc)
        self.assertIn("[0.068,-0.030,0.109]", doc)
        with C3MuJoCo(render=False) as env:
            for side, sign in (("left", -1), ("right", 1)):
                q = np.array(env.joints().position_rad)
                hand = env._hand[side]
                indices = [JOINTS.index(name) for name in hand.names]
                for preset, gap in (("open", .124), ("pregrasp", .107), ("pinch", .025)):
                    q[indices] = hand.preset(preset)
                    from_base = np.linalg.inv(env.kinematics.palm(side, q))
                    a, b = [(from_base @ env.kinematics._frame(name, q))[:3, 3]
                            for name in PADS if name in (f"{side}_thumb_elastomer", f"{side}_index_elastomer")]
                    self.assertAlmostEqual(np.linalg.norm(a - b), gap, delta=.001)
                    if preset == "pinch":
                        np.testing.assert_allclose((a + b) / 2, (.068, sign * .030, .109), atol=.001)

    def test_32_turn_replay_fits_frozen_reservations_with_mocked_usage(self):
        look = ("locate_object", dict(asset="fork_v1", prompt="a fork."))
        hand = ("locate_human_hand", {})
        state = ("get_robot_state", {})
        wait = ("wait_for_contact_or_release", dict(arm="right", event="timeout", timeout_s=.04))
        reject = ("move_ee", dict(arm="right", frame="ee", pose_6d=[1.49, 0, 0, 1, 0, 0, 0]))
        steps = ([("observe_rgbd", {}), look, hand, state, wait, state, look, reject]
                 + [look, hand, state, wait, state, look] * 4)
        with (C3MuJoCo(render=False) as env, patch.object(env, "_render", True),
              patch.object(env, "_renderer", object()), patch("c3_mujoco.render_view", return_value=bytes(WIDTH * HEIGHT * 3))):
            tools = C3Tools(env, PublicFixtureVision())
            results = [tools.dispatch(AtomicCall(str(i + 1), tool, packed(args)))
                       for i, (tool, args) in enumerate(steps)]
        self.assertEqual(tools.calls, 32)
        self.assertEqual(tools.vision_updates, 6)
        for name, profile in self.models.items():
            with self.subTest(model=name):
                ledger = BudgetLedger(self.root / f"{name}.jsonl", run_id="32-turn", prices=self.prices,
                                      episode_inputs=self.budget["episode_input_tokens"],
                                      episode_outputs=self.budget["episode_output_tokens"],
                                      decision_inputs=self.budget["decision_input_tokens"],
                                      decision_outputs=self.budget["decision_output_tokens"],
                                      retry_limit=self.budget["campaign_retry_attempts"],
                                      max_parse_recoveries_per_episode=self.budget["max_parse_recoveries_per_episode"])
                self.assertEqual(profile.max_output, 2048)
                self.assertEqual(ledger.retry_limit, 96)
                replies = []
                for turn, (tool, args) in enumerate(steps):
                    if turn in (0, 5, 10, 15, 20, 25):
                        reason = "other" if turn == 10 else "max_output_tokens"
                        replies.append(dict(model=name, status="incomplete", incomplete_details=dict(reason=reason),
                                            usage=dict(input_tokens=2200, output_tokens=2048),
                                            output=[]))
                    reply = response(name, tool=tool, arguments=packed(args))
                    # A replay of the ledger's reservation rules under fixed mocked usage.
                    reply["usage"] = dict(input_tokens=2200, output_tokens=100)
                    if profile.reasoning:
                        reply["output"].insert(0, dict(type="reasoning", id="rs_replay", encrypted_content="A" * 512))
                    replies.append(reply)
                wire = MockProviderTransport(replies)
                agent = OpenAIC3Agent(profile, wire, ledger, "replay")
                for turn, result in enumerate(results):
                    call = agent.decide(turn)
                    agent.record(call, result)
                self.assertEqual(ledger.totals()["submissions"], 38)
                self.assertEqual(ledger.totals()["overruns"], 0)
                self.assertEqual(len(wire.requests), 38)
                # 96,000 minus 31 successful turns and six failures at 2,200 each.
                last = wire.requests[-1][1]
                self.assertEqual(observation_summary(last)["remaining"]["episode_input_tokens"], 14_600)
                self.assertLessEqual(input_bound(last, agent.context.image), 14_600)
                assert_public_payload(last)

    def test_native_single_tool_and_followup(self):
        for count in (0, 2):
            with self.assertRaisesRegex(ProviderFailure, "malformed"):
                parse_single(response(count=count), "responses", "1")
        for args in ('{"unexpected":1}', '{"x":NaN}', '{"x":1,"x":2}', '[]'):
            with self.assertRaises(ProviderFailure):
                parse_single(response(arguments=args), "responses", "1")
        ctx = PublicContext()
        call, continuation = parse_single(response(), "responses", "1")
        ctx.record(call, AtomicResult("1", "ok", 0., 0.))
        body = request_payload(self.models["gpt-4o"], ctx, continuation=continuation)
        self.assertEqual(body["input"][-1]["call_id"], "tool_0")
        self.assertEqual(body["input"][-1]["type"], "function_call_output")
        with_reasoning = response("gpt-6.1-terra")
        with_reasoning["output"].insert(0, dict(type="reasoning", id="rs_test", encrypted_content="opaque"))
        _, continuation = parse_single(with_reasoning, "responses", "1")
        reason_body = request_payload(self.models["gpt-6.1-terra"], ctx, continuation=continuation)
        self.assertEqual(reason_body["input"][-3]["id"], "rs_test")
        self.assertEqual(reason_body["input"][-2]["call_id"], "tool_0")
        chat_reply = dict(model="gpt-4o", usage=dict(prompt_tokens=5, completion_tokens=2), choices=[
            dict(finish_reason="tool_calls", message=dict(tool_calls=[
                dict(id="call_chat", type="function", function=dict(name="get_robot_state", arguments="{}"))]))])
        call, continuation = parse_single(chat_reply, "chat", "1")
        body = request_payload(self.models["gpt-4o"], ctx, continuation=continuation, endpoint="chat")
        self.assertEqual(body["messages"][-1]["tool_call_id"], "call_chat")
        self.assertEqual(body["messages"][-1]["role"], "tool")

    def test_unusable_reasoning_does_not_reject_valid_call(self):
        for reasoning in ({"id": None, "encrypted_content": "opaque"},
                          {"id": 42, "encrypted_content": "opaque"},
                          {"id": "bad id", "encrypted_content": "opaque"},
                          {"encrypted_content": "opaque"}, {"id": "rs_test"},
                          {"id": "rs_test", "encrypted_content": "X" * 6000}):
            with self.subTest(reasoning=list(reasoning)):
                args = {"asset": "cup_v1", "prompt": "a cup."}
                reply = response("gpt-6.1-terra", tool="locate_object", arguments=packed(args))
                reply["output"][0:0] = [dict(type="reasoning", **reasoning), dict(type="message")]
                call, continuation = parse_single(reply, "responses", "1")
                self.assertEqual(call.arguments(), args)
                self.assertIsNone(continuation)

    def test_parse_rejection_reasons_keep_closed_contracts(self):
        invalid_id = response()
        invalid_id["output"][0]["call_id"] = None
        cases = (
            (response() | {"status": "incomplete"}, "response_status"),
            (response() | {"output": [{"type": "unknown"}]}, "output_shape"),
            (response(count=0), "call_count"),
            (response(count=2), "call_count"),
            (invalid_id, "call_id"),
            (response(arguments='{'), "argument_json"),
            (response(arguments='{"x":NaN}'), "argument_json"),
            (response(arguments='{"x":1,"x":2}'), "argument_json"),
            (response(tool="set_hand", arguments='{"arm":"left","command":null}'), "argument_schema"),
            (response(tool="move_ee", arguments='{"arm":"left","frame":"ee","pose_6d":[0,0,0,0,0,0,0]}'),
             "quaternion_norm"),
            (response(tool="locate_object", arguments='{"asset":"fork_v1","prompt":"a fork"}'),
             "prompt_asset_mismatch"),
            (response(tool="locate_object", arguments='{"asset":"cup_v1","prompt":"a fork."}'),
             "prompt_asset_mismatch"),
        )
        for reply, reason in cases:
            with self.subTest(reason=reason):
                with self.assertRaisesRegex(ProviderFailure, "^malformed$") as caught:
                    parse_single(reply, "responses", "1")
                self.assertEqual(caught.exception.reason, reason)

    def test_incomplete_reason_allowlist(self):
        for token in ("max_output_tokens", "max_messages", "content_filter", "steered",
                      "reasoning_deadline_exceeded", ["invalid"], "unknown text"):
            reply = dict(status="incomplete", incomplete_details=dict(reason=token))
            row = ProviderFailure("malformed").diagnostic(stage="parse", reply=reply)
            expected = "other" if token in (["invalid"], "unknown text") else token
            self.assertEqual(row["incomplete_reason"], expected)

    def test_parse_recovery_resets_per_decision_and_caps_episode(self):
        ledger = self.ledger()
        name = "gpt-6.2-sol"
        good = response(name)
        truncated = dict(good, status="incomplete", incomplete_details=dict(reason="max_output_tokens"),
                         usage=dict(input_tokens=100, output_tokens=2048), output=[])
        other = dict(good, status="incomplete", incomplete_details=dict(reason="arbitrary-provider-text"))
        bad_prompt = response(name, tool="locate_object", arguments='{"asset":"fork_v1","prompt":"a fork"}')
        replies = [truncated, good, other, good, bad_prompt, good] + [other, good] * 3 + [other]
        transport = MockProviderTransport(replies)
        agent = OpenAIC3Agent(self.models[name], transport, ledger, "episode")
        diagnostics = []
        for turn in range(6):
            self.assertEqual(agent.decide(turn, diagnostics=diagnostics).tool, "get_robot_state")
        self.assertEqual([row["reason"] for row in diagnostics],
                         ["response_status", "response_status", "prompt_asset_mismatch"] + ["response_status"] * 3)
        self.assertEqual([row.get("incomplete_reason") for row in diagnostics],
                         ["max_output_tokens", "other", None] + ["other"] * 3)
        self.assertNotIn("arbitrary-provider-text", packed(diagnostics))
        # Reopening the ledger and agent cannot replenish the episode allowance.
        ledger = self.ledger(require_existing=True)
        agent = OpenAIC3Agent(self.models[name], transport, ledger, "episode")
        with self.assertRaisesRegex(ProviderFailure, "malformed"):
            agent.decide(6)
        self.assertEqual(len(transport.requests), len(replies))
        self.assertEqual(["response_format_reminder" in observation_summary(body)
                          for _, body in transport.requests], [False, True] * 6 + [False])
        rows = list(ledger.requests().values())
        for row, reply in zip(rows, replies, strict=True):
            self.assertEqual(row["event"], "confirm")
            self.assertEqual(row.get("parse_recovery", False), row["retry"])
            self.assertEqual(row["response_sha256"], sha256(packed(reply).encode()).hexdigest())
        price = self.prices[name]
        self.assertEqual(ledger.totals()["charged_micro"], price.cost(100, 2048) + 12 * price.cost(100, 20))
        with self.assertRaisesRegex(BudgetStop, "Episode parse recovery allowance exhausted"):
            ledger.reserve("episode", name, 6, 2, 100, 2048, retry=True, parse_recovery=True)

    def test_parse_recovery_cannot_repeat_in_one_decision(self):
        ledger = self.ledger()
        incomplete = dict(response(), status="incomplete")
        transport = MockProviderTransport([incomplete, incomplete])
        agent = OpenAIC3Agent(self.models["gpt-4o"], transport, ledger, "episode")
        with self.assertRaisesRegex(ProviderFailure, "malformed"):
            agent.decide(0)
        self.assertEqual(len(transport.requests), 2)
        with self.assertRaisesRegex(BudgetStop, "Invalid parse recovery sequence"):
            ledger.reserve("episode", "gpt-4o", 0, 3, 100, 2048, retry=True, parse_recovery=True)

    def test_parse_recovery_shares_global_retry_limit_with_transport_retries(self):
        ledger = self.ledger(retry_limit=1)
        transport = MockProviderTransport([ProviderFailure("rate_limit"), response(), response(count=0)])
        agent = OpenAIC3Agent(self.models["gpt-4o"], transport, ledger, "other-episode", wait=Mock())
        self.assertEqual(agent.decide(0).tool, "get_robot_state")
        agent = OpenAIC3Agent(self.models["gpt-4o"], transport, ledger, "episode")
        with self.assertRaisesRegex(BudgetStop, "Campaign retry allowance exhausted"):
            agent.decide(0)
        self.assertEqual(len(transport.requests), 3)
        self.assertEqual(ledger.totals()["submissions"], 3)

    def test_429_5xx_then_success_and_circuit_breaker(self):
        ledger = self.ledger()
        transport = MockProviderTransport([ProviderFailure("rate_limit", 1.25), ProviderFailure("unavailable"),
                                           response(), *[ProviderFailure("pre_submit")]*3])
        sleeper = Mock()
        agent = OpenAIC3Agent(self.models["gpt-4o"], transport, ledger, "episode", wait=sleeper)
        self.assertEqual(agent.decide(0).tool, "get_robot_state")
        self.assertEqual(sleeper.call_args_list[0].args, (1.25,))
        self.assertGreater(ledger.totals()["charged_micro"], 450)
        with self.assertRaisesRegex(ProviderFailure, "circuit_open"):
            agent.decide(1)
        with self.assertRaisesRegex(ProviderFailure, "circuit_open"):
            agent.decide(2)
        self.assertEqual(len(transport.requests), 6)

    def test_post_submit_timeout_reserves_and_blocks_resume(self):
        ledger = self.ledger()
        transport = MockProviderTransport([TimeoutError("fake timeout text")])
        agent = OpenAIC3Agent(self.models["gpt-4o"], transport, ledger, "episode")
        with self.assertRaisesRegex(ProviderFailure, "^ambiguous$"):
            agent.decide(0)
        resumed = self.ledger()
        self.assertEqual(resumed.totals()["unresolved"], 1)
        self.assertGreater(resumed.totals()["outstanding_micro"], 0)
        with self.assertRaises(BudgetStop):
            resumed.reserve("next", "gpt-4o", 0, 1, 10, 10)
        self.assertEqual(len(transport.requests), 1)
        self.assertNotIn("fake timeout text", resumed.path.read_text())

    def test_transport_sanitizes_http_and_exception_details(self):
        canary = "offline-fake-credential-marker"
        redirect_handler = Mock()
        opener = Mock()
        with patch("c3_agents.build_opener", return_value=opener):
            transport = OpenAITransport(lambda: canary, redirect_handler)
        for status, code in ((401, "authentication"), (403, "denied"), (400, "schema"),
                             (429, "rate_limit"), (503, "unavailable")):
            body = packed({"error": {"message": canary}}).encode()
            opener.open.side_effect = HTTPError("https://api.openai.com/v1/responses", status, canary,
                                                {"Retry-After": "1.5"}, BytesIO(body))
            with self.assertRaisesRegex(ProviderFailure, "^"+code+"$") as caught:
                transport("responses", {})
            self.assertIsNone(caught.exception.__context__)
            diagnostic = caught.exception.diagnostic(stage="transport")
            self.assertEqual((diagnostic["http_status"], diagnostic["exception_class"]), (status, "HTTPError"))
            self.assertNotIn(canary, packed(diagnostic))
        opener.open.side_effect = HTTPError("https://api.openai.com/v1/responses", 429, canary, {},
                                            BytesIO(b'{"error":{"code":"insufficient_quota"}}'))
        with self.assertRaisesRegex(ProviderFailure, "^quota$"):
            transport("responses", {})
        opener.open.side_effect = TimeoutError(canary)
        with self.assertRaisesRegex(ProviderFailure, "^ambiguous$"):
            transport("responses", {})
        self.assertEqual(opener.open.call_args.args[0].full_url, "https://api.openai.com/v1/responses")

    def test_fail_fast_and_compatibility_fallback(self):
        ledger = self.ledger()
        for i, code in enumerate(("authentication", "denied", "schema", "quota")):
            wire = MockProviderTransport([ProviderFailure(code)])
            agent = OpenAIC3Agent(self.models["gpt-4o"], wire, ledger, f"episode{i}")
            with self.assertRaisesRegex(ProviderFailure, "^"+code+"$"):
                agent.decide(0)
            self.assertEqual(len(wire.requests), 1)
        chat = dict(model="gpt-4o", usage=dict(prompt_tokens=40, completion_tokens=10), choices=[
            dict(finish_reason="tool_calls", message=dict(tool_calls=[
                dict(id="chat_1", type="function", function=dict(name="get_robot_state", arguments="{}"))]))])
        wire = MockProviderTransport([ProviderFailure("endpoint_unsupported"), chat])
        agent = OpenAIC3Agent(self.models["gpt-4o"], wire, ledger, "fallback")
        self.assertEqual(agent.decide(0).tool, "get_robot_state")
        self.assertEqual([path for path, _ in wire.requests], ["responses", "chat"])

    def test_microdollars_reserve_reconcile_and_reject(self):
        self.assertEqual(usd_to_micro("33.00"), 33_000_000)
        self.assertEqual(HARD_CAP, 33_000_000)
        self.assertEqual(Price(2_500_000, 10_000_000).cost(1, 1), 13)
        ledger = self.ledger(ceiling=25, episode_inputs=4, episode_outputs=4,
                             decision_inputs=3, decision_outputs=2)
        with self.assertRaises(BudgetStop):
            ledger.reserve("x", "gpt-4o", 0, 1, 4, 1)
        first = ledger.reserve("x", "gpt-4o", 0, 1, 2, 2)
        self.assertEqual(ledger.totals()["outstanding_micro"], 25)
        with self.assertRaises(BudgetStop):
            ledger.reserve("y", "gpt-4o", 0, 1, 1, 1)
        self.assertEqual(ledger.reconcile(first, usage=(1, 1)), "confirm")
        self.assertEqual(ledger.totals()["charged_micro"], 13)
        with self.assertRaises(BudgetStop):
            ledger.reserve("x", "gpt-4o", 0, 1, 1, 1)
        with self.assertRaises(BudgetStop):
            ledger.reserve("y", "gpt-4o", 0, 1, 1, 1)
        with self.assertRaises(ValueError):
            self.ledger(ceiling=33_000_001)

    def test_reserve_rejects_invalid_attempt_sequence_without_appending(self):
        ledger = self.ledger()
        first = ledger.reserve("x", "gpt-4o", 0, 1, 10, 10)
        ledger.reconcile(first, usage=(10, 10))
        intact = ledger.path.read_bytes()
        for decision, attempt, retry in ((1, 2, True), (0, 3, True), (0, 2, False), (1, 1, True)):
            with self.subTest(decision=decision, attempt=attempt, retry=retry):
                with self.assertRaisesRegex(BudgetStop, "Invalid provider attempt sequence"):
                    ledger.reserve("x", "gpt-4o", decision, attempt, 10, 10, retry=retry)
                self.assertEqual(ledger.path.read_bytes(), intact)

    def test_cli_quote_eval_and_resume(self):
        output = self.root / "dry"
        self.assertEqual(main(["--mode", "dry-run", "--output-dir", str(output)]), 0)
        report = json.loads((output / "results.json").read_text())
        self.assertEqual((report["planned"], report["quote_micro"]), (48, 32_497_920))
        self.assertEqual(report["budget"]["submissions"], 0)
        self.assertTrue((output / "SUMMARY.md").is_file())
        test_dir = self.root / "ci"
        args = ["--mode", "eval", "--output-dir", str(test_dir), "--models", "gpt-4o",
                "--scenarios", "S0", "--seeds", "101"]
        self.assertEqual(main(args), 0)
        episode = next((test_dir / "episodes").iterdir())
        score = json.loads((episode / "score.json").read_text())
        self.assertFalse(score["official_ranking_eligible"])
        self.assertFalse(score["anti_leak_verified"])
        self.assertTrue((episode / "private_telemetry.json").is_file())
        with patch("c3_runner.make_platform", side_effect=AssertionError("duplicate episode")):
            self.assertEqual(main(args+["--resume"]), 0)
        with self.assertRaises(SystemExit):
            main(args[:-1] + ["102", "--resume"])
        manifest_file = test_dir / "run_manifest.json"
        manifest = json.loads(manifest_file.read_text())
        write_json(manifest_file, dict(manifest, confirmed_leak=True))
        self.assertEqual(main(args + ["--resume"]), 1)
        invalid = json.loads((test_dir / "results.json").read_text())
        self.assertFalse(invalid["batch_valid"])
        self.assertIsNone(invalid["mean_score"])
        with self.assertRaises(SystemExit):
            main(["--mode", "preflight", "--output-dir", str(self.root / "blocked")])
        with self.assertRaises(SystemExit):
            main(["--mode", "eval", "--backend", "c2c_gpu", "--output-dir", str(self.root / "paid")])

    def test_paid_checkpoint_resume_never_reissues_an_accepted_call(self):
        name = "gpt-4o"
        models, prices = {name: self.models[name]}, {name: self.prices[name]}
        preflight_dir = self.root / "preflight"
        preflight_dir.mkdir()
        probe_args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=preflight_dir)
        wire = MockProviderTransport([dict(data=[dict(id=name)]), response(), response(), response()])
        self.assertTrue(preflight(probe_args, models, prices, self.budget, transport_factory=lambda: wire))
        output = self.root / "eval"
        output.mkdir()
        args = SimpleNamespace(output_dir=output, mode="eval", backend="c2c_gpu", scenarios=["S0"], seeds=[101],
                               max_micro=HARD_CAP, confirm_micro=HARD_CAP, resume=False,
                               preflight_report=preflight_dir / "preflight.json",
                               vision_url="http://localhost:8111", vision_inventory_digest="a"*64)
        transport = Mock(side_effect=AssertionError("unexpected provider transport"))
        episode = output / "episodes" / "e00-gpt-4o"
        ledger_file = output / "budget_ledger.jsonl"

        def interrupt(path, row, frozen, args, agent, vision, ledger):
            key = ledger.reserve(row["id"], name, 0, 1, 100, 100)
            ledger.reconcile(key, usage=(12, 7))
            metrics = dict(tool_calls=0, vision_calls=0, wall_seconds=0., sim_seconds=0.,
                           **ledger.totals(row["id"]))
            _checkpoint(path, row, frozen, state="accepted", turns=[], metrics=metrics,
                        pending=dict(tool="get_robot_state", arguments={}, provider_model=name))
            raise RuntimeError("simulated interruption")

        def run(factory=transport):
            return run_campaign(args, models, prices, self.budget, transport_factory=factory,
                                agent_factory=Mock())

        with (patch("c3_runner.load_vision"), patch("c3_runner._run_campaign_episode", side_effect=interrupt),
              patch.dict("os.environ", {"C3_VISION_TOKEN": "b"*64}),
              self.assertRaisesRegex(RuntimeError, "simulated interruption")):
            run(lambda: wire)
        args.resume = True
        original = ledger_file.read_bytes()
        header = original.splitlines(keepends=True)[0]
        checkpoint = (episode / "checkpoint.json").read_bytes()
        bad_amount = original.replace(b'"cost_micro":100', b'"cost_micro":0')
        self.assertNotEqual(original, bad_amount)
        cases = [(None, "Missing"), (b"", "Empty"), (original + b"{", "Invalid"),
                 (bad_amount, "Invalid"), (header, "does not cover accepted"),
                 (original.replace(b'"e00-gpt-4o","gpt-4o",0,1', b'"e00-gpt-4o","gpt-4o",2,1'),
                  "exceeds checkpoint progress"),
                 (original.replace(b"e00-gpt-4o", b"e99-gpt-4o"), "outside the frozen campaign")]
        with (patch("c3_runner.load_vision"),
              patch("c3_runner._run_campaign_episode", side_effect=AssertionError("duplicate episode"))):
            for content, message in cases:
                with self.subTest(message=message):
                    if content is None:
                        ledger_file.unlink()
                    else:
                        ledger_file.write_bytes(content)
                    with self.assertRaisesRegex(BudgetStop, message):
                        run()
                    if content is None:
                        self.assertFalse(ledger_file.exists())
                    else:
                        self.assertEqual(ledger_file.read_bytes(), content)
                    self.assertEqual((episode / "checkpoint.json").read_bytes(), checkpoint)
            ledger_file.write_bytes(original)
            self.assertTrue(run())
            score = json.loads((episode / "score.json").read_text())
            self.assertEqual(score["outcome"], "AUDIT_INVALID")
            self.assertEqual(score["pending_tool"]["tool"], "get_robot_state")
            self.assertTrue(run())
            self.assertEqual(ledger_file.read_bytes(), original)
            ledger_file.write_bytes(header)
            with self.assertRaisesRegex(BudgetStop, "differs from completed checkpoint"):
                run()
        transport.assert_not_called()

    def test_paid_resume_rejects_orphan_retry_after_executed_checkpoint(self):
        name = "gpt-4o"
        models, prices = {name: self.models[name]}, {name: self.prices[name]}
        preflight_dir = self.root / "preflight"
        preflight_dir.mkdir()
        probe_args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=preflight_dir)
        wire = MockProviderTransport([dict(data=[dict(id=name)]), response(), response(), response()])
        self.assertTrue(preflight(probe_args, models, prices, self.budget, transport_factory=lambda: wire))
        output = self.root / "eval"
        output.mkdir()
        args = SimpleNamespace(output_dir=output, mode="eval", backend="c2c_gpu", scenarios=["S0"], seeds=[101],
                               max_micro=HARD_CAP, confirm_micro=HARD_CAP, resume=False,
                               preflight_report=preflight_dir / "preflight.json",
                               vision_url="http://localhost:8111", vision_inventory_digest="a"*64)
        checkpoint_file = output / "episodes" / "e00-gpt-4o" / "checkpoint.json"
        ledger_file = output / "budget_ledger.jsonl"
        transport = Mock(side_effect=AssertionError("unexpected provider transport"))

        def interrupt(path, row, frozen, args, agent, vision, ledger):
            first = ledger.reserve(row["id"], name, 0, 1, 1600, 200)
            ledger.reconcile(first, usage=(1600, 200))
            metrics = dict(tool_calls=1, vision_calls=0, wall_seconds=0., sim_seconds=0.,
                           **ledger.totals(row["id"]))
            _checkpoint(path, row, frozen, state="executed", metrics=metrics,
                        turns=[dict(tool="get_robot_state", arguments={}, provider_model=name)])
            for attempt in (1, 2):
                key = ledger.reserve(row["id"], name, 1, attempt, 1600, 200, retry=attempt > 1)
                ledger.reconcile(key, usage=(1600, 200))
            raise RuntimeError("simulated interruption")

        def run(factory=transport):
            return run_campaign(args, models, prices, self.budget, transport_factory=factory,
                                agent_factory=Mock())

        with (patch("c3_runner.load_vision"), patch("c3_runner._run_campaign_episode", side_effect=interrupt),
              patch.dict("os.environ", {"C3_VISION_TOKEN": "b"*64}),
              self.assertRaisesRegex(RuntimeError, "simulated interruption")):
            run(lambda: wire)
        args.resume = True
        original = ledger_file.read_bytes()
        checkpoint = checkpoint_file.read_bytes()
        header, *entries = original.splitlines(keepends=True)
        through_checkpoint = header + b"".join(entries[:2])
        first, retry = b"".join(entries[2:4]), b"".join(entries[4:])
        cases = {"orphan retry": through_checkpoint + retry,
                 "unmarked retry": through_checkpoint + first + retry.replace(b'"retry":true', b'"retry":false'),
                 "first attempt marked as retry":
                     through_checkpoint + first.replace(b'"retry":false', b'"retry":true') + retry}
        with (patch("c3_runner.load_vision"),
              patch("c3_runner._run_campaign_episode", side_effect=AssertionError("duplicate episode"))):
            for case, content in cases.items():
                with self.subTest(case=case):
                    ledger_file.write_bytes(content)
                    with self.assertRaisesRegex(BudgetStop, "Invalid budget_ledger"):
                        run()
                    self.assertEqual(checkpoint_file.read_bytes(), checkpoint)
                    self.assertEqual(ledger_file.read_bytes(), content)
                    self.assertFalse((output / "results.json").exists())
            ledger_file.write_bytes(original)
            self.assertTrue(run())
        report = json.loads((output / "results.json").read_text())
        self.assertIsNone(report["halt"])
        self.assertEqual((report["budget"]["submissions"], report["budget"]["charged_micro"]), (3, 18_000))
        self.assertEqual(ledger_file.read_bytes(), original)
        transport.assert_not_called()

    def test_preflight_rejects_cross_tier_resolution_and_unverified_prices(self):
        terra, astra = "gpt-6.1-terra", "gpt-6.3-astra"
        profile = self.models[terra]
        models, prices = {terra: profile}, {terra: self.prices[terra]}
        args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=self.root)
        factory = Mock(side_effect=AssertionError("request with unverified price"))
        for bad in ({}, {terra: Price(1, 1)}):
            with self.subTest(prices=bad), self.assertRaisesRegex(ValueError, "Missing or mismatched pricing"):
                preflight(args, models, bad, self.budget, transport_factory=factory)
        factory.assert_not_called()
        self.assertFalse((self.root / "budget_ledger.jsonl").exists())

        for offered, reported, failure in ((astra, astra, "model_missing"), (terra, astra, "schema"),
                                           (terra, terra + "-2099-01-01", "schema")):
            with self.subTest(offered=offered, reported=reported):
                output = self.root / reported / offered
                output.mkdir(parents=True)
                wire = MockProviderTransport([dict(data=[dict(id=offered)]), response(reported)])
                self.assertFalse(preflight(SimpleNamespace(**(vars(args) | {"output_dir": output})),
                                           models, prices, self.budget, transport_factory=lambda: wire))
                receipt = json.loads((output / "preflight.json").read_text())
                self.assertEqual(receipt["models"][terra]["failure"], failure)
                self.assertNotIn("resolved", receipt["models"][terra])
                self.assertEqual(len(wire.requests), 1 if failure == "model_missing" else 2)
                if failure == "schema":
                    _, reservation, uncertain = [json.loads(line) for line in
                                                 (output / "budget_ledger.jsonl").read_text().splitlines()]
                    self.assertEqual(uncertain["event"], "uncertain")
                    self.assertEqual(uncertain["cost_micro"], reservation["cost_micro"])

    def test_offline_preflight_three_probes(self):
        names = {"gpt-4o": self.models["gpt-4o"]}
        snapshot = names["gpt-4o"].snapshots[0]
        wire = MockProviderTransport([dict(data=[dict(id="gpt-4o"), dict(id=snapshot)]),
                                      response(snapshot), response(snapshot), response(snapshot)])
        args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=self.root)
        self.assertTrue(preflight(args, names, {"gpt-4o": self.prices["gpt-4o"]}, self.budget,
                                  transport_factory=lambda: wire))
        self.assertEqual([path for path, _ in wire.requests], ["models", "responses", "responses", "responses"])
        self.assertTrue(all(body["model"] == snapshot for _, body in wire.requests[1:]))
        self.assertEqual(wire.requests[-1][1]["input"][-1]["type"], "function_call_output")
        image = wire.requests[2][1]["input"][0]["content"][1]["image_url"]
        self.assertTrue(image.startswith("data:image/png;base64,"))
        self.assertGreater(input_bound(wire.requests[2][1], image), 2048)

    def test_offline_preflight_multi_argument_native_calls_all_tiers(self):
        pose = dict(arm="right", frame="ee", pose_6d=[0, 0, 0, 1, 0, 0, 0])
        followups = (("locate_object", dict(asset="cup_v1", prompt="a cup.")),
                     ("set_hand", dict(arm="right", command="open")),
                     ("set_hand", dict(arm="left", command=[0.] * 22)), ("move_ee", pose))
        replies = [dict(data=[dict(id=name) for name in self.models])]
        for name, (tool, args) in zip(self.models, followups, strict=True):
            image = response(name, tool="locate_object", arguments='{"asset":"fork_v1", "prompt":"a fork."}')
            if self.models[name].reasoning:
                image["output"].insert(0, dict(type="reasoning", id="rs_live", encrypted_content="opaque"))
            image["output"].insert(0, dict(type="message"))
            replies.extend((response(name), image, response(name, tool=tool, arguments=packed(args))))
        wire = MockProviderTransport(replies)
        args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=self.root)
        self.assertTrue(preflight(args, self.models, self.prices, self.budget, transport_factory=lambda: wire))
        self.assertEqual(len(wire.requests), 13)
        receipt = json.loads((self.root / "preflight.json").read_text())
        self.assertFalse(receipt["anti_leak_verified"])
        self.assertFalse(receipt["official_ranking_eligible"])
        for index, name in enumerate(self.models):
            with self.subTest(model=name):
                row = receipt["models"][name]
                self.assertEqual(row["probes"], ["text_tool", "image_tool", "tool_result"])
                self.assertEqual(row["probe_diagnostics"], {probe: [] for probe in row["probes"]})
                followup = wire.requests[3 + 3 * index][1]["input"]
                self.assertEqual(followup[-2]["type"], "function_call")
                self.assertEqual(json.loads(followup[-2]["arguments"]), dict(asset="fork_v1", prompt="a fork."))
                self.assertEqual(followup[-1]["type"], "function_call_output")
                self.assertEqual(followup[-1]["call_id"], followup[-2]["call_id"])
                if self.models[name].reasoning:
                    self.assertEqual(followup[-3]["id"], "rs_live")

    def test_offline_preflight_records_recovered_and_terminal_rejections(self):
        name = "gpt-4o"
        canary = "offline-fake-secret-in-rejected-reply"
        bad_prompt = response(tool="locate_object", arguments=packed(dict(asset="fork_v1", prompt=canary)))
        bad_call = response(tool=canary, arguments=canary)
        wire = MockProviderTransport([dict(data=[dict(id=name)]), response(), bad_prompt, response(), bad_call, bad_call])
        args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=self.root)
        self.assertFalse(preflight(args, {name: self.models[name]}, {name: self.prices[name]}, self.budget,
                                   transport_factory=lambda: wire))
        raw_receipt = (self.root / "preflight.json").read_text()
        raw_ledger = (self.root / "budget_ledger.jsonl").read_text()
        self.assertNotIn(canary, raw_receipt + raw_ledger)
        receipt = json.loads(raw_receipt)
        row = receipt["models"][name]
        self.assertEqual(row["failure"], "malformed")
        self.assertEqual(row["status"], "BLOCKED")
        self.assertEqual(row["probes"], ["text_tool", "image_tool"])
        self.assertEqual(row["probe_diagnostics"], {
            "text_tool": [],
            "image_tool": [dict(attempt=1, stage="parse", reason="prompt_asset_mismatch", tool_name="locate_object",
                                exception_class="ProviderFailure", response_status="completed")],
            "tool_result": [dict(attempt=attempt, stage="parse", reason="argument_schema",
                                 exception_class="ProviderFailure", response_status="completed")
                            for attempt in (1, 2)],
        })
        self.assertEqual(len(wire.requests), 6)
        self.assertEqual(receipt["spend_micro"], 2250)
        confirmed = [event for event in map(json.loads, raw_ledger.splitlines()) if event["event"] == "confirm"]
        self.assertEqual([event["cost_micro"] for event in confirmed], [450] * 5)

    def test_offline_preflight_reports_missing_native_continuation(self):
        name = "gpt-6.1-terra"
        image = response(name)
        image["output"].insert(0, dict(type="reasoning", id=None, encrypted_content="opaque"))
        wire = MockProviderTransport([dict(data=[dict(id=name)]), response(name), image])
        args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=self.root)
        self.assertFalse(preflight(args, {name: self.models[name]}, {name: self.prices[name]}, self.budget,
                                   transport_factory=lambda: wire))
        row = json.loads((self.root / "preflight.json").read_text())["models"][name]
        self.assertEqual(row["probes"], ["text_tool", "image_tool"])
        self.assertEqual(row["failure"], "schema")
        self.assertEqual(row["probe_diagnostics"]["tool_result"],
                         [dict(stage="continuation", reason="missing_native_continuation")])
        self.assertEqual(len(wire.requests), 3)

    def test_paid_eval_rejects_tampered_receipt_before_reservation(self):
        terra, astra = "gpt-6.1-terra", "gpt-6.3-astra"
        names, prices = {terra: self.models[terra]}, {terra: self.prices[terra]}
        wire = MockProviderTransport([dict(data=[dict(id=terra)]), *[response(terra)]*3])
        probe_args = SimpleNamespace(max_micro=HARD_CAP, confirm_micro=400_000, output_dir=self.root)
        self.assertTrue(preflight(probe_args, names, prices, self.budget, transport_factory=lambda: wire))
        receipt_path = self.root / "preflight.json"
        original = receipt_path.read_bytes()
        output = self.root / "eval"
        output.mkdir()
        args = SimpleNamespace(output_dir=output, mode="eval", backend="c2c_gpu", scenarios=["S0"], seeds=[101],
                               max_micro=HARD_CAP, confirm_micro=HARD_CAP, resume=False,
                               preflight_report=receipt_path)
        transport = Mock(side_effect=AssertionError("unexpected provider transport"))
        for change in ({"resolved": astra}, {"configuration": {"price": {"input_per_million": 1}}},
                       {"resolved": terra + "-2099-01-01"}):
            with self.subTest(change=change):
                receipt = json.loads(original)
                receipt["models"][terra].update(change)
                write_json(receipt_path, receipt)
                with self.assertRaisesRegex(ValueError, "unverified model, endpoint, or price"):
                    run_campaign(args, names, prices, self.budget, transport_factory=transport)
                self.assertFalse((output / "budget_ledger.jsonl").exists())
        self.assertEqual(prices[terra].cost(64_000, 8_000), 120_000)
        self.assertEqual(self.prices[astra].cost(64_000, 8_000), 960_000)
        transport.assert_not_called()

    def test_public_canary_and_differential_match(self):
        token = "C3_PRIVATE_TEST_CANARY"
        with C3MuJoCo(render=False) as env:
            call = AtomicCall("1", "get_robot_state", "{}")

            def snapshot():
                result = C3Tools(env, CIMockVision()).dispatch(call)
                context = PublicContext()
                context.record(call, result)
                return packed(request_payload(self.models["gpt-4o"], context))

            before = snapshot()
            env.seed = token
            env.metadata = dict(scenario=token, score=token)
            env._receiver.center += .01
            env._data.joint("fork_free").qpos[0] += .1
            mj.mj_forward(env._model, env._data)
            after = snapshot()
            self.assertEqual(before, after)
            self.assertNotIn(token, after)
            env._data.qpos[env._sensors.qa[0]] += .01
            self.assertNotEqual(before, snapshot())
        for name in ("c3_agents", "c3_budget"):
            for forbidden in ("from c3_evaluate import PhysicsTrace", "import c3_scenarios",
                              "dict(object_gt=1)", "import c3_mujoco"):
                with self.assertRaises(ValueError):
                    inspect_source(name, forbidden)

