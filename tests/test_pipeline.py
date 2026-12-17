import base64
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from http.client import HTTPException
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch
from urllib.error import HTTPError, URLError

from PIL import Image

from agents import MAX_RAW_CHARS, AgentProviderError, DummyAgent, OpenAICompatibleVLMAgent
from contracts import Action, ActionFormatError, BaseAgent
from mock_env import MockForkHandoverEnv
from runner import main, run_episode

FAKE_KEY = "test-only-credential-do-not-log"
TRANSPORT_PROFILE = """
[agents.test_vlm]
class = "agents:OpenAICompatibleVLMAgent"
model = "test-vision"
base_url = "https://test.invalid/v1/"
api_key_env = "HRI_TEST_API_KEY"
"""


class LocalAgent(BaseAgent):
    def __init__(self):
        self.calls = 0
        self.policy = DummyAgent()

    def act(self, observation):
        self.calls += 1
        if self.calls == 1:
            return Action("pickup", cue="fresh agent")
        return self.policy.act(observation)


def evaluate_fixture(trajectory):
    return {"row_count": len(trajectory), "native_result": trajectory[-1]["env_result"]}


class FixtureEvaluator:
    def evaluate(self, trajectory):
        return evaluate_fixture(trajectory)


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.calls = 0

    def test_mujoco_skill_rejections_reflect_handover_phase(self):
        # Stub simulator dependencies while importing the adapter for this offline test.
        with patch.dict(sys.modules, {
            "h5py": Mock(),
            "imageio_ffmpeg": Mock(),
            "mujoco": Mock(),
            "numpy": Mock(),
            "scipy.spatial.transform": SimpleNamespace(Rotation=Mock()),
        }):
            from mujoco_env import MuJoCoForkHandoverEnv

        env = object.__new__(MuJoCoForkHandoverEnv)
        env.done = False
        env.policy = SimpleNamespace(phase="pickup", pickup_ready=False)
        env.transfer = SimpleNamespace(robot_holds=True, human_supports=False, shared_support_s=0.0)
        self.assertEqual(env._rejection("present_handle"), "Presentation requires a pickup-ready neck grip.")

        for phase in ("human_grip", "human_take_load"):
            env.policy.phase = phase
            for support_s, expected in (
                (.29, "Handle is already presented; wait for measured human handle grip and support, then release."),
                (.30, "Handle is already presented and shared support >= 0.30 s; release when ready."),
            ):
                with self.subTest(phase=phase, shared_support_s=support_s):
                    env.transfer.shared_support_s = support_s
                    self.assertEqual(env._rejection("present_handle"), expected)

        env.policy.phase = "human_retention"
        for skill in ("present_handle", "robot_release"):
            with self.subTest(skill=skill):
                self.assertEqual(
                    env._rejection(skill),
                    "Fork has already been released; retreat once human retention is confirmed.",
                )

        env.policy.phase = "human_grip"
        env.transfer.shared_support_s = 0.0
        self.assertEqual(
            env._rejection("robot_release"),
            "Release requires load-taking and 0.30 s of uninterrupted shared support.",
        )

    def run_cli(self, *args, config=None):
        self.calls += 1
        output_dir = self.directory / f"outputs_{self.calls}"
        command = ["--output-dir", str(output_dir), *args]
        if config is not None:
            path = self.directory / "test_profiles.toml"
            path.write_text(config, encoding="utf-8")
            command.extend(["--config", str(path)])
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            code = main(command)
        run_dir, = output_dir.iterdir()
        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        return code, summary, run_dir, stdout.getvalue()

    def read_episode(self, run_dir, episode):
        episode_dir = run_dir / episode["directory"]
        path = episode_dir / "trajectory.jsonl"
        return episode_dir, [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def run_vlm(self, transport, *args):
        with (
            patch.dict(os.environ, {"HRI_TEST_API_KEY": FAKE_KEY}),
            patch("agents._http_transport", transport),
        ):
            run = self.run_cli("--agent", "test_vlm", "--episodes", "1", *args,
                               config=TRANSPORT_PROFILE)
        _, _, run_dir, stdout = run
        self.assertNotIn(FAKE_KEY, stdout)
        for path in run_dir.rglob("*.json*"):
            self.assertNotIn(FAKE_KEY, path.read_text(encoding="utf-8"))
        return run

    def test_dummy_end_to_end(self):
        code, summary, run_dir, stdout = self.run_cli("--agent", "dummy", "--episodes", "2", "--seed", "0")
        self.assertEqual(code, 0)
        self.assertIn("Env success", stdout)
        self.assertEqual(len(summary["episodes"]), 2)
        for seed, waits, episode in zip((0, 1), (2, 4), summary["episodes"], strict=True):
            self.assertEqual((episode["seed"], episode["steps"], episode["status"]),
                             (seed, waits + 4, "completed"))
            self.assertIs(episode["env_success"], True)
            episode_dir, trajectory = self.read_episode(run_dir, episode)
            reset, *decisions, terminal = trajectory
            self.assertEqual((reset["type"], terminal["type"]), ("reset", "terminal"))
            self.assertEqual(len(decisions), episode["steps"])
            self.assertEqual([row["action"]["skill"] for row in decisions],
                             ["pickup", "present_handle"] + ["wait"] * waits + ["robot_release", "retreat"])
            self.assertEqual(terminal["env_result"], episode["env_info"])
            self.assertEqual(terminal["env_result"], decisions[-1]["info"])
            self.assertEqual(terminal["env_result"]["evidence_source"], "mock")
            self.assertEqual(terminal["observation"], decisions[-1]["next_observation"])

            observations = [reset["observation"]] + [row["next_observation"] for row in decisions]
            frames = []
            for index, observation in enumerate(observations):
                frame = observation["frames"]["robot_head"]
                self.assertEqual(frame, f"frames/{index:03d}_robot_head.png")
                with Image.open(episode_dir / frame) as image:
                    self.assertEqual((image.format, image.mode, image.size), ("PNG", "RGB", (320, 240)))
                    frames.append(image.tobytes())
            self.assertEqual(len({frames[0], frames[2], frames[-1]}), 3)
            for row, before, after in zip(decisions, observations[:-1], observations[1:], strict=True):
                self.assertEqual(row["observation"], before)
                self.assertEqual(row["sim_time_before_s"], before["public_state"]["sim_time_s"])
                self.assertEqual(row["sim_time_after_s"], after["public_state"]["sim_time_s"])
                self.assertEqual(row["status"], "executed")

    def test_early_release_rejected(self):
        for seed, waits_to_contact_support in ((0, 1), (1, 3)):
            with self.subTest(seed=seed):
                env = MockForkHandoverEnv(human_utterance="ready")
                env.reset(seed)
                env.step(Action("pickup"))
                presented = env.step(Action("present_handle")).observation
                self.assertTrue(presented.transfer.human_handle_contacts_only)
                early = env.step(Action("robot_release"))
                self.assertEqual(early.status, "rejected")
                self.assertEqual(early.observation.sim_time_s, presented.sim_time_s)
                self.assertTrue(early.observation.transfer.robot_holds)
                for _ in range(waits_to_contact_support):
                    self.assertFalse(presented.transfer.human_supports)
                    self.assertEqual(presented.transfer.human_upward_support_n, 0.0)
                    self.assertEqual(presented.transfer.shared_support_s, 0.0)
                    presented = env.step(Action("wait")).observation
                self.assertTrue(presented.transfer.human_supports)
                self.assertEqual(presented.transfer.shared_support_s, 0)
                rejected = env.step(Action("robot_release"))
                self.assertEqual(rejected.status, "rejected")
                self.assertTrue(rejected.observation.transfer.robot_holds)
                self.assertEqual(rejected.observation.sim_time_s, presented.sim_time_s)
                self.assertEqual(rejected.observation.rgb, presented.rgb)
                waited = env.step(Action("wait")).observation
                self.assertEqual(waited.transfer.shared_support_s, 0.50)
                self.assertEqual(waited.transfer.human_upward_support_n, 0.28)
                self.assertAlmostEqual(waited.transfer.human_upward_support_n / waited.transfer.object_weight_n,
                                       0.70)
                self.assertAlmostEqual(waited.sim_time_s - presented.sim_time_s, 0.50)
                released = env.step(Action("robot_release")).observation
                self.assertTrue(released.transfer.human_retains)
                self.assertEqual(released.transfer.shared_support_s, 0)

    def test_episode_dir_injection_and_pickup_facing_receiver(self):
        received = []

        class RecordingEnv(MockForkHandoverEnv):
            def __init__(self, episode_dir):
                super().__init__()
                received.append(episode_dir)

        for cls in (RecordingEnv, MockForkHandoverEnv):
            path = self.directory / cls.__name__
            episode = run_episode(path, 0, DummyAgent, {}, cls, {}, 10, None)
            self.assertEqual(episode["status"], "completed")
        self.assertEqual(received, [self.directory / "RecordingEnv"])

        env = MockForkHandoverEnv()
        env.reset()
        picked = env.step(Action("pickup")).observation
        facing = replace(picked.transfer, handle_points_to_receiver=True)
        self.assertEqual(DummyAgent().act(replace(picked, transfer=facing)), Action("present_handle"))

    def test_dummy_waits_while_receiver_moves_outside_pointing_cone(self):
        env = MockForkHandoverEnv()
        env.reset()
        env.step(Action("pickup"))
        agent = DummyAgent()
        for skill in ("present_handle", "wait"):
            obs = env.step(Action(skill)).observation
            aligning = replace(obs.transfer, human_handle_contacts_only=False, handle_points_to_receiver=False)
            self.assertEqual(agent.act(replace(obs, transfer=aligning)), Action("wait"))

    def test_multimodal_transport(self):
        raw = f'```json\n{{"skill":"pickup","cue":"{FAKE_KEY}"}}\n```'
        transport = Mock(return_value=json.dumps({
            "choices": [{"message": {"content": raw}}],
            "usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28},
        }).encode())
        _, summary, run_dir, _ = self.run_vlm(transport, "--model", "vision-override", "--max-decisions", "1")
        transport.assert_called_once()
        request, timeout_s = transport.call_args.args
        self.assertEqual(request.full_url, "https://test.invalid/v1/chat/completions")
        self.assertEqual(request.get_method(), "POST")
        self.assertEqual(request.get_header("Authorization"), f"Bearer {FAKE_KEY}")
        self.assertEqual(request.get_header("User-agent"), "hri-eval-pipeline/0.1")
        self.assertEqual(timeout_s, 60)
        payload = json.loads(request.data)
        self.assertEqual(payload["model"], "vision-override")
        self.assertEqual(payload["max_tokens"], 300)
        user_message, = payload["messages"]
        self.assertEqual(user_message["role"], "user")
        state, image = user_message["content"]
        self.assertIn("DEV-FORK-R2H-001", state["text"])
        self.assertIn("human_wrist.L", state["text"])
        self.assertNotIn("support_delay", state["text"])
        self.assertNotIn('"seed"', state["text"])
        self.assertEqual(image["type"], "image_url")
        data_type, encoded = image["image_url"]["url"].split(",", 1)
        self.assertEqual(data_type, "data:image/png;base64")
        episode_dir, (_, decision, _) = self.read_episode(run_dir, summary["episodes"][0])
        logged_frame = episode_dir / decision["observation"]["frames"]["robot_head"]
        self.assertEqual(base64.b64decode(encoded, validate=True), logged_frame.read_bytes())
        self.assertEqual(decision["action"]["skill"], "pickup")
        self.assertEqual(decision["action"]["cue"], "[REDACTED]")
        self.assertEqual(decision["raw_model_reply"], "[REDACTED]")
        self.assertEqual(decision["status"], "executed")
        self.assertEqual(decision["usage"]["total_tokens"], 28)

    def test_format_error_does_not_step(self):
        raw = "malformed" * MAX_RAW_CHARS
        transport = Mock(return_value=json.dumps({"choices": [{"message": {"content": raw}}]}).encode())
        with patch.object(MockForkHandoverEnv, "step") as step:
            code, summary, run_dir, _ = self.run_vlm(transport)
        transport.assert_called_once()
        step.assert_not_called()
        self.assertEqual(code, 1)
        episode, = summary["episodes"]
        self.assertEqual((episode["status"], episode["steps"]), ("format_error", 0))
        episode_dir, (_, decision, terminal) = self.read_episode(run_dir, episode)
        self.assertEqual(decision["status"], "format_error")
        self.assertIsNone(decision["raw_model_reply"])
        self.assertEqual(decision["sim_time_before_s"], decision["sim_time_after_s"])
        self.assertIsNone(terminal["env_result"].get("success"))
        self.assertEqual(len(list((episode_dir / "frames").iterdir())), 1)

    def test_invalid_reply_with_escaped_credential_is_not_retained(self):
        escaped_key = "".join(f"\\u{ord(char):04x}" for char in FAKE_KEY)
        raw = f'{{"skill":"wait","unexpected":"{escaped_key}"}}'
        self.assertEqual(json.loads(raw)["unexpected"], FAKE_KEY)
        transport = Mock(return_value=json.dumps({"choices": [{"message": {"content": raw}}]}).encode())
        with patch.dict(os.environ, {"HRI_TEST_API_KEY": FAKE_KEY}):
            agent = OpenAICompatibleVLMAgent("test-vision", api_key_env="HRI_TEST_API_KEY", transport=transport)
            with self.assertRaises(ActionFormatError):
                agent.act(MockForkHandoverEnv().reset())
        self.assertIsNone(agent.last_raw_response)

        with patch.object(MockForkHandoverEnv, "step") as step:
            code, summary, run_dir, stdout = self.run_vlm(transport)
        step.assert_not_called()
        episode, = summary["episodes"]
        self.assertEqual((code, episode["status"], episode["steps"]), (1, "format_error", 0))
        _, (_, decision, _) = self.read_episode(run_dir, episode)
        self.assertIsNone(decision["raw_model_reply"])
        self.assertNotIn(escaped_key, stdout)
        for path in run_dir.rglob("*.json*"):
            self.assertNotIn(escaped_key.replace("\\", "\\\\"), path.read_text(encoding="utf-8"))

    def test_duplicate_skill_does_not_step(self):
        raw = '{"skill":"wait","skill":"pickup"}'
        transport = Mock(return_value=json.dumps({"choices": [{"message": {"content": raw}}]}).encode())
        with patch.object(MockForkHandoverEnv, "step") as step:
            code, summary, run_dir, _ = self.run_vlm(transport)
        step.assert_not_called()
        episode, = summary["episodes"]
        self.assertEqual((code, episode["status"], episode["steps"]), (1, "format_error", 0))
        _, (_, decision, _) = self.read_episode(run_dir, episode)
        self.assertIsNone(decision["action"])
        self.assertEqual(decision["sim_time_before_s"], decision["sim_time_after_s"])

    def test_plugin_failure_diagnostics_are_secret_safe(self):
        config = """
[agents.custom_local]
class = "test_pipeline:LocalAgent"
"""
        for error_type, status in ((AgentProviderError, "provider_error"), (ActionFormatError, "format_error")):
            with (
                self.subTest(status=status),
                patch.object(LocalAgent, "act", side_effect=error_type(f"Request failed with {FAKE_KEY}")),
                patch.object(LocalAgent, "last_raw_response", FAKE_KEY, create=True),
                patch.object(LocalAgent, "last_usage", {"diagnostic": FAKE_KEY}, create=True),
                patch.object(MockForkHandoverEnv, "step") as step,
            ):
                code, summary, run_dir, stdout = self.run_cli("--agent", "custom_local", "--episodes", "1",
                                                             config=config)
                step.assert_not_called()
                episode, = summary["episodes"]
                self.assertEqual((code, episode["status"], episode["steps"]), (1, status, 0))
                episode_dir, (_, decision, terminal) = self.read_episode(run_dir, episode)
                self.assertEqual(decision["reason"], terminal["error"])
                self.assertEqual(terminal["error"], episode["error"])
                self.assertIsNone(decision["raw_model_reply"])
                self.assertIsNone(decision["usage"])
                self.assertNotIn(FAKE_KEY, stdout)
                for path in (run_dir / "summary.json", episode_dir / "trajectory.jsonl"):
                    self.assertNotIn(FAKE_KEY, path.read_text(encoding="utf-8"))

    def test_successful_plugin_diagnostics_are_secret_safe(self):
        config = """
[agents.custom_local]
class = "test_pipeline:LocalAgent"
"""
        bearer = f"Bearer {FAKE_KEY}"
        with (
            patch.object(LocalAgent, "last_raw_response", bearer, create=True),
            patch.object(LocalAgent, "last_usage", {"prompt_tokens": bearer, "debug": bearer}, create=True),
        ):
            code, summary, run_dir, stdout = self.run_cli("--agent", "custom_local", "--episodes", "1",
                                                         config=config)
        episode, = summary["episodes"]
        self.assertEqual((code, episode["status"], episode["steps"]), (0, "completed", 6))
        episode_dir, (_, *decisions, _) = self.read_episode(run_dir, episode)
        self.assertEqual(len(decisions), 6)
        for decision in decisions:
            self.assertEqual(decision["status"], "executed")
            self.assertIsNone(decision["raw_model_reply"])
            self.assertIsNone(decision["usage"])
        self.assertNotIn(FAKE_KEY, stdout)
        for path in (run_dir / "summary.json", episode_dir / "trajectory.jsonl"):
            self.assertNotIn(FAKE_KEY, path.read_text(encoding="utf-8"))

    def test_custom_action_redacts_configured_credential(self):
        config = """
[agents.custom_local]
class = "test_pipeline:LocalAgent"
api_key_env = "HRI_TEST_API_KEY"
"""
        for field in ("say", "cue"):
            with self.subTest(field=field):
                text = {"say": "ready", "cue": "fresh agent"}
                action = Action("pickup", **(text | {field: f"Bearer {FAKE_KEY}"}))
                with (
                    patch.dict(os.environ, {"HRI_TEST_API_KEY": f" {FAKE_KEY} "}),
                    patch.object(LocalAgent, "__init__", return_value=None),
                    patch.object(LocalAgent, "act", return_value=action),
                    patch.object(MockForkHandoverEnv, "step", autospec=True,
                                 side_effect=MockForkHandoverEnv.step) as step,
                ):
                    _, summary, run_dir, _ = self.run_cli(
                        "--agent", "custom_local", "--episodes", "1", "--max-decisions", "1", config=config,
                    )
                step.assert_called_once()
                self.assertIs(step.call_args.args[1], action)
                episode, = summary["episodes"]
                episode_dir, (_, decision, _) = self.read_episode(run_dir, episode)
                self.assertEqual(decision["status"], "executed")
                self.assertEqual(decision["action"], {"skill": "pickup", **text, field: "[REDACTED]"})
                self.assertNotIn(FAKE_KEY, (episode_dir / "trajectory.jsonl").read_text(encoding="utf-8"))

    def test_environment_result_redacts_echoed_credential(self):
        auth = self.directory / "auth.json"
        auth.write_text(json.dumps({"api_key": FAKE_KEY}), encoding="utf-8")
        action = Action("pickup", say="ready", cue=f"Bearer {FAKE_KEY}")
        config_prefix = 'evaluator = "test_pipeline:evaluate_fixture"\n[agents.echo]\n'
        profiles = (
            (LocalAgent, 'class = "test_pipeline:LocalAgent"\napi_key_env = "HRI_TEST_API_KEY"\n'),
            (OpenAICompatibleVLMAgent, 'class = "agents:OpenAICompatibleVLMAgent"\nmodel = "test-vision"\n'),
        )

        original_step = MockForkHandoverEnv.step
        def fail_with_echo(env, received):
            self.assertIs(received, action)
            return replace(
                original_step(env, received), status="failed", reason=f"Rejected {received.cue}",
                info={"success": False, "native": [({received.cue: received.cue}, "retained", 7)]},
            )

        for agent_class, profile in profiles:
            with (
                self.subTest(agent=agent_class.__name__),
                patch.dict(os.environ, {"HRI_TEST_API_KEY": FAKE_KEY}, clear=True),
                patch("agents.CODEX_AUTH_PATH", auth),
                patch.object(LocalAgent, "__init__", return_value=None),
                patch.object(agent_class, "act", return_value=action),
                patch.object(MockForkHandoverEnv, "step", autospec=True, side_effect=fail_with_echo),
            ):
                code, summary, run_dir, stdout = self.run_cli(
                    "--agent", "echo", "--episodes", "1", config=config_prefix + profile,
                )
            episode, = summary["episodes"]
            episode_dir, (_, decision, terminal) = self.read_episode(run_dir, episode)
            self.assertEqual((code, episode["status"], episode["steps"]), (1, "env_error", 1))
            self.assertEqual(decision["action"], {"skill": "pickup", "say": "ready", "cue": "[REDACTED]"})
            self.assertEqual(decision["reason"], "[REDACTED]")
            self.assertEqual(terminal["error"], decision["reason"])
            self.assertEqual(episode["error"], decision["reason"])
            self.assertIn("[REDACTED]", stdout)
            self.assertNotIn(FAKE_KEY, stdout)
            expected_info = {"success": False, "native": [[{"[REDACTED]": "[REDACTED]"}, "retained", 7]]}
            for recorded_info in (decision["info"], terminal["env_result"], episode["env_info"],
                                  episode["evaluation"]["native_result"]):
                self.assertEqual(recorded_info, expected_info)
            for path in (run_dir / "summary.json", episode_dir / "trajectory.jsonl"):
                self.assertNotIn(FAKE_KEY, path.read_text(encoding="utf-8"))

    def test_http_error_is_secret_safe(self):
        transport = Mock(side_effect=HTTPError(
            f"https://test.invalid/{FAKE_KEY}", 401, FAKE_KEY, {"Authorization": FAKE_KEY}, None,
        ))
        code, summary, run_dir, _ = self.run_vlm(transport)
        transport.assert_called_once()
        self.assertEqual(code, 1)
        episode, = summary["episodes"]
        self.assertEqual((episode["status"], episode["steps"]), ("provider_error", 0))
        _, (_, decision, _) = self.read_episode(run_dir, episode)
        self.assertEqual(decision["reason"], "Provider returned HTTP 401.")
        self.assertEqual(episode["error"], decision["reason"])

    def test_transport_failures_log_only_exception_class(self):
        for exception_type in (URLError, TimeoutError, OSError, HTTPException, ValueError):
            with self.subTest(exception=exception_type.__name__), patch("agents.time.sleep"):
                transport = Mock(side_effect=exception_type(f"Bearer {FAKE_KEY}"))
                code, summary, _, _ = self.run_vlm(transport)
                episode, = summary["episodes"]
                self.assertEqual((code, episode["status"], episode["steps"]), (1, "provider_error", 0))
                self.assertIn(f"({exception_type.__name__})", episode["error"])

    def test_transient_network_retry_recovers(self):
        observation = MockForkHandoverEnv().reset()
        transport = Mock(side_effect=[
            HTTPException("RemoteDisconnected"),
            br'{"choices":[{"message":{"content":"{\"skill\":\"pickup\"}"}}]}',
        ])
        with patch("agents.time.sleep") as sleep_mock:
            agent = OpenAICompatibleVLMAgent(
                "test-vision", api_key_env="", max_retries=2, retry_backoff_s=0.5, transport=transport,
            )
            self.assertEqual(agent.act(observation), Action("pickup"))
        self.assertEqual(transport.call_count, 2)
        sleep_mock.assert_called_once_with(0.5)

    def test_https_transport_uses_proxy_from_environment(self):
        proxy = "http://127.0.0.1:7897"
        response = MagicMock(code=200)
        response.__enter__.return_value = response
        response.read.return_value = br'{"choices":[{"message":{"content":"{\"skill\":\"wait\"}"}}]}'
        env = {"HTTP_PROXY": proxy, "HTTPS_PROXY": proxy, "NO_PROXY": "localhost"}
        # Windows needs SystemRoot to initialize TLS before https_open is mocked.
        if os.name == "nt":
            env["SystemRoot"] = os.environ["SystemRoot"]
        with (
            patch.dict(os.environ, env, clear=True),
            patch("urllib.request.HTTPSHandler.https_open", autospec=True, return_value=response) as https_open,
        ):
            agent = OpenAICompatibleVLMAgent("test-vision", base_url="https://test.invalid/v1", api_key_env="")
            self.assertEqual(agent.act(MockForkHandoverEnv().reset()), Action("wait"))
        https_open.assert_called_once()
        _, request = https_open.call_args.args
        self.assertEqual(request.host, "127.0.0.1:7897")
        self.assertEqual(request._tunnel_host, "test.invalid")

    def test_optional_auth_and_missing_image(self):
        observation = MockForkHandoverEnv().reset()
        transport = Mock(return_value=br'{"choices":[{"message":{"content":"{\"skill\":\"pickup\"}"}}]}')
        agent = OpenAICompatibleVLMAgent("local-vision", api_key_env="", transport=transport)
        with self.assertRaises(AgentProviderError):
            agent.act(replace(observation, rgb={}))
        transport.assert_not_called()
        self.assertEqual(agent.act(observation), Action("pickup"))
        self.assertIsNone(transport.call_args.args[0].get_header("Authorization"))

    def test_codex_auth_fallback_and_env_precedence(self):
        auth = self.directory / "auth.json"
        auth.write_text(json.dumps({"api_key": f" {FAKE_KEY}\r\n"}), encoding="utf-8")
        transport = Mock(return_value=br'{"choices":[{"message":{"content":"{\"skill\":\"wait\"}"}}]}')
        observation = MockForkHandoverEnv().reset()
        with patch("agents.CODEX_AUTH_PATH", auth), patch.dict(os.environ, {}, clear=True):
            OpenAICompatibleVLMAgent("local-vision", transport=transport).act(observation)
            self.assertEqual(transport.call_args.args[0].get_header("Authorization"), f"Bearer {FAKE_KEY}")
            with patch.dict(os.environ, {"OPENAI_API_KEY": " env-test-only\n"}):
                OpenAICompatibleVLMAgent("local-vision", transport=transport).act(observation)
                self.assertEqual(transport.call_args.args[0].get_header("Authorization"), "Bearer env-test-only")

    def test_action_fields(self):
        self.assertEqual(Action.from_json('```JSON\n{"skill":"wait","say":"ready"}\n```'),
                         Action("wait", say="ready"))
        for raw in ('[]', '{}', '{"skill":"turn"}', '{"skill":"wait","cue":null}',
                    '{"skill":"wait","say":4}', '{"skill":"wait","extra":true}', '{}{}',
                    '{"skill":"wait","say":"first","say":"second"}',
                    r'{"skill":"wait","cue":"first","c\u0075e":"second"}'):
            with self.subTest(raw=raw), self.assertRaises(ActionFormatError):
                Action.from_json(raw)

    def test_custom_agent_env_and_evaluator(self):
        for evaluator in ("evaluate_fixture", "FixtureEvaluator"):
            with self.subTest(evaluator=evaluator):
                code, summary, run_dir, _ = self.run_cli(
                    "--agent", "custom_local", "--env", "mock_env:MockForkHandoverEnv",
                    config=f"""
evaluator = "test_pipeline:{evaluator}"
[agents.custom_local]
class = "test_pipeline:LocalAgent"
""",
                )
                self.assertEqual(code, 0)
                for episode in summary["episodes"]:
                    _, rows = self.read_episode(run_dir, episode)
                    self.assertEqual(rows[1]["action"]["cue"], "fresh agent")
                    self.assertEqual(episode["evaluation"]["row_count"], len(rows))
                    self.assertEqual(episode["evaluation"]["native_result"], episode["env_info"])
                    self.assertIs(episode["env_success"], True)
