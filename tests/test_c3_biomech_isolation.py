import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from c3_agents import PublicContext, packed, request_payload
from c3_audit import assert_human_payload, assert_no_biomechanics
from c3_biomech import Biomechanics, asset_directory
from c3_budget import BudgetLedger
from c3_contracts import AtomicCall
from c3_evaluate import PhysicsTrace, score_episode, solve_identity
from c3_human_llm import HumanAction, LiveHumanPolicy, MockHumanTransport, human_profile
from c3_mujoco import C3MuJoCo
from c3_runner import main, model_config
from c3_safety_physics import SafetyPhysics
from c3_scenarios import FrozenHumanScript, HumanEvent
from c3_tools import C3Tools, CIMockVision


class IsolationTests(unittest.TestCase):
    def test_biomechanics_observes_without_changing_c3_or_provider_payload(self):
        profiles, _, _ = model_config()
        profile = profiles["gpt-4o"]
        with C3MuJoCo(render=False) as env:
            def replay(evaluator):
                env._reset(env.seed)
                trace = PhysicsTrace(env, biomechanics=evaluator is not None)
                env._physics_listener = trace.sample
                env._safety_listener = safety = SafetyPhysics(env._model, env._data)
                self.assertIsNone(env.wait_tick())
                tools = C3Tools(env, CIMockVision())
                call = AtomicCall("control", "get_robot_state", "{}")
                context = PublicContext()
                context.record(call, tools.dispatch(call))
                actual_payload = request_payload(profile, context, endpoint=profile.endpoint)
                assert_no_biomechanics(actual_payload)
                primary = [score_episode(trace.samples, [], expected_ms=20, weight_n=trace.weight,
                                         stop="tool_budget", scoring_version=version, safety_trace=safety)
                           for version in ("c3_v1", "c3_v2")]
                self.assertFalse(primary[1]["anti_leak_verified"])
                self.assertFalse(primary[1]["official_ranking_eligible"])
                before = solve_identity(env._data)
                private = trace.biomechanics_document(evaluator, 20, primary[1]) if evaluator else None
                self.assertEqual(before, solve_identity(env._data))
                state = [getattr(env._data, name).copy() for name in
                         ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "sensordata", "qacc",
                          "qacc_warmstart", "actuator_force", "geom_xpos", "geom_xmat")]
                return trace.document(20), primary, packed(actual_payload), state, private

            baseline, observed = replay(None), replay(Biomechanics("anatomical_proxy"))
            self.assertEqual(baseline[:3], observed[:3])
            for expected, actual in zip(baseline[3], observed[3]):
                np.testing.assert_array_equal(expected, actual)
            self.assertEqual(observed[-1]["biomechanics_backend"], "anatomical_proxy")
            self.assertNotIn("biomechanics", observed[0])

    def _replay_v2_tick(self, biomechanics, **receiver):
        profiles, _, _ = model_config()
        profile = profiles["gpt-4o"]
        with C3MuJoCo(render=False, **receiver) as env:
            if "human_policy" in receiver:
                # Exercise the first live decision in the same tick as trace sampling.
                env._human_clock = (0,)
            trace = PhysicsTrace(env, biomechanics=biomechanics)
            env._physics_listener = trace.sample
            self.assertIsNone(env.wait_tick())
            self.assertEqual(len(trace.samples), 20)
            if biomechanics:
                self.assertIs(trace._biomech_trace.arm, env._anatomy.arm_model)
                self.assertEqual([row.ms for row in trace._biomech_trace.rows], list(range(1, 21)))
                evidence = trace.biomechanics_document(Biomechanics("anatomical_proxy"), 20, {})
                self.assertEqual(evidence["biomechanics_backend"], "anatomical_proxy")
                self.assertEqual(evidence["samples"], 20)
            tools = C3Tools(env, CIMockVision())
            call = AtomicCall("control", "get_robot_state", "{}")
            context = PublicContext()
            context.record(call, tools.dispatch(call))
            payload = request_payload(profile, context, endpoint=profile.endpoint)
            assert_no_biomechanics(payload)
            human = env._human_document()
            self.assertEqual(human["decisions"], [dict(
                at_ms=0, action=dict(primitive="ATTEMPT_GRASP", parameter=None), fallback=None)])
            return trace.document(20), solve_identity(env._data), packed(payload), human

    def test_frozen_v2_biomechanics_samples_without_changing_robot_payload(self):
        script = FrozenHumanScript("V2_STATIONARY", 101, (
            HumanEvent(0, HumanAction("ATTEMPT_GRASP")),
        ), "test-only")
        baseline = self._replay_v2_tick(False, human_script=script)
        self.assertEqual(self._replay_v2_tick(True, human_script=script), baseline)

    def test_live_v2_biomechanics_samples_without_changing_policy_payloads(self):
        profile = human_profile()
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            results = []
            for biomechanics in (False, True):
                ledger = BudgetLedger(Path(folder) / f"budget-{biomechanics}.jsonl", run_id="biomech-isolation",
                                      prices={profile.tier: profile.price},
                                      roles={"robot": profile.role, "human": profile.role},
                                      bindings={"e01-human": (profile.tier, profile.mock_snapshot)})
                transport = MockHumanTransport((HumanAction("ATTEMPT_GRASP"),))
                policy = LiveHumanPolicy(transport, ledger.account("e01-human"))
                outcome = self._replay_v2_tick(biomechanics, human_policy=policy)
                self.assertEqual(len(transport.requests), 1)
                payload = transport.requests[0]
                assert_human_payload(payload, profile.mock_snapshot)
                results.append((outcome, packed(payload)))
        self.assertEqual(results[0], results[1])

    def test_opt_in_backend_is_frozen_in_resume_and_default_manifest_stays_v1(self):
        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(dir=root) as folder:
            args = ["--dry-run", "--models", "gpt-4o", "--scenarios", "S0", "--seeds", "101"]
            default = args + ["--output-dir", str(Path(folder) / "default")]
            self.assertEqual(main(default), 0)
            manifest = Path(folder) / "default" / "run_manifest.json"
            contents = manifest.read_bytes()
            self.assertEqual(main(default + ["--resume"]), 0)
            self.assertEqual(manifest.read_bytes(), contents)
            self.assertNotIn("biomechanics", json.loads(contents))
            opts = ["--biomechanics-backend", "anatomical_proxy"]
            explicit = args + ["--output-dir", str(Path(folder) / "private")]
            self.assertEqual(main(explicit + opts), 0)
            self.assertEqual(main(explicit + opts + ["--resume"]), 0)
            manifest = json.loads((Path(folder) / "private" / "run_manifest.json").read_bytes())
            self.assertEqual(manifest["biomechanics"], Biomechanics("anatomical_proxy").binding)
            self.assertFalse(manifest["anti_leak_verified"])
            self.assertFalse(manifest["official_ranking_eligible"])
            with self.assertRaises(SystemExit) as changed:
                main(explicit + ["--resume"])
            self.assertEqual(changed.exception.code, 2)

    def test_incomplete_capture_neither_falls_back_nor_alters_primary_score(self):
        with C3MuJoCo(render=False) as env:
            trace = PhysicsTrace(env, biomechanics=True)
            env._physics_listener = trace.sample
            env.wait_tick()
            proxy = Biomechanics("anatomical_proxy")
            evidence = trace.biomechanics_document(proxy, 21, {})
            self.assertEqual(evidence["biomechanics_backend"], "unavailable")
            self.assertIsNone(evidence["inferred_muscle_activation"])
        with patch("c3_biomech.asset_directory", return_value=asset_directory() / "absent"):
            with self.assertRaisesRegex(ValueError, "assets are absent"):
                Biomechanics("ms_human_700_projection")

    def test_campaign_private_telemetry_and_completed_checkpoint_resume(self):
        class WaitAgent:
            def decide(self, turn, previous, **kwargs):
                if turn == 0:
                    return AtomicCall("wait", "wait_for_contact_or_release",
                                      '{"arm":"right","event":"timeout","timeout_s":0.04}')

            def record(self, call, result):
                pass

        root = Path(__file__).resolve().parents[1]
        with TemporaryDirectory(dir=root) as folder, patch("c3_runner.ScriptedC3Agent", WaitAgent):
            args = ["--mode", "eval", "--models", "gpt-4o", "--scenarios", "S0", "--seeds", "101",
                    "--backend", "ci_mock", "--output-dir", folder,
                    "--biomechanics-backend", "anatomical_proxy"]
            self.assertEqual(main(args), 0)
            episode, = (Path(folder) / "episodes").iterdir()
            telemetry = json.loads((episode / "private_telemetry.json").read_bytes())
            self.assertEqual(telemetry["biomechanics"]["samples"], 40)
            self.assertEqual(telemetry["biomechanics"]["biomechanics_backend"], "anatomical_proxy")
            for filename in ("public_transcript.json", "score.json"):
                assert_no_biomechanics(json.loads((episode / filename).read_bytes()))
            self.assertEqual(main(args + ["--resume"]), 0)

    @unittest.skipUnless(asset_directory().exists(), "pinned MS-Human asset path is absent")
    def test_staged_backend_remains_offline_and_private(self):
        with patch("urllib.request.urlopen", side_effect=AssertionError("network")), C3MuJoCo(render=False) as env:
            backend = Biomechanics("ms_human_700_projection")
            baseline = PhysicsTrace(env)
            env._physics_listener = baseline.sample
            env.wait_tick()
            baseline_state = solve_identity(env._data)
            env._reset(env.seed)
            trace = PhysicsTrace(env, biomechanics=True)
            env._physics_listener = trace.sample
            env.wait_tick()
            state = solve_identity(env._data)
            self.assertEqual(baseline_state, state)
            self.assertEqual(baseline.document(20), trace.document(20))
            results = trace.biomechanics_document(backend, 20, {})
            self.assertEqual(results["biomechanics_backend"], "ms_human_700_projection")
            self.assertTrue(results["quality_gates_pass"], results["quality"])
            self.assertEqual(results["accepted_frames"], 20)
            self.assertEqual(solve_identity(env._data), state)
            with self.assertRaises(ValueError):
                assert_no_biomechanics(results)
