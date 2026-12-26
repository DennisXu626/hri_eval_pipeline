"""Offline M4 campaign and fail-closed execution checks."""

from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from c3_agents import MockProviderTransport, OpenAIC3Agent, ROBOT_CONTEXT_V2
from c3_budget import HARD_CAP
from c3_evaluate import PROGRESS_FIELDS
from c3_runner import _new_ledger, _run_campaign_episode, model_config, run_campaign
from c3_scenarios import make_platform
from c3_vision_client import PerceptionInfraFailure, VisionClient

ROOT = Path(__file__).resolve().parents[1]
WAIT = ("wait_for_contact_or_release", dict(arm="right", event="timeout", timeout_s=.04))


class IntegrationTests(unittest.TestCase):
    def test_frozen_campaign_binds_the_three_milestones(self):
        from c3_agents import ScriptedC3Agent

        models, prices, budget = model_config()
        with TemporaryDirectory(dir=ROOT) as folder, patch(
                "c3_runner.make_platform", partial(make_platform, render=False)):
            root = Path(folder)
            args = SimpleNamespace(output_dir=root, scoring_version="c3_v2", human_mode="frozen",
                                   scenarios=["V2_SHIFT"], seeds=[101], backend="ci_mock", mode="eval",
                                   max_micro=HARD_CAP, resume=False, biomechanics_backend="ms_human_700_projection")
            self.assertTrue(run_campaign(args, models, prices, budget,
                                         agent_factory=lambda row, ledger: ScriptedC3Agent((WAIT,))))
            manifest = json.loads((root / "run_manifest.json").read_bytes())
            report = json.loads((root / "results.json").read_bytes())
            self.assertEqual(len(report["episodes"]), 4)
            for episode in report["episodes"]:
                folder = root / "episodes" / episode["episode_id"]
                private = json.loads((folder / "private_telemetry.json").read_bytes())
                score = json.loads((folder / "score.json").read_bytes())
                row = next(row for row in manifest["matrix"] if row["id"] == episode["episode_id"])
                self.assertEqual(private["human_actor"]["script_sha256"], row["human_script_sha256"])
                self.assertEqual(private["physical_safety"]["observed_samples"], 40)
                self.assertEqual(private["biomechanics"]["biomechanics_backend"], "ms_human_700_projection")
                self.assertEqual(len(private["biomechanics"]["muscles"]), 81)
                self.assertEqual(len(score["manipulation_progress"]), len(PROGRESS_FIELDS))
                self.assertEqual(episode["score"]["manipulation_progress"], score["manipulation_progress"])
                self.assertFalse(score["anti_leak_verified"] or score["official_ranking_eligible"])
            self.assertFalse(report["anti_leak_verified"] or report["official_ranking_eligible"])
            self.assertEqual(report["budget"]["submissions"], 0)
            self.assertTrue(all(field in (root / "SUMMARY.md").read_text(encoding="utf-8")
                                for field in PROGRESS_FIELDS))

    def test_truncation_and_ambiguous_primary_survive_cleanup(self):
        models, prices, budget = model_config()
        name = "gpt-6.2-sol"
        secret = "fake-credential-and-reasoning-canary"
        truncated = dict(model=name, status="incomplete", incomplete_details=dict(reason="max_output_tokens"),
                         usage=dict(input_tokens=225, output_tokens=900), output=[{"text": secret}])
        transport = MockProviderTransport([truncated, TimeoutError(secret)])
        with TemporaryDirectory(dir=ROOT) as directory, patch(
                "c3_runner.make_platform", partial(make_platform, render=False)):
            root = Path(directory)
            ledger = _new_ledger(root, "integration", prices, HARD_CAP, budget)
            row = dict(id="mock-sol", spec=dict(name="S0", seed=101))
            agent = OpenAIC3Agent(models[name], transport, ledger, row["id"], context_schema=ROBOT_CONTEXT_V2)
            vision = VisionClient(54321, "a" * 64, "b" * 64)
            vision.session = "offline-fixture"
            vision.reset = Mock()
            vision.close = Mock(side_effect=PerceptionInfraFailure())
            score, metrics, halt = _run_campaign_episode(root / "episode", row, "mock-run",
                                                         SimpleNamespace(backend="c2c_gpu", scoring_version="c3_v2"),
                                                         agent, vision, ledger)
            self.assertEqual((score["outcome"], metrics["stop"], halt),
                             ("PROVIDER_FAILURE", "provider_failure", "ambiguous"))
            self.assertEqual(metrics["primary_failure"], dict(stop="provider_failure", code="ambiguous"))
            self.assertEqual(metrics["cleanup_failure"]["reason"], "PERCEPTION_INFRA_FAILURE")
            first, second = metrics["provider_diagnostics"]
            self.assertEqual((first["response_status"], first["incomplete_reason"], first["reason"]),
                             ("incomplete", "max_output_tokens", "response_status"))
            self.assertEqual(second["exception_class"], "TimeoutError")
            self.assertEqual(ledger.totals()["unresolved"], 1)
            self.assertEqual(len(transport.requests), 2)
            self.assertTrue(all(body["max_output_tokens"] == 1024 for _, body in transport.requests))
            for file in root.rglob("*"):
                if file.is_file():
                    self.assertNotIn(secret.encode(), file.read_bytes())

    def test_accounting_overrun_preserves_sanitized_response_and_halts(self):
        models, prices, budget = model_config()
        name = "gpt-6.2-sol"
        secret = "fake-accounting-overrun-canary"
        reply = dict(model=name, status="incomplete", incomplete_details=dict(reason="max_output_tokens"),
                     usage=dict(input_tokens=225, output_tokens=1025), output=[{"text": secret}])
        transport = MockProviderTransport([reply])
        with TemporaryDirectory(dir=ROOT) as directory, patch(
                "c3_runner.make_platform", partial(make_platform, render=False)):
            root = Path(directory)
            ledger = _new_ledger(root, "overrun", prices, HARD_CAP, budget)
            row = dict(id="mock-sol", spec=dict(name="S0", seed=101))
            agent = OpenAIC3Agent(models[name], transport, ledger, row["id"], context_schema=ROBOT_CONTEXT_V2)
            vision = VisionClient(54321, "a" * 64, "b" * 64)
            vision.session = "offline-fixture"
            vision.reset, vision.close = Mock(), Mock()
            path = root / "episode"
            score, metrics, halt = _run_campaign_episode(path, row, "mock-run",
                                                         SimpleNamespace(backend="c2c_gpu", scoring_version="c3_v2"),
                                                         agent, vision, ledger)
            self.assertEqual((score["outcome"], metrics["stop"], halt),
                             ("PROVIDER_FAILURE", "uncertain", "budget_review"))
            self.assertEqual(metrics["provider_diagnostics"], [dict(
                decision=0, attempt=1, stage="accounting", reason="usage_overrun", exception_class="UsageOverrun",
                response_status="incomplete", incomplete_reason="max_output_tokens")])
            checkpoint = json.loads((path / "checkpoint.json").read_bytes())
            self.assertEqual(checkpoint["metrics"]["provider_diagnostics"], metrics["provider_diagnostics"])
            totals = ledger.totals()
            self.assertEqual((totals["submissions"], totals["overruns"], totals["unresolved"]), (1, 1, 0))
            self.assertEqual(totals["charged_micro"], prices[name].cost(225, 1025))
            self.assertEqual(len(transport.requests), 1)
            for file in root.rglob("*"):
                if file.is_file():
                    self.assertNotIn(secret.encode(), file.read_bytes())
