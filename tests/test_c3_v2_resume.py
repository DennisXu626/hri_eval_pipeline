"""V2 manifests, checkpoints and accounting agree across interruption and replay."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from c3_agents import ScriptedC3Agent
from c3_budget import HARD_CAP, BudgetStop
from c3_runner import _checkpoint, _new_ledger, _read_episode, model_config, run_campaign
from c3_scenarios import make_platform

ROOT = Path(__file__).resolve().parents[1]


class ResumeTests(unittest.TestCase):
    def test_offline_mock_human_billing_matches_completed_replay(self):
        models, prices, budget = model_config()
        name = "gpt-4o"
        models, prices = {name: models[name]}, {name: prices[name]}
        wait = ("wait_for_contact_or_release", dict(arm="right", event="timeout", timeout_s=.04))

        def platform(*args, **kwargs):
            result = make_platform(*args, render=False, **kwargs)
            # Advance the private clock's first decision into the short local test.
            result._human_clock = (0,)
            return result

        with TemporaryDirectory(dir=ROOT) as directory, patch("c3_runner.make_platform", platform):
            root = Path(directory)
            args = SimpleNamespace(output_dir=root, scoring_version="c3_v2", human_mode="live",
                                   scenarios=["V2_STATIONARY"], seeds=[101], backend="ci_mock", mode="eval",
                                   max_micro=HARD_CAP, resume=False)
            self.assertTrue(run_campaign(args, models, prices, budget,
                                         agent_factory=lambda row, ledger: ScriptedC3Agent((wait,))))
            prefixes = ("results.json", "SUMMARY.md", "budget_ledger.jsonl", "run_manifest.json")
            baseline = {name: (root / name).read_bytes() for name in prefixes}
            report = json.loads(baseline["results.json"])
            self.assertEqual((report["paid_provider_calls"], report["budget"]["submissions"]), (0, 1))
            args.resume = True
            never_dispatch = lambda *args: self.fail("A completed decision was rerun")
            self.assertTrue(run_campaign(args, models, prices, budget, agent_factory=never_dispatch))
            self.assertEqual(baseline, {name: (root / name).read_bytes() for name in prefixes})
            score_path = next((root / "episodes").glob("*/score.json"))
            score_path.write_bytes(score_path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "evidence hash mismatch"):
                run_campaign(args, models, prices, budget, agent_factory=never_dispatch)

    def test_unresolved_attempt_is_never_resubmitted(self):
        models, prices, budget = model_config()
        name = "gpt-4o"
        with TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            row = dict(id="e00", spec=dict(name="V2_STATIONARY", seed=101))
            ledger = _new_ledger(root, "isolated", prices, HARD_CAP, budget)
            key = ledger.reserve("e00", name, 0, 1, 42, models[name].max_output)
            ledger.reconcile(key)
            with self.assertRaisesRegex(BudgetStop, "Missing checkpoint"):
                _read_episode(root / "e00", row, "isolated", ledger, resolved=name, scoring_version="c3_v2")
            _checkpoint(root / "e00", row, "isolated", state="started", turns=[], metrics={})
            replay = _new_ledger(root, "isolated", prices, HARD_CAP, budget, resume=True)
            score, metrics = _read_episode(root / "e00", row, "isolated", replay, resolved=name,
                                           scoring_version="c3_v2")
            self.assertEqual((score["outcome"], metrics["unresolved"]), ("AUDIT_INVALID", 1))
            self.assertEqual(_read_episode(root / "e00", row, "isolated", replay, resolved=name,
                                           scoring_version="c3_v2"), (score, metrics))
            self.assertEqual(replay.requests(), ledger.requests())
            with self.assertRaises(BudgetStop):
                replay.reserve("e00", name, 0, 1, 42, models[name].max_output)
