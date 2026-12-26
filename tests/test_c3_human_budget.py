import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from c3_audit import assert_human_payload
from c3_budget import BudgetLedger, BudgetStop, Price, RoleLimit
from c3_human_llm import HumanAction, HumanDecisionView, LiveHumanPolicy, MockHumanTransport, human_profile
from c3_runner import _checkpoint, _read_episode
from c3_scenarios import scenario_spec
from dataclasses import asdict


class HumanBudgetTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parents[1])))
        self.path = self.folder / "budget_ledger.jsonl"
        self.profile = human_profile()
        self.robot = "e01-robot"
        self.human = "e01-human"
        self.model = self.profile.tier
        self.config = dict(run_id="m3b", prices={self.model: self.profile.price}, ceiling=100_000,
                           retry_limit=4, decision_inputs=24576, decision_outputs=1152,
                           episode_inputs=30000, episode_outputs=2000,
                           roles=dict(robot=RoleLimit(95_000, (30000, 2000), (24576, 1152), retries=True),
                                      human=self.profile.role),
                           bindings={self.robot: (self.model, "robot-snapshot"),
                                     self.human: (self.model, self.profile.mock_snapshot)})

    @staticmethod
    def view(i):
        return HumanDecisionView(i, "READY", "READY", "NONE", 3, ("HOLD_READY", "REFUSE"), i, i*20)

    def test_role_accounts_six_decisions_zero_paid_and_no_replay(self):
        ledger = BudgetLedger(self.path, **self.config)
        key = ledger.reserve(self.robot, self.model, 0, 1, 1000, 100)
        ledger.reconcile(key, usage=(900, 80))
        transport = MockHumanTransport((HumanAction("HOLD_READY", .4), '{"primitive":"REFUSE","parameter":null,"gt":1}'))
        policy = LiveHumanPolicy(transport, ledger.account(self.human))
        with patch("c3_agents.OpenAITransport.__call__", side_effect=AssertionError("network must be unreachable")) as paid:
            for i in range(6):
                self.assertIn(policy.decide(self.view(i)).primitive, ("HOLD_READY", "REFUSE"))
                if i == 1:
                    self.assertEqual(policy.fallback_reason, "malformed_primitive")
            self.assertEqual(policy.decide(self.view(0)), HumanAction("HOLD_READY", .4))
            paid.assert_not_called()
        self.assertEqual(len(transport.requests), 6)
        for payload in transport.requests:
            assert_human_payload(payload, self.profile.mock_snapshot)
        self.assertEqual(ledger.totals(self.human)["charged_micro"], 6*self.profile.price.cost(700, 20))
        self.assertEqual(ledger.totals(self.robot)["charged_micro"], self.profile.price.cost(900, 80))
        with self.assertRaises(BudgetStop):
            ledger.reserve(self.human, self.model, 6, 1, 1, 1)
        with self.assertRaises(BudgetStop):
            ledger.reserve(self.human, self.model, 0, 2, 1, 1, retry=True)
        reopened = BudgetLedger(self.path, **self.config, require_existing=True)
        self.assertEqual(reopened.totals(), ledger.totals())
        retry = LiveHumanPolicy(transport, reopened.account(self.human))
        self.assertEqual(retry.decide(self.view(0)), HumanAction("HOLD_READY", .4))
        self.assertEqual(len(transport.requests), 6)

    def test_role_ceiling_aggregate_and_active_reservation(self):
        limits = dict(self.config["roles"], human=RoleLimit(2000, (24576, 768), (4096, 128), 6))
        cfg = dict(self.config, roles=limits, ceiling=2100)
        ledger = BudgetLedger(self.path, **cfg)
        with self.assertRaisesRegex(BudgetStop, "Role cost"):
            ledger.reserve(self.human, self.model, 0, 1, 2000, 1)
        key = ledger.reserve(self.human, self.model, 0, 1, 1200, 20)
        with self.assertRaisesRegex(BudgetStop, "unresolved"):
            ledger.reserve(self.robot, self.model, 0, 1, 100, 1)
        ledger.reconcile(key, usage=(1200, 20))
        with self.assertRaisesRegex(BudgetStop, "campaign ceiling"):
            ledger.reserve(self.robot, self.model, 0, 1, 800, 20)
        with self.assertRaisesRegex(BudgetStop, "role binding"):
            ledger.reserve("e02-human", self.model, 0, 1, 1, 1)

    def append_reservation(self, episode, decision, attempt, inputs, outputs, **overrides):
        row = dict(run_id="m3b", event="reserve", request=[episode, self.model, decision, attempt],
                   inputs=inputs, outputs=outputs, retry=attempt > 1,
                   cost_micro=self.profile.price.cost(inputs, outputs))
        with self.path.open("a", encoding="utf8") as stream:
            stream.write(json.dumps(dict(row, **overrides)) + "\n")

    def test_cumulative_replay_decision_26000_and_episode_31000(self):
        ledger = BudgetLedger(self.path, **self.config)
        key = ledger.reserve(self.robot, self.model, 0, 1, 20000, 100)
        ledger.reconcile(key, usage=(20000, 100))
        valid_prefix = self.path.read_bytes()
        for decision, attempt, inputs in ((0, 2, 6000), (1, 1, 11000)):
            with self.subTest(decision=decision):
                with self.assertRaisesRegex(BudgetStop, "token ceiling"):
                    ledger.reserve(self.robot, self.model, decision, attempt, inputs, 100, retry=attempt > 1)
                self.append_reservation(self.robot, decision, attempt, inputs, 100)
                with self.assertRaisesRegex(BudgetStop, "Invalid budget_ledger"):
                    BudgetLedger(self.path, **self.config, require_existing=True)
                self.path.write_bytes(valid_prefix)

    def test_orphan_malformed_binding_and_no_blind_resubmit(self):
        ledger = BudgetLedger(self.path, **self.config)
        valid_prefix = self.path.read_bytes()
        for row in (dict(event="confirm"), dict(event="unknown"), dict(invalid_field=True)):
            self.append_reservation(self.human, 0, 1, 1, 1, **row)
            with self.assertRaises(BudgetStop):
                ledger.requests()
            self.path.write_bytes(valid_prefix)
        self.path.write_bytes(valid_prefix + b'{"event":"reserve"')
        with self.assertRaises(BudgetStop):
            ledger.requests()
        self.path.write_bytes(valid_prefix)
        with self.assertRaises(BudgetStop):
            BudgetLedger(self.path, **dict(self.config, bindings={self.human: (self.model, "changed")}))
        key = ledger.reserve(self.human, self.model, 0, 1, 1, 1)
        with self.assertRaises(BudgetStop):
            ledger.reserve(self.robot, self.model, 0, 1, 1, 1)
        ledger.reconcile(key, usage=(1, 1))
        row = dict(id="e01", spec=asdict(scenario_spec("V2_STATIONARY", 101)),
                   robot_account_id=self.robot, human_account_id=self.human)
        episode = self.folder / "e01"
        with self.assertRaisesRegex(BudgetStop, "Missing checkpoint"):
            _read_episode(episode, row, "frozen", ledger)
        _checkpoint(episode, row, "frozen", state="started", turns=[], metrics={})
        score, metrics = _read_episode(episode, row, "frozen", ledger)
        self.assertFalse(score["valid"])
        self.assertEqual(metrics["stop"], "interrupted")
        self.assertEqual(metrics["human_accounting_mock"]["submissions"], 1)
        self.assertEqual(_read_episode(episode, row, "frozen", ledger), (score, metrics))

    def test_failed_provider_submission_falls_back_and_blocks_followups(self):
        ledger = BudgetLedger(self.path, **self.config)

        def transport(_):
            raise TimeoutError

        policy = LiveHumanPolicy(transport, ledger.account(self.human))
        self.assertEqual(policy.decide(self.view(0)), HumanAction("HOLD_READY", .4))
        self.assertEqual(policy.fallback_reason, "provider_failure")
        self.assertEqual(policy.decide(self.view(1)), HumanAction("HOLD_READY", .4))
        self.assertEqual(policy.fallback_reason, "budget_stop")
        self.assertEqual(ledger.totals(self.human)["unresolved"], 1)
