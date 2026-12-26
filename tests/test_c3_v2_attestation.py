"""V2 domain and evidence binding checks without an execution approval."""

from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from c3_agents import MockProviderTransport, ProviderFailure, ROBOT_CONTEXT_V2, packed
from c3_audit import (DOMAINS, attest, evidence, inspect_source, source_digest, static_checks,
                      v2_configuration_manifest, verify_attestation, verify_execution)
from c3_budget import HARD_CAP
from c3_runner import _provider_receipt, model_config, preflight
from c3_vision_client import BACKEND, SCHEMA
from perception import encode
from perception_assets import sha256

ROOT = Path(__file__).resolve().parents[1]


class AttestationTests(unittest.TestCase):
    def test_classification_and_direction(self):
        self.assertEqual(set(static_checks()), set().union(*DOMAINS.values()))
        self.assertEqual(len(DOMAINS), 6)
        for module, fragment in (
                ("c3_demo_control", "from c3_scenarios import scenario_spec"),
                ("c3_demo_control", "import c3_safety_physics"),
                ("c3_demo_control", "import c3_human_llm"),
                ("c3_agents", "from c3_demo_render import feed_policy"),
                ("c3_human_llm", "from c3_robot import RobotKinematics"),
                ("c3_human_llm", "from c3_agents import PublicContext"),
                ("c3_budget", "import c3_runner"),
                ("c3_receiver", "import c3_tools"),
                ("c3_mujoco", "import c3_evaluate")):
            with self.subTest(module=module, fragment=fragment), self.assertRaises(ValueError):
                inspect_source(module, fragment)

    def test_explicit_catalog_profile_and_manifest_byte_binding(self):
        manifest = v2_configuration_manifest()
        files = ("profiles_c3.toml", "profiles_safety_v2.toml", "profiles_biomech.toml", "profiles_human_v2.toml",
                 "scenarios/c3_v2/frozen_human_scripts.json", "scenarios/c3_v2/anatomical_postures.json",
                 "assets_manifests/ms_human_700.lock.json", "ops/c3/stage_ms_human.py")
        original = source_digest()
        read = Path.read_bytes
        for filename in files:
            self.assertIn(filename, manifest)

            def tamper(path):
                raw = read(path)
                return raw + b" " if path == ROOT / filename else raw

            with self.subTest(file=filename), patch.object(Path, "read_bytes", tamper):
                self.assertNotEqual(v2_configuration_manifest()[filename], manifest[filename])
                self.assertNotEqual(source_digest(), original)

    def test_unapproved_v2_runtime_and_synthetic_execution_remain_ineligible(self):
        args = ("a" * 64, b"audited scene", b"audited score")
        report = evidence(*args, scoring_version="c3_v2")
        identity = dict(schema=SCHEMA, backend=BACKEND, stereo_scale=.5, engine_digest=report["backend_digest"])
        runtime = dict(run_id="offline-m4", source_commit=report["source_commit"],
                       source_digest=report["source_digest"], health=identity,
                       v2_protocol=report["v2_protocol"], execution_kind="offline")
        report["runtime_sha256"] = sha256(encode(runtime))
        raw = attest(report)
        self.assertFalse(verify_attestation(raw, *args, runtime=encode(runtime), scoring_version="c3_v2"))
        signed = json.loads(raw)
        self.assertFalse(signed["anti_leak_verified"] or signed["official_ranking_eligible"])
        report_sha = sha256(encode(report))
        ready = dict(identity, inventory_digest=args[0])
        record = dict(report_sha256=report_sha, historical=report["historical"], runtime=runtime, ready=ready,
                      job=123, scheduler="physical=0 device=cuda:0 job=123", application_exit="0",
                      isolation=dict(job=123, run_id=runtime["run_id"], verdict="PASS",
                                     runtime_sha256=report["runtime_sha256"], ready_sha256=sha256(encode(ready))))
        with self.assertRaisesRegex(ValueError, "Missing live v2"):
            verify_execution(report, encode(record), sha256(encode(record)))
        signed["report"]["v2_protocol"]["human_schedule_sha256"] = "0" * 64
        signed["sha256"] = sha256(encode({k: v for k, v in signed.items() if k != "sha256"}))
        with self.assertRaisesRegex(ValueError, "Attestation mismatch"):
            verify_attestation(encode(signed), *args, runtime=encode(runtime), scoring_version="c3_v2")

    def test_provider_receipt_cannot_cross_context_versions(self):
        models, prices, budget = model_config()
        name = "gpt-4o"
        models, prices = {name: models[name]}, {name: prices[name]}
        snapshot, alternative, *_ = models[name].snapshots
        response = dict(model=snapshot, status="completed", usage=dict(input_tokens=100, output_tokens=20),
                        output=[dict(type="function_call", call_id="offline-call",
                                     name="get_robot_state", arguments="{}")])
        transport = MockProviderTransport([dict(data=[dict(id=snapshot)]), response, response, response])
        with TemporaryDirectory(dir=ROOT) as directory:
            root = Path(directory)
            args = SimpleNamespace(output_dir=root, max_micro=HARD_CAP, confirm_micro=400000,
                                   scoring_version="c3_v2")
            self.assertTrue(preflight(args, models, prices, budget, transport_factory=lambda: transport))
            receipt = root / "preflight.json"
            document, original = _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)
            for _, payload in transport.requests[1:]:
                self.assertIn(ROBOT_CONTEXT_V2, packed(payload))
            with self.assertRaises(ValueError):
                _provider_receipt(receipt, models)
            document["protocol"]["robot_context_schema_sha256"] = "f" * 64
            receipt.write_bytes(encode(document))
            with self.assertRaises(ValueError):
                _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)

            valid = json.loads(original)
            self.assertEqual(valid["spend_micro"], 1350)
            self.assertEqual((valid["models"][name]["endpoint"], valid["models"][name]["resolved"]),
                             ("responses", snapshot))
            for field, value in (("endpoint", "chat"), ("resolved", alternative)):
                with self.subTest(field=field):
                    invalid = deepcopy(valid)
                    invalid["models"][name][field] = value
                    receipt.write_bytes(encode(invalid))
                    with self.assertRaisesRegex(ValueError, "probe identity does not match"):
                        _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)
            for probes in ([], ["image_tool", "text_tool", "tool_result"]):
                with self.subTest(probes=probes):
                    invalid = deepcopy(valid)
                    invalid["models"][name]["probes"] = probes
                    receipt.write_bytes(encode(invalid))
                    with self.assertRaisesRegex(ValueError, "incomplete probe sequence"):
                        _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)

            receipt.write_bytes(encode(dict(valid, spend_micro=0)))
            with self.assertRaisesRegex(ValueError, "spending does not match"):
                _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)

            # Remove the last probe and its charge, first with the original
            # digest and then with a digest matching the shortened ledger.
            ledger = root / "budget_ledger.jsonl"
            entries = ledger.read_bytes().splitlines(keepends=True)
            for index in (2, 4, 6):
                self.assertEqual(json.loads(entries[index])["probe_identity"], ["responses", snapshot])
            for identity in (None, ["chat", snapshot], ["responses", alternative]):
                with self.subTest(first_probe_identity=identity):
                    first = json.loads(entries[2])
                    first.pop("probe_identity")
                    if identity is not None:
                        first["probe_identity"] = identity
                    mixed = b"".join([*entries[:2], encode(first), *entries[3:]])
                    ledger.write_bytes(mixed)
                    receipt.write_bytes(encode(dict(valid, ledger_sha256=sha256(mixed))))
                    with self.assertRaisesRegex(ValueError, "probe identity does not match"):
                        _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)
            short = b"".join(entries[:-2])
            ledger.write_bytes(short)
            receipt.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "accounting evidence does not match"):
                _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)
            receipt.write_bytes(encode(dict(valid, ledger_sha256=sha256(short), spend_micro=900)))
            with self.assertRaisesRegex(ValueError, "does not cover every successful probe"):
                _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)

    def test_preflight_fallback_requires_all_successful_probes_on_chat(self):
        models, prices, budget = model_config()
        name = "gpt-4o"
        models, prices = {name: models[name]}, {name: prices[name]}
        snapshot = models[name].snapshots[0]
        inventory = dict(data=[dict(id=snapshot)])
        responses = dict(model=snapshot, status="completed", usage=dict(input_tokens=100, output_tokens=20),
                         output=[dict(type="function_call", call_id="offline-call",
                                      name="get_robot_state", arguments="{}")])
        chat = dict(model=snapshot, usage=dict(prompt_tokens=100, completion_tokens=20),
                    choices=[dict(finish_reason="tool_calls", message=dict(tool_calls=[
                        dict(type="function", id="offline-chat-call",
                             function=dict(name="get_robot_state", arguments="{}"))]))])
        for switch_after_success in (False, True):
            with self.subTest(switch_after_success=switch_after_success), TemporaryDirectory(dir=ROOT) as directory:
                replies = [inventory]
                if switch_after_success:
                    replies.append(responses)
                replies.extend((ProviderFailure("endpoint_unsupported"), chat, chat, chat))
                transport = MockProviderTransport(replies)
                root = Path(directory)
                args = SimpleNamespace(output_dir=root, max_micro=HARD_CAP, confirm_micro=400000,
                                       scoring_version="c3_v2")
                self.assertEqual(preflight(args, models, prices, budget, transport_factory=lambda: transport),
                                 not switch_after_success)
                receipt = root / "preflight.json"
                row = json.loads(receipt.read_bytes())["models"][name]
                endpoints = [endpoint for endpoint, _ in transport.requests]
                if switch_after_success:
                    self.assertEqual(endpoints, ["models", "responses", "responses", "chat"])
                    self.assertEqual(row["status"], "BLOCKED")
                    self.assertEqual(row["probes"], ["text_tool"])
                    self.assertEqual(row["probe_diagnostics"]["image_tool"][-1]["reason"], "probe_identity_changed")
                    with self.assertRaises(ValueError):
                        _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)
                else:
                    self.assertEqual(endpoints, ["models", "responses", "chat", "chat", "chat"])
                    self.assertEqual(transport.requests[-1][1]["messages"][-1]["role"], "tool")
                    verified, _ = _provider_receipt(receipt, models, ROBOT_CONTEXT_V2)
                    self.assertEqual(verified["models"][name]["endpoint"], "chat")
