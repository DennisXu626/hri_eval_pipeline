import json
from dataclasses import replace
from inspect import getsourcefile
from pathlib import Path
import unittest
from unittest.mock import patch

from c3_audit import (ARCHIVE, attest, behavioral_checks, evidence, inspect_source,
                      source_digest, static_checks, verify_archive, verify_attestation)
from c3_mujoco import C3MuJoCo
from c3_robot import ROOT as REFERENCE_ROOT, C3HandController
from perception import encode
from perception_assets import sha256
from c3_vision_client import BACKEND, SCHEMA


class AuditTests(unittest.TestCase):
    def test_ast_graph_and_negative_controls(self):
        self.assertIn("c3_tools", static_checks())
        for code in ("import contracts as c", "import mujoco", "from agents import AuthorizedForkPolicy",
                     "x.contact", "dict(object_gt=1)", "update(contact_guard=True)",
                     "update(return_contacts=flag)", "__import__('os')", "read_text('private/scores')"):
            with self.assertRaises(ValueError):
                inspect_source("c3_tracking", code)
        with self.assertRaises(ValueError):
            inspect_source("c3_mujoco", "hand.update(data, target)")

    def test_canary_differential_and_future_frames(self):
        self.assertEqual(behavioral_checks(), dict(canary="PASS", differential="PASS", causality="PASS"))
        from c3_vision_client import public_packet
        def leak(obs, *args):
            return dict(public_packet(obs, *args), debug=obs.instruction)
        with patch("c3_audit.public_packet", leak), self.assertRaisesRegex(ValueError, "canary"):
            behavioral_checks()

    def test_differential_rejects_derived_object_and_human_gt_at_sensor_boundary(self):
        capture = C3MuJoCo.capture
        for name in ("fork", "human_root"):
            for field in ("xpos", "xmat"):
                with self.subTest(body=name, field=field):
                    def leak(env):
                        obs = capture(env)
                        derived = getattr(env._data.body(name), field)
                        positions = (*map(float, derived), *obs.joints.position_rad[len(derived):])
                        return replace(obs, joints=replace(obs.joints, position_rad=positions))

                    with (patch.object(C3MuJoCo, "capture", leak),
                          self.assertRaisesRegex(ValueError, "Differential mutation")):
                        behavioral_checks()

    def test_all_571_hashes_and_one_byte_mutation(self):
        self.assertEqual(verify_archive()["hashes"], 571)
        path = ARCHIVE/"c2c_r2_results/predictions_c2c_r2_half/runtime.json"
        read = Path.read_bytes
        def altered(file):
            data = read(file)
            return data[:-1]+b"!" if file == path else data
        with patch.object(Path, "read_bytes", altered), self.assertRaisesRegex(ValueError, "hash mismatch"):
            verify_archive()

    def test_attestation_tamper_and_version_change(self):
        args = ("a"*64, b"scene", b"score")
        raw = attest(evidence(*args))
        self.assertFalse(verify_attestation(raw, *args))
        record = json.loads(raw)
        record["anti_leak_verified"] = True
        with self.assertRaises(ValueError):
            verify_attestation(encode(record), *args)
        with self.assertRaises(ValueError):
            verify_attestation(raw, "b"*64, *args[1:])
        with self.assertRaises(ValueError):
            verify_attestation(raw[:-1]+b" ", *args)

    def test_each_w01_dependency_mutation_invalidates_attestation(self):
        args = ("a"*64, b"scene", b"score")
        report = evidence(*args)
        raw = attest(report)
        self.assertFalse(verify_attestation(raw, *args))
        firmware = REFERENCE_ROOT / "assets/vendor/sharpa/wave_01/W01_firmware_joint_limits"
        dependencies = (Path(getsourcefile(C3HandController.update)),
                        firmware / "firmware_lookup_tables.py", firmware / "joint_soft_limits.py")
        read_bytes = Path.read_bytes
        for path in dependencies:
            dependency = path.resolve(strict=True)
            with self.subTest(dependency=dependency.name):
                def tampered(file):
                    raw_bytes = read_bytes(file)
                    return raw_bytes + b"\n# changed\n" if file == dependency else raw_bytes

                with patch.object(Path, "read_bytes", tampered):
                    self.assertNotEqual(source_digest(), report["source_digest"])
                    with self.assertRaisesRegex(ValueError, "Incomplete checks"):
                        attest(report)
                    with self.assertRaisesRegex(ValueError, "Attestation mismatch"):
                        verify_attestation(raw, *args)

    def test_independent_execution_record_and_external_pin(self):
        args = ("a"*64, b"scene", b"score")
        report = evidence(*args)
        identity = dict(schema=SCHEMA, backend=BACKEND, stereo_scale=.5, engine_digest=report["backend_digest"])
        ready = dict(identity, inventory_digest=args[0])
        runtime = dict(run_id="test-run", source_commit=report["source_commit"],
                       source_digest=report["source_digest"], health=identity)
        evaluated = encode(runtime)
        report["runtime_sha256"] = sha256(evaluated)
        record = dict(report_sha256=sha256(encode(report)), historical=report["historical"],
                      runtime=runtime, ready=ready,
                      scheduler="physical=0 device=cuda:0 job=123", job=123, application_exit="0",
                      isolation=dict(job=123, run_id="test-run", verdict="PASS",
                                     runtime_sha256=sha256(evaluated), ready_sha256=sha256(encode(ready))))
        raw = encode(record)
        approval = dict(reviewer="test-only", report_sha256=record["report_sha256"],
                        execution_evidence_sha256=sha256(raw), execution_provenance="PASS", verdict="PASS")
        pin = sha256(encode(approval))
        signed = attest(report, approval, pin, execution_evidence=raw)
        self.assertTrue(verify_attestation(signed, *args, pin, runtime=evaluated, execution_evidence=raw))
        with self.assertRaises(ValueError):
            attest(report, approval, "0"*64, execution_evidence=raw)
        for bad in (None, raw[:-1]+b" ", encode(dict(record, job=999))):
            with self.assertRaises(ValueError):
                verify_attestation(signed, *args, pin, runtime=evaluated, execution_evidence=bad)
        # Even a matching pin and evidence digest cannot repair a broken binding.
        for changed in (dict(runtime=dict(runtime, run_id="other")), dict(job=999),
                        dict(ready=dict(record["ready"], engine_digest="f"*64)),
                        dict(historical={}), dict(isolation={}), dict(application_exit="1")):
            substituted = encode(dict(record, **changed))
            other = dict(approval, execution_evidence_sha256=sha256(substituted))
            with self.assertRaises(ValueError):
                attest(report, other, sha256(encode(other)), execution_evidence=substituted)
