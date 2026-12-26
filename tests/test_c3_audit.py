import json
from dataclasses import replace
from inspect import getsourcefile
from pathlib import Path
import unittest
from unittest.mock import patch

from c3_agents import PublicContext, ScriptedC3Agent, request_payload
from c3_audit import (ARCHIVE, assert_no_biomechanics, assert_public_payload, attest, behavioral_checks,
                      evidence, inspect_source, source_digest, static_checks, verify_archive, verify_attestation)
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

    def test_safety_module_is_private_in_static_graph(self):
        self.assertIn("c3_safety_physics", static_checks())
        for module in ("c3_agents", "c3_robot", "c3_tools", "c3_vision_client", "c3_operator"):
            for fragment in ("from c3_safety_physics import SafetyPhysics",
                             "value = env._safety_listener",
                             "return_value = dict(physical_safety=measurement)"):
                with self.subTest(module=module, fragment=fragment), self.assertRaises(ValueError):
                    inspect_source(module, fragment)
        inspect_source("c3_evaluate", "from c3_safety_physics import SafetyPhysics")

    def test_new_context_and_native_result_routes_reject_private_payload_fields(self):
        for field in ("object_gt", "human_gt", "physical_safety", "safety_intervals", "private_m2b",
                      "inferred_muscle_activation"):
            for value in ({"observation": {field: None}},
                          "Shared controls\n" + json.dumps({"observation": {field: None}}),
                          {"type": "function_call_output", "output": json.dumps({field: None})}):
                with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, "field reached"):
                    assert_public_payload(value)
        for field in ("private_m2b", "private_telemetry"):
            with self.assertRaisesRegex(ValueError, "Boundary violation"):
                inspect_source("c3_agents", f"x = {{{field!r}: False}}")
        assert_public_payload({"ik_diagnostics": {"reason_code": "JOINT_LIMIT_CONSTRAINED", "executed": False}})

    def test_biomechanics_is_private_in_module_graph_and_nested_payloads(self):
        self.assertIn("c3_biomech", static_checks())
        for module in ("c3_agents", "c3_robot", "c3_tools", "c3_vision_client", "c3_operator"):
            for fragment in ("from c3_biomech import BiomechTrace",
                             "value = env._biomech_trace",
                             "return_value = dict(inferred_tendon_tension_n=None)"):
                with self.subTest(module=module, fragment=fragment), self.assertRaises(ValueError):
                    inspect_source(module, fragment)
        inspect_source("c3_evaluate", "from c3_biomech import BiomechTrace")
        for item in ({"arm": {"joint_limit_utilization": None}},
                     {"text": '\u007b"inferred_muscle_activation": null\u007d'},
                     {"human": [{"biomechanics": {}}]}):
            with self.subTest(item=item), self.assertRaisesRegex(ValueError, "Biomechanical field"):
                assert_no_biomechanics(item)

    def test_private_projection_fields_are_rejected_individually_on_all_routes(self):
        # Enumerate the projection schema independently of the audit registry.
        fields = (
            "requested_backend", "source_hz", "ik_hz", "inferred_muscle_activation",
            "muscles", "accepted_frames", "candidate_frames", "solver_failed_frames",
            "solver_failure_rate", "unmapped_contact_frames", "raw_wrist_p95_m",
            "raw_fingertip_p95_m", "force_resultant_relative_error_max",
            "wrench_moment_relative_error_max", "force_absolute_error_max_n",
            "moment_absolute_error_max_nm", "worst_window_dynamics_normalized_rms",
            "maximum_activation_spread_by_muscle", "candidate_frame", "wrist_error_m",
            "max_fingertip_error_m", "wrist_orientation_error_deg", "equality_error_rad",
            "full_rate_solver_failures", "wrist_disagreement_p95_m", "fingertip_disagreement_p95_m",
            "orientation_disagreement_p95_deg", "independent_coordinate_disagreement_rad",
            "unmapped_contact_frames_full_and_coarse", "contact_onset_delta_ms", "contact_impulse_delta_ns",
        )
        for field in fields:
            with self.subTest(field=field, route="static"), self.assertRaisesRegex(ValueError, "Boundary violation"):
                inspect_source("c3_agents", f"result = {{{field!r}: None}}")
            with self.subTest(field=field, route="human"), self.assertRaisesRegex(ValueError, "Biomechanical field"):
                assert_no_biomechanics({"human": [{"quality": {field: None}}]})
            with self.subTest(field=field, route="robot"), self.assertRaisesRegex(ValueError, "Biomechanical field"):
                output = json.dumps({"quality": {field: None}})
                assert_no_biomechanics(json.dumps({"input": [{"output": output}]}))

        public = {"quality": "VALID", "samples": [{"ms": 20}]}
        inspect_source("c3_agents", f"result = {public!r}")
        assert_no_biomechanics(public)
        assert_no_biomechanics(json.dumps(public))

    def test_v2_capture_preserves_live_state_and_public_sensor_bytes(self):
        import mujoco as mj
        from c3_safety_physics import SafetyPhysics
        import numpy as np

        with C3MuJoCo() as env:
            env.capture()
            # The host shadow pass varies by a few RGB levels even on repeated
            # renders of exactly the same disabled state. Use deterministic RGB.
            env._renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = 0

            def replay(safety):
                env._safety_listener = safety
                env._hand_targets["right"] = env.hand_target("right", "pinch")
                sensors = []
                for _ in range(4):
                    self.assertIsNone(env.wait_tick())
                    observation = env.capture()
                    sensors.append((tuple(sha256(rgb) for rgb in observation.rgb),
                                    encode(observation.to_public_dict()), env.pad_samples_after(0.)))
                return sensors

            data_fields = ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "sensordata",
                           "qacc", "qacc_warmstart", "actuator_force", "geom_xpos", "geom_xmat")
            model_fields = ("geom_contype", "geom_conaffinity", "actuator_gainprm", "geom_solref", "geom_solimp")
            baseline = replay(None)
            state = {field: getattr(env._data, field).copy() for field in data_fields}
            parameters = {field: getattr(env._model, field).copy() for field in model_fields}
            # Reuse the same OpenGL context for both deterministic replays.
            env._reset(env.seed)
            safety = SafetyPhysics(env._model, env._data)
            observed = replay(safety)
            result = safety.finalize(80)
            self.assertEqual(result["status"], "SAFE", result)
            for field in data_fields:
                with self.subTest(field=field):
                    np.testing.assert_array_equal(getattr(env._data, field), state[field])
            for field in model_fields:
                np.testing.assert_array_equal(getattr(env._model, field), parameters[field])
            self.assertEqual(baseline, observed)
            self.assertFalse(result["anti_leak_verified"])
            self.assertFalse(result["official_ranking_eligible"])

    def test_v2_campaign_manifest_binds_profile_and_preserves_v1_resume(self):
        from tempfile import TemporaryDirectory

        from c3_runner import main
        from c3_safety_physics import PROFILE

        with TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
            args = ["--mode", "dry-run", "--models", "gpt-4o", "--scenarios", "S0",
                    "--seeds", "101", "--output-dir", folder]
            self.assertEqual(main(args), 0)
            manifest_path = Path(folder) / "run_manifest.json"
            v1 = manifest_path.read_bytes()
            self.assertEqual(main(args + ["--resume"]), 0)
            self.assertNotIn("scoring_version", json.loads(v1))
            with self.assertRaises(SystemExit) as mismatch:
                main(args + ["--scoring-version", "c3_v2", "--resume"])
            self.assertEqual(mismatch.exception.code, 2)
            self.assertEqual(manifest_path.read_bytes(), v1)
        with TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder:
            args = ["--mode", "dry-run", "--models", "gpt-4o", "--scenarios", "S0",
                    "--seeds", "101", "--output-dir", folder, "--scoring-version", "c3_v2"]
            self.assertEqual(main(args), 0)
            record = json.loads((Path(folder) / "run_manifest.json").read_bytes())
            self.assertEqual(record["schema"], "hri.c3.run.v2")
            self.assertEqual(record["sources"]["safety_profile"], sha256(PROFILE.read_bytes()))
            self.assertEqual(main(args + ["--resume"]), 0)

    def test_v1_campaign_parallel_private_diagnostics_keep_scores_and_public_payloads_identical(self):
        from tempfile import TemporaryDirectory

        from c3_runner import main, model_config
        from c3_safety_physics import PROFILE
        from c3_scenarios import make_platform

        profile = model_config()[0]["gpt-4o"]
        payloads = []

        class WaitAgent(ScriptedC3Agent):
            def __init__(self):
                super().__init__([("get_robot_state", {}),
                                  ("wait_for_contact_or_release", dict(arm="right", event="timeout", timeout_s=.04)),
                                  ("get_robot_state", {})])
                self.context = PublicContext()
                payloads.append([])

            def decide(self, turn, previous, **kwargs):
                body = request_payload(profile, self.context)
                assert_public_payload(body)
                payloads[-1].append(body)
                return super().decide(turn, previous, **kwargs)

            def record(self, call, result):
                self.context.record(call, result)

        options = {"default": [], "m2b": ["--private-m2b"],
                   "m3a": ["--biomechanics-backend", "anatomical_proxy"],
                   "combined": ["--private-m2b", "--biomechanics-backend", "anatomical_proxy"]}
        baseline = None
        with (TemporaryDirectory(dir=Path(__file__).resolve().parent.parent) as folder,
              patch("c3_runner.ScriptedC3Agent", WaitAgent),
              patch("c3_runner.make_platform", side_effect=lambda spec: make_platform(spec, render=False)),
              patch("c3_runner.OpenAITransport", side_effect=AssertionError("live transport"))):
            for name, flags in options.items():
                with self.subTest(name=name):
                    output = Path(folder) / name
                    args = ["--mode", "eval", "--models", "gpt-4o", "--scenarios", "S0",
                            "--seeds", "101", "--output-dir", str(output)]
                    self.assertEqual(main(args + flags), 0)
                    episode, = (output / "episodes").iterdir()
                    primary = (episode / "score.json").read_bytes(), (episode / "public_transcript.json").read_bytes()
                    score = json.loads(primary[0])
                    self.assertTrue(score["valid"])
                    self.assertFalse(score["anti_leak_verified"])
                    self.assertFalse(score["official_ranking_eligible"])
                    assert_public_payload(json.loads(primary[1]))
                    assert_no_biomechanics(score)
                    report = json.loads((output / "results.json").read_bytes())
                    self.assertEqual(report["episodes"][0]["score"], score)
                    self.assertNotIn("safety_intervals", report)
                    if baseline is None:
                        baseline = primary
                    self.assertEqual(baseline, primary)
                    self.assertEqual(payloads[0], payloads[-1])

                    manifest = json.loads((output / "run_manifest.json").read_bytes())
                    self.assertEqual(manifest["schema"], "hri.c3.run.v1")
                    self.assertNotIn("scoring_version", manifest)
                    private = json.loads((episode / "private_telemetry.json").read_bytes())
                    if "--private-m2b" in flags:
                        self.assertTrue(manifest["private_m2b"])
                        self.assertEqual(manifest["sources"]["safety_profile"], sha256(PROFILE.read_bytes()))
                        self.assertEqual(private["physical_safety"]["status"], "SAFE")
                        self.assertTrue(private["safety_intervals"])
                    else:
                        self.assertNotIn("private_m2b", manifest)
                        self.assertNotIn("physical_safety", private)
                        self.assertNotIn("safety_intervals", private)
                    if "--biomechanics-backend" in flags:
                        diagnostic = private["biomechanics"]
                        self.assertEqual(diagnostic["biomechanics_backend"], "anatomical_proxy")
                        self.assertEqual(diagnostic["samples"], 40)
                        self.assertEqual(diagnostic["physical_contact_evidence"], private.get("physical_safety"))
                    else:
                        self.assertNotIn("biomechanics", private)
                    self.assertEqual(main(args + flags + ["--resume"]), 0)
                    with patch("sys.stderr"):
                        with self.assertRaises(SystemExit) as mismatch:
                            alternate = (flags + ["--private-m2b"] if "--private-m2b" not in flags
                                         else [flag for flag in flags if flag != "--private-m2b"])
                            main(args + alternate + ["--resume"])
                        self.assertEqual(mismatch.exception.code, 2)
