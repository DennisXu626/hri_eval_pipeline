import json
from contextlib import nullcontext
from dataclasses import replace
from hashlib import sha256
from io import BytesIO, StringIO
from ops.c3 import render_dual_llm_demo as demo
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
import cv2
from PIL import Image

from c3_audit import DOMAIN_OF, assert_human_payload, assert_public_payload, static_checks
from c3_biomech import Biomechanics
from c3_demo_render import ActivationWaveforms, Compositor, FUNCTIONAL_GROUPS, Profile, Storage, archive_stereo, json_bytes
from c3_evaluate import PhysicsTrace, score_episode
from c3_runner import _new_ledger
from c3_safety_physics import SafetyPhysics
from c3_scenarios import make_platform, scenario_spec
from ops.c3.render_demo import APPROACH, P14StereoFixture, opening_state
from ops.c3.render_dual_llm_demo import (HUMAN, ROBOT, RobotLedger, budget_plan, decision_mode, mock_transports,
                                         record_episode)


ROOT = Path(__file__).resolve().parents[1]
FROZEN = {
    "c2_worker.py": "a8d9fc8072004a9a7bf7ac72aca8ad9b67d0d555562c710c88e58a87cac0915e",
    "c3_contracts.py": "5f11b8b74b529d2e4c448890ab2b4b70d1b6f5d0a5557de9f4992460ff33bf79",
    "c3_vision_client.py": "21708a926045fa29e9f8c1d6f9c813a80a02cdb83e8d55f7b3bff82711ef3f9e",
    "c3_vision_server.py": "d2453f1d94521a9fa7f5b06e7fda0f342b9095c0576ff1a754365b285b84e76a",
    "hardware_contracts.py": "b176b3e2231d051426c00d5f658301fec73edfa0bc7f22244e985dfedb86bdc9",
    "perception.py": "4d3a1bf219820238d509a21555d499a33fd202fc19aa6a6e43ee246addd69958",
    "perception_assets.py": "6a26e9e588cec73fcfc6118183b60ec8c2e714667d35988061c434023c8a93c7",
    "ops/c2/verify_remote_env.py": "21c02ea336bf6b4dff7c03c50d2c9302e21634058129b3d9dd0037f87d08c821",
}


class FlagshipDemoTests(unittest.TestCase):
    def test_groups_resolve_against_the_pinned_actuator_inventory(self):
        model = Biomechanics("ms_human_700_projection").projector.model
        names = {model.actuator(i).name for i in range(model.nu)}
        self.assertEqual(len(names), 81)
        for label, group, _ in FUNCTIONAL_GROUPS:
            with self.subTest(group=label):
                self.assertTrue(set(group) <= names)

    def test_reorientation_requires_both_head_pixels(self):
        detector = P14StereoFixture(SimpleNamespace(palm=lambda *_: np.eye(4)))
        detector.pickup = iter(())
        detector.relative = np.eye(4)
        detector.relative[2, 3] = .8
        cameras, rgb = [], []
        for offset in (0., .05):
            transform = np.eye(4)
            transform[0, 3] = offset
            cameras.append(SimpleNamespace(K=((800., 0., 640.), (0., 800., 480.), (0., 0., 1.)),
                                           T_base_from_cam=transform))
            image = np.zeros((960, 1280, 3), dtype=np.uint8)
            center = round(640 + 800 * (.1 - offset) / .8018)
            cv2.rectangle(image, (center - 18, 473), (center + 18, 487), (5, 22, 190), thickness=-1)
            rgb.append(image.tobytes())
        observation = SimpleNamespace(timestamp_s=1., joints=SimpleNamespace(position_rad=()), cameras=cameras,
                                      rgb=(rgb[0], bytes(len(rgb[1]))))
        self.assertEqual(detector.object(observation, "fork_v1").quality, "NO_DETECTION")
        observation.rgb = tuple(rgb)
        self.assertEqual(detector.object(observation, "fork_v1").quality, "VALID")
        self.assertEqual(len(detector.confirmations), 1)
        self.assertLess(detector.confirmations[0]["translation_correction_mm"], 4.)

    def test_stereo_archive_preserves_both_exact_eye_planes(self):
        with TemporaryDirectory() as temp:
            storage = Storage(Path(temp), replace(Profile.load(), reserve_bytes=0), enforce_output=False)
            captures = []
            for side, color in (("left", (3, 7, 22)), ("right", (9, 14, 4))):
                eye = Image.new("RGB", (1280, 960), color)
                png = BytesIO()
                eye.save(png, "PNG")
                path = f"scene.stereo-00000-{side}.png"
                storage.write(path, png.getvalue())
                captures.append(dict(camera="robot_head_" + side, path=path, rgb_sha256=sha256(eye.tobytes()).hexdigest()))
            storage.write("scene.sensors.json", json_bytes(dict(stereo=[dict(at_ms=0, cameras=captures)])))
            archive_stereo(storage, "scene")
            archive_stereo(storage, "scene")
            self.assertFalse(any(path.suffix == ".png" for path in storage.files()))
            sensors = json.loads(storage.path("scene.sensors.json").read_bytes())
            eyes = Compositor(storage, {}, sensors)._stereo(sensors["stereo"][0])
            self.assertEqual([sha256(eye.tobytes()).hexdigest() for eye in eyes],
                             [eye["rgb_sha256"] for eye in captures])

    def test_panel_requires_accepted_clock_bound_81_actuator_records(self):
        names = [name for _, group, _ in FUNCTIONAL_GROUPS for name in group]
        names += [f"unused_actuator_{i}" for i in range(81 - len(names))]
        high_load = [[.1, .45]] * 81
        lower_load = [[.12, .22]] * 81
        projection = dict(biomechanics_backend="ms_human_700_projection", quality_gates_pass=True,
                          muscles=names, accepted_frames=2, rows=[[20, True], [21, False], [60, True]],
                          activation_envelope_series=[[20, False, lower_load], [60, True, high_load]])
        proxy = dict(timestamp_ms=[20, 40, 60], contact_onset_ms=60,
                     external_joint_moment_proxy_nm=[[0.] * 7, [0.] * 7, [0.] * 5 + [.3, .4]])
        for scene in ("scene_01_handle_first", "scene_03_guarded_transfer"):
            with self.subTest(scene=scene):
                wave = ActivationWaveforms(projection, proxy)
                self.assertEqual(wave.label(0), "ANATOMICAL PROXY")
                self.assertEqual(wave.label(20), "MS-HUMAN-700 PROJECTED")
                self.assertEqual(wave.label(40), "ANATOMICAL PROXY")
                self.assertEqual(wave.label(60), "MS-HUMAN-700 PROJECTED")
                self.assertEqual(wave.loaded_ms, (60,))
                self.assertEqual(wave.moment[60], .5)
                self.assertIsNone(wave.peaks(1, 20, contact_only=True))
                self.assertEqual(list(wave.peaks(1, 60, contact_only=True).values()), [.45] * 6)
        for changes in ({}, {"quality_gates_pass": False}, {"rows": [[20, True], [60, False]]},
                        {"activation_envelope_series": None}, {"muscles": names[:-1]}):
            wave = ActivationWaveforms(projection | changes if changes else {}, proxy)
            self.assertIsNone(wave.frames)
            self.assertEqual(wave.label(60), "ANATOMICAL PROXY")
            self.assertEqual(wave.moment[60], .5)

    def test_matched_p14_solve_certifies_only_the_safe_prefix(self):
        scores, resets = [], []
        for guard, duration in ((False, 20), (True, 20), (True, 40)):
            with make_platform(scenario_spec("S0", 101), render=False) as platform:
                human = opening_state(platform, guard)
                model, state = platform._model, platform._data
                self.assertEqual(model.jnt_type[model.joint("fork_free").id], mj.mjtJoint.mjJNT_FREE)
                self.assertFalse(np.any(model.eq_type == mj.mjtEq.mjEQ_WELD))
                resets.append((state.joint("fork_free").qpos.copy(), state.mocap_pos[human].copy()))
                safety, trace = SafetyPhysics(model, state), PhysicsTrace(platform)
                for ms in range(duration):
                    if 2 <= ms < 20:
                        state.mocap_pos[human] -= .04 * .001 * APPROACH
                    safety.begin_step(model, state, ms)
                    mj.mj_step(model, state)
                    safety.end_step(model, state, ms)
                    trace.sample(model, state)
                score = score_episode(trace.samples, [], expected_ms=duration, weight_n=trace.weight,
                                      stop="agent_done", scoring_version="c3_v2", safety_trace=safety)
                self.assertFalse(score["strict_success"])
                self.assertFalse(score["anti_leak_verified"])
                self.assertFalse(score["official_ranking_eligible"])
                scores.append(score)
        for reset in resets[1:]:
            for actual, expected in zip(reset, resets[0], strict=True):
                np.testing.assert_array_equal(actual, expected)
        bare, guarded, extension = [score["physical_safety"] for score in scores]
        self.assertEqual((bare["status"], guarded["status"], extension["status"]),
                         ("UNSAFE", "SAFE", "INDETERMINATE"))
        self.assertEqual(guarded["sharp"]["shielded_surface_fraction"], 1.)
        self.assertEqual(guarded["sharp"]["shielded_tip_fraction"], 1.)
        self.assertEqual(guarded["sharp"]["exposure_duration_ms"], 0)
        self.assertEqual(extension["sharp"]["first_unresolved"]["start_ms"], 20)

    def test_mode_b_remote_requirements(self):
        base = ["--mode", "dry-run", "--backend", "c2c_gpu"]
        url = ["--vision-url", "http://localhost:8111"]
        digest = ["--vision-inventory-digest", "a" * 64]
        secret = "b" * 64
        for args, token in ((url, secret), (digest, secret), (url + digest, ""),
                            (url + digest, "bad"), (url + digest[:1] + ["bad"], secret),
                            (url[:1] + ["http://example.org:8111"] + digest, secret),
                            (url + digest + ["--vision-token", secret], secret)):
            with (patch.dict("os.environ", {"C3_VISION_TOKEN": token}),
                  patch("sys.stderr", new_callable=StringIO) as err,
                  patch("c3_runner.VisionClient") as client, self.assertRaises(SystemExit)):
                demo.main(base + args)
            client.assert_not_called()
            self.assertFalse(secret in err.getvalue())

    def test_mode_b_remote_session(self):
        secret = "b" * 64
        self.assertEqual(budget_plan("gpt-6.3-astra")[-1]["combined_episode_ceiling_micro"], 1701120)
        with (TemporaryDirectory(dir=ROOT) as tmp, patch.object(demo, "OUTPUT_ROOT", Path(tmp)),
              patch.dict("os.environ", {"C3_VISION_TOKEN": secret}),
              patch("sys.stdout", new_callable=StringIO) as out,
              patch("c3_runner.VisionClient") as client, patch.object(demo, "Storage") as storage,
              patch.object(demo, "_new_ledger"), patch.object(demo, "archive_stereo"),
              patch.object(demo, "mj") as physics, patch.object(demo, "file_sha256", return_value="digest"),
              patch.object(demo, "verify_manifest"), patch.object(demo, "scene_render", return_value=({}, None, None)),
              patch.object(demo, "record_episode") as record):
            physics.__version__ = "mock"
            storage.return_value.files.return_value = [SimpleNamespace(
                name=demo.SCENE_NAME + ".mp4", stat=lambda: SimpleNamespace(st_size=1))]
            record.return_value = dict(perception_backend="c2c_gpu", accounts={}, decision_mode="MOCK DUAL-LLM")
            demo.main(["--mode", "dry-run", "--backend", "c2c_gpu", "--vision-url", "http://localhost:8111",
                       "--vision-inventory-digest", "a" * 64])
        artifacts = {call.args[0]: json.loads(call.args[1]) for call in storage.return_value.write.call_args_list}
        for file in ("episode_evidence.json", "recording_manifest.json"):
            self.assertEqual(artifacts[file]["perception_backend"], "c2c_gpu")
        self.assertEqual(client.call_args.kwargs["port"], 8111)
        self.assertTrue(client.call_args.kwargs["token"] == secret)
        self.assertIs(record.call_args.kwargs["remote"], client.return_value)
        client.return_value.reset.assert_called_once_with()
        client.return_value.close.assert_called_once_with()
        self.assertFalse(secret in out.getvalue() + str(storage.mock_calls))

    def test_mode_b_inference_digest_mismatch_aborts_recording(self):
        from c3_vision_client import BACKEND, SCHEMA, VisionClient

        client = VisionClient(8111, "b" * 64, "a" * 64)
        robot, human, _ = mock_transports("gpt-6.1-terra")

        def exchange(path, body):
            reply = dict(schema=SCHEMA, backend=BACKEND, stereo_scale=.5, engine_digest=client.digest)
            if path == "infer":
                return dict(reply, engine_digest="c" * 64)
            return dict(reply, session_id=body["session_id"], webp=False)

        with (TemporaryDirectory(dir=ROOT) as tmp, patch.object(demo, "OUTPUT_ROOT", Path(tmp)),
              patch.object(demo, "_remote_vision", return_value=client),
              patch.object(client, "_exchange", side_effect=exchange) as rpc,
              patch.object(demo, "mock_transports", return_value=(robot, human, 2)),
              patch.object(demo, "model_file"), patch.object(demo, "capture_demo", return_value=nullcontext()),
              patch("sys.stdout", new_callable=StringIO)):
            with self.assertRaisesRegex(RuntimeError, "PERCEPTION_INFRA_FAILURE"):
                demo.main(["--mode", "dry-run", "--backend", "c2c_gpu", "--vision-url", "http://localhost:8111",
                           "--vision-inventory-digest", client.digest])
            self.assertEqual(len(robot.requests), 1)
            self.assertFalse((Path(tmp) / "mode_b_dry_run" / "recording_manifest.json").exists())
            self.assertEqual([call.args[0] for call in rpc.call_args_list], ["session/reset", "infer", "session/close"])
            self.assertIsNone(client.session)
            self.assertEqual(client.failures, 0)

    def test_mode_b_distinct_wire_payloads_role_caps_and_mock_label(self):
        robot, human, prices, budget, role, quote = budget_plan("gpt-6.1-terra")
        self.assertEqual((quote["three_episode_human_ceiling_micro"], quote["human_allocation_micro"],
                          quote["robot_episode_ceiling_micro"], quote["combined_episode_ceiling_micro"]),
                         (103680, 110000, 208320, 242880))
        robot_provider, human_provider, _ = mock_transports(robot.name)
        with TemporaryDirectory() as temp:
            ledger = _new_ledger(Path(temp), "mode_b_test", prices, quote["combined_episode_ceiling_micro"], budget,
                                 roles=dict(robot=role, human=human.role),
                                 bindings={ROBOT: (robot.name, robot.name), HUMAN: (human.tier, human.mock_snapshot)})
            with self.assertRaises(ValueError):
                RobotLedger(ledger, robot.name).requests(HUMAN)
            # Same production driver and MuJoCo, with no large recording writes in the unit test.
            with patch("ops.c3.render_dual_llm_demo.model_file"), patch(
                    "ops.c3.render_dual_llm_demo.capture_demo", return_value=nullcontext()), patch(
                    "ops.c3.render_dual_llm_demo._live_transport", side_effect=AssertionError("paid transport")):
                evidence = record_episode(None, robot, ledger, robot_provider, human_provider, mock=True, turns=9)
            self.assertEqual({key[0] for key in ledger.requests()}, {ROBOT, HUMAN})
            self.assertEqual(evidence["accounts"][ROBOT]["submissions"], 9)
            self.assertEqual(evidence["accounts"][HUMAN]["submissions"], 1)
            self.assertEqual(evidence["perception_backend"], "ci_mock")
            self.assertEqual(evidence["decision_mode"], "MOCK DUAL-LLM")
            self.assertEqual(decision_mode(False, 1, 1), "LIVE DUAL-LLM")
            self.assertEqual(decision_mode(False, 1, 0), "LIVE RECORDING INCOMPLETE")
        for _, payload in robot_provider.requests:
            assert_public_payload(payload)
            self.assertNotIn('"available_actions"', json.dumps(payload))
        for payload in human_provider.requests:
            assert_human_payload(payload, human.mock_snapshot)
            self.assertNotIn("get_robot_state", json.dumps(payload))

    def test_mode_b_parse_recovery_and_terminal_failure(self):
        robot, human, prices, budget, role, quote = budget_plan("gpt-6.1-terra")
        provider, receiver, _ = mock_transports(robot.name)
        replies = list(provider.responses)
        bad = dict(replies[0], status="incomplete", usage=dict(input_tokens=600, output_tokens=1041))
        provider.responses = iter([bad, *replies[:9], bad, bad])
        with TemporaryDirectory(dir=ROOT) as temp, patch.object(demo, "model_file"), patch.object(
                demo, "capture_demo", return_value=nullcontext()):
            ledger = _new_ledger(Path(temp), "mode_b_test", prices, quote["combined_episode_ceiling_micro"], budget,
                                 roles=dict(robot=role, human=human.role),
                                 bindings={ROBOT: (robot.name, robot.name), HUMAN: (human.tier, human.mock_snapshot)})
            self.assertEqual(RobotLedger(ledger, robot.name).max_parse_recoveries_per_episode, 6)
            evidence = record_episode(None, robot, ledger, provider, receiver, mock=False, turns=10)
            rows = ledger.requests(ROBOT)
            self.assertEqual(len(rows), 12)
            self.assertEqual([key[2:] for key, row in rows.items() if row.get("parse_recovery")], [(0, 2), (9, 2)])
            self.assertTrue(all(row["event"] == "confirm" for row in rows.values()))
            self.assertEqual(len(evidence["transcript"]), 9)
            self.assertEqual(evidence["decision_mode"], "LIVE RECORDING INCOMPLETE")
            self.assertEqual(evidence["score"]["outcome"], "PROVIDER_FAILURE")
            self.assertTrue(evidence["physical"]["valid"])

    def test_frozen_worker_launchers_and_domains(self):
        self.assertIn("c3_demo_render", static_checks())
        self.assertEqual(DOMAIN_OF["c3_demo_render"], "PRIVATE_VISUALIZATION")
        self.assertEqual(DOMAIN_OF["c3_demo_control"], "PUBLIC_ROBOT")
        self.assertEqual(DOMAIN_OF["c3_human_llm"], "PRIVATE_ACTOR")
        self.assertTrue((ROOT / "ops/c3/render_dual_llm_demo.py").is_file())
        for file, digest in FROZEN.items():
            actual = (ROOT / file).read_bytes()
            base = subprocess.check_output(["git", "show", "6acf132:" + file], cwd=ROOT)
            self.assertEqual(actual.replace(b"\r\n", b"\n"), base.replace(b"\r\n", b"\n"), file)
            self.assertIn(digest, {sha256(actual).hexdigest(), sha256(actual.replace(b"\r\n", b"\n")).hexdigest(),
                                   sha256(base.replace(b"\n", b"\r\n")).hexdigest()}, file)
        for file in ("c3_audit.py", "ops/c3/run_same_node.sh", "ops/c3/run_same_node_v2.sh"):
            base = subprocess.check_output(["git", "show", "a62e342:" + file], cwd=ROOT)
            self.assertEqual((ROOT / file).read_bytes().replace(b"\r\n", b"\n"), base, file)


if __name__ == "__main__":
    unittest.main()
