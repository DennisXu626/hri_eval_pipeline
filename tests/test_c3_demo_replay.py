from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from c3_audit import DOMAIN_OF, assert_public_payload, inspect_source, static_checks
from c3_contracts import AtomicCall
from c3_demo_render import (COMMAND, COUNTERFACTUAL, ORIGINAL, RECORDED, Profile, Recording,
                            RecordingLimit, Storage, file_sha256, verify_manifest)
from c3_runner import _log_value, capture_demo
from c3_scenarios import make_platform, scenario_spec
from c3_tools import C3Tools, CIMockVision


class DemoReplayTests(unittest.TestCase):
    def test_provenance_and_hashes_are_verified(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            artifacts = {}
            for i, label in enumerate((ORIGINAL, RECORDED, COMMAND, COUNTERFACTUAL)):
                name = f"{i}.bin"
                path = root / name
                path.write_bytes(bytes([i]))
                artifacts[name] = dict(bytes=1, provenance=label, sha256=file_sha256(path))
            manifest = dict(schema="hri.c3.demo.v1", complete=True, anti_leak_verified=False,
                            official_ranking_eligible=False, artifacts=artifacts)
            verify_manifest(root, manifest)
            actual = artifacts["0.bin"]["provenance"]
            artifacts["0.bin"]["provenance"] = "UNKNOWN"
            with self.assertRaises(ValueError):
                verify_manifest(root, manifest)
            artifacts["0.bin"]["provenance"] = actual
            (root / "0.bin").write_bytes(b"X")
            with self.assertRaisesRegex(ValueError, "integrity"):
                verify_manifest(root, manifest)

    def test_state_and_command_recording_cannot_feed_back_into_public_result(self):
        with TemporaryDirectory() as temp:
            storage = Storage(Path(temp), replace(Profile.load(), reserve_bytes=0), enforce_output=False)
            spec = scenario_spec("V2_STATIONARY", 101)

            def actions(platform):
                tools = C3Tools(platform, CIMockVision())
                out = [_log_value(tools.dispatch(AtomicCall("1", "get_robot_state", "{}")))]
                self.assertIsNone(platform.wait_tick())
                out.append(_log_value(tools.dispatch(AtomicCall("2", "get_robot_state", "{}"))))
                return out, platform._human_document()

            with make_platform(spec, render=False) as platform:
                base = actions(platform)
            with make_platform(spec, render=False) as platform:
                with capture_demo(platform, storage, "recorded"):
                    with_recording = actions(platform)
                self.assertEqual(with_recording, base)
            assert_public_payload(with_recording[0])
            metadata = json.loads(storage.path("recorded.sensors.json").read_bytes())
            self.assertTrue(metadata["complete"])
            self.assertEqual(metadata["state_ms"], [0, 20])
            self.assertEqual(metadata["command_ms"], list(range(20)))
            self.assertEqual(metadata["provenance"], ORIGINAL)

    def test_private_visualization_domain_and_no_reverse_import(self):
        self.assertIn("c3_demo_render", static_checks())
        self.assertEqual(DOMAIN_OF["c3_demo_render"], "PRIVATE_VISUALIZATION")
        for module in ("c3_tools", "c3_demo_control", "c3_human_llm"):
            for code in ("import c3_demo_render", "from c3_runner import capture_demo", "x = payload.demo_state"):
                with self.subTest(module=module, code=code), self.assertRaises(ValueError):
                    inspect_source(module, code)
        with self.assertRaises(ValueError):
            assert_public_payload(dict(spectator_rgb="pixels"))

    def test_stereo_sink_failure_cannot_become_public_vision_unavailable(self):
        spec = scenario_spec("S0", 101)
        arguments = '{"asset":"fork_v1","prompt":"a fork."}'
        call = AtomicCall("1", "locate_object", arguments)
        with make_platform(spec) as platform:
            expected = _log_value(C3Tools(platform, CIMockVision()).dispatch(call))
        with TemporaryDirectory() as temp, make_platform(spec) as platform:
            storage = Storage(Path(temp), replace(Profile.load(), reserve_bytes=0), enforce_output=False)
            with self.assertRaisesRegex(RuntimeError, "recording stopped"):
                with capture_demo(platform, storage, "failed_recording"):
                    with patch.object(Recording, "capture", side_effect=RecordingLimit("storage")):
                        actual = _log_value(C3Tools(platform, CIMockVision()).dispatch(call))
                        self.assertEqual(actual, expected)
            index = json.loads(storage.path("failed_recording.sensors.json").read_bytes())
            self.assertFalse(index["complete"])

    def test_caps_fail_closed_while_retaining_bounded_partial_evidence(self):
        profile = replace(Profile.load(), reserve_bytes=0, scene_bytes=500, package_bytes=700)
        with TemporaryDirectory() as temp:
            storage = Storage(Path(temp), profile, enforce_output=False)
            storage.write("first.bin", b"x" * 400, "first")
            with self.assertRaises(RecordingLimit):
                storage.write("first.more.bin", b"x" * 101, "first")
            storage.write("second.bin", b"x" * 300, "second")
            with self.assertRaises(RecordingLimit):
                storage.write("third.bin", b"y")
            self.assertEqual(sum(path.stat().st_size for path in storage.files()), 700)
        with TemporaryDirectory() as temp:
            storage = Storage(Path(temp), replace(Profile.load(), reserve_bytes=0), enforce_output=False)
            recorder = Recording(storage, "partial", [0.], 1)
            recorder.step(0, [2.])
            recorder.finish(complete=False)
            self.assertFalse(json.loads(storage.path("partial.sensors.json").read_bytes())["complete"])
