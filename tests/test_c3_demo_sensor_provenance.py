from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from c3_demo_render import (HEAD, PADS, Profile, Recording, Storage, action_lines, biomechanics_panel,
                            file_sha256, latest)
from hardware_contracts import FingertipWrench
from PIL import Image


class DemoSensorTests(unittest.TestCase):
    def test_only_original_head_frames_and_lossless_pixels(self):
        profile = replace(Profile.load(), reserve_bytes=0)
        with TemporaryDirectory() as temp:
            storage = Storage(Path(temp), profile, enforce_output=False)
            sink = Recording(storage, "scene", [0.], 1)
            left = bytes((4, 35, 214)) * (1280*960)
            right = bytes((40, 15, 64)) * (1280*960)
            packet = SimpleNamespace(timestamp_s=0., cameras=tuple(SimpleNamespace(name=n) for n in HEAD),
                                     rgb=(left, right))
            with self.assertRaises(ValueError):
                sink.capture(SimpleNamespace(timestamp_s=0., rgb=packet.rgb,
                                             cameras=(packet.cameras[0], SimpleNamespace(name="wrist"))),
                             circulation="scripted controller")
            sink.capture(packet, circulation="scripted controller")
            sink.capture(packet, circulation="scripted controller")
            self.assertEqual(len(sink.captures), 1)
            self.assertIsNone(latest(sink.captures, -1, "at_ms"))
            self.assertEqual(latest(sink.captures, 500, "at_ms")["at_ms"], 0)
            for row, expected in zip(sink.captures[0]["cameras"], packet.rgb, strict=True):
                path = storage.path(row["path"])
                with Image.open(path) as image:
                    self.assertEqual(sha256(image.tobytes()).hexdigest(), row["rgb_sha256"])
                    self.assertEqual(image.tobytes(), expected)
                self.assertNotEqual(file_sha256(path), row["rgb_sha256"])

    def test_tactile_requires_actual_ten_channel_packet_and_release_clock(self):
        with TemporaryDirectory() as temp:
            sink = Recording(Storage(Path(temp), replace(Profile.load(), reserve_bytes=0),
                                     enforce_output=False), "scene", [0.], 1)
            packet = tuple(FingertipWrench(pad, 0., (0., 0., 0.), (0., 0., 0.)) for pad in PADS)
            with self.assertRaises(ValueError):
                sink.released((packet,))
            for k in range(20):
                sink.step(k, [0.])
            sink.tick(20, [.02])
            with self.assertRaises(ValueError):
                sink.released((packet[:-1],))
            sink.released((packet,))
            self.assertIsNone(latest(sink.tactile, 19, "release_ms"))
            self.assertEqual(latest(sink.tactile, 20, "release_ms")["pads"][-1]["pad"], PADS[-1])

    def test_muscles_appear_only_after_passed_gate_and_explicit_group_mapping(self):
        projection = dict(biomechanics_backend="ms_human_700_projection", quality_gates_pass=True,
                          accepted_frames=2, available_ms=20, muscles=["EDCI"],
                          inferred_muscle_activation=[[.1, .2]])
        proxy = dict(timestamp_ms=[20], external_joint_moment_proxy_nm=[[0., 0., 0., .2, 0., .3, .4]])
        groups = {"Finger extensors": ("EDCI",), "Unmapped": ("bad",)}
        self.assertIsNone(biomechanics_panel(projection, proxy, groups, 0)["wrist_nm"])
        failed = dict(projection, quality_gates_pass=False)
        self.assertEqual(biomechanics_panel(failed, proxy, groups, 20)["wrist_nm"], .5)
        self.assertEqual(biomechanics_panel(failed, proxy, groups, 20)["label"], "ANATOMICAL PROXY")
        self.assertEqual(biomechanics_panel(projection, proxy, groups, 20)["groups"],
                         {"Finger extensors": (.1, .2)})

    def test_structured_decision_acceptance_and_result_are_causal(self):
        rows = [dict(at_ms=0, completed_ms=20, action="move_ee", source="scripted", result="ok"),
                dict(at_ms=40, completed_ms=60, action="SHIFT_TARGET", source="live", result="accepted")]
        self.assertEqual(len(action_lines(rows, 20)), 1)
        self.assertEqual(action_lines(rows, 0)[0][1], "scripted  /  in progress")
        self.assertEqual(action_lines(rows, 20)[0][1], "scripted  /  ok")
        self.assertEqual(action_lines(rows, 60)[1][1], "live  /  accepted")
        with self.assertRaises(ValueError):
            action_lines([dict(rows[0], source="unknown")], 20)
