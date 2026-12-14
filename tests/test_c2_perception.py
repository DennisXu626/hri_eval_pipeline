import ast
from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from c2_capture import CLIPS, RESETS, CUPS
from c2_evaluate import depth_errors, iou, panel, stats, summarize
from c2_worker import Engine, FoundationPose, GroundedSAM2, mediapipe_stereo, mesh_data
from perception import SyntheticPerceptionBackend, depth_supported, invalid
from perception_assets import ASSETS, build
from test_c2_contracts import vision


class Native:
    def register(self, k, rgb, depth, mask, iteration):
        self.calls = [iteration]
        self.pose_last = np.eye(4)
        self.pose_last[:3, 3] = [.037, 0, .6]
        t = self.pose_last.copy()
        t[0, 3] = 0
        return t

    def track_one(self, rgb, depth, k, iteration):
        self.calls.append(iteration)
        t = self.pose_last.copy()
        t[0, 3] -= .037
        return t


class PerceptionTests(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(len(RESETS), 12)
        self.assertEqual(len(CUPS), 4)
        self.assertEqual(list(CLIPS), [180, 332, 646, 870])
        self.assertEqual(len({t for first in CLIPS for t in range(first, first+11, 2)}), 24)

    def test_registration_and_loss(self):
        p = vision()
        native = Native()
        tracker = FoundationPose(native, [.037, 0, 0])
        mask = np.ones((20, 20), bool)
        depth = mask.astype(float)
        t = tracker.update(p, depth, mask)
        tracker.tracking = True
        np.testing.assert_allclose(t, tracker.update(p, depth, mask))
        self.assertEqual(native.calls, [5, 2])
        self.assertEqual(native.pose_last[0, 3], .037)
        self.assertIsNone(tracker.update(p, depth*0, mask))
        self.assertIsNone(native.pose_last)
        self.assertFalse(tracker.tracking)
        tracker.update(p, depth, mask)
        self.assertEqual(native.calls, [5])

    def test_engine_loss_and_reregistration(self):
        # Real gate logic, native calls stubbed. A rejected frame must break tracking.
        p = vision()
        native = Native()
        tracker = FoundationPose(native, [.037, 0, 0])
        asset = json.loads(build("fork_v1")["asset.json"])
        mask = np.ones((20, 20), bool)

        class Segment:
            def reset(self):
                pass

            def update(self, packet, timed):
                return [mask, mask], .9, "VALID"

        engine = Engine(None, Segment(), {"fork_v1": tracker}, lambda rgb: [],
                        {"fork_v1": None}, lambda: None)
        engine.reset(asset)
        with patch("c2_worker.stereo_depth", return_value=mask.astype(float)), patch(
                "c2_worker.consistency", side_effect=[(.8, 0.), (.8, 0.), (0., 1.), (.9, 0.)]):
            states = [engine.update(replace(p, frame_index=i, timestamp_s=i*.04)) for i in range(4)]
        self.assertEqual([s.quality.status for s in states], ["VALID", "VALID", "OCCLUDED", "VALID"])
        self.assertIsNone(states[2].estimated_fork)
        self.assertEqual(native.calls, [5])
        self.assertEqual(engine.mode, "registration")

    def test_native_fallback_without_centered_state(self):
        tracker = FoundationPose(Native(), [.037, 0, 0])
        mask = np.ones((20, 20), bool)
        with patch.object(tracker.estimator, "register", return_value=np.eye(4)):
            self.assertIsNone(tracker.update(vision(), mask.astype(float), mask))

    def test_filtered_fallback(self):
        mask = np.ones((40, 40), bool)
        d = np.ones(mask.shape)
        filtered = np.zeros_like(d)
        filtered.flat[:3] = 1
        self.assertFalse(depth_supported(d, mask, filtered))
        native = Native()
        tracker = FoundationPose(native, [.037, 0, 0], lambda x: filtered)
        self.assertIsNone(tracker.update(vision(), d, mask))
        self.assertFalse(hasattr(native, "calls"))
        filtered.flat[3] = 1
        self.assertTrue(depth_supported(d, mask, filtered))
        d.flat[200:] = 0
        self.assertFalse(depth_supported(d, mask))
        self.assertFalse(depth_supported(d[:9, :10], mask[:9, :10]))

    def test_no_stale_pose(self):
        engine = SyntheticPerceptionBackend()
        engine.reset(json.loads(build("fork_v1")["asset.json"]))
        p = vision()
        self.assertTrue(engine.update(p).quality.valid)
        stale = engine.update(replace(p, timestamp_s=1.121, frame_index=1))
        self.assertEqual(stale.quality.status, "STALE")
        for state in (stale, invalid(p, "OCCLUDED", 1.)):
            self.assertIsNone(state.estimated_object)
            self.assertIsNone(state.estimated_fork)
        with self.assertRaises(ValueError):
            engine.update(p)

    def test_ambiguous_detection(self):
        detector = GroundedSAM2(lambda rgb, text: [([0, 0, 8, 9], .8)]*2, None)
        masks, _, status = detector.update(vision(), lambda key, f, *args: f(*args))
        self.assertIsNone(masks)
        self.assertEqual(status, "AMBIGUOUS_IDENTITY")

    def test_hand_stereo_only(self):
        p = vision()
        def detect(rgb):
            x = 660 if rgb is p.robot_head_left else 610
            return [("Left", .9, [(x+i, 350+i%3, 42.) for i in range(21)])]
        hand, pose = mediapipe_stereo(p, detect)
        self.assertAlmostEqual(hand["wrist"]["position_m"][2], .625548179)
        np.testing.assert_allclose(hand["palm"]["position_m"], np.mean(
            [hand[k+"_base"]["position_m"] for k in ("index", "middle", "ring", "pinky")], axis=0))
        self.assertIsNotNone(pose)
        self.assertEqual(mediapipe_stereo(p, lambda rgb: detect(rgb)*2), ({}, None))

    def test_evaluator_denominators(self):
        ref = np.array([[1, 1, 1, 1]], bool)
        pred = np.array([[1, 1, 0, 0]], bool)
        self.assertEqual(iou(ref, pred), .5)
        values, count = depth_errors(ref*500, pred*508, ref)
        self.assertEqual((stats(values)["median"], len(values), count), (8, 2, 4))
        rows = [dict(visibility=v, phase="occlusion", split="evaluation", visible_hand=[],
                     valid=True, detected=True, correct=i == 3, iou_left=None, iou_right=None)
                for i, v in enumerate(["complete", "complete", "recovery", "recovery"])]
        metrics, gates = summarize(rows, {"full":[values]}, dict(timings_ms=[], peak_gpu_gib=None,
                                  min_free_gpu_gib=None, peak_rss_gib=None, retries=0, downloads=0, backend="dry_run"))
        self.assertEqual((metrics["false_valid"], metrics["recovery_frames"]), (2, 2))
        self.assertFalse(gates["false_valid"])
        self.assertFalse(gates["real_inference"])

    def test_overlay(self):
        packet = vision()
        pose = np.eye(4)
        pose[2, 3] = .6
        mask = np.zeros((960, 1280), bool)
        mesh = mesh_data(ASSETS / "cup_v1/mesh.obj")
        image = panel(Image.fromarray(packet.robot_head_left), packet, mesh,
                      json.loads(build("cup_v1")["asset.json"]), pose, mask, mask*500,
                      {"palm":[0, 0, .5]}, "synthetic")
        self.assertEqual(image.size, (800, 600))

    def test_worker_import_isolation(self):
        for name in ("c2_worker", "perception", "perception_assets", "hardware_contracts"):
            tree = ast.parse(Path(__file__).parents[1].joinpath(name+".py").read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
                    self.assertFalse(any(m.startswith(("mujoco", "c2_evaluate", "c2_capture",
                                                       "multiprocessing")) for m in modules))
