"""C2b CPU-only regressions. No network, model imports, or Slurm submission."""
import os
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from c2_evaluate import evaluate, summarize, validate_runtime, verdict
from c2_worker import FoundationPose, FoundationStereo, grounded_boxes, native_disparity
from ops.c2.verify_remote_env import layout, require_slurm, validate_config
from test_c2_contracts import vision

OPS = Path(__file__).resolve().parents[1] / "ops/c2"


class WorkerTests(unittest.TestCase):
    def test_disparity_in_native_horizontal_pixels(self):
        # Actual rounded width, not height or requested scale, controls disparity.
        grid = np.full((3, 7), 3.5)
        np.testing.assert_allclose(native_disparity(grid, 15, 8), np.full((8, 15), 7.5))

    def test_native_grid_no_double_scale(self):
        grid = np.arange(12, dtype=np.float32).reshape(3, 4)
        np.testing.assert_array_equal(native_disparity(grid, 4, 3), grid)

    def test_invalid_stereo_scale(self):
        for scale in (0, -1, 1.1):
            with self.assertRaises(ValueError):
                FoundationStereo(None, None, scale=scale)

    def test_transformers_453(self):
        class Processor:
            def post_process_grounded_object_detection(self, outputs, *, input_ids, threshold,
                                                       text_threshold, target_sizes):
                return [(outputs, input_ids, threshold, text_threshold, target_sizes)]

        self.assertEqual(grounded_boxes(Processor(), "boxes", "ids", (960, 1280)),
                         ("boxes", "ids", .3, .25, [(960, 1280)]))

    def test_old_dino_signature(self):
        class Processor:
            def post_process_grounded_object_detection(self, outputs, box_threshold, **kwargs):
                return [box_threshold]

        self.assertEqual(grounded_boxes(Processor(), None, None, (8, 8)), .3)

    def test_unrecognized_dino_signature(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            grounded_boxes(Mock(), None, None, (8, 8))

    def test_rotated_center_offset_and_native_return(self):
        pose = np.eye(4)
        pose[:2, :2] = [[0, -1], [1, 0]]
        pose[2, 3] = .5
        native = Mock()
        tracker = FoundationPose(native, [.037, 0, 0])
        native.pose_last = pose.copy()
        native.pose_last[1, 3] = .037
        native.register.return_value = pose
        mask = np.ones((20, 20), bool)
        np.testing.assert_allclose(tracker.update(vision(), mask.astype(float), mask), pose)
        native.pose_last[1, 3] = 0
        with self.assertRaisesRegex(ValueError, "centered"):
            tracker.update(vision(), mask.astype(float), mask)

    def test_three_filtered_pixels_abort_tracking(self):
        native = Mock()
        depth = np.ones((20, 20))
        kept = np.zeros_like(depth)
        kept.flat[:3] = 1
        tracker = FoundationPose(native, [0, 0, 0], lambda _: kept)
        tracker.tracking = True
        self.assertIsNone(tracker.update(vision(), depth, depth > 0))
        native.track_one.assert_not_called()
        self.assertFalse(tracker.tracking)

    def test_no_remote_weights(self):
        config, _ = layout()
        with self.assertRaisesRegex(ValueError, "paths"):
            validate_config(dict(config, files={}, stereo_checkpoint="https://test.invalid/model"))

    def test_missing_inventory(self):
        config, _ = layout()
        with self.assertRaisesRegex(ValueError, "inventory"):
            validate_config(dict(config, files={}))


class JobTests(unittest.TestCase):
    def test_shell_files(self):
        for name in ("job.sh", "setup_remote_env.sh"):
            script = (OPS / name).read_bytes()
            self.assertTrue(script.startswith(b"#!/bin/bash\n"))
            self.assertNotIn(b"\r", script)

    def test_driver_compatible_warp(self):
        self.assertIn("'warp-lang>=1.6,<1.9'", (OPS / "setup_remote_env.sh").read_text())

    def test_slurm_limits_and_offline_mode(self):
        job = (OPS / "job.sh").read_text()
        for token in ("#SBATCH --export=NONE", "#SBATCH --no-requeue", "#SBATCH --time=00:30:00",
                      "#SBATCH --cpus-per-task=4", "lyg0383", "SLURM_JOB_GPUS", "--compare-sgbm",
                      "HF_HUB_OFFLINE=1", "TRANSFORMERS_OFFLINE=1", "HF_DATASETS_OFFLINE=1"):
            self.assertIn(token, job)

    def test_single_physical_gpu(self):
        with patch.dict(os.environ, {"SLURM_JOB_ID": "174289", "SLURM_JOB_GPUS": "0"}):
            require_slurm()
            for value in ("", "8", "0,1"):
                os.environ["SLURM_JOB_GPUS"] = value
                with self.assertRaises(ValueError):
                    require_slurm()

    def test_no_login_node_run(self):
        with patch.dict(os.environ, {"SLURM_JOB_ID": "", "SLURM_JOB_GPUS": "0"}):
            with self.assertRaises(ValueError):
                require_slurm()


class ScoringTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(phase="mixed", asset="fork_v1", visibility="clear", split="evaluation",
                        visible_hand=["palm"], valid=True, correct=True, detected=True,
                        translation_mm=2., confidence=.75, palm_mm=3., iou_left=.9, iou_right=.9)
        self.miss = dict(phase="mixed", asset="cup_v1", visibility="clear", split="evaluation",
                         visible_hand=["palm"], valid=False, correct=False, detected=False,
                         confidence=0., iou_left=0., iou_right=0.)
        self.runtime = dict(timings_ms=[], backend="gpu", retries=0, downloads=0,
                            peak_gpu_gib=19, min_free_gpu_gib=68, peak_rss_gib=6)

    def score(self, *rows):
        return summarize(rows, {"full": [np.array([1, 1, 1]), np.array([40])]}, self.runtime)

    def test_mixed_invalid_denominators(self):
        m, gates = self.score(self.row, self.miss)
        self.assertEqual(m["cross_object_by_asset"]["cup_v1"], {"hits": 0, "total": 1})
        self.assertEqual(m["cross_object_hits"], 1)
        self.assertEqual((m["hand_coverage"], m["object_coverage"]), (.5, .5))
        self.assertFalse(gates["hand_coverage"])

    def test_pixel_weighted_depth(self):
        m, _ = self.score(self.row, self.miss)
        self.assertEqual(m["full_depth_mm"]["median"], 1)
        self.assertAlmostEqual(m["full_depth_mm"]["p95"], 34.15)

    def test_missing_near_measurements(self):
        m, gates = self.score(*[dict(self.miss, phase="pre_contact")] * 6)
        self.assertIsNone(m["near_normal_mm"]["median"])
        for name in ("near_normal", "near_orientation", "pre_contact_visible"):
            self.assertFalse(gates[name])

    def test_confidence_uses_valid_measurements_only(self):
        m, _ = self.score(self.row, self.miss, dict(self.row, confidence=1., translation_mm=1.))
        self.assertAlmostEqual(m["confidence_translation_pearson"], -1)
        self.assertEqual([b["n"] for b in m["confidence_bins"]], [1, 0, 0, 2])

    def test_component_and_warm_tracking(self):
        self.runtime["timings_ms"] = [dict(mode="registration", total=4000, dino=100),
                                      dict(mode="tracking", total=230, dino=0)]
        m, gates = self.score(self.row)
        self.assertEqual(m["component_ms"]["dino"]["median"], 50)
        self.assertEqual(m["component_ms"]["total"]["median"], 2115)
        self.assertEqual(m["tracking_ms"]["p95"], 230)
        self.assertTrue(gates["registration_p95"])

    def test_hard_failure_vs_partial(self):
        m, gates = self.score(self.row, self.miss)
        self.assertEqual(verdict(m, gates, self.runtime), "PARTIAL")
        for name in ("flips", "false_valid"):
            self.assertEqual(verdict(dict(m, **{name: 1}), gates, self.runtime), "FAIL")
        self.assertEqual(verdict(m, {"all": True}, self.runtime), "PASS")

    def test_swapped_and_synthetic_inputs(self):
        for backend, stereo in (("gpu", "stereo_sgbm"), ("dry_run", None)):
            runtime = dict(self.runtime, backend=backend, stereo=stereo, input_sha256="a",
                           updates=0, sequences=25)
            with self.assertRaisesRegex(ValueError, "Wrong GPU backend"):
                validate_runtime(runtime, [], "a", "foundation_stereo")

    def test_no_smoke_gpu_mix(self):
        with self.assertRaisesRegex(ValueError, "Smoke"):
            evaluate(".", dry_run_smoke=True, predictions_dir="predictions_gpu")


    def test_dual_backend_outcomes_stay_separate(self):
        # Same two prompts, different depth and pose outcomes. Never pool backends.
        primary = dict(self.runtime, stereo="foundation_stereo")
        reference = dict(self.runtime, stereo="stereo_sgbm")
        fork = dict(self.row, correct=False, flip=True, translation_mm=140.)
        a, ga = summarize([fork, self.miss], {"full": [np.array([1, 3])]}, primary)
        b, gb = summarize([self.row, self.miss], {"full": [np.array([7, 9])]}, reference)
        self.assertEqual((a["full_depth_mm"]["median"], b["full_depth_mm"]["median"]), (2, 8))
        self.assertEqual((a["cross_object_hits"], b["cross_object_hits"]), (0, 1))
        self.assertEqual((verdict(a, ga, primary), verdict(b, gb, reference)), ("FAIL", "PARTIAL"))

    def test_held_out_recall_includes_misses_and_excludes_dev(self):
        hit = dict(self.row, phase="reset", split="held_out", full_pixels=10, full_depth_mm={"n": 9})
        miss = dict(self.miss, phase="reset", split="held_out", full_pixels=30, full_depth_mm={"n": 0})
        m, gates = self.score(*([hit]*7 + [miss, dict(hit, split="dev")]))
        self.assertEqual(m["held_out_recall"], 7/8)
        self.assertEqual(m["reset_depth_coverage"], 72/110)
        self.assertTrue(gates["held_out_hits"])

