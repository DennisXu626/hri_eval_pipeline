"""CPU-only C2c regressions with synthetic RGB, masks, encoders and metric CAD."""
import ast
from dataclasses import replace
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

import c2_worker as worker
from hardware_contracts import HEIGHT, JOINTS, WIDTH
from perception import K, robot_links, robot_masks
from test_c2_contracts import vision

ROOT = Path(__file__).resolve().parents[1]
SHAPE = HEIGHT, WIDTH
Z = K[0][0]*.05/50


def rectangle(x, y, w, h):
    mask = np.zeros(SHAPE, bool)
    mask[y:y+h, x:x+w] = True
    return mask


def stereo(mask):
    return [mask, np.roll(mask, -50, axis=1)]


def asymmetric():
    # A planar stepped plate with an offset coordinate origin.
    vertices = np.array([[0, 0, 0], [120, 0, 0], [120, 24, 0], [0, 24, 0],
                         [0, 24, 0], [40, 24, 0], [40, 58, 0], [0, 58, 0]])*.001
    faces = [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]]
    return vertices, faces


class ScaleTests(unittest.TestCase):
    def test_half_roundtrip(self):
        network = worker.FoundationStereo(None, None, scale=.5)
        left = np.zeros((*SHAPE, 3), np.uint8)
        left[:, 610:670] = 255
        right = np.roll(left, -50, axis=1)
        a, b = map(network.resize, (left, right))
        self.assertEqual(a.shape, (480, 640, 3))
        np.testing.assert_allclose(network.K, [
            [K[0][0] * .5, 0., 319.5],
            [0., K[1][1] * .5, 239.5],
            [0., 0., 1.],
        ])
        disparity = np.argmax(a[0, :, 0])-np.argmax(b[0, :, 0])
        self.assertEqual(disparity, 25)
        scaled = np.full(a.shape[:2], disparity, np.float32)
        full = worker.native_disparity(scaled)
        np.testing.assert_array_equal(full, np.full(SHAPE, 50.))
        depth = worker.stereo_depth(lambda l, r: full, left, right)
        np.testing.assert_allclose(depth[:, 50:], Z, atol=1e-7)
        np.testing.assert_array_equal(depth[:, :50], 0)
        np.testing.assert_allclose(network.K[0, 0]*.05/disparity, Z)

    def test_scale_limits(self):
        for bad in (.25, .1, 1.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                worker.FoundationStereo(None, None, scale=bad)
        self.assertEqual(worker.stereo_scale("0.251"), .251)

    def test_dual_pass_uses_same_network_and_tasks(self):
        model = worker.FoundationStereo(object(), object())
        engine = Mock(stereo=model)
        passes = []

        def capture(root, tasks, out, backend, current, stereo, folder, init, scale):
            passes.append((tasks, current.stereo.model, folder, current.stereo.scale, scale))
            return {}

        from contextlib import nullcontext
        torch = Mock()
        torch.inference_mode.return_value = nullcontext()
        with patch.dict(sys.modules, torch=torch), patch.object(worker, "verify_public", return_value=["a"]), \
                patch.object(worker, "Budget"), patch.object(worker, "load_engine", return_value=engine), \
                patch("ops.c2.verify_remote_env.require_slurm"), patch("ops.c2.verify_remote_env.validate_config"), \
                patch.object(worker, "predict", side_effect=capture):
            worker.run(".", ".", "gpu", {}, "foundation_stereo", compare_half=True)
        self.assertEqual(passes, [(["a"], model.model, "predictions_gpu", 1., 1.),
                                  (["a"], model.model, "predictions_gpu_half", .5, .5)])


class HandTests(unittest.TestCase):
    def setUp(self):
        self.p = vision()
        self.mask = rectangle(600, 420, 80, 120)
        self.depth = np.where(self.mask, Z, 0.)
        self.pair = (stereo(self.mask), .9, "VALID")
        self.empty = np.zeros((2, *SHAPE), bool)

    def test_palm_outliers_and_base_transform(self):
        t = np.array([[0., -1, 0, .15], [1, 0, 0, -.2], [0, 0, 1, .03], [0, 0, 0, 1]])
        p = replace(self.p, T_base_from_left=t.tolist())
        self.depth[::9, ::3] = 1.9
        points, pose = worker.receiving_hand(p, self.depth, self.pair, self.empty, lambda rgb: [])
        np.testing.assert_allclose(points["palm"]["position_m"], [.15, -.2, Z+.03], atol=.002)
        self.assertNotIn("wrist", points)
        self.assertAlmostEqual(np.linalg.norm(pose.quaternion_wxyz), 1.)
        self.assertEqual(pose.to_public_dict()["frame_id"], "base_link")
        self.assertTrue(pose.valid)

    def test_wrist_requires_continuing_depth(self):
        self.depth[375:420, 612:668] = Z
        points, _ = worker.receiving_hand(self.p, self.depth, self.pair, self.empty)
        np.testing.assert_allclose(points["wrist"]["position_m"], [0, -.060, Z], atol=.009)

    def test_absent_occluded_wrong_scale_and_robot(self):
        for pair, depth, blocked in [
                ((None, 0., "NO_DETECTION"), self.depth, self.empty),
                (self.pair, self.depth*0, self.empty),
                ((stereo(rectangle(300, 200, 450, 400)), .9, "VALID"), np.full(SHAPE, Z), self.empty),
                (self.pair, self.depth, stereo(self.mask))]:
            self.assertEqual(worker.receiving_hand(self.p, depth, pair, blocked), ({}, None))

    def test_encoder_exclusion_both_eyes(self):
        q = [0.]*len(JOINTS)
        links = list(robot_links(q))
        for start, end, radius in (links[7], links[len(links)//2+7]):
            # Aim a calibrated synthetic camera at the actual FK palm midpoint.
            t = np.eye(4)
            t[:3, 3] = (start+end)/2-[0, 0, Z]
            p = replace(self.p, robot_state=q, T_base_from_left=t.tolist())
            robot = robot_masks(p, self.depth)
            self.assertTrue(robot[0][480, 640] and robot[1][480, 590])
            self.assertFalse(robot[1][480, 670])
            self.assertEqual(worker.receiving_hand(p, self.depth, self.pair, robot), ({}, None))
            self.assertFalse(robot_masks(p, self.depth*3)[0].any())
        q[JOINTS.index("left_elbow_joint")] = .7
        self.assertGreater(np.linalg.norm(list(robot_links(q))[7][1]-links[7][1]), .05)
        for invalid in (q[:-1], [np.nan]*len(q), {"position_rad": q}, [True]*len(q)):
            with self.assertRaises(ValueError):
                replace(self.p, robot_state=invalid)


class BoxSAM:
    def set_image(self, rgb):
        self.rgb = rgb

    def predict(self, box, multimask_output):
        x, y, u, v = box
        return rectangle(x, y, u-x+1, v-y+1), [.95], None


class AssociationTests(unittest.TestCase):
    def test_fk_object_support_floor_and_metric_veto(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        left, right = stereo(rectangle(500, 400, 100, 100))
        depth = np.where(left, Z, 0.)
        vertices = asymmetric()[0]
        weak = np.roll(right, 61, 0)
        for packet, target, mesh, expected in (
                (p, weak, vertices, "NO_DETECTION"),
                (p, np.roll(right, 60, 0), vertices, "VALID"),
                (p, right, vertices*.01, "POSE_INCONSISTENT"),
                (p, weak, None, "VALID"), (vision(), weak, vertices, "VALID")):
            result = worker.associate(packet, depth, [(left, .9)], [(target, .9)], mesh)
            self.assertEqual(result[2], expected)

    def test_turn16_below_stereo_floor(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        left, right = stereo(rectangle(500, 400, 100, 100))
        depth = np.where(left, Z, 0.)
        for support in (.039, .133, .366, .367, .368, .369):
            other = np.roll(right, 100, 0)
            count = round(support*right.sum())
            other.flat[np.flatnonzero(other)[:count]] = False
            other.flat[np.flatnonzero(right)[:count]] = True
            diagnostic = {}
            result = worker.associate(p, depth, [(left, .34)], [(other, .34)], asymmetric()[0], diagnostic)
            self.assertEqual(diagnostic["association_support"], support)
            self.assertEqual(result, (None, 0., "NO_DETECTION"))

    def test_weak_stereo_uses_native_common_crop_without_filling_holes(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        left, right = stereo(rectangle(500, 400, 100, 20))
        initial = np.where(left & rectangle(500, 400, 100, 7), Z, 0.)
        duplicate = [np.roll(mask, 40, 0) for mask in (left, right)]
        tied = [[(mask, .9), (other, .9)] for mask, other in zip((left, right), duplicate)]
        self.assertIsNone(worker.weak_stereo_pair(p, initial+np.roll(initial, 40, 0), tied,
                                                 [left | duplicate[0], right | duplicate[1]]))
        # Distinct images let the detector and matcher identify each eye.
        a, b = np.zeros((HEIGHT, WIDTH, 3), np.uint8), np.ones((HEIGHT, WIDTH, 3), np.uint8)
        p = replace(p, robot_head_left=a, robot_head_right=b)
        class FullSAM(BoxSAM):
            def predict(self, box, multimask_output):
                return right if self.rgb is p.robot_head_right else left, [.95], None

        segmenter = worker.GroundedSAM2(
            lambda rgb, prompt: [(worker.mask_box(right if rgb is p.robot_head_right else left), .9)]
            if prompt == p.object_prompt else [], FullSAM())
        matcher = worker.FoundationStereo(None, None, scale=.5)
        empty = [np.zeros(SHAPE, bool)]*2
        timing = lambda name, fn, *args: fn(*args)
        for disparity, overlap, robot_only, status in (
                (50., True, False, "VALID"), (0., True, False, "NO_DETECTION"),
                (50., False, False, "NO_DETECTION"), (50., True, True, "NO_DETECTION")):
            with self.subTest(disparity=disparity, overlap=overlap, robot_only=robot_only):
                segmenter.reset()
                def infer(first, second):
                    self.assertEqual(first.shape, (116, 278, 3))
                    self.assertEqual(second.shape, first.shape)
                    self.assertNotEqual(first[0, 0, 0], second[0, 0, 0])
                    grid = np.full(first.shape[:2], disparity, np.float32)
                    grid[48] = 0.  # Native row 400 had coarse depth but lacks a new match.
                    return grid

                with (patch.object(matcher, "disparity", side_effect=infer) as fine,
                      patch.object(worker, "fk_silhouette", return_value=left | right if overlap else empty[0]),
                      patch.object(worker, "robot_masks", side_effect=[empty, [left, right] if robot_only else empty])):
                    masks, _, quality = segmenter.update(p, timing, initial, asymmetric(),
                        recover_depth=lambda pair: matcher.crop_depth(p, pair))
                self.assertEqual(quality, status)
                self.assertEqual(fine.call_count, 2 if overlap else 0)
                if status == "VALID":
                    self.assertEqual(segmenter.association["association_support"], .95)
                    np.testing.assert_array_equal(masks, [left, right])
                    self.assertAlmostEqual(segmenter.object_depth[419, 550], Z)
                    self.assertEqual(segmenter.object_depth[400, 550], 0.)
                    self.assertEqual(segmenter.object_depth[399, 50], 0.)
                else:
                    self.assertIs(segmenter.object_depth, initial)

    def test_slender_noisy_edges_prefer_metric_scale(self):
        p = vision()
        vertices = np.array([[0, 0, 0], [.200, .020, .010]])
        target, right = stereo(rectangle(500, 400, 201, 21))
        big, other = stereo(rectangle(300, 200, 601, 61))
        depth = np.where(target | big, Z, 0.)
        # Opposite edge rows bleed by 8-12 mm in depth and up to 12 mm laterally.
        noise = np.linspace(.008, .012, 201)
        depth[400, 500:701] -= noise
        depth[420, 500:701] += noise
        y, x = np.where(target)
        cloud = worker.backproject(p, y, x, depth[y, x])
        cloud[y == 400, 1] -= .012
        cloud[y == 420, 1] += .012
        self.assertIsNotNone(worker.metric_match(cloud, vertices))
        pair, score, status = worker.associate(
            p, depth, [(big, .99), (target, .72)], [(other, .99), (right, .73)], vertices)
        self.assertEqual((status, score), ("VALID", .72))
        self.assertIs(pair[0], target)

    def test_partial_target_beats_oversized_distractor(self):
        target, right = stereo(rectangle(500, 400, 28, 20))
        big, other = stereo(rectangle(300, 200, 601, 61))
        depth = np.where(target | big, Z, 0.)
        vertices = np.array([[0, 0, 0], [.200, .020, .010]])
        pair, score, status = worker.associate(
            vision(), depth, [(big, .99), (target, .72)], [(other, .99), (right, .73)], vertices)
        self.assertEqual((status, score), ("VALID", .72))
        self.assertIs(pair[0], target)
        self.assertIs(pair[1], right)

    def test_short_visible_fragment_and_wide_cylinder(self):
        from test_c2_perception import Native
        p = vision()
        angle = np.linspace(0, 2*np.pi, 64, endpoint=False)
        cylinder = np.array([[.06*np.cos(a), .06*np.sin(a), z]
                             for a in angle for z in (0., .08)])
        y, x = np.ogrid[:HEIGHT, :WIDTH]
        for shape, vertices, mask in [
                ("fragment", np.array([[0, 0, 0], [.2, .02, .01]]), rectangle(500, 400, 28, 20)),
                ("cylinder", cylinder, (x-640)**2 + (y-480)**2 <= 60**2)]:
            with self.subTest(shape=shape):
                depth = np.where(mask, Z, 0.)
                pair, _, status = worker.associate(p, depth, [(mask, .8)], [(stereo(mask)[1], .8)], vertices)
                self.assertEqual(status, "VALID")
                tracker = worker.FoundationPose(Native(), [.037, 0, 0])
                self.assertIsNotNone(tracker.update(p, depth, pair[0]))
                tracker.tracking = True
                self.assertIsNotNone(tracker.update(p, depth, pair[0]))
                self.assertEqual(tracker.estimator.calls, [5, 2])

    def test_robot_overlap_only_excludes_hand_even_on_rescue(self):
        from test_c2_perception import Native
        p = vision()
        target = stereo(rectangle(500, 400, 90, 70))
        robot = stereo(rectangle(480, 380, 140, 110))
        human = stereo(rectangle(800, 320, 80, 120))
        depth = np.where(robot[0] | human[0], Z, 0.)

        def detect(rgb, prompt):
            eye = int(rgb is p.robot_head_right)
            if "robotic" in prompt:
                return [(worker.mask_box(robot[eye]), .95)]
            if "human" in prompt:
                return [(worker.mask_box(m[eye]), .9) for m in (robot, human)]
            return [(worker.mask_box(target[eye]), .8)] if eye else []

        model = worker.GroundedSAM2(detect, BoxSAM())
        mesh = (np.array([[0, 0, 0], [.09, .07, .03]]), [])
        tracker = worker.FoundationPose(Native(), [.037, 0, 0])
        engine = worker.Engine(None, model, {p.asset_id: tracker}, None, {p.asset_id: mesh}, lambda: None)
        engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))
        with patch("c2_worker.stereo_depth", return_value=depth), \
                patch("c2_worker.consistency", return_value=(.9, 0.)) as check:
            state = engine.update(p)
        self.assertTrue(state.quality.valid)
        self.assertIsNone(check.call_args.args[5])  # No coarse arm veto in CAD reprojection.
        np.testing.assert_array_equal(engine.masks, target)
        np.testing.assert_array_equal(model.hand_pair[0], human)
        self.assertIn("palm", engine.hand)

    def test_full_frame_detections_skip_tiles_and_retry_reuses_hands(self):
        p = vision()
        target = stereo(rectangle(500, 400, 90, 70))
        human = stereo(rectangle(800, 320, 80, 120))
        depth = np.where(target[0] | human[0], Z, 0.)
        calls = []

        def detect(rgb, prompt):
            self.assertEqual(rgb.shape[:2], SHAPE)
            calls.append(prompt)
            eye = int(rgb is p.robot_head_right)
            if "robotic" in prompt:
                return []
            if "human" in prompt:
                return [(worker.mask_box(human[eye]), .40)]
            return [(worker.mask_box(target[eye]), .30)]

        model = worker.GroundedSAM2(detect, BoxSAM())
        for retry in (False, True):
            _, score, status = model.update(p, lambda key, f, *args: f(*args), depth,
                                             (np.array([[0, 0, 0], [.09, .07, .03]]), []), retry=retry)
            self.assertEqual((status, score), ("VALID", .30))
            self.assertEqual(len(calls), 8 if retry else 6)
            np.testing.assert_array_equal(model.hand_pair[0], human)
            points, _ = worker.receiving_hand(p, depth, model.hand_pair, model.robot)
            self.assertEqual(points["palm"]["confidence"], .40)

    def test_weak_hand_recovers_palm_with_one_crop_per_eye(self):
        p = vision()
        human = stereo(rectangle(800, 640, 80, 120))
        depth = np.where(human[0], Z, 0.)
        crops = []

        def detect(rgb, prompt):
            eye = int(np.shares_memory(rgb, p.robot_head_right))
            if "human" not in prompt:
                self.assertEqual(rgb.shape[:2], SHAPE)
                return [] if "robotic" in prompt else [([500, 400, 589, 469], .30)]
            box = worker.mask_box(human[eye])
            if rgb.shape[:2] == SHAPE:
                return [(box, .35)]
            crops.append(eye)
            return [(box - [WIDTH//3, HEIGHT//3]*2, .90)]

        model = worker.GroundedSAM2(detect, BoxSAM())
        mesh = (np.array([[0, 0, 0], [.09, .07, .03]]), [])
        engine = worker.Engine(None, model, {p.asset_id: Mock(tracking=False)}, None,
                               {p.asset_id: mesh}, lambda: None)
        engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))
        with patch("c2_worker.stereo_depth", return_value=depth):
            state = engine.update(p)
        self.assertIn("palm", engine.hand)
        self.assertTrue(state.estimated_receiver_hand.valid)
        self.assertEqual(state.estimated_receiver_hand.confidence, .90)
        np.testing.assert_array_equal(model.hand_pair[0], human)
        self.assertEqual(crops, [0, 1])

    def test_wrong_size_high_score_and_epipolar_decoy(self):
        p = vision()
        target, right = stereo(rectangle(500, 400, 80, 100))
        huge, other = stereo(rectangle(760, 70, 380, 300))
        vertices = np.array([[0, 0, 0], [.08, .10, .06]])
        depth = np.where(target | huge, Z, 0.)
        pair, score, status = worker.associate(p, depth, [(huge, .99), (target, .72)],
                                              [(other, .99), (np.roll(right, 135, 0), .98),
                                               (right, .75)], vertices)
        self.assertEqual((status, score), ("VALID", .72))
        self.assertIs(pair[0], target)
        self.assertIs(pair[1], right)
        self.assertIsNone(worker.associate(p, depth, [(huge, .99)], [(other, .99)], vertices)[0])

    def test_tie_is_invalid_duplicates_are_merged(self):
        a, b = stereo(rectangle(500, 400, 80, 100))
        c, d = stereo(rectangle(800, 400, 80, 100))
        depth = np.where(a | c, Z, 0.)
        self.assertEqual(worker.associate(vision(), depth, [(a, .8), (c, .81)],
                                         [(b, .8), (d, .81)])[2], "AMBIGUOUS_IDENTITY")
        self.assertEqual(worker.associate(vision(), depth, [(a, .8)]*2, [(b, .8)])[2], "VALID")

    def test_both_eyes_miss_full_image(self):
        p = vision()
        mask = rectangle(950, 710, 80, 100)
        calls = []

        def detect(rgb, prompt):
            if prompt != p.object_prompt:
                return []
            calls.append(rgb.shape[:2])
            if rgb.shape[:2] == SHAPE:
                return []
            # Only the final overlapping tile contains this entire target.
            eye = int(np.shares_memory(rgb, p.robot_head_right))
            x, y, u, v = worker.mask_box(stereo(mask)[eye])
            if np.shares_memory(rgb, getattr(p, ("robot_head_left", "robot_head_right")[eye])[850:, 1150:]):
                return [([x-WIDTH//3, y-HEIGHT//3, u-WIDTH//3, v-HEIGHT//3], .82)]
            return []

        model = worker.GroundedSAM2(detect, BoxSAM())
        pair, _, status = model.update(p, lambda key, f, *args: f(*args), np.where(mask, Z, 0.),
                                       (np.array([[0, 0, 0], [.08, .10, .06]]), []))
        self.assertEqual((status, len(calls)), ("VALID", 10))
        np.testing.assert_array_equal(pair[0], mask)
        self.assertIsNone(model.hand_pair[0])

    def test_one_eye_rescue_and_hand_prompt(self):
        p = vision()
        obj, right = stereo(rectangle(400, 250, 90, 70))
        human = stereo(rectangle(610, 440, 80, 120))
        robot = stereo(rectangle(850, 300, 120, 120))
        depth = np.where(obj | human[0] | robot[0], Z, 0.)

        def detect(rgb, prompt):
            i = int(rgb is p.robot_head_right)
            if "robotic" in prompt:
                return [(worker.mask_box(robot[i]), .95)]
            if "human" in prompt:
                return [(worker.mask_box(mask[i]), .9) for mask in (robot, human)]
            return [(worker.mask_box(right), .8)] if i else []

        model = worker.GroundedSAM2(detect, BoxSAM())
        pair, _, status = model.update(p, lambda key, f, *args: f(*args), depth,
                                       (np.array([[0, 0, 0], [.09, .07, .03]]), []))
        self.assertEqual(status, "VALID")
        np.testing.assert_array_equal(pair[0], obj)
        np.testing.assert_array_equal(model.hand_pair[0][0], human[0])
        np.testing.assert_array_equal(model.robot[0], robot[0])


class PoseTests(unittest.TestCase):
    def test_pinch_translation_rechecks_reversal_and_resets_native_tracking(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        nominal = np.eye(4)
        nominal[:3, 3] = [0., 0., .20]
        z = nominal[2, 3]
        # Thin stepped plate makes a sub-3 mm lateral correction observable.
        vertices = asymmetric()[0].copy()
        vertices[:, 1] *= .075
        fitted = nominal.copy()
        fitted[1, 3] += .0015
        for symmetric in (False, True):
            mesh = (vertices[:4], asymmetric()[1][:2]) if symmetric else (vertices, asymmetric()[1])
            masks = [np.isfinite(worker.cad_depth(mesh, fitted, p.K, i*p.baseline_m, SHAPE))
                     for i in range(2)]
            depth = np.where(masks[0], z, 0.)
            sam = Mock()
            sam.predict.side_effect = [(mask, [.95], None) for mask in masks]
            detect = lambda rgb, prompt: [(worker.mask_box(masks[int(rgb is p.robot_head_right)]), .46)] \
                if prompt == p.object_prompt else []
            segmenter = worker.GroundedSAM2(detect, sam)
            tracker = Mock(tracking=False)
            tracker.update.return_value = nominal
            engine = worker.Engine(None, segmenter, {p.asset_id: tracker}, None,
                                   {p.asset_id: mesh}, lambda: None)
            engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))
            robot = [np.zeros(SHAPE, bool) for _ in range(2)]
            y, x = np.argwhere(masks[0])[0]
            robot[0][y, x] = True
            with (patch.object(worker, "stereo_depth", return_value=depth),
                  patch.object(worker, "robot_masks", return_value=robot),
                  patch.object(worker, "refine_pinch", wraps=worker.refine_pinch) as refine):
                state = engine.update(p)
            refine.assert_called_once()
            self.assertEqual(state.quality.valid, not symmetric)
            if symmetric:
                self.assertEqual(engine.rejections[0]["reason"], "IOU")
                self.assertIsNone(engine.last)
            else:
                np.testing.assert_allclose(engine.last, np.asarray(p.T_base_from_left) @ fitted)
                self.assertFalse(tracker.tracking)
                self.assertEqual(tracker.reset.call_count, 2)

    def test_step_plate_direction_and_ambiguity(self):
        p, mesh = vision(), asymmetric()
        pose = np.eye(4)
        pose[:3, 3] = [-.06, -.029, Z]
        masks = [np.isfinite(worker.cad_depth(mesh, pose, p.K, i*.05, SHAPE)) for i in range(2)]
        depth = np.where(masks[0], Z, 0.)
        score, _ = worker.consistency(p, pose, mesh, masks, depth)
        self.assertGreater(score, .99)
        flipped = pose.copy()
        flipped[:2, :2] *= -1
        flipped[:2, 3] *= -1
        self.assertEqual(worker.consistency(p, flipped, mesh, masks, depth)[0], 0.)
        robot = [mask.copy() for mask in masks]
        self.assertEqual(worker.consistency(p, pose, mesh, masks, depth, robot), (0., 1.))
        # Hide the distinguishing end. Identical support cannot certify a direction.
        symmetric = (mesh[0][:4], mesh[1][:2])
        masks = [np.isfinite(worker.cad_depth(symmetric, pose, p.K, i*.05, SHAPE)) for i in range(2)]
        depth = np.where(masks[0], Z, 0.)
        self.assertEqual(worker.consistency(p, pose, symmetric, masks, depth)[0], 0.)

    def test_registered_meshes_observable_and_edge_on(self):
        import json
        from scipy.spatial.transform import Rotation
        p = vision()
        for asset in (ROOT/"assets").iterdir():
            mesh = worker.mesh_data(asset/"mesh.obj")
            meta = json.loads((asset/"asset.json").read_bytes())
            for angles in [(0, 20, 25), (35, 45, 75), (90, 0, 0), (0, 0, 0), (140, 15, 0)]:
                with self.subTest(asset=asset.name, angles=angles):
                    t = np.eye(4)
                    t[:3, :3] = Rotation.from_euler("xyz", angles, degrees=True).as_matrix()
                    t[:3, 3] = [0, 0, .6]-t[:3, :3] @ meta["bbox_center_m"]
                    grids = [worker.cad_depth(mesh, t, p.K, i*.05, SHAPE) for i in range(2)]
                    masks = list(map(np.isfinite, grids))
                    depth = np.where(masks[0], grids[0], 0)
                    pair, _, status = worker.associate(p, depth, [(masks[0], .8)], [(masks[1], .8)], mesh[0])
                    self.assertEqual(status, "VALID")
                    score, _ = worker.consistency(p, t, mesh, pair, depth, symmetry=meta["symmetry"])
                    self.assertEqual(score > .5, angles != (90, 0, 0))

    def test_low_confidence_and_same_frame_recovery(self):
        p = vision()
        from test_c2_perception import Native
        tracker = worker.FoundationPose(Native(), [.037, 0, 0])
        segment = Mock()
        mask = np.ones((20, 20), bool)
        segment.update.side_effect = [([mask, mask], c, "VALID") for c in (.39, .421, .50, .8, .8)]
        engine = worker.Engine(None, segment, {p.asset_id: tracker}, None, {p.asset_id: None}, lambda: None)
        engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))
        with patch("c2_worker.stereo_depth", return_value=mask.astype(float)), \
                patch("c2_worker.consistency", side_effect=[(.9, 0.), (.9, 0.), (.85, 0.), (.39, 0.), (.84, 0.)]), \
                patch.object(tracker, "update", wraps=tracker.update) as update:
            states = [engine.update(replace(p, frame_index=i, timestamp_s=.04*i)) for i in range(4)]
        self.assertEqual([s.quality.status for s in states], ["POSE_INCONSISTENT"]*2 + ["VALID"]*2)
        self.assertEqual(states[2].quality.confidence, .50)
        self.assertEqual(update.call_count, 5)
        self.assertEqual(engine.mode, "registration")
        self.assertAlmostEqual(states[-1].quality.confidence, .8)

    def test_recovery_with_registered_symmetries(self):
        import json
        from perception import PROMPTS
        from scipy.spatial.transform import Rotation

        for asset in (ROOT/"assets").iterdir():
            meta = json.loads((asset/"asset.json").read_bytes())
            mesh = worker.mesh_data(asset/"mesh.obj")
            p = replace(vision(), asset_id=asset.name, object_prompt=PROMPTS[asset.name])
            initial = np.eye(4)
            initial[:3, :3] = Rotation.from_euler("xyz", (35, 45, 75), degrees=True).as_matrix()
            initial[:3, 3] = [0, 0, .6]-initial[:3, :3] @ meta["bbox_center_m"]
            grids = [worker.cad_depth(mesh, initial, p.K, i*.05, SHAPE) for i in range(2)]
            masks = list(map(np.isfinite, grids))
            depth = np.where(masks[0], grids[0], 0)
            equivalent = {"axial_z": Rotation.from_euler("z", 90, degrees=True).as_matrix(),
                          "roll_x_180": np.diag([1, -1, -1])}[meta["symmetry"]]
            for label, rotation, expected in (("unchanged", np.eye(3), "VALID"),
                                              ("equivalent", equivalent, "VALID"),
                                              ("reversed", np.diag([-1, 1, -1]), "POSE_INCONSISTENT")):
                with self.subTest(asset=asset.name, case=label):
                    candidate = initial.copy()
                    candidate[:3, :3] = initial[:3, :3] @ rotation
                    registrations = iter((initial, candidate))
                    native = Mock()

                    def register(*args, **kwargs):
                        pose = next(registrations)
                        native.pose_last = pose.copy()
                        native.pose_last[:3, 3] += pose[:3, :3] @ meta["bbox_center_m"]
                        return pose

                    native.register.side_effect = register
                    native.track_one.side_effect = ValueError("tracking failed")
                    tracker = worker.FoundationPose(native, meta["bbox_center_m"])
                    segment = Mock()
                    segment.update.return_value = masks, .8, "VALID"
                    engine = worker.Engine(None, segment, {p.asset_id: tracker}, None,
                                           {p.asset_id: mesh}, lambda: None)
                    engine.reset(meta)
                    with patch("c2_worker.stereo_depth", return_value=depth):
                        self.assertEqual(engine.update(p).quality.status, "VALID")
                        state = engine.update(replace(p, frame_index=1, timestamp_s=p.timestamp_s+.04))
                    native.track_one.assert_called_once()
                    self.assertEqual(native.register.call_count, 2)
                    self.assertEqual(state.quality.status, expected)

    def test_recovery_continuity_limits(self):
        from scipy.spatial.transform import Rotation

        p = vision()
        mask = np.ones((20, 20), bool)
        segment = Mock()
        segment.update.return_value = [mask, mask], .8, "VALID"
        tracker = Mock()
        engine = worker.Engine(None, segment, {p.asset_id: tracker}, None, {p.asset_id: None}, lambda: None)
        for symmetry, equivalent in (("identity", np.eye(3)), ("axial_z", np.diag([-1, -1, 1])),
                                     ("roll_x_180", np.diag([1, -1, -1]))):
            for tilt, shift, expected in ((59, .120, "VALID"), (61, 0, "TRACK_LOST"),
                                          (0, .121, "TRACK_LOST"), (180, 0, "TRACK_LOST")):
                with self.subTest(symmetry=symmetry, tilt=tilt, shift=shift):
                    engine.reset(dict(asset_id=p.asset_id, symmetry=symmetry))
                    tracker.tracking = True
                    engine.last = np.eye(4)
                    engine.last[2, 3] = .6
                    candidate = engine.last.copy()
                    candidate[0, 3] = shift
                    candidate[:3, :3] = Rotation.from_euler("y", tilt, degrees=True).as_matrix() @ equivalent
                    tracker.update.side_effect = [None, candidate]
                    # Isolate continuity even when a reversal passes the independent CAD gate.
                    with patch("c2_worker.stereo_depth", return_value=mask.astype(float)), \
                            patch("c2_worker.consistency", return_value=(1., 0.)):
                        self.assertEqual(engine.update(p).quality.status, expected)


class RobotSelfTests(unittest.TestCase):
    def infer(self, p, depth, pairs, pose=None, prior=None, retry=None, mesh=None, score=.9):
        from c3_vision_client import validate_diagnostics

        # Script only the model outputs. Run the actual filter, stereo pairing,
        # CAD checks and invalid-state serializer.
        sam = Mock()

        def detect(rgb, prompt):
            if prompt != p.object_prompt:
                return []
            eye = int(rgb is p.robot_head_right)
            current = retry if retry is not None and sam.predict.call_count >= 2*len(pairs) else pairs
            sam.predict.side_effect = [(pair[eye], [.95], None) for pair in current]
            return [(worker.mask_box(pair[eye]), score) for pair in current]

        segment = worker.GroundedSAM2(detect, sam)
        tracker = Mock(tracking=prior is not None)
        tracker.update.return_value = pose
        engine = worker.Engine(None, segment, {p.asset_id: tracker}, None,
                               {p.asset_id: mesh or asymmetric()}, lambda: None)
        engine.reset(dict(asset_id=p.asset_id, symmetry="axial_z" if mesh else "identity"))
        engine.last = prior
        with patch.object(worker, "stereo_depth", return_value=depth):
            state = engine.update(p)
        validate_diagnostics(engine.rejections, state.quality.valid)
        if not state.quality.valid:
            self.assertIsNone(state.quality.occlusion_ratio)
            self.assertIsNone(state.to_public_dict()["quality"]["occlusion_ratio"])
            self.assertNotIn("ROBOT_SELF_MASK", str(state.to_public_dict()))
        return engine, state.quality.status

    def anchored(self, status):
        from test_c3_tracking import TrackingTests
        rig = TrackingTests()
        rig.setUp()
        rig.anchor()
        for ms in range(120, 721, 20):
            rig.sample(ms)
        return rig.observe(status=status), rig.tracker.state

    def test_r9_cover_weak_stereo_clutter(self):
        import json
        from c3b_live_validate import DESTINATION

        # Rounded waist and left arm encoders from trial00 motion replay.
        # Synthetic depth and masks reproduce counts, not lost GPU bitmaps.
        q = (0.,)*12 + (.000579, .000468, .000170, -.855176, -.059867, -.808165,
                        -.588603, .137661, .587662, .195979) + (0.,)*51
        camera = np.array([[-.604726, -.519497, .603680, .111218],
                           [-.796434, .394707, -.458148, .019793],
                           [-.000270, -.757845, -.652434, .413990], [0., 0., 0., 1.]])
        p = replace(vision(), robot_state=q, T_base_from_left=camera.tolist())
        depth = np.zeros(SHAPE)
        depth[:, 560:1080] = .11
        depth[:, 190:340] = K[0][0]*p.baseline_m/100
        cover = list(robot_masks(p, depth))
        for mask in cover:
            mask.flat[np.flatnonzero(mask)[146704:]] = False
        prior = camera.copy()
        prior[:3, 3] += camera[:3, :3] @ [.02, -.15, Z]
        for run, index in ((9, 0), (9, 1), (9, 2), (10, 0), (10, 1)):
            trial = json.loads((DESTINATION/f"c3b_20261222_r{run}/trial0{index}.json").read_bytes())
            row, = next(a for a in trial["summary"]["rpc"] if a.get("turn") == 16)["rejections"]
            left, right = row["mask_px"]
            matches = round(right*row["association_support"])
            # Exactly 'matches' pixels coincide after the 100 px disparity.
            a, b = np.zeros((2, *SHAPE), bool)
            a[550:750, 190:340].flat[:left] = True
            end = 550*150 + matches
            b[:, 90:240].flat[end-right:end] = True
            for history, expected in ((None, "NO_DETECTION"), (prior, "OCCLUDED")):
                # r10 stopped before recording a detector score.
                engine, status = self.infer(p, depth, [cover, (a, b)], prior=history,
                                            score=row["detection_score"] or .34)
                self.assertEqual(engine.rejections[0]["mask_px"], row["mask_px"])
                self.assertEqual(engine.rejections[0]["association_support"], row["association_support"])
                self.assertGreaterEqual(len(engine.segmenter.mask_rejections), 2)
                engine.tracker.update.assert_not_called()
                self.assertEqual(status, expected)
                result, state = self.anchored(status)
                self.assertEqual((result.source, state), ("fk_propagated", "FK_PROPAGATED"))

    def test_robot_edge_speckles_preserve_connected_residual(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        links = stereo(rectangle(400, 400, 300, 100))
        for connected in (False, True):
            left = links[0].copy()
            if connected:
                left[500:510, 400:410] = True
            else:
                left[500, 400:700:2] = True
            with patch.object(worker, "robot_masks", return_value=links), \
                    patch.object(worker, "fk_silhouette", side_effect=lambda p, i, *args: links[i]):
                engine, status = self.infer(p, np.full(SHAPE, Z), [stereo(left)])
            self.assertEqual(len(engine.segmenter.mask_rejections), 0 if connected else 2)
            self.assertEqual(status, "INSUFFICIENT_DEPTH" if connected else "NO_DETECTION")

    def test_cover_before_pose_with_stereo_holes(self):
        q = (0.,)*len(JOINTS)
        a, b, _ = list(robot_links(q))[7]
        camera = np.eye(4)
        camera[:3, 3] = (a+b)/2-[0, 0, .12]
        p = replace(vision(), robot_state=q, T_base_from_left=camera.tolist())
        depth = np.full(SHAPE, .12)
        depth.reshape(-1, 5)[:, :3] = 0.
        cover = [rectangle(390-round(i*K[0][0]*.05/.12), 340, 500, 280) for i in range(2)]
        prior = camera.copy()
        prior[:3, 3] += [-.06, -.029, Z]
        for history, expected in ((prior, "OCCLUDED"), (None, "NO_DETECTION")):
            engine, status = self.infer(p, depth, [cover], prior=history)
            self.assertEqual(status, expected)
            engine.tracker.update.assert_not_called()
            self.assertEqual(engine.rejections[0]["mask_px"], [140000, 140000])
            self.assertGreaterEqual(len(engine.segmenter.mask_rejections), 2)
            for row in engine.segmenter.mask_rejections:
                self.assertEqual((row["reason"], row["measured_px"], row["remaining_px"]),
                                 ("ROBOT_SELF_MASK", 112000, 0))
            result, tracking = self.anchored(status)
            self.assertEqual((result.source, tracking), ("fk_propagated", "FK_PROPAGATED"))

    def test_held_survives_and_bad_pose_cannot_propagate(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        pose = np.eye(4)
        pose[:3, 3] = [-.06, -.029, Z]
        held = [np.isfinite(worker.cad_depth(asymmetric(), pose, K, i*.05, SHAPE)) for i in range(2)]
        self.assertEqual([int(m.sum()) for m in held], [4240, 4240])
        arm = stereo(rectangle(100, 90, 500, 280))
        depth = np.where(held[0] | arm[0], Z, 0.)
        for fraction, support, score in ((.04, .85, .44), (.10, .69, .39), (.10, .75, .41),
                                         (.04, .4516, .40), (.04, .4642, .40)):
            links = np.array(arm)
            for link, mask in zip(links, held):
                link.flat[np.flatnonzero(mask)[:int(fraction*mask.sum())]] = True
            with patch.object(worker, "robot_masks", return_value=links):
                partial = depth.copy()
                pixels = np.flatnonzero(held[0])
                holes = np.linspace(0, len(pixels)-1, round((1-support)*len(pixels)), dtype=int)
                partial.flat[pixels[holes]] = 0.
                engine, status = self.infer(p, partial, [arm, held], pose, score=score)
                self.assertAlmostEqual(engine.segmenter.association["association_support"], support, places=3)
                self.assertEqual(status, "VALID")
                np.testing.assert_array_equal(engine.masks, held)
                wrong = pose.copy()
                wrong[0, 3] += .09
                engine, status = self.infer(p, depth, [arm, held], wrong, prior=pose, retry=[arm])
                self.assertEqual(engine.rejections[0]["reason"], "IOU")
                self.assertEqual(status, "POSE_INCONSISTENT")
                self.assertEqual(self.anchored(status), (None, "INVALID"))

    def test_robot_only_retry_after_successful_stereo_crop(self):
        q = (0.,)*len(JOINTS)
        a, b, _ = list(robot_links(q))[7]
        camera = np.eye(4)
        camera[:3, 3] = (a+b)/2-[0, 0, Z]
        p = replace(vision(), robot_state=q, T_base_from_left=camera.tolist())
        mesh = asymmetric()
        on_robot = np.eye(4)
        on_robot[:3, 3] = [-.06, -.029, Z]
        crop_z = Z*50/80
        foreground = np.eye(4)
        foreground[:3, 3] = [-.06, .012*crop_z/Z, crop_z]
        arm, held = [
            [np.isfinite(worker.cad_depth(mesh, pose, p.K, i*p.baseline_m, SHAPE)) for i in range(2)]
            for pose in (on_robot, foreground)
        ]

        # Sparse foreground matches trigger a native crop. On coarse depth the
        # retry proposal is completely explained by the FK link.
        coarse = np.where(arm[0], Z, 0.)
        coarse.flat[np.flatnonzero(held[0] & ~arm[0])[::3]] = crop_z
        self.assertEqual([int((mask & link).sum()) for mask, link in zip(arm, robot_masks(p, coarse))],
                         [4240, 4240])
        wrong = foreground.copy()
        wrong[0, 3] += .20
        tracker = Mock(tracking=True)
        tracker.update.side_effect = [wrong, on_robot]
        sam = Mock()

        def predict(**kwargs):
            eye = int(sam.set_image.call_args.args[0] is p.robot_head_right)
            return (arm if tracker.update.called else held)[eye], [.95], None

        sam.predict.side_effect = predict
        segment = worker.GroundedSAM2(lambda rgb, prompt: [([0, 0, 1, 1], .9)]
                                     if prompt == p.object_prompt else [], sam)
        matcher = worker.FoundationStereo(None, None, scale=.5)
        engine = worker.Engine(matcher, segment, {p.asset_id: tracker}, None,
                               {p.asset_id: mesh}, lambda: None)
        engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))
        engine.last = camera @ on_robot

        stereo_depth = worker.stereo_depth
        with (patch.object(worker, "stereo_depth", side_effect=lambda infer, *args:
                           coarse if infer is matcher else stereo_depth(infer, *args)),
              patch.object(matcher, "disparity", side_effect=lambda left, right: np.full(left.shape[:2], 80.)),
              patch.object(matcher, "crop_depth", wraps=matcher.crop_depth) as crop):
            state = engine.update(p)

        crop.assert_called_once()
        self.assertEqual(state.quality.status, "POSE_INCONSISTENT")
        first, retry = engine.rejections
        self.assertEqual(first["association_support"], 1.)
        self.assertEqual(first["reason"], "IOU")
        self.assertEqual(retry["reason"], "NO_DETECTION")
        tracker.update.assert_called_once()
        self.assertEqual([(row["reason"], row["measured_px"]) for row in segment.mask_rejections],
                         [("ROBOT_SELF_MASK", 4240), ("ROBOT_SELF_MASK", 4240)])

    def test_receiving_hand_excludes_coarse_robot_after_successful_stereo_crop(self):
        q = (0.,)*len(JOINTS)
        a, b, _ = list(robot_links(q))[7]
        camera = np.eye(4)
        camera[:3, 3] = (a+b)/2-[0, 0, Z]
        p = replace(vision(), robot_state=q, T_base_from_left=camera.tolist())
        mesh = asymmetric()
        crop_z = Z*50/80
        object_pose = np.eye(4)
        object_pose[:3, 3] = [-.06, .012*crop_z/Z, crop_z]
        held = [np.isfinite(worker.cad_depth(mesh, object_pose, p.K, i*p.baseline_m, SHAPE))
                for i in range(2)]
        hand = stereo(rectangle(600, 340, 80, 120))
        # The arm patch borders the hand and falls inside the object crop.
        arm = stereo(rectangle(610, 460, 60, 40))
        coarse = np.where(hand[0] | arm[0], Z, 0.)
        coarse.flat[np.flatnonzero(held[0])[::3]] = crop_z
        coarse_robot = robot_masks(p, coarse)

        sam = Mock()

        def predict(*, box, multimask_output):
            eye = int(sam.set_image.call_args.args[0] is p.robot_head_right)
            mask = hand[eye] if np.array_equal(box, worker.mask_box(hand[eye])) else held[eye]
            return mask, [.95], None

        def detect(rgb, prompt):
            eye = int(rgb is p.robot_head_right)
            masks = held if prompt == p.object_prompt else hand
            return [(worker.mask_box(masks[eye]), .9)]

        sam.predict.side_effect = predict
        segment = worker.GroundedSAM2(detect, sam)
        matcher = worker.FoundationStereo(None, None, scale=.5)
        tracker = Mock(tracking=False)
        tracker.update.return_value = object_pose
        engine = worker.Engine(matcher, segment, {p.asset_id: tracker}, None,
                               {p.asset_id: mesh}, lambda: None)
        engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))

        stereo_depth = worker.stereo_depth
        with (patch.object(worker, "stereo_depth", side_effect=lambda infer, *args:
                           coarse if infer is matcher else stereo_depth(infer, *args)),
              patch.object(matcher, "disparity", side_effect=lambda left, right: np.full(left.shape[:2], 80.)),
              patch.object(matcher, "crop_depth", wraps=matcher.crop_depth) as crop,
              patch.object(worker, "receiving_hand", wraps=worker.receiving_hand) as receive):
            state = engine.update(p)

        crop.assert_called_once()
        self.assertTrue(state.quality.valid)
        tracker.update.assert_called_once()
        self.assertIsNot(segment.object_depth, coarse)
        self.assertIs(tracker.update.call_args.args[1], segment.object_depth)
        np.testing.assert_array_equal(segment.robot, robot_masks(p, segment.object_depth))
        self.assertEqual([int((mask & link).sum()) for mask, link in zip(arm, coarse_robot)], [2400, 2400])
        self.assertEqual([int((mask & link).sum()) for mask, link in zip(arm, segment.robot)], [0, 0])

        baseline, baseline_pose = worker.receiving_hand(p, coarse, segment.hand_pair, coarse_robot)
        mixed, _ = worker.receiving_hand(p, coarse, segment.hand_pair, segment.robot)
        self.assertNotIn("wrist", baseline)
        self.assertIn("wrist", mixed)
        shift = np.linalg.norm(np.subtract(mixed["palm"]["position_m"], baseline["palm"]["position_m"]))
        self.assertGreater(shift, .005)

        receive.assert_called_once()
        self.assertIs(receive.call_args.args[1], coarse)
        self.assertEqual([int((mask & link).sum()) for mask, link in zip(arm, receive.call_args.args[3])],
                         [2400, 2400])
        self.assertEqual(engine.hand, baseline)
        self.assertEqual(state.estimated_receiver_hand, baseline_pose)

    def test_monocular_survivor_after_robot_only_rescue(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        arm = stereo(rectangle(100, 90, 500, 280))
        held = stereo(rectangle(700, 480, 100, 40))
        sam = Mock()
        # Initial pair has only a genuine left proposal. The rescue prompt
        # elicits the right arm again, leaving an unverified left candidate.
        sam.predict.side_effect = [(mask, [.95], None) for mask in (held[0], arm[1], arm[1])]
        segment = worker.GroundedSAM2(lambda rgb, text: [([0, 0, 1, 1], .8)]
                                     if text == p.object_prompt else [], sam)
        with patch.object(worker, "robot_masks", return_value=arm):
            result = segment.update(p, lambda key, fn, *args: fn(*args), np.full(SHAPE, Z), asymmetric())
        self.assertEqual(result[2], "NO_DETECTION")
        self.assertEqual(self.anchored(result[2])[1], "FK_PROPAGATED")
        self.assertEqual(len(segment.mask_rejections), 2)

    def test_r9_cup_negatives_reach_geometry(self):
        import json
        from PIL import Image
        from c3b_live_validate import ARCHIVE, DESTINATION, PUBLIC, fixture

        rows = json.loads((DESTINATION/"c3b_20261222_r9/consistency.json").read_bytes())
        self.assertEqual(len(rows), 20)
        self.assertTrue(all(r["encoder_fk"] == r["rgbd"] and not r.get("flip") for r in rows))
        negatives = {r["packet"]: r for r in rows if r["encoder_fk"] != "VALID"}
        self.assertEqual({key[:8] for key in negatives}, {"a1034c4a", "9adad07c"})
        folder = ARCHIVE/"c2c_r2_results/predictions_c2c_r2_half"
        for stem in ("35fd379691f553dc", "be77f1c4b446320c"):
            name = f"packets/{stem}.json"
            row = negatives[worker.sha256((PUBLIC/name).read_bytes())]
            asset, obs = fixture(name)
            self.assertEqual((asset, row["encoder_fk"], row.get("flip", False)),
                             ("cup_v1", "POSE_INCONSISTENT", False))
            p = replace(worker.VisionPacket.from_observation(obs, asset, "0"*16, 0),
                        robot_state=obs.joints.position_rad)
            with Image.open(folder/f"{stem}_mm.png") as image:
                depth = np.asarray(image)*.001
            masks = []
            for eye in worker.HEAD:
                with Image.open(folder/f"{stem}_{eye}.png") as image:
                    masks.append(np.asarray(image, bool))
            d, = row["rpc"][1]["rejections"]
            self.assertEqual([int(m.sum()) for m in masks], d["mask_px"])
            # Replay the archived reprojection scores, including the tied reversal.
            # No rejected FoundationPose transform was archived.
            def replay(packet, pose, mesh, masks, depth, robot, diagnostic=None):
                if diagnostic is not None:
                    diagnostic.update(iou=d["iou"], depth_fit=d["depth_fit"], depth_px=d["depth_px"])
                return min(d["iou"]), d["depth_fit"], d["hidden_ratio"]

            mesh = worker.mesh_data(PUBLIC/"assets"/asset/"mesh.obj")
            pose = np.eye(4)
            pose[2, 3] = Z
            with patch.object(worker, "reprojection", side_effect=replay):
                engine, status = self.infer(p, depth, [masks], pose, mesh=mesh, score=d["detection_score"])
            engine.tracker.update.assert_called_once()
            self.assertAlmostEqual(engine.rejections[0]["association_support"], d["association_support"], delta=.005)
            self.assertEqual(engine.rejections[0]["reason"], d["reason"])
            self.assertEqual(status, "POSE_INCONSISTENT")
            self.assertEqual(self.anchored(status), (None, "INVALID"))
            self.assertFalse(engine.segmenter.mask_rejections)


class GraspVerificationTests(unittest.TestCase):
    def test_r11c_cup_refinement_ineligible(self):
        import json
        from c3b_live_validate import DESTINATION

        rows = json.loads((DESTINATION/"c3b_20261222_r11c/consistency.json").read_bytes())
        rejects = {r["packet"][:8]: r for r in rows if r["encoder_fk"] != "VALID"}
        self.assertEqual(set(rejects), {"a1034c4a", "9adad07c"})
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        for key, reason in (("a1034c4a", "REVERSAL_MARGIN"), ("9adad07c", "IOU")):
            row = rejects[key]
            self.assertEqual(row["encoder_fk"], "POSE_INCONSISTENT")
            self.assertFalse(row.get("flip", False))
            rejection, = next(rpc["rejections"] for rpc in row["rpc"] if rpc.get("rejections"))
            self.assertEqual(rejection["reason"], reason)
            self.assertIsNone(worker.refine_pinch(p, None, None, None, None, None, "axial_z", rejection))

    def test_r6_offer_and_bilateral_support_boundary(self):
        import json
        from c3b_live_validate import DESTINATION

        run = DESTINATION / "c3b_20261221_r6"

        def accepted(row, held=True):
            agreement = min(*row["iou"], row["depth_fit"])
            return worker.verified_confidence(row["detection_score"], agreement, row, held) >= .5

        for index in range(3):
            trial = json.loads((run / f"trial{index:02d}.json").read_bytes())
            row, = next(r for r in trial["summary"]["rpc"] if r.get("turn") == 18)["rejections"]
            self.assertEqual(row["reason"], "CONFIDENCE")
            self.assertTrue(accepted(row))
            self.assertFalse(accepted(row, held=False))
        boundary = dict(iou=[.70, .80], depth_fit=.85, association_support=.40,
                        detection_score=.38, reversal_margin=.035)
        self.assertTrue(accepted(boundary))
        for change in (dict(iou=[.6999, .8]), dict(iou=[.8, .6999]), dict(iou=[.8]),
                       dict(association_support=.3999), dict(depth_fit=.8499),
                       dict(reversal_margin=.0349), dict(detection_score=.3799)):
            self.assertFalse(accepted(dict(boundary, **change)))
        moderate = dict(boundary, iou=[.5, .9], association_support=.75)
        self.assertTrue(accepted(moderate))
        self.assertFalse(accepted(dict(moderate, association_support=.7499)))
        self.assertFalse(accepted(dict(moderate, iou=[.4999, .9])))

    def test_r10_offer_needs_held_pose_and_verified_agreement(self):
        for support in (.4516, .4642):
            row = dict(iou=[.70, .80], depth_fit=.85, reversal_margin=.035, association_support=support)
            self.assertEqual(worker.verified_confidence(.40, .70, row, True), .70)
            self.assertLess(worker.verified_confidence(.40, .70, row, False), .5)
            self.assertLess(worker.verified_confidence(.40, .4999, row, True), .5)
            self.assertLess(worker.verified_confidence(.40, .69, dict(row, iou=[.69, .8]), True), .5)

    def test_robot_visibility_and_held_direction(self):
        p = replace(vision(), robot_state=(0.,)*len(JOINTS))
        mesh = asymmetric()
        pose = np.eye(4)
        pose[:3, 3] = [-.06, -.029, Z]
        projected = [np.isfinite(worker.cad_depth(mesh, pose, K, i*.05, SHAPE)) for i in range(2)]
        depth = np.where(projected[0], Z, 0.)
        segment = Mock(spec=worker.GroundedSAM2)
        segment.hand_pair = None
        segment.association = {"association_support": .84}
        robot = stereo(rectangle(604, 435, 8, 85))
        masks = [m & ~r for m, r in zip(projected, robot)]
        # Conservative FK boundary includes a few visible object pixels.
        segment.robot = stereo(rectangle(603, 435, 10, 85))
        filtered, held = worker.object_visibility(p, segment, masks)
        self.assertTrue(held)
        self.assertEqual(worker.object_visibility(replace(p, robot_state=None), segment, masks), (None, False))
        before = worker.consistency(p, pose, mesh, masks, depth)[0]
        after = worker.consistency(p, pose, mesh, masks, depth, filtered)[0]
        self.assertGreater(after, before)
        self.assertGreater(after, .99)
        tracker = Mock(tracking=False)
        engine = worker.Engine(None, segment, {p.asset_id: tracker}, None, {p.asset_id: mesh}, lambda: None)
        flipped = pose.copy()
        flipped[:2, :2] *= -1
        flipped[:2, 3] *= -1
        low_iou = [masks[0], np.roll(masks[1], 90, axis=1)]
        for candidate, pair, link, score, valid in (
                (pose, masks, segment.robot, .436, True), (pose, masks, segment.robot, .379, False),
                (pose, masks, stereo(np.zeros(SHAPE, bool)), .469, False),
                (flipped, masks, segment.robot, .469, False),
                (pose, low_iou, segment.robot, .9, False), (pose, projected, projected, .9, False)):
            segment.robot = link
            segment.update.return_value = pair, score, "VALID"
            tracker.update.return_value = candidate
            tracker.tracking = False
            engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))
            with (patch("c2_worker.stereo_depth", return_value=depth),
                  patch("c2_worker.receiving_hand", return_value=({}, None))):
                state = engine.update(p)
            self.assertEqual(state.quality.valid, valid)
            if not valid:
                self.assertIsNone(state.estimated_object)
                self.assertIsNone(state.quality.occlusion_ratio)
                self.assertIsNone(state.to_public_dict()["quality"]["occlusion_ratio"])

    def test_r5_diagnostics_and_negative_controls(self):
        import json
        from c3b_live_validate import DESTINATION

        run = DESTINATION / "c3b_20261221_r5"
        def passes(d):
            agreement = min(*d["iou"], d["depth_fit"])
            return worker.verified_confidence(d["detection_score"], agreement, d, True) >= .5

        for index in range(10):
            summary = json.loads((run / f"trial{index:02d}.json").read_bytes())["summary"]
            attempt, = next(r for r in summary["rpc"] if r.get("turn") == 8)["rejections"]
            self.assertEqual(passes(attempt), index != 6)
            self.assertEqual(attempt["reason"], "IOU" if index == 6 else "CONFIDENCE")
        for changes in (dict(depth_fit=.849), dict(association_support=.749), dict(reversal_margin=0.),
                        dict(reversal_margin=None), dict(detection_score=.379), dict(iou=[.7, .499])):
            self.assertFalse(passes(dict(attempt, **changes)))
        self.assertLess(worker.verified_confidence(.46, 0., attempt, True), .5)
        rows = json.loads((run / "consistency.json").read_bytes())
        self.assertEqual(sum(r["encoder_fk"] == "VALID" for r in rows), 18)
        self.assertTrue(all(r["encoder_fk"] == r["rgbd"] and not r.get("flip") for r in rows))
        self.assertEqual([r["worker_replay"] == r["rgbd"] for r in rows if "worker_replay" in r], [True]*2)
        rejects = {r["packet"][:8]: r["rpc"][1]["rejections"][0] for r in rows if r["encoder_fk"] != "VALID"}
        self.assertEqual(set(rejects), {"a1034c4a", "9adad07c"})
        for d in rejects.values():
            self.assertFalse(passes(d))
            # The geometry must veto even with a borderline detector and strong association.
            self.assertFalse(passes(dict(d, detection_score=.46, association_support=.95)))

    def test_c2c_r2_all_archived_decisions_without_encoders(self):
        import json
        from c3b_live_validate import ARCHIVE, PUBLIC
        from perception import VisionPacket

        # These predictions did not retain rejected box scores. Exercise the
        # exact eligibility path on every packet, even with ideal geometry.
        ideal = dict(iou=[1., 1.], depth_fit=1., association_support=1., reversal_margin=1.)
        root = ARCHIVE / "c2c_r2_results"
        for scale in ("half", "full"):
            folder = root / ("predictions_c2c_r2_"+scale)
            scores = json.loads((root / ("diagnostics_c2c_r2_"+scale) / "scores.json").read_bytes())
            rows = scores["backends"]["foundation_stereo"]["rows"]
            self.assertEqual(len({r["task"] for r in rows}), 52)
            self.assertEqual(sum(r["case"] in ("partial", "complete") for r in rows), 4)
            self.assertEqual(sum(not r["valid"] for r in rows), 30)
            for row in rows:
                name = row["task"]+".json"
                p = VisionPacket(**json.loads((PUBLIC / "packets" / name).read_bytes()))
                prediction = json.loads((folder / name).read_bytes())
                q = prediction["quality"]
                self.assertIsNone(p.robot_state)
                self.assertIsNone(worker.refine_pinch(p, None, None, None, None, None, "identity", {}))
                robot, held = worker.object_visibility(p, Mock(spec=worker.GroundedSAM2), None)
                self.assertIsNone(robot)
                self.assertFalse(held)
                for score in (.38, .469, .499999, .5, .9):
                    for agreement in (0., .499999, .5, 1.):
                        self.assertEqual(worker.verified_confidence(score, agreement, ideal, held),
                                         min(score, agreement))
                self.assertEqual(row["status"], q["status"])
                self.assertEqual(q["valid"], row["valid"])
                self.assertFalse(row.get("flip", False))
                if not q["valid"]:
                    self.assertEqual(q["status"], "POSE_INCONSISTENT")
                    self.assertNotIn("estimated_object", prediction)
                    self.assertIsNone(worker.invalid(p, q["status"]).quality.occlusion_ratio)
                if row["case"] in ("partial", "complete"):
                    self.assertFalse(q["valid"])


class BoundaryTests(unittest.TestCase):
    def test_rejected_occlusion_is_evaluator_only(self):
        p, mesh = vision(), asymmetric()
        pose = np.eye(4)
        pose[:3, 3] = [-.06, -.029, Z]
        projected = [np.isfinite(worker.cad_depth(mesh, pose, p.K, i*.05, SHAPE)) for i in range(2)]
        pixels = np.flatnonzero(projected[0])
        for fraction, score, status in ((.9, .8, "OCCLUDED"), (.1, .49, "POSE_INCONSISTENT"),
                                        (.1, .5, "VALID")):
            with self.subTest(status=status):
                # A nearer surface hides a known portion of the left projection.
                hidden = pixels[:int(fraction*len(pixels))]
                ratio = len(hidden)/len(pixels)
                masks = [m.copy() for m in projected]
                masks[0].flat[hidden] = False
                depth = np.where(masks[0], Z, 0.)
                depth.flat[hidden] = Z-.02
                segment, tracker = Mock(), Mock(tracking=False)
                segment.update.return_value = masks, score, "VALID"
                tracker.update.return_value = pose
                engine = worker.Engine(None, segment, {p.asset_id: tracker}, None,
                                       {p.asset_id: mesh}, lambda: None)
                engine.reset(dict(asset_id=p.asset_id, symmetry="identity"))
                with patch("c2_worker.stereo_depth", return_value=depth):
                    state = engine.update(p)
                self.assertEqual(state.quality.status, status)
                expected = ratio if status == "VALID" else None
                self.assertEqual(state.quality.occlusion_ratio, expected)
                self.assertEqual(state.to_public_dict()["quality"]["occlusion_ratio"], expected)
                if not state.quality.valid:
                    rejected, = engine.rejections
                    self.assertEqual(rejected["hidden_ratio"], ratio)
                    # Legacy records can still supply the ratio directly to the serializer.
                    legacy = replace(state, quality=replace(state.quality, occlusion_ratio=ratio))
                    self.assertIsNone(legacy.to_public_dict()["quality"]["occlusion_ratio"])

    def test_public_only_no_asset_branches(self):
        for file in ("perception.py", "c2_worker.py"):
            tree = ast.parse((ROOT/file).read_bytes())
            for node in ast.walk(tree):
                if isinstance(node, (ast.Import, ast.ImportFrom)):
                    names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
                    for name in names:
                        self.assertNotRegex(name, r"^(mujoco|c2_capture|c2_evaluate|multiprocessing|concurrent)")
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    self.assertNotRegex(node.value.lower(), r"private[/\\]|ground_truth|fork_v1|cup_v1|marker|scores\.json")
                if isinstance(node, ast.Attribute):
                    self.assertNotIn(node.attr, ("qpos", "xpos", "geom_xpos", "ProcessPoolExecutor"))

    def test_job_and_frozen_environment(self):
        ops = ROOT/"ops/c2"
        for path in ops.glob("*.sh"):
            self.assertNotIn(b"\r", path.read_bytes())
        self.assertIn("warp-lang>=1.6,<1.9", (ops/"setup_remote_env.sh").read_text())
        job = (ops/"job.sh").read_text()
        for token in ("^(lyg0318|lyg0383)$", "C2_DUAL_SCALE", "--compare-half", "--compare-sgbm",
                      "predictions_gpu_half", "timeout -k 5 1740", "#SBATCH --time=00:30:00",
                      "shared_c2", "HF_HUB_OFFLINE=1"):
            self.assertIn(token, job)
        self.assertNotRegex(job, r"pip install|wget |curl ")
