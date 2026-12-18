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


class BoundaryTests(unittest.TestCase):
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
