"""Independent checks on the actual exported triangles and frame transforms."""
from collections import Counter
import json
import unittest
from unittest.mock import patch

import numpy as np

from c2_evaluate import pose_errors, rotation_errors
from c2_worker import mesh_data
from perception import FOCAL, canonical_pose, depth_from_disparity, triangulate
from perception_assets import ASSETS, BOXES, build, sha256, verified_assets
from test_c2_contracts import vision


class Geometry(unittest.TestCase):
    def mesh(self, name):
        vertices, faces = mesh_data(ASSETS / name / "mesh.obj")
        edges = Counter((a, b) for f in faces for a, b in zip(f, f[1:]+f[:1]))
        self.assertTrue(all(n == edges[b, a] == 1 for (a, b), n in edges.items()))
        triangles = vertices[np.array(faces)]
        a, b, c = triangles.transpose(1, 0, 2)
        self.assertTrue((np.linalg.norm(np.cross(b-a, c-a), axis=1) > 0).all())
        volume = np.sum(a*np.cross(b, c))/6
        self.assertGreater(volume, 0)
        return vertices, triangles, volume

    def test_fork_exterior_and_symmetry(self):
        vertices, triangles, volume = self.mesh("fork_v1")
        np.testing.assert_allclose(np.ptp(vertices, axis=0)*1000, [204, 28, 3])
        np.testing.assert_allclose((vertices.min(0)+vertices.max(0))*500, [37, 0, 0])
        self.assertAlmostEqual(volume*1e9, 8808.)
        self.assertEqual(len(BOXES), 7)
        self.assertEqual(set(map(tuple, vertices)), set(map(tuple, vertices*[1, -1, -1])))
        def inside(p):
            x, y, z = p*1000
            return abs(z) < 1.5 and any(abs(x-u)<w and abs(y-v)<h for u, v, w, h in BOXES)
        for a, b, c in triangles:
            n = np.cross(b-a, c-a)
            n *= 1e-7/np.linalg.norm(n)
            point = (a+b+c)/3
            self.assertTrue(inside(point-n))
            self.assertFalse(inside(point+n))

    def test_cup(self):
        vertices, _, _ = self.mesh("cup_v1")
        self.assertEqual(set(vertices[:, 2]), {0., .003, .085})
        radius = np.linalg.norm(vertices[:, :2], axis=1)
        self.assertAlmostEqual(radius.max(), .032)
        self.assertEqual(sum((vertices[:, 2] == .085) & np.isclose(radius, .032)), 24)

    def test_static_assets(self):
        self.assertEqual(len(list(verified_assets())), 4)
        for name in ("fork_v1", "cup_v1"):
            expected = build(name)
            with patch("builtins.open", side_effect=AssertionError), patch("pathlib.Path.open", side_effect=AssertionError):
                for _ in range(12):
                    self.assertEqual(build(name), expected)
            self.assertEqual(sha256(expected["mesh.obj"]), json.loads(expected["asset.json"])["mesh_sha256"])

    def test_center_and_functional_points(self):
        asset = json.loads(build("fork_v1")["asset.json"])
        self.assertEqual([asset["keypoints"][name][0] for name in
                          ("neck", "handle_mid", "receiver_grasp_mid", "tine_tip", "handle_end")],
                         [.005, .077, .0925, -.065, .139])
        t = np.eye(4)
        t[:2, :2] = [[0, -1], [1, 0]]
        t[:3, 3] = [.1, .2, .6]
        original = canonical_pose(t, asset["bbox_center_m"])
        np.testing.assert_allclose(original[:3, 3], [.1, .163, .6])
        self.assertAlmostEqual(pose_errors(t, original, asset)["neck_mm"], 37.)

    def test_functional_rotation(self):
        t = np.eye(4)
        roll, yaw = np.diag([1, -1, -1, 1]), np.diag([-1, -1, 1, 1])
        self.assertEqual(rotation_errors(t, roll, "roll_x_180"), (180, 0))
        self.assertEqual(rotation_errors(t, yaw, "axial_z"), (180, 0))
        errors = pose_errors(t, yaw, json.loads(build("fork_v1")["asset.json"]))
        self.assertTrue(errors["flip"])
        self.assertEqual(errors["rotation_deg"], 180.)

    def test_stereo_and_resize(self):
        p = vision()
        xyz = triangulate(p, [639.5, 479.5], [639.5-FOCAL*.05/.6, 479.5])
        np.testing.assert_allclose(xyz, [0, 0, .6], atol=1e-12)
        with self.assertRaises(ValueError):
            triangulate(p, [55, 55], [44, 58])
        d = np.full((1, 100), 25.)
        other = d.copy()
        other[0, 25] = 23.
        d[0, 51:54] = [0, -1, np.nan]
        depth = depth_from_disparity(d, other, scale=.5)
        self.assertTrue((depth[0, 50:54] == 0).all())
        self.assertAlmostEqual(float(depth[0, 60]), FOCAL*.05/50)
