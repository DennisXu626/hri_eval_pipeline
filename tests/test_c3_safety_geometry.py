import unittest

import numpy as np

from c3_mujoco import C3MuJoCo
from c3_safety_physics import Geometry, Hull, SharpSweep, Work, _box, segment_gap, shield_chord


class SafetyGeometryTests(unittest.TestCase):
    def test_authored_collision_inventory_excludes_visuals_and_markers(self):
        with C3MuJoCo(render=False) as env:
            m = env._model
            geo = Geometry(m)
            self.assertEqual(len(geo.human), 58)
            self.assertEqual(len(geo.digits), 30)
            self.assertEqual(len(geo.guards), 52)
            self.assertEqual(len(geo.digest), 64)
            self.assertEqual(geo.digest, Geometry(m).digest)
            self.assertTrue(any(not m.geom(i).name for i in geo.guards))
            self.assertTrue(all(m.geom_group[g] == 3 for g in geo.guards))
            self.assertEqual([m.geom(g).name for g in geo.tines], [f"fork_tine_{i}" for i in range(4)])
            self.assertTrue(not set(geo.guards) & (set(geo.human) | set(geo.fork)))

    def test_capsule_segment_distance_degenerate_parallel_and_crossing(self):
        a = np.array([[0., 0., 0.], [2., 0., 0.]])
        b = np.array([[[1., -1., 0.], [1., 1., 0.]],
                      [[0., 2., 0.], [2., 2., 0.]],
                      [[5., 0., 0.], [5., 0., 0.]],
                      [[3., .5, 0.], [4., .5, 0.]]])
        np.testing.assert_allclose(segment_gap(a, b), [0., 2., 3., np.hypot(1., .5)])

    def test_eroded_thickness_and_blocker_order(self):
        source, target = np.array([[-.010, 0., 0.]]), np.array([[.010, 0., 0.]])
        thick = Hull.build(_box([.003, .005, .005]))
        skin = thick.offsets - .001
        self.assertAlmostEqual(shield_chord(source, target, thick.normals, skin, .020), .004, places=8)
        rear = skin + thick.normals @ np.array([.020, 0., 0.])
        self.assertEqual(shield_chord(source, target, thick.normals, rear, .020), 0.)
        p = source + [0., .005, 0.]
        h = target + [0., .005, 0.]
        self.assertEqual(shield_chord(p, h, thick.normals, skin, .020), 0.)
        shallow = Hull.build(_box([.0019, .005, .005]))
        self.assertLess(shield_chord(source, target, shallow.normals, shallow.offsets - .001, .020), .002)

    def test_all_patch_vertices_are_certified_by_two_common_sections(self):
        p = np.array([[-.015, -.002, -.002], [-.015, .002, -.002], [-.015, 0., .002]])
        h = p + [.030, 0., 0.]
        hull = Hull.build(_box([.004, .005, .005]))
        self.assertAlmostEqual(shield_chord(p, h, hull.normals, hull.offsets - .001, .030), .006, places=8)
        self.assertEqual(shield_chord(p, h, hull.normals, hull.offsets - .0015, .030),
                         shield_chord(h, p, hull.normals, hull.offsets - .0015, .030))

    def test_sparse_ray_trap_has_no_continuous_certificate(self):
        source = np.array([[-.015, -.006, -.006], [-.015, .006, -.006], [-.015, 0., .006]])
        target = source + [.030, 0., 0.]
        centers = np.vstack((source[:, 1:], source[:, 1:].mean(0)))
        hull = Hull.build(_box([.004, .0018, .0018]))
        blockers = [(i, hull.normals, hull.offsets - .001 + hull.normals @ np.r_[0., c])
                    for i, c in enumerate(centers)]
        for yz in centers:
            p, h = np.array([[-.015, *yz]]), np.array([[.015, *yz]])
            self.assertTrue(any(shield_chord(p, h, n, b, .030) >= .002 for _, n, b in blockers))
        self.assertTrue(all(shield_chord(source, target, n, b, .030) < .002 for _, n, b in blockers))
        sweep = SharpSweep.__new__(SharpSweep)
        sweep.band, sweep.chord, sweep.spatial_depth, sweep.tolerance = .045, .002, 8, .00025
        exposed, unresolved, _, guard, witness = sweep._bundle(
            source, target, blockers, blockers, 0., .030, Work(1000))
        self.assertLess(exposed, .045)
        self.assertTrue(witness)
        self.assertFalse(unresolved)
        self.assertFalse(guard)

