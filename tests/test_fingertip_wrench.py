from types import SimpleNamespace
import unittest

import numpy as np

from mujoco_sensors import PadSampler, measurement, pad_wrench, sum_pads


class WrenchTests(unittest.TestCase):
    def test_force_sign_and_moment_arm(self):
        for second, sign in ((True, 1), (False, -1)):
            w = pad_wrench(np.array([0., 3., 0., 0., 0., .1]), np.eye(3), np.array([1.04, 0., 0.]),
                           np.eye(3), np.array([1., 0., 0.]), second)
            np.testing.assert_allclose(w, np.array([0., 3., 0., 0., 0., .22])*sign)

    def test_contact_and_pad_rotation(self):
        r = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        w = pad_wrench(np.array([2., 0., 0., 1., 0., 0.]), r, np.zeros(3), r, np.zeros(3), True)
        np.testing.assert_allclose(w, [-2, 0, 0, -1, 0, 0])

    def test_opposing_identity_irrelevant(self):
        def contact(i, j):
            return SimpleNamespace(geom1=i, geom2=j, frame=np.eye(3), pos=np.zeros(3))
        d = SimpleNamespace(geom_xmat=np.array([np.eye(3)]*2), geom_xpos=np.zeros((2, 3)),
                            contact=[contact(0, 286), contact(0, 999), contact(1, 0), contact(98, 45)])
        w = sum_pads(d, {0: 0, 1: 1}, lambda i: np.array([1., 0., 0., 0., 0., 0.]))
        np.testing.assert_equal(w[:, 0], [-1, -1])
        d.contact[0].geom2 = 34
        np.testing.assert_equal(w, sum_pads(d, {0: 0, 1: 1}, lambda i: np.array([1., 0., 0., 0., 0., 0.])))

    def test_quantization_saturation_latency(self):
        w = measurement("left_thumb_elastomer", .1, np.array([.031, -.009, -33., 1e-7, 0., 0.]))
        self.assertEqual(w.force_n, (.04, 0., -30.))
        self.assertTrue(w.saturated)
        self.assertEqual(w.torque_nm[0], 1e-7)
        sampler = object.__new__(PadSampler)
        sampler.latency = .02
        sampler.queue = [(.1, (w,))]
        self.assertEqual(sampler.latest(.119), ())
        self.assertEqual(sampler.latest(.120), (w,))
