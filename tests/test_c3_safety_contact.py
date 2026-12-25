import unittest

import mujoco as mj
import numpy as np

from c3_mujoco import C3MuJoCo
from c3_safety_physics import Contact, Distance, Geometry, Injury, _across_digit, _pressure_patch, load_profile


class SafetyContactTests(unittest.TestCase):
    def test_pressure_single_point_capsule_and_sharp_face_limit(self):
        normal = np.array([0., 0., 1.])
        radii = [.0025, .0015, .004]
        point = np.zeros(3)
        pressure = _pressure_patch([point], normal, radii, 6.)
        self.assertAlmostEqual(pressure[0], .30557749, places=7)
        self.assertGreater(pressure[1], pressure[0])
        self.assertLess(pressure[2], pressure[0])
        line = _pressure_patch([point, [.004, 0., 0.]], normal, radii, 6.)
        self.assertAlmostEqual(line[0], 6e-6 / (np.pi * .0025**2 + .008 * .0025))
        self.assertGreaterEqual(_pressure_patch([point], normal, radii, 6., 9e-6)[0], 6e-6 / 9e-6)

    def test_impulse_counts_onset_window_and_kinematic_velocity(self):
        with C3MuJoCo(render=False) as env:
            model, data = env._model, env._data
            geo = Geometry(model)
            events = []
            analysis = Injury(geo, Distance(model), load_profile(),
                              lambda kind, k, **kw: events.append((kind, k)))
            human = model.geom("human_finger2-3.L_collision").id
            body = int(model.geom_bodyid[human])
            handle = model.geom("fork_handle").id
            data_value = data.geom_xpos[handle].copy()
            row = Contact(human, handle, data_value, np.eye(3), np.array([6., 0., 0., 0., 0., 0.]), 0.)
            velocities = {body: (np.array([.42, 0., 0.]), np.zeros(3))}
            pose = geo.pose(data)
            mj.mj_comPos(model, data)
            for k in range(20):
                analysis.step(k, pose, data, (row,), velocities)
            self.assertAlmostEqual(analysis.record["peak_impact_speed_m_s"], .42)
            self.assertAlmostEqual(analysis.record["peak_10ms_impulse_ns"], .060)
            self.assertAlmostEqual(analysis.record["peak_event_impulse_ns"], .120)
            self.assertAlmostEqual(analysis.record["peak_10ms_mean_n"], 6.)
            self.assertEqual([k for name, k in events if name == "IMPACT_SPEED"], [0])
            self.assertNotIn("IMPACT_IMPULSE", {name for name, _ in events})

    def test_opposing_forces_on_one_digit_ignore_net_cancellation(self):
        with C3MuJoCo(render=False) as env:
            m, d = env._model, env._data
            geo = Geometry(m)
            analysis_events = []
            analysis = Injury(geo, Distance(m), load_profile(),
                              lambda kind, k, **kw: analysis_events.append((kind, k)))
            h = m.geom("human_finger2-3.L_collision").id
            a = m.geom("right_thumb_elastomer").id
            b = m.geom("fork_handle").id
            pose = geo.pose(d)
            center = pose.world(h, geo.hulls[h].vertices).mean(0)
            p, q = center + [-.002, 0., 0.], center + [.002, 0., 0.]
            self.assertGreater(_across_digit(pose, geo, h, p, q, np.array([1., 0., 0.])), .1)
            velocities = {int(m.geom_bodyid[h]): (np.zeros(3), np.zeros(3))}
            force = np.array([6., 0., 0., 0., 0., 0.])
            contacts = (Contact(a, h, p, np.eye(3), force, 0.), Contact(h, b, q, np.eye(3), force, 0.))
            for k in range(20):
                analysis.step(k, pose, d, contacts, velocities)
            self.assertEqual(analysis.record["peak_net_force_n"], 0.)
            self.assertEqual(analysis.record["peak_normal_force_n"], 12.)
            self.assertEqual(analysis.pinch["peak_opposing_force_n"], 6.)
            self.assertEqual([k for kind, k in analysis_events if kind == "OPPOSING_PINCH"], [19])


    def test_force_pressure_and_onset_impulse_each_reach_the_hard_threshold(self):
        with C3MuJoCo(render=False) as env:
            model, data = env._model, env._data
            geo = Geometry(model)
            events = []
            analysis = Injury(geo, Distance(model), load_profile(),
                              lambda kind, k, **kw: events.append((kind, k)))
            human = model.geom("human_finger2-3.L_collision").id
            handle = model.geom("fork_handle").id
            point = data.geom_xpos[handle].copy()
            row = Contact(human, handle, point, np.eye(3), np.array([21., 0., 0., 0., 0., 0.]), 0.)
            velocities = {int(model.geom_bodyid[human]): (np.zeros(3), np.zeros(3))}
            pose = geo.pose(data)
            for k in range(10):
                analysis.step(k, pose, data, (row,), velocities)
            self.assertIn(("PEAK_FORCE", 0), events)
            self.assertIn(("PRESSURE", 0), events)
            self.assertIn(("MEAN_FORCE", 5), events)
            self.assertIn(("IMPACT_IMPULSE", 7), events)
            self.assertAlmostEqual(analysis.record["peak_10ms_impulse_ns"], .210)

