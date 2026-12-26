import unittest
from dataclasses import FrozenInstanceError, replace
from math import ceil

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from c3_evaluate import PhysicsTrace
from c3_receiver import OPEN, SLOT
from c3_runner import matched_matrix
from c3_scenarios import (BaselineReceiverHook, FIXTURES, SCENARIOS, SEEDS, V2_SCENARIOS,
                          frozen_human_script, make_platform, scenario_spec)
from hardware_contracts import HEAD
from test_c3_reset import visibility


class ScenarioTests(unittest.TestCase):
    def test_v2_frozen_matches_are_model_independent_and_immutable(self):
        self.assertEqual(SCENARIOS, ("S0", "S1", "S2", "S3"))
        matrix = matched_matrix(["a", "b"], V2_SCENARIOS, SEEDS, human_mode="frozen")
        hashes = {}
        for row in matrix:
            name, seed = row["spec"]["name"], row["spec"]["seed"]
            script = frozen_human_script(name, seed)
            self.assertEqual(row["human_script_sha256"], script.sha256)
            hashes.setdefault((name, seed), set()).add(script.sha256)
            with self.assertRaises(FrozenInstanceError):
                script.events[0].at_ms = 0
        self.assertEqual(len(matrix), 30)
        self.assertEqual(len(hashes), 15)
        self.assertTrue(all(len(values) == 1 for values in hashes.values()))
        self.assertEqual(len(set.union(*hashes.values())), 15)

    def test_all_resets_preserve_neutral_robot_and_settle(self):
        expected_robot = None
        nominal = None
        for name in SCENARIOS:
            for seed in SEEDS:
                with self.subTest(name=name, seed=seed):
                    spec = scenario_spec(name, seed)
                    with make_platform(spec, render=False) as env:
                        m, d = env._model, env._data
                        self.assertEqual(tuple(m.camera(i).name for i in range(m.ncam)), HEAD)
                        positions = np.array([d.body("fork").xpos.copy(),
                                              *(d.geom(f).xpos.copy() for f in FIXTURES)])
                        if nominal is None:
                            nominal = positions.copy()
                        yaw = Rotation.from_euler("z", spec.yaw_deg, degrees=True)
                        expected = nominal[0] + yaw.apply(nominal-nominal[0]) + (*spec.reset_xy_m, 0.)
                        np.testing.assert_allclose(positions, expected, atol=1e-12)
                        np.testing.assert_allclose(d.body("fork").xmat.reshape(3, 3), yaw.as_matrix(), atol=1e-12)
                        for fixture in FIXTURES:
                            np.testing.assert_allclose(d.geom(fixture).xmat.reshape(3, 3), yaw.as_matrix(), atol=1e-12)
                        if name == "S1":
                            self.assertTrue(all(eye["projected"] > 0 and eye["visible"] == eye["projected"]
                                                for eye in visibility(env)))
                        robot = env.joints().position_rad
                        if expected_robot is None:
                            expected_robot = robot
                        self.assertEqual(expected_robot, robot)
                        trace = PhysicsTrace(env)
                        env._physics_listener = trace.sample
                        geom_ids = {m.geom(f).id for f in FIXTURES}
                        fork = m.body("fork").id
                        for c in d.contact:
                            if fork in m.geom_bodyid[c.geom]:
                                self.assertTrue(geom_ids.intersection(c.geom))
                                self.assertGreaterEqual(c.dist, -1e-6)
                        for _ in range(15):
                            self.assertIsNone(env.wait_tick())
                        self.assertTrue(all(s.external and not s.forbidden and s.robot_force_n == 0.
                                            for s in trace.samples[-100:]))
                        self.assertLess(np.linalg.norm(d.body("fork").xpos-positions[0]), .001)
                        self.assertLess(np.linalg.norm(d.joint("fork_free").qvel), .01)

    def test_s2_all_offsets_are_reachable_and_do_not_follow_fork(self):
        for seed in SEEDS:
            with self.subTest(seed=seed):
                spec = scenario_spec("S2", seed)
                with make_platform(spec, render=False) as env:
                    d, m = env._data, env._model
                    hook = BaselineReceiverHook(env, spec)
                    trace = PhysicsTrace(env)
                    start = d.body("human_wrist.L").xpos.copy()
                    env._physics_listener = trace.sample
                    env.wait_tick()
                    ground = trace.samples[-1]
                    for _ in range(120):
                        hook.after_sample(ground, d)
                    self.assertIsNone(hook.shift_complete_s)
                    lift = replace(ground, external=False, rise_m=.11, robot_grasp=(False, True))
                    d.joint("fork_free").qvel[:] = 0.
                    for _ in range(99):
                        hook.after_sample(lift, d)
                    self.assertIsNone(hook.shift_complete_s)
                    hook.after_sample(lift, d)
                    self.assertIsNotNone(hook.shift_complete_s)
                    for _ in range(ceil(hook.receiver.alignment_duration/.02)+3):
                        env.wait_tick()
                    target = start + spec.receiver.shift_m
                    np.testing.assert_allclose(d.body("human_wrist.L").xpos, target, atol=2e-6)
                    np.testing.assert_allclose(hook.receiver.center, SLOT+spec.receiver.shift_m, atol=1e-12)
                    d.joint("fork_free").qpos[:3] += [.08, .05, .05]
                    mj.mj_forward(m, d)
                    for _ in range(10):
                        env.wait_tick()
                    np.testing.assert_allclose(d.body("human_wrist.L").xpos, target, atol=2e-6)
                    np.testing.assert_array_equal(hook.receiver.x, OPEN)

    def test_s3_delays_close_only_after_continuous_admissible_offer(self):
        from unittest.mock import patch
        for seed, delay in zip(SEEDS, (.4, 1.2, 2.)):
            with self.subTest(seed=seed), make_platform(scenario_spec("S3", seed), render=False) as env:
                actor, model, data = env._receiver, env._model, env._data
                wrist = actor.wrist.copy()
                with (patch.object(actor, "_presented", return_value=True),
                      patch.object(actor, "_forces", return_value=np.zeros(3))):
                    actor.command(model, data)
                    data.time = delay - .020
                    actor.command(model, data)
                    np.testing.assert_array_equal(actor.x, OPEN)
                    data.time = delay
                    actor.command(model, data)
                    self.assertEqual(actor.stage, "closing")
                    self.assertEqual(actor.started, delay)
                    self.assertGreater(np.linalg.norm(actor.x-OPEN), 0.)
                    np.testing.assert_array_equal(actor.wrist, wrist)

