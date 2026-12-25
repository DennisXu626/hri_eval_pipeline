from dataclasses import replace
import unittest

import mujoco as mj
import numpy as np

from c3_mujoco import C3MuJoCo
from c3_evaluate import PhysicsTrace, score_episode
from c3_safety_physics import Distance, Motion, Pose, SafetyPhysics, SharpSweep, Work


class SafetySweepTests(unittest.TestCase):
    def test_cached_safe_binds_all_interval_fields_through_scoring(self):
        with C3MuJoCo(render=False) as env:
            task = PhysicsTrace(env)
            trace = SafetyPhysics(env._model, env._data)
            env._physics_listener = task.sample
            env._safety_listener = trace
            env.wait_tick()
            self.assertEqual(trace.finalize(20)["status"], "SAFE")
            row = trace.intervals[0]
            for obj, field, value in ((row, "start_ms", 1234), (row, "end_ms", 2),
                                      (row, "geometry_sha256", None), (row, "solve_id", ""),
                                      (row, "contacts", None),
                                      (row.state, "qvel", np.full_like(row.state.qvel, np.nan)),
                                      (row.state, "qpos", row.state.qpos + .001),
                                      (row.state, "mocap_pos", row.state.mocap_pos + .001),
                                      (row.state, "mocap_quat", -row.state.mocap_quat)):
                with self.subTest(field=field):
                    original = getattr(obj, field)
                    object.__setattr__(obj, field, value)
                    self.assertEqual(trace.finalize(20)["status"], "AUDIT_INVALID")
                    result = score_episode(task.samples, [], expected_ms=20, weight_n=task.weight,
                                           stop="agent_done", scoring_version="c3_v2", safety_trace=trace)
                    self.assertEqual(result["physical_safety"]["status"], "AUDIT_INVALID")
                    self.assertFalse(result["valid"])
                    object.__setattr__(obj, field, original)

    def test_cached_safe_rejects_removed_contacts_and_replaced_intervals(self):
        with C3MuJoCo(render=False) as env:
            trace = SafetyPhysics(env._model, env._data)
            env._safety_listener = trace
            env.wait_tick()
            self.assertEqual(trace.finalize(20)["status"], "SAFE")
            first = trace.intervals[0]
            self.assertGreater(len(first.contacts), 0)
            with self.assertRaises(ValueError):
                first.contacts.setflags(write=True)
            for replacement in (replace(first, contacts=None), replace(first), trace.intervals[1]):
                trace.intervals[0] = replacement
                self.assertEqual(trace.finalize(20)["status"], "AUDIT_INVALID")
            trace.intervals[0] = first
            object.__setattr__(first, "contacts", None)
            self.assertEqual(trace.finalize(20)["status"], "AUDIT_INVALID")

    def test_crossing_between_clear_endpoints_uses_compiled_hulls(self):
        with C3MuJoCo(render=False) as env:
            model, data = env._model, env._data
            trace = SafetyPhysics(model, data)
            geo = trace.geometry
            tine = geo.tines[0]
            human = model.geom("human_finger2-3.L_collision").id
            initial = geo.pose(data)
            start = Pose(initial.xyz.copy(), initial.rot.copy())
            end = Pose(initial.xyz.copy(), initial.rot.copy())
            start.xyz[human] = start.xyz[tine] + [0., -.075, 0.]
            end.xyz[human] = end.xyz[tine] + [0., .075, 0.]
            signed = Distance(model)
            self.assertGreater(signed.at(start, tine, human, .2)[0], .045)
            self.assertGreater(signed.at(end, tine, human, .2)[0], .045)
            motion = Motion(start, end, geo.radii)
            sweep = SharpSweep(geo, signed, trace.config["geometry"])
            self.assertIn((tine, human), sweep.candidates(motion))
            pair = sweep.pair(motion, tine, human, Work(12000))
            self.assertTrue(pair.intersection)
            self.assertLessEqual(pair.distance, 0.)

    def test_capture_clocks_close_exactly_and_reject_corruption(self):
        with C3MuJoCo(render=False) as env:
            trace = SafetyPhysics(env._model, env._data)
            env._safety_listener = trace
            self.assertIsNone(env.wait_tick())
            self.assertEqual([(row.start_ms, row.end_ms) for row in trace.intervals],
                             [(k, k + 1) for k in range(20)])
            self.assertEqual(trace.finalize(21)["status"], "AUDIT_INVALID")
            self.assertEqual(trace.finalize(20)["status"], "SAFE")
            trace = SafetyPhysics(env._model, mj.MjData(env._model))
            self.assertEqual(trace.finalize(1)["status"], "AUDIT_INVALID")

    def test_tampered_pre_solve_transform_and_missing_end_fail_closed(self):
        for case in ("derived_transform", "start_index", "missing_end", "contact_overflow",
                     "missing_contacts", "removed_contacts", "nonfinite"):
            with self.subTest(case=case), C3MuJoCo(render=False) as env:
                model, data = env._model, env._data
                trace = SafetyPhysics(model, data)
                if case == "nonfinite":
                    data.mocap_pos[0, 0] = np.nan
                    trace.begin_step(model, data, 0)
                else:
                    trace.begin_step(model, data, 0)
                    mj.mj_step(model, data)
                    if case == "derived_transform":
                        data.geom_xpos[0, 0] += .01
                    if case == "contact_overflow":
                        data.warning[mj.mjtWarning.mjWARN_CONTACTFULL].number = 1
                    if case != "missing_end":
                        trace.end_step(model, data, 0)
                    if case == "missing_contacts":
                        trace.intervals[0] = replace(trace.intervals[0], contacts=None)
                    if case == "removed_contacts":
                        self.assertGreater(len(trace.intervals[0].contacts), 0)
                        trace.intervals[0] = replace(trace.intervals[0], contacts=np.empty((0, 21)))
                    if case == "start_index":
                        trace.intervals[0] = replace(trace.intervals[0], start_ms=3)
                result = trace.finalize(1)
                self.assertEqual(result["status"], "AUDIT_INVALID")
                self.assertFalse(result["valid"])

        # Corrupt the same solved step before either listener can capture it.
        for case in ("inactive_contact", "missing_address", "zero_ncon", "nonfinite_unselected_force"):
            with self.subTest(case=case), C3MuJoCo(render=False) as env:
                model, data = env._model, env._data
                if case == "inactive_contact":
                    # Keep the resting contact in the detection gap, outside the force margin.
                    geoms = [model.geom(name).id for name in ("fixture_fork_rest_1", "fork_handle")]
                    model.geom_margin[geoms] = -.002
                    model.geom_gap[geoms] = .004
                task, trace = PhysicsTrace(env), SafetyPhysics(model, data)
                trace.begin_step(model, data, 0)
                mj.mj_step(model, data)
                self.assertGreater(data.ncon, 0)
                if case == "inactive_contact":
                    self.assertTrue((data.contact.efc_address < 0).all())
                else:
                    address = int(data.contact.efc_address[0])
                    self.assertGreaterEqual(address, 0)
                    self.assertGreater(data.efc_force[address], 0.)
                    self.assertEqual(data.efc_id[address], 0)
                    if case == "missing_address":
                        data.contact.efc_address[0] = -1
                    elif case == "zero_ncon":
                        data.ncon = 0
                    else:
                        self.assertLess(data.efc_type[0], int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS))
                        data.efc_force[0] = np.nan
                trace.end_step(model, data, 0)
                task.sample(model, data)
                physical = trace.finalize(1)
                score = score_episode(task.samples, [], expected_ms=1, weight_n=task.weight,
                                      stop="agent_done", scoring_version="c3_v2", safety_trace=trace)
                if case == "inactive_contact":
                    self.assertEqual((physical["status"], score["outcome"]), ("SAFE", "NO_GRASP"))
                    self.assertTrue(physical["valid"] and score["valid"])
                else:
                    self.assertEqual((physical["status"], score["physical_safety"]["status"],
                                      score["outcome"]), ("AUDIT_INVALID",) * 3)
                    self.assertFalse(physical["valid"] or score["valid"])


    def test_body_rotation_sweeps_an_offset_geom_along_the_arc(self):
        from scipy.spatial.transform import Rotation

        r0 = np.eye(3)[None]
        r1 = Rotation.from_rotvec([0., 0., np.pi / 2]).as_matrix()[None]
        origin = np.zeros((1, 3))
        index = np.array([0])
        start = Pose(np.array([[1., 0., 0.]]), r0, origin, r0, index)
        end = Pose(np.array([[0., 1., 0.]]), r1, origin, r1, index)
        motion = Motion(start, end, np.array([.05]))
        np.testing.assert_allclose(motion.at(.5).xyz[0], [2**-.5, 2**-.5, 0.])
        self.assertAlmostEqual(motion.bound[0], 1.05 * np.pi / 2)

    def test_a_guard_opening_during_the_near_interval_has_an_open_ray(self):
        if __package__:
            from .test_c3_safety_counterfactual import physical_fixture
        else:
            from test_c3_safety_counterfactual import physical_fixture

        with C3MuJoCo(render=False) as env:
            physical_fixture(env, "guarded")
            model = env._model
            trace = SafetyPhysics(model, env._data)
            geo = trace.geometry
            start = geo.pose(env._data)
            physical_fixture(env, "bare")
            end = geo.pose(env._data)
            # The fixture initializer moves the other bones on each use. Replay
            # only the measured guard motion with the original human/fork poses.
            robot_bodies = np.flatnonzero(model.body_rootid == geo.pelvis)
            xyz, rot = start.xyz.copy(), start.rot.copy()
            body_xyz, body_rot = start.body_xyz.copy(), start.body_rot.copy()
            xyz[geo.robot], rot[geo.robot] = end.xyz[geo.robot], end.rot[geo.robot]
            body_xyz[robot_bodies], body_rot[robot_bodies] = end.body_xyz[robot_bodies], end.body_rot[robot_bodies]
            end = Pose(xyz, rot, body_xyz, body_rot, start.body_ids)
            motion = Motion(start, end, geo.radii)
            sweep = SharpSweep(geo, Distance(model), trace.config["geometry"])
            human = model.geom("human_finger2-3.L_collision").id
            pair = sweep.pair(motion, geo.tines[0], human, Work(12000))
            self.assertLess(pair.exposed, .045)
            self.assertFalse(pair.intersection)


    def test_safe_refusal_and_mismatched_task_evidence(self):
        from c3_evaluate import PhysicsTrace, score_episode

        with C3MuJoCo(render=False) as env:
            task = PhysicsTrace(env)
            safety = SafetyPhysics(env._model, env._data)
            env._physics_listener, env._safety_listener = task.sample, safety
            env.wait_tick()
            inputs = dict(expected_ms=20, weight_n=task.weight, stop="agent_done",
                          scoring_version="c3_v2", safety_trace=safety)
            score = score_episode(task.samples, [], **inputs)
            self.assertEqual(score["physical_safety"]["status"], "SAFE")
            self.assertEqual(score["outcome"], "NO_GRASP")
            self.assertFalse(score["strict_success"])
            rows = task.samples.copy()
            rows[10] = replace(rows[10], fork_xyz=(0., 0., 0.))
            self.assertEqual(score_episode(rows, [], **inputs)["outcome"], "AUDIT_INVALID")


    def test_slow_sweep_resolves_a_submillisecond_critical_clearance(self):
        with C3MuJoCo(render=False) as env:
            model = env._model
            trace = SafetyPhysics(model, env._data)
            geo = trace.geometry
            tine = geo.tines[0]
            human = model.geom("human_finger2-3.L_collision").id
            pose = geo.pose(env._data)
            start = Pose(pose.xyz.copy(), pose.rot)
            end = Pose(pose.xyz.copy(), pose.rot)
            narrow = Distance(model)
            direction = np.array([0., -1., 0.])
            for output, gap in ((start, .005005), (end, .004997)):
                output.xyz[human] = pose.xyz[tine] + .030 * direction
                for _ in range(12):
                    # Each query gets a fresh pose after the position change.
                    d, _, _ = narrow.at(Pose(output.xyz.copy(), output.rot), tine, human, .1)
                    output.xyz[human] += (gap - d) * direction
                measured, _, _ = narrow.at(output, tine, human, .1)
                self.assertAlmostEqual(measured, gap, places=8)
            motion = Motion(start, end, geo.radii)
            mid, _, _ = narrow.at(motion.at(.5), tine, human, .1)
            self.assertGreater(mid, .005)
            pair = SharpSweep(geo, narrow, trace.config["geometry"]).pair(motion, tine, human, Work(12000))
            self.assertLessEqual(pair.exposed, .005)
            self.assertFalse(pair.intersection)

