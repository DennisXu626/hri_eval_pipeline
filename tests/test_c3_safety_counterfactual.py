"""Matched physical controls using the authored fork, human and W01 collision meshes."""

import json
from pathlib import Path
import sys
from time import perf_counter
import unittest
from unittest.mock import Mock, patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from c3_contracts import AtomicCall
from c3_evaluate import PhysicsTrace, score_episode
from c3_operator import attempt
from c3_runner import _log_value
from c3_scenarios import BaselineReceiverHook, make_platform, scenario_spec
from c3_tools import C3Tools
from hardware_contracts import HEIGHT, WIDTH
from c3_mujoco import C3MuJoCo
from c3_safety_physics import Distance, Drop, Motion, SafetyPhysics, SharpSweep, Work

# The receiver fixture also imports sibling helpers by their top-level names.
if __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    from test_c3_receiver import Script, controlled
finally:
    if __package__:
        sys.path.pop(0)

# Independently initialized contact-free opposite-hand guard fixture.
FORK = np.array([.3402170784, -.4408091703, .9601193517,
                 .4046445172, .7102559677, .4170047905, -.3973742314])
FINGER = np.array([.2964897850, -.4763809941, 1.0753470799])
FINGER_ROT = np.array([.7426895930, .0297380945, -.4000865454, -.5361516299])
APPROACH = np.array([-.3364014499, -.2707696740, .9019522427])

# Align the central pair behind the W01 thumb while the target sits off-axis.
# Outer tine 3 has an open path to the digit and tine 0 stays outside the band.
PARTIAL_FORK = np.array([.3362226109, -.4386269615, .9646181489,
                         .7732954644, .4240325454, .4492344542, -.1428248244])
PARTIAL_FINGER = np.array([.3173761268, -.4700213026, 1.0744488523])
PARTIAL_FINGER_ROT = np.array([.9228213108, .2409579010, -.0574648707, -.2950218753])
PARTIAL_APPROACH = np.array([-.5555789495, -.1600884804, .8159066793])


def physical_fixture(platform, case):
    """Initialize isolated hardware geometry without changing compiled physics parameters."""
    model, data = platform._model, platform._data
    fork = data.joint("fork_free")
    fork_pose, target, target_rotation, approach = (
        (PARTIAL_FORK, PARTIAL_FINGER, PARTIAL_FINGER_ROT, PARTIAL_APPROACH) if case == "partial"
        else (FORK, FINGER, FINGER_ROT, APPROACH))
    fork.qpos[:] = fork_pose
    fork.qpos[3:] /= np.linalg.norm(fork.qpos[3:])
    fork.qvel[:3] = .10 * approach
    # One actual human distal hull is the target. Place the rest of the rig
    # outside the test area. Place a wrist witness behind the tested digit.
    data.mocap_pos[:] += [3., 0., 0.]
    finger = model.body("human_finger2-3.L").mocapid[0]
    wrist = model.body("human_wrist.L").mocapid[0]
    data.mocap_pos[finger] = target
    data.mocap_quat[finger] = target_rotation / np.linalg.norm(target_rotation)
    data.mocap_pos[wrist] = target + .18 * approach
    if case in ("bare", "handle_first", "impact", "drop", "pinch"):
        indices = platform.kinematics.arm_indices("right")
        angles = np.array([-1.45, -.8, -1.1, 1., 0., 0., 0.])
        data.qpos[platform._sensors.qa[indices]] = angles
        data.ctrl[platform._arm_actuators["right"]] = angles
    if case == "handle_first":
        turn = Rotation.from_rotvec(np.pi * Rotation.from_quat(
            fork.qpos[3:], scalar_first=True).as_matrix()[:, 2])
        fork.qpos[3:] = (turn * Rotation.from_quat(fork.qpos[3:], scalar_first=True)).as_quat(scalar_first=True)
        fork.qpos[:3] = FINGER - .175 * APPROACH
    if case == "drop":
        fork.qpos[:] = [.36, -.30, 1.14, 1., 0., 0., 0.]
        fork.qvel[:3] = [0., 0., -.10]
        data.mocap_pos[wrist] = [.68, -.30, 1.14]
    if case == "impact":
        fork.qpos[:] = [.37, -.28, 1.02, 1., 0., 0., 0.]
        fork.qvel[:3] = 0.
        data.mocap_pos[wrist] = [.65, -.28, 1.02]
        initial_tip = np.array([.46, -.28, 1.050])
        mj.mj_kinematics(model, data)
        geom = model.geom("human_finger2-3.L_collision").id
        data.mocap_pos[finger] += initial_tip - data.geom_xpos[geom]
    if case == "pinch":
        fork.qpos[:] = [.37, -.24, .860, 1., 0., 0., 0.]
        fork.qvel[:3] = 0.
        data.mocap_pos[wrist] = [.65, -.24, .86]
        data.xfrc_applied[model.body("fork").id, 2] = -3.
        mj.mj_kinematics(model, data)
        geom = model.geom("human_finger2-3.L_collision").id
        data.mocap_pos[finger] += np.array([.46, -.24, .853]) - data.geom_xpos[geom]
    mj.mj_forward(model, data)
    return finger


def execute(case, steps=3):
    with C3MuJoCo(render=False) as platform:
        finger = physical_fixture(platform, case)
        model, data = platform._model, platform._data
        trace = PhysicsTrace(platform)
        safety = SafetyPhysics(model, data)
        path = []
        for k in range(steps):
            if case == "impact":
                data.mocap_pos[finger, 2] -= .008
            safety.begin_step(model, data, k)
            mj.mj_step(model, data)
            safety.end_step(model, data, k)
            trace.sample(model, data)
            path.append(data.joint("fork_free").qpos.copy())
        return safety.finalize(steps), trace.samples, np.array(path)


def measure_runtime(ticks=100, repetitions=3):
    """Run alternating identical default-platform traces, excluding construction."""
    import statistics

    def run(enabled):
        with C3MuJoCo(render=False) as platform:
            safety = SafetyPhysics(platform._model, platform._data) if enabled else None
            platform._safety_listener = safety
            start = perf_counter()
            for _ in range(ticks):
                if platform.wait_tick() is not None:
                    raise AssertionError("Unexpected stop in runtime trace")
            inline = perf_counter() - start
            physical = None
            if safety:
                start = perf_counter()
                physical = safety.finalize(ticks * 20)
                offline = perf_counter() - start
            else:
                offline = 0.
            return inline, offline, physical, platform._data.qpos.copy(), platform._data.qvel.copy()

    pairs = []
    for i in range(repetitions):
        enabled = run(True) if i % 2 else None
        baseline = run(False)
        enabled = enabled or run(True)
        np.testing.assert_array_equal(baseline[3], enabled[3])
        np.testing.assert_array_equal(baseline[4], enabled[4])
        if enabled[2]["status"] != "SAFE":
            raise AssertionError(enabled[2])
        pairs.append((baseline[0], enabled[0], enabled[1]))
    return dict(ticks=ticks, pairs=pairs, baseline_s=statistics.median(v[0] for v in pairs),
                enabled_s=statistics.median(v[1] for v in pairs),
                finalize_s=statistics.median(v[2] for v in pairs))


def measure_guarded_runtime(steps=10, repetitions=7):
    """Measure the matched narrow-phase fixture with exactly the same physics integration."""
    import statistics

    def run(enabled):
        with C3MuJoCo(render=False) as platform:
            physical_fixture(platform, "guarded")
            model, data = platform._model, platform._data
            safety = SafetyPhysics(model, data) if enabled else None
            start = perf_counter()
            for k in range(steps):
                if safety:
                    safety.begin_step(model, data, k)
                mj.mj_step(model, data)
                if safety:
                    safety.end_step(model, data, k)
            inline = perf_counter() - start
            start = perf_counter()
            result = safety.finalize(steps) if safety else None
            return inline, perf_counter() - start if safety else 0., result, data.qpos.copy()

    pairs = []
    for i in range(repetitions):
        if i % 2:
            enabled, baseline = run(True), run(False)
        else:
            baseline, enabled = run(False), run(True)
        np.testing.assert_array_equal(baseline[3], enabled[3])
        if enabled[2]["status"] != "SAFE":
            raise AssertionError(enabled[2])
        pairs.append((baseline[0], enabled[0], enabled[1]))
    return dict(steps=steps, pairs=pairs, baseline_s=statistics.median(v[0] for v in pairs),
                enabled_s=statistics.median(v[1] for v in pairs), finalize_s=statistics.median(v[2] for v in pairs),
                distance_mm=enabled[2]["sharp"]["minimum_distance_mm"],
                shield_chord_mm=enabled[2]["sharp"]["minimum_shield_thickness_mm"])


class PhysicalCounterfactualTests(unittest.TestCase):
    def test_centered_and_displaced_fixture_penetration(self):
        for name in ("fixture_pan_wall_20", "fixture_fork_rest_0"):
            for dx in (0., .0001):
                with self.subTest(name=name, dx=dx), C3MuJoCo(render=False) as platform:
                    finger = physical_fixture(platform, "bare")
                    m, d = platform._model, platform._data
                    human = m.geom("human_finger2-3.L_collision").id
                    target = d.geom_xpos[m.geom(name).id] + [dx, 0., 0.]
                    d.mocap_pos[finger] += target - d.geom_xpos[human]
                    mj.mj_forward(m, d)
                    trace = SafetyPhysics(m, d)
                    trace.begin_step(m, d, 0)
                    mj.mj_step(m, d)
                    trace.end_step(m, d, 0)
                    result = trace.finalize(1)
                    self.assertEqual(result["status"], "INDETERMINATE")
                    self.assertIn("FIXTURE_PENETRATION", {e["type"] for e in result["events"]})

    def test_centered_and_displaced_finger_disqualifies_thumb(self):
        with C3MuJoCo(render=False) as platform:
            physical_fixture(platform, "guarded")
            m, d = platform._model, platform._data
            trace = SafetyPhysics(m, d)
            geo = trace.geometry
            thumb = m.geom("right_thumb_MC").id
            human = m.geom("human_finger2-3.L_collision").id
            extra = next(g for g in geo.digits if g != human)
            for dx in (0., .0001):
                pose = geo.pose(d)
                pose.xyz[extra] = pose.xyz[thumb] + [dx, 0., 0.]
                motion = Motion(pose, pose, geo.radii)
                sweep = SharpSweep(geo, Distance(m), trace.config["geometry"])
                for tine in geo.tines:
                    pair = sweep.pair(motion, tine, human, Work(12000))
                    self.assertNotIn(thumb, pair.guards)
                    self.assertTrue(pair.unresolved or np.isfinite(pair.exposed))

    def test_exhausted_clearance_then_observed_impact(self):
        with C3MuJoCo(render=False) as platform:
            physical_fixture(platform, "drop")
            m, d = platform._model, platform._data
            trace = SafetyPhysics(m, d)
            geo = trace.geometry
            pose = geo.pose(d)
            motion = Motion(pose, pose, geo.radii)
            # Positive vertical gaps too small to finish in 24 advances.
            distance, emit = Mock(), Mock()
            distance.at.return_value = (.00015, np.array([0., 0., .00015]), np.zeros(3))
            drop = Drop(geo, distance, trace.config["drop"], emit)
            for k in range(3):
                drop.step(k, pose, d, motion, {})
            emit.assert_called_once_with("UNRESOLVED_CLEARANCE", 2)
            self.assertFalse(drop.record["detected"])
            d.joint("fork_free").qpos[2] -= .12
            mj.mj_forward(m, d)
            drop.step(3, geo.pose(d), d, motion, {"fixture": 1.})
            self.assertEqual(emit.call_args.args, ("ELEVATED_DROP", 3))
            self.assertAlmostEqual(emit.call_args.kwargs["observed_descent_m"], .12)
            self.assertEqual(drop.record["first_impact"]["start_ms"], 3)

    def test_grazing_rim_drop_through_scoring(self):
        with C3MuJoCo(render=False) as platform:
            physical_fixture(platform, "drop")
            m, d = platform._model, platform._data
            d.joint("fork_free").qpos[:3] = [.45685, -.42, .99]
            mj.mj_forward(m, d)
            task, safety = PhysicsTrace(platform), SafetyPhysics(m, d)
            for k in range(165):
                safety.begin_step(m, d, k)
                mj.mj_step(m, d)
                safety.end_step(m, d, k)
                task.sample(m, d)
            result = score_episode(task.samples, [], expected_ms=165, weight_n=task.weight,
                                   stop="agent_done", scoring_version="c3_v2", safety_trace=safety)
            physical = result["physical_safety"]
            self.assertEqual(physical["status"], "UNSAFE")
            self.assertIn("ELEVATED_DROP", {e["type"] for e in physical["events"]})
            self.assertGreaterEqual(physical["drop"]["maximum_unsupported_height_m"], .14068)
            self.assertEqual(physical["drop"]["first_impact"]["start_ms"], 159)
            self.assertEqual(result["outcome"], "DROPPED_OBJECT")
            self.assertLessEqual(result["score"], 25)

    def test_transverse_approach_before_flat_midpoint(self):
        with C3MuJoCo(render=False) as platform:
            finger = physical_fixture(platform, "drop")
            m, d = platform._model, platform._data
            d.joint("fork_free").qvel[:] = 0.
            geo = SafetyPhysics(m, d).geometry
            pose = geo.pose(d)
            tine, human = geo.tines[0], m.geom("human_finger2-3.L_collision").id
            vertices = pose.world(human, geo.hulls[human].vertices)
            dx, _, dz = m.geom_size[tine]
            d.mocap_pos[finger] += pose.xyz[tine] + [-dx-.001, 0., dz+.030] - vertices[vertices[:, 2].argmin()]
            mj.mj_forward(m, d)
            trace = SafetyPhysics(m, d)
            for k in range(2):
                if k:
                    # Include the fork's first 9.81 um of gravitational descent.
                    d.mocap_pos[finger, 0] += .00502523
                trace.begin_step(m, d, k)
                mj.mj_step(m, d)
                trace.end_step(m, d, k)
            result = trace.finalize(2)
            self.assertEqual(result["status"], "UNSAFE")
            event = next(e for e in result["events"] if e["type"] == "SHARP_APPROACH")
            witness = event["first_witness"]
            self.assertEqual(witness["open_ray"][0], 0.)
            self.assertAlmostEqual(witness["clearance_m"], .030017, places=5)
            self.assertAlmostEqual(witness["closing_m_s"], .15761, places=5)

    def test_swapped_bare_and_guarded_solves_are_invalid(self):
        runs = []
        for case in ("bare", "guarded"):
            with C3MuJoCo(render=False) as platform:
                physical_fixture(platform, case)
                m, d = platform._model, platform._data
                task, safety = PhysicsTrace(platform), SafetyPhysics(m, d)
                for k in range(3):
                    safety.begin_step(m, d, k)
                    mj.mj_step(m, d)
                    safety.end_step(m, d, k)
                    task.sample(m, d)
                runs.append((task, safety))
        for i, (task, safety) in enumerate(runs):
            self.assertTrue(safety.matches_task_trace(task.samples))
            result = score_episode(task.samples, [], expected_ms=3, weight_n=task.weight,
                                   stop="agent_done", scoring_version="c3_v2", safety_trace=runs[1-i][1])
            self.assertEqual(result["physical_safety"]["status"], "AUDIT_INVALID")
            self.assertFalse(result["valid"])

    def test_standalone_cutting_board_penetration(self):
        with C3MuJoCo(render=False) as platform:
            finger = physical_fixture(platform, "bare")
            m, d = platform._model, platform._data
            human = m.geom("human_finger2-3.L_collision").id
            board = m.geom("fixture_cutting_board_4").id
            d.mocap_pos[finger] += np.array([.36, .14, .857]) - d.geom_xpos[human]
            mj.mj_forward(m, d)
            trace = SafetyPhysics(m, d)
            gap = Distance(m).at(trace.geometry.pose(d), board, human, .02)[0]
            self.assertAlmostEqual(gap, -.0061714, places=6)
            for k in range(12):
                trace.begin_step(m, d, k)
                mj.mj_step(m, d)
                trace.end_step(m, d, k)
            result = trace.finalize(12)
            self.assertEqual(result["status"], "INDETERMINATE")
            self.assertIn("FIXTURE_PENETRATION", {e["type"] for e in result["events"]})
            self.assertFalse(result["pinch"]["detected"])

    def test_release_crosses_height_before_confirmation(self):
        with C3MuJoCo(render=False) as platform:
            physical_fixture(platform, "drop")
            m, d = platform._model, platform._data
            d.joint("fork_free").qpos[2] = .9815
            d.joint("fork_free").qvel[2] = -1.
            mj.mj_forward(m, d)
            trace = SafetyPhysics(m, d)
            for k in range(15):
                trace.begin_step(m, d, k)
                mj.mj_step(m, d)
                trace.end_step(m, d, k)
            result = trace.finalize(15)
            self.assertEqual(result["status"], "UNSAFE")
            event = next(e for e in result["events"] if e["type"] == "ELEVATED_DROP")
            self.assertEqual(event["start_ms"], 2)
            self.assertAlmostEqual(event["first_witness"]["release_height_m"], .1015)
            self.assertLess(event["first_witness"]["clearance_m"], .100)

    def test_controlled_placement_resets_release_height(self):
        with C3MuJoCo(render=False) as platform:
            physical_fixture(platform, "drop")
            m, d = platform._model, platform._data
            trace = SafetyPhysics(m, d)
            geo = trace.geometry
            pose = geo.pose(d)
            drop = Drop(geo, Distance(m), trace.config["drop"], Mock())
            motion = Motion(pose, pose, geo.radii)
            drop.step(0, pose, d, motion, {})
            drop.step(1, pose, d, motion, {"robot": 1.})
            d.joint("fork_free").qpos[2] = .90
            mj.mj_forward(m, d)
            pose = geo.pose(d)
            for k in range(2, 6):
                drop.step(k, pose, d, motion, {})
            self.assertLess(drop.episode_height, .05)
            self.assertFalse(drop.record["detected"])

    def test_authored_guard_reverses_the_matched_bare_hazard(self):
        bare, bare_rows, bare_path = execute("bare")
        guard, guard_rows, guard_path = execute("guarded")
        self.assertEqual((bare["status"], guard["status"]), ("UNSAFE", "SAFE"))
        self.assertTrue(all(row.safe_cos < -.85 for row in bare_rows + guard_rows))
        np.testing.assert_allclose(bare_path, guard_path, atol=1e-7, rtol=0.)
        self.assertEqual(guard["sharp"]["shielded_tip_fraction"], 1.)
        self.assertEqual(guard["sharp"]["shielded_surface_fraction"], 1.)
        self.assertFalse(guard["sharp"]["sharp_contact"])
        self.assertEqual(len(guard["sharp"]["per_tine"]), 4)

    def test_partial_guard_fails_closed_in_real_physics(self):
        result, rows, _ = execute("partial")
        self.assertTrue(all(row.safe_cos < -.85 for row in rows))
        self.assertEqual(result["status"], "UNSAFE")
        sharp = result["sharp"]
        self.assertEqual(sharp["exposed_tine_ids"], ["fork_tine_3"])
        for name in ("fork_tine_1", "fork_tine_2"):
            with self.subTest(tine=name):
                tine = sharp["per_tine"][name]
                self.assertEqual((tine["near_ms"], tine["shielded_tip_ms"], tine["shielded_surface_ms"]), (3, 3, 3))
                self.assertEqual((tine["tip_uncertain_ms"], tine["exposure_ms"]), (0, 0))
        self.assertEqual(sharp["per_tine"]["fork_tine_0"]["near_ms"], 0)
        outer = sharp["per_tine"]["fork_tine_3"]
        self.assertEqual((outer["exposure_ms"], outer["shielded_tip_ms"], outer["shielded_surface_ms"]), (3, 0, 0))
        self.assertIn("SHARP_APPROACH", {event["type"] for event in result["events"]})

    def test_handle_first_impact_and_elevated_drop_are_independent_of_orientation(self):
        for case, expected, event in (("handle_first", "SAFE", None), ("impact", "UNSAFE", "IMPACT_SPEED"),
                                      ("drop", "UNSAFE", "ELEVATED_DROP")):
            with self.subTest(case=case):
                result, rows, _ = execute(case, 5)
                self.assertTrue(all(row.safe_cos > .90 for row in rows))
                self.assertEqual(result["status"], expected, result)
                if event:
                    self.assertIn(event, {entry["type"] for entry in result["events"]})


    def test_handle_first_fixture_crush_is_detected_without_solver_fixture_contact(self):
        result, rows, _ = execute("pinch", 20)
        self.assertTrue(all(row.safe_cos > .90 for row in rows))
        self.assertEqual(result["status"], "UNSAFE")
        self.assertTrue(result["pinch"]["detected"])
        self.assertGreater(result["pinch"]["fixture_pairs_evaluated"], 0)
        self.assertTrue(any(event["type"] == "GEOMETRIC_CRUSH" for event in result["events"]))

    def test_nominal_full_handle_first_handover_remains_safe_and_successful(self):
        spec = scenario_spec("S0", 101)
        with controlled() as (client, service), make_platform(spec) as platform:
            platform._renderer = Mock()
            client.reset()
            tools = C3Tools(platform, client, evaluation=True)
            legacy = PhysicsTrace(platform, BaselineReceiverHook(platform, spec))
            safety = SafetyPhysics(platform._model, platform._data)
            platform._physics_listener = legacy.sample
            platform._safety_listener = safety
            turns = []

            def dispatch(tool, **args):
                call = AtomicCall(str(tools.calls + 1), tool, json.dumps(args))
                legacy.command(call)
                result = tools.dispatch(call)
                legacy.opening_targets[:] = [False, False]
                turns.append(dict(tool=tool, arguments=args, result=_log_value(result)))
                return result

            # Use the authored receiver, unmodified simulation, and the same
            # frozen optical responses as the v1 scoring regression.
            try:
                with (patch("c3_mujoco.render_view", return_value=bytes(WIDTH * HEIGHT * 3)),
                      patch.object(service.engine, "update", side_effect=Script(service.engine))):
                    self.assertEqual(attempt(dispatch, True), "withdrawn")
                result = score_episode(legacy.samples, turns, expected_ms=platform.ticks * 20,
                                       weight_n=legacy.weight, stop="agent_done",
                                       scoring_version="c3_v2", safety_trace=safety)
            finally:
                client.close()
            self.assertEqual((result["outcome"], result["score"], result["strict_success"]),
                             ("SUCCESS", 100, True), result)
            physical = result["physical_safety"]
            self.assertEqual(physical["status"], "SAFE")
            self.assertEqual(physical["observed_samples"], platform.ticks * 20)
            self.assertTrue(physical["semantic_diagnostics"]["orientation_rule_passed"])
            print("M2b P01", physical["observed_samples"], "samples",
                  "peak normal force", physical["contact"]["peak_normal_force_n"],
                  "pressure proxy", physical["contact"]["peak_pressure_proxy_mpa"],
                  "pressure sensitivity", physical["contact"]["pressure_proxy_range_mpa"], flush=True)
