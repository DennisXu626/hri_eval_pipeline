from dataclasses import replace
import tomllib
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np

from c3_biomech import (DISTAL, DT, PROFILE, ArmFrame, Biomechanics, MuscleDynamics, Projection,
                        Registration, Wrench, _contact_evidence, asset_directory, projection_model)
from c3_evaluate import PhysicsTrace
from c3_mujoco import C3MuJoCo


PROFILE_DATA = tomllib.loads(PROFILE.read_text(encoding="utf-8"))
CONTROL_ARM = """
<mujoco>
  <compiler angle="radian"/>
  <option timestep=".001"><flag contact="disable"/></option>
  <worldbody>
    <site name="origin" pos="-.2 0 .15"/>
    <body name="hand">
      <joint name="elbow" axis="0 1 0" range="-1.4 1.4" damping=".02" armature=".01"/>
      <geom pos=".2 0 0" size=".05" mass="1"/>
      <site name="insertion" pos=".26 0 0"/>
    </body>
  </worldbody>
  <tendon><spatial name="flexor"><site site="origin"/><site site="insertion"/></spatial></tendon>
  <actuator><muscle name="flexor" tendon="flexor" lengthrange=".29 .60" force="100"/></actuator>
</mujoco>
"""


def feasible_projection_fixture():
    # Give the analytic one-DOF elbow the landmarks and skin needed by Projection.
    fingers = ["""<body name="firstmc" pos=".03 .045 0">
      <body name="proximal_thumb" pos=".025 0 0"><body name="distal_thumb" pos=".02 0 0">
        <geom name="distal_thumb_skin_r" type="capsule" fromto=".002 0 0 .018 0 0" size=".004" group="1" mass="0"/>
      </body></body></body>"""]
    for digit, metacarpal, offset in ((2, "secondmc", .025), (3, "thirdmc", .005),
                                       (4, "fourthmc", -.015), (5, "fifthmc", -.035)):
        fingers.append(f"""<body name="{metacarpal}"><body name="{digit}proxph" pos=".08 {offset} 0">
          <body name="{digit}midph" pos=".025 0 0"><body name="{digit}distph" pos=".02 0 0">
            <geom name="{digit}distph_skin_r" type="capsule" fromto=".002 0 0 .018 0 0" size=".004" group="1" mass="0"/>
          </body></body></body></body>""")
    model = mj.MjModel.from_xml_string(f"""<mujoco>
      <compiler angle="radian"/><option timestep=".001"><flag contact="disable"/></option>
      <worldbody><site name="origin" pos=".1 .2 .15"/>
        <body name="pelvis"><body name="humerus_r" pos="0 .2 0">
          <body name="ulna_r" pos=".3 0 0">
            <joint name="elbow" axis="0 1 0" range="-1.4 1.4" damping=".02" armature=".01"/>
            <geom pos=".2 0 0" size=".05" mass="1"/><site name="insertion" pos=".26 0 0"/>
            <body name="radius_r"/><body name="proximal_row" pos=".3 0 0">
              <body name="capitate">{''.join(fingers)}</body>
            </body>
          </body>
        </body></body>
      </worldbody>
      <tendon><spatial name="flexor"><site site="origin"/><site site="insertion"/></spatial></tendon>
      <actuator><muscle name="flexor" tendon="flexor" lengthrange=".29 .60" force="100"/></actuator>
    </mujoco>""")
    projection = Projection(model, PROFILE_DATA)
    native = mj.MjData(model)
    native.act[:] = .3
    mj.mj_forward(model, native)
    landmarks = projection.landmarks()
    registration = Registration(landmarks[0], projection.basis, landmarks[0], projection.basis)
    source = registration.point(native.xpos[projection.segment_body])
    arm = SimpleNamespace(human=SimpleNamespace(head={
        "wrist.L": source[4], "finger2-1.L": source[8],
        "finger3-1.L": source[11], "finger5-1.L": source[17],
    }))
    offsets = registration.point(landmarks[8:]) - source[DISTAL]
    tip = projection.tip_geom[1]
    point = registration.point(native.geom_xpos[tip] + [0., model.geom_size[tip, 0], 0.])
    # Balance the native gravity and muscle torque at the reference pose. The
    # nonzero force runs along the hinge axis and contributes no elbow moment.
    moment = (native.qfrc_bias - native.qfrc_passive - native.qfrc_actuator)[0]
    load = Wrench(10, point - source[10], point, registration.polar(np.array([0., 2., 0.])),
                  registration.axial(np.array([0., moment, 0.])))
    frames = [ArmFrame(ms, source, np.broadcast_to(np.eye(3), (len(source), 3, 3)),
                       projection.basis, (load,)) for ms in range(1, 7)]
    return projection, frames, arm, offsets


class DynamicsTests(unittest.TestCase):
    def setUp(self):
        self.model = mj.MjModel.from_xml_string(CONTROL_ARM)
        self.dynamics = MuscleDynamics(self.model, PROFILE_DATA["projection"])
        self.zero = np.zeros(self.model.nv)
        self.q, self.tangent = self.dynamics.coordinates.expand(self.zero)
        self.dynamics.prepare(self.q, self.zero)

    def test_static_unloaded_downward_force_and_fixed_posture_load_scaling(self):
        func = self.dynamics.required
        unloaded, gravity = func(self.zero, self.zero, self.tangent)
        np.testing.assert_allclose(gravity, [-1.962], atol=1e-12)
        np.testing.assert_array_equal(unloaded, gravity)
        hand = self.model.body("hand").id
        point = np.array([.30, 0., 0.])
        loads = [(hand, point, np.array([0., 0., -10.]), np.zeros(3))]
        external = self.dynamics.generalized_external(loads)
        np.testing.assert_allclose(external, [3.], atol=1e-12)
        loaded, reference = func(self.zero, external, self.tangent)
        np.testing.assert_array_equal(reference, unloaded)
        np.testing.assert_allclose(loaded, unloaded - 3., atol=1e-12)
        doubled = self.dynamics.generalized_external([(hand, point, loads[0][2]*2., np.zeros(3))])
        np.testing.assert_allclose(func(self.zero, doubled, self.tangent)[0], unloaded - 6., atol=1e-12)
        np.testing.assert_array_equal(self.dynamics.data.qfrc_applied, self.zero)

    def test_pure_torque_maps_with_no_lever_arm_and_no_applied_state_mutation(self):
        hand = self.model.body("hand").id
        torque = np.array([0., -1.7, 0.])
        for point in (np.array([.30, 0., 0.]), np.array([.60, -.4, .1])):
            load = (hand, point, np.zeros(3), torque)
            np.testing.assert_allclose(self.dynamics.generalized_external([load]), [-1.7], atol=1e-12)
        np.testing.assert_array_equal(self.dynamics.data.xfrc_applied, 0.)

    def test_forward_generated_muscle_trajectory_replays_native_inverse_requirements(self):
        forward = mj.MjData(self.model)
        forward.act[:] = .3
        residual = []
        prior = None
        history = []
        for i in range(40):
            forward.ctrl[:] = .30 + .1 * np.sin(i * .08)
            mj.mj_forward(self.model, forward)
            self.dynamics.prepare(forward.qpos, forward.qvel)
            required, unloaded = self.dynamics.required(forward.qacc, self.zero, self.tangent)
            np.testing.assert_allclose(required, forward.qfrc_actuator, atol=1e-10)
            transmission, bias, gain = self.dynamics.muscle_terms(self.tangent)
            np.testing.assert_allclose(transmission @ (bias + gain * forward.act), unloaded, atol=1e-10)
            activation, tension, error, success = self.dynamics.recruit(required, transmission, bias, gain, prior)
            self.assertTrue(success)
            self.assertTrue(np.all(activation >= 0.) and np.all(activation <= 1.))
            self.assertTrue(np.all(tension >= 0.))
            lower, upper = self.dynamics.activation_bounds(prior)
            self.assertTrue(np.all(activation >= lower-1e-12) and np.all(activation <= upper+1e-12))
            prior = activation
            residual.extend(error)
            history.extend(required)
            mj.mj_step(self.model, forward)
        self.assertLess(np.linalg.norm(residual) / np.linalg.norm(history), .10)

    def test_millisecond_contact_onsets_and_impulses_survive_ik_decimation(self):
        with C3MuJoCo(render=False) as env:
            trace = PhysicsTrace(env, biomechanics=True)
            env._physics_listener = trace.sample
            env.wait_tick()
            captured = trace._biomech_trace
            frame = captured.rows[1]
            point = frame.position[4]
            load = Wrench(4, np.zeros(3), point, np.array([0., 0., -10.]), np.zeros(3))
            captured.rows[1] = replace(frame, contacts=(load,))
            evidence = Biomechanics("anatomical_proxy").evaluate(captured, 20)
            self.assertEqual(evidence["contact_onset_ms"], 2)
            np.testing.assert_allclose(evidence["resultant_impulse_ns"], [0., 0., -.01])
            zeroed = [replace(row, contacts=()) for row in captured.rows]
            control = _contact_evidence(zeroed)
            self.assertIsNone(control["contact_onset_ms"])
            self.assertEqual(control["resultant_impulse_ns"], [0., 0., 0.])

    def test_feasible_projection_accepts_frames_and_reports_bounded_muscle_outputs(self):
        projection, frames, arm, offsets = feasible_projection_fixture()
        result = projection.replay(frames, arm, offsets)
        self.assertTrue(result["quality_gates_pass"], result["quality"])
        self.assertEqual(result["accepted_frames"], len(frames))
        self.assertEqual(result["muscles"], ["flexor"])
        activation = np.asarray(result["inferred_muscle_activation"])
        tension = np.asarray(result["inferred_tendon_tension_n"])
        for envelope in (activation, tension):
            self.assertEqual(envelope.shape, (1, 2))
            self.assertTrue(np.isfinite(envelope).all())
            self.assertGreaterEqual(envelope[0, 0], 0.)
            self.assertLessEqual(envelope[0, 0], envelope[0, 1])
        self.assertLessEqual(activation[0, 1], 1.)
        np.testing.assert_allclose(activation, .3, atol=1e-3)
        for field, limit in (("wrist_p95_m", .005), ("fingertip_p95_m", .008),
                             ("wrist_orientation_p95_deg", 5.), ("contact_point_p95_m", .005),
                             ("force_resultant_relative_error_max", .01), ("wrench_moment_relative_error_max", .02),
                             ("worst_window_dynamics_normalized_rms", .10)):
            with self.subTest(field=field):
                self.assertLessEqual(result["quality"][field], limit)
        for field in ("joint_limit_violations", "unmapped_contact_frames", "solver_failed_frames"):
            self.assertEqual(result["quality"][field], 0)

    def test_rejected_ik_knot_cannot_change_accepted_dynamics(self):
        def replay(rejected_displacement, *, reject_all=False):
            projection, frames, arm, offsets = feasible_projection_fixture()
            frames = [replace(frames[0], ms=ms) for ms in range(36)]
            original_targets = projection.targets

            def targets(frame, arm, offsets):
                landmarks, *rest = original_targets(frame, arm, offsets)
                return landmarks + frame.ms * 1e-10, *rest

            def solve(target, orientation, previous):
                failed = reject_all or np.array_equal(target, rejected_target)
                # Valid solves echo their seed to expose any warm-start contamination.
                return previous + (rejected_displacement if failed else 0.), not failed

            rejected_target = targets(frames[15], arm, offsets)[0]
            projection.targets = targets
            projection.solve = solve
            return projection.replay(frames, arm, offsets)

        control, perturbed = replay(0.), replay(-.00005)
        for result in (control, perturbed):
            self.assertTrue(result["quality_gates_pass"], result["quality"])
        accepted = [[row for row in result["rows"] if row[1]] for result in (control, perturbed)]
        self.assertEqual([row[7:10] for row in accepted[0]], [row[7:10] for row in accepted[1]])
        self.assertEqual([row[0] for row in accepted[0]], [*range(5), *range(25, 36)])
        for field in ("inferred_muscle_activation", "inferred_tendon_tension_n", "regularization_sensitivity"):
            self.assertEqual(control[field], perturbed[field], field)

        with self.subTest("rejected knot leaves accepted excursion unchanged"):
            self.assertEqual(control["muscle_tendon_excursion_m"], [0.])
            self.assertEqual(perturbed["muscle_tendon_excursion_m"], control["muscle_tendon_excursion_m"])

        with self.subTest("zero valid frames suppress excursion"):
            rejected = replay(-.01, reject_all=True)
            self.assertFalse(rejected["quality_gates_pass"])
            self.assertEqual(rejected["accepted_frames"], 0)
            self.assertEqual(rejected["quality"]["candidate_frames"], 0)
            self.assertIsNone(rejected["muscle_tendon_excursion_m"])

    def test_projection_rejects_out_of_gate_contact_and_suppresses_muscle_outputs(self):
        projection, frames, arm, offsets = feasible_projection_fixture()
        load, = frames[0].contacts
        shift = np.array([0., 0., .05])
        missed = replace(load, point=load.point + shift, local_point=load.local_point + shift)
        result = projection.replay([replace(frame, contacts=(missed,)) for frame in frames], arm, offsets)
        self.assertGreater(result["quality"]["contact_point_p95_m"], .005)
        self.assertFalse(result["quality_gates_pass"])
        self.assertEqual(result["accepted_frames"], 0)
        self.assertIsNone(result["inferred_muscle_activation"])
        self.assertIsNone(result["inferred_tendon_tension_n"])

    @unittest.skipUnless(asset_directory().exists(), "pinned MS-Human asset path is absent")
    def test_staged_model_wrench_transport_native_dynamics_and_reference_ik(self):
        model, _ = projection_model()
        projection = Projection(model, PROFILE_DATA)
        dynamics = projection.dynamics
        independent = projection.initial
        q, jac = dynamics.coordinates.expand(independent)
        zero = np.zeros(model.nv)
        dynamics.prepare(q, zero)
        self.assertLess(dynamics.coordinates.equality_error(q), 1e-8)
        self.assertEqual(dynamics.coordinates.violations(q), 0)
        self.assertEqual(dynamics.data.ncon, 0)
        points = projection.landmarks()
        result, successful = projection.solve(points, projection.wrist_rotation().copy(), independent)
        self.assertTrue(successful)
        np.testing.assert_allclose(result, independent, atol=1e-6)
        dynamics.prepare(q, zero)
        tip = int(projection.tip_geom[1])
        axis = dynamics.data.geom_xmat[tip].reshape(3, 3)[:, 2]
        perpendicular = np.cross(axis, np.eye(3)[np.argmin(abs(axis))])
        perpendicular /= np.linalg.norm(perpendicular)
        point = dynamics.data.geom_xpos[tip] + perpendicular * model.geom_size[tip, 0]
        registration = Registration(np.zeros(3), np.eye(3), np.zeros(3), np.eye(3))
        with C3MuJoCo(render=False) as env:
            trace = PhysicsTrace(env, biomechanics=True)
            env._physics_listener = trace.sample
            env.wait_tick()
            captured = trace._biomech_trace
            frame = captured.rows[0]
            source = registration.point(point)
            load = Wrench(10, frame.rotation[10].T @ (source-frame.position[10]), source,
                          np.array([0., 0., -10.]), np.array([.15, 0., .10]))
            mapped, distances, conservation, valid = projection.transfer(replace(frame, contacts=(load,)), registration)
            self.assertTrue(valid)
            self.assertLess(max(distances), .005)
            self.assertLess(max(conservation[0]), 1e-12)
            external = dynamics.generalized_external(mapped)
            required, unloaded = dynamics.required(zero, external, jac)
            np.testing.assert_allclose(unloaded-required, jac.T @ external, atol=1e-12)

            offset = perpendicular * .07
            shifted = replace(load, point=source+offset,
                              local_point=load.local_point + frame.rotation[10].T @ offset)
            displaced = replace(frame, contacts=(shifted,))
            self.assertGreater(max(projection.transfer(displaced, registration)[1]), .005)
            geometry = {10: (point+offset, point, axis, 0.)}
            _, distances, conservation, valid = projection.transfer(displaced, registration, geometry)
            self.assertTrue(valid)
            self.assertLess(max(distances), 1e-12)
            self.assertLess(max(conservation[0]), 1e-12)

    @unittest.skipUnless(asset_directory().exists(), "pinned MS-Human asset path is absent")
    def test_staged_muscles_recruit_bounded_activations_on_forward_trajectory(self):
        model, _ = projection_model()
        projection = Projection(model, PROFILE_DATA)
        dynamics, coordinates = projection.dynamics, projection.coords
        native = mj.MjData(model)
        native.act[:] = .05
        midpoint = (coordinates.high + coordinates.low) / 2
        position = projection.initial + .125 * (midpoint - projection.initial)
        speed = np.zeros_like(position)
        zero = np.zeros(model.nv)
        mass = np.empty((model.nv, model.nv))
        previous = None
        residual_square = torque_square = 0.
        for step in range(40):
            q, tangent, velocity, curvature = coordinates.expand(position, speed, np.zeros_like(speed))
            native.qpos[:], native.qvel[:] = q, velocity
            native.ctrl[:] = .05 + .015 * np.sin(.13 * step + .3 * np.arange(model.nu))
            mj.mj_forward(model, native)
            mj.mj_fullM(model, native, mass)
            torque = native.qfrc_actuator + native.qfrc_passive - native.qfrc_bias
            acceleration = np.linalg.solve(tangent.T @ mass @ tangent,
                                           tangent.T @ (torque - mass @ curvature))

            dynamics.prepare(q, velocity)
            required, _ = dynamics.required(tangent @ acceleration + curvature, zero, tangent)
            transmission, bias, gain = dynamics.muscle_terms(tangent)
            np.testing.assert_allclose(required, tangent.T @ native.qfrc_actuator, atol=1e-12)
            np.testing.assert_allclose(transmission @ (bias + gain * native.act), required, atol=1e-12)
            activation, tension, residual, success = dynamics.recruit(required, transmission, bias, gain, previous)
            self.assertTrue(success)
            self.assertTrue(np.all((0. <= activation) & (activation <= 1.)))
            self.assertTrue(np.all(tension >= 0.))
            self.assertEqual(coordinates.violations(q), 0)
            residual_square += residual @ residual
            torque_square += required @ required
            previous = activation
            native.act[:] = np.clip(native.act + DT * native.act_dot, 0., 1.)
            speed += DT * acceleration
            position += DT * speed
        self.assertLess(np.sqrt(residual_square / torque_square), .10)
