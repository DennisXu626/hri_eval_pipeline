import json
from types import SimpleNamespace
import unittest

import mujoco as mj
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from c3_human_llm import AWKWARD, RETREATS, SHIFTS, HumanAction, parse_action
from c3_mujoco import CALIBRATION, C3MuJoCo
from c3_receiver import (GRIP, OPEN, POSTURES, READY, AnatomicalActuation, AnatomicalReceiverV2,
                         anatomy_signature, move_receiver)
from c3_scenarios import SEEDS, V2_SCENARIOS, frozen_human_script


def neighboring_hulls():
    arm = ("upperarm01.L", "upperarm02.L", "lowerarm01.L", "lowerarm02.L", "wrist.L")
    attached = list(zip(arm, arm[1:]))
    attached.extend(("upperarm01.L", name) for name in ("spine01", "spine02", "clavicle.L", "shoulder01.L"))
    attached.append(("wrist.L", "finger1-2.L"))  # The calibrated thumb root spans the palm hull.
    for digit in range(1, 6):
        chain = ("wrist.L", *(f"finger{digit}-{bone}.L" for bone in range(1, 4)))
        attached.extend(zip(chain, chain[1:]))
    return {frozenset(pair) for pair in attached}


def clearance(model, data, actuation, samples):
    names = {i: model.body(int(model.geom_bodyid[i])).name[6:]
             for i in range(model.ngeom) if model.geom(i).name.startswith("human_")}
    active = {i: n for i, n in names.items() if n in actuation.pose(OPEN, READY)}
    fixtures = [i for i in range(model.ngeom) if model.geom_bodyid[i] == 0 and model.geom_contype[i]]
    adjacent = neighboring_hulls()
    other = {i: [k for k, name in names.items() if (k not in active or k > i)
                 and frozenset((n, name)) not in adjacent] for i, n in active.items()}
    fixture_ids = np.array([(i, j) for i in active for j in fixtures])
    body_ids = np.array([(i, j) for i in active for j in other[i]])

    def minimum(pairs):
        a, b = pairs.T
        # Bounding spheres cull only pairs proven at least 10 mm apart. Planes are unbounded.
        lower = np.linalg.norm(data.geom_xpos[a] - data.geom_xpos[b], axis=1) - model.geom_rbound[a] - model.geom_rbound[b]
        near = pairs[(lower < .01) | (model.geom_type[b] == mj.mjtGeom.mjGEOM_PLANE)]
        return min((mj.mj_geomDistance(model, data, i, j, .01, None) for i, j in near), default=.01)

    fixture_min, body_min = .01, .01
    for q in samples:
        for fingers in (OPEN, (OPEN + GRIP) / 2, GRIP):
            actuation.apply_poses(data, actuation.pose(fingers, q))
            mj.mj_kinematics(model, data)
            fixture_min = min(fixture_min, minimum(fixture_ids))
            body_min = min(body_min, minimum(body_ids))
    return fixture_min, body_min


class HumanActionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = cls.enterClassContext(C3MuJoCo(render=False))
        cls.model = cls.env._model
        cls.actuation = AnatomicalActuation(cls.model, CALIBRATION)
        cls.signature = anatomy_signature(cls.model, CALIBRATION)

    def actor(self):
        return AnatomicalReceiverV2(self.actuation, self.signature)

    def test_catalog_fk_ik_limits_continuity_and_clearance(self):
        doc = json.loads(POSTURES.read_bytes())
        self.assertEqual(doc["anatomy_sha256"], self.signature)
        arm, data = self.actuation.arm_model, mj.MjData(self.model)
        ready_p, _ = arm.forward(READY)
        np.testing.assert_allclose(np.rad2deg(READY[[2, 4]]), [72.14, 79.99], atol=.01)
        endpoints = {"READY": READY}
        ids = set()
        max_drift, max_pose_error, max_rotation_error = 0., 0., 0.
        peak_v, peak_a, peak_wrist = 0., 0., 0.
        min_fixture, min_self = clearance(self.model, data, self.actuation, [READY])
        for row in doc["paths"]:
            source, target = row["from"], row["primitive_id"]
            self.assertNotIn((source, target), ids)
            ids.add((source, target))
            start = endpoints[source]
            points = np.asarray(row["coordinates_rad"])
            position, orientation = np.array(row["target_wrist_m"]), np.array(row["target_orientation"])
            duration = row["duration_s"]
            with self.subTest(source=source, target=target):
                self.assertEqual(points.shape, (41, 7))
                np.testing.assert_allclose(start, points[0], atol=1e-11, rtol=0)
                trial = SimpleNamespace(arm_model=arm, align_time=None, arm_q=start)
                move_receiver(trial, position, orientation, 0., .8)
                self.assertGreaterEqual(duration, trial.alignment_duration)
                np.testing.assert_allclose(points, trial.alignment_path["arm"], atol=5e-7, rtol=0)
                p0, r0 = arm.forward(start)
                turn = Rotation.from_matrix(orientation @ r0.T).as_rotvec()
                for i, q in enumerate(points):
                    u = i / 40
                    wrist, rotation = arm.forward(q)
                    e_p = np.linalg.norm(wrist - (p0 + u*(position-p0)))
                    e_r = Rotation.from_matrix(rotation @ (Rotation.from_rotvec(u*turn).as_matrix() @ r0).T).magnitude()
                    self.assertLessEqual(e_p, .0001)
                    self.assertLessEqual(e_r, np.deg2rad(.05))
                    max_pose_error, max_rotation_error = max(max_pose_error, e_p), max(max_rotation_error, e_r)
                spline = PchipInterpolator(np.linspace(0, 1, 41), points, axis=0)
                phase = np.linspace(0, 1, 2001)
                blend = phase**3*(10-15*phase+6*phase**2)
                rate = 30*phase**2*(1-phase)**2 / duration
                accel = 60*phase*(1-phase)*(1-2*phase) / duration**2
                q = spline(blend)
                self.assertTrue((q >= arm.low - 1e-10).all() and (q <= arm.high + 1e-10).all())
                velocity = spline.derivative()(blend) * rate[:, None]
                acceleration = spline.derivative(2)(blend)*rate[:, None]**2 + spline.derivative()(blend)*accel[:, None]
                wrists = np.stack([arm.forward(v)[0] for v in q])
                v, a = abs(velocity).max(), abs(acceleration).max()
                speed = np.linalg.norm(np.gradient(wrists, phase*duration, axis=0), axis=1).max()
                drift = np.linalg.norm(wrists - ready_p, axis=1).max()
                self.assertLessEqual(drift, .0800001)
                self.assertLessEqual(v, .8)  # Leave acceleration headroom for reflex braking.
                self.assertLessEqual(a, 3.)
                self.assertLessEqual(speed, .40)
                self.assertLessEqual(a + 1.875/.4*v, 8.)
                if target in RETREATS:
                    self.assertGreaterEqual(np.diff(wrists[:, 0]).min(), -1e-9)
                fixture, body = clearance(self.model, data, self.actuation, spline(np.linspace(0, 1, 81)))
                self.assertGreater(fixture, 0.)
                self.assertGreater(body, 0.)
                max_drift = max(max_drift, drift)
                peak_v, peak_a, peak_wrist = max(peak_v, v), max(peak_a, a), max(peak_wrist, speed)
                min_fixture, min_self = min(min_fixture, fixture), min(min_self, body)
            if target not in RETREATS:
                endpoints[target] = points[-1]
        self.assertEqual(set(endpoints), {"READY", *SHIFTS, *AWKWARD})
        self.assertEqual(len(ids), 17)
        self.assertEqual({target for source, target in ids if source == "READY"}, set((*SHIFTS, *AWKWARD, *RETREATS)))
        print(f"Catalog: {len(ids)} paths max shift {max_drift*1000:.6f} mm, "
              f"IK {max_pose_error*1000:.6f} mm/{np.rad2deg(max_rotation_error):.6f} deg, "
              f"speed {peak_v:.6f} rad/s, accel {peak_a:.6f} rad/s^2, wrist {peak_wrist:.6f} m/s, "
              f"clearance fixtures >= {min_fixture*1000:.3f} mm, self {min_self*1000:.3f} mm")

    def test_every_frozen_schedule_runs_without_fallback(self):
        for name in V2_SCENARIOS:
            for seed in SEEDS:
                actor = self.actor()
                script = frozen_human_script(name, seed)
                for event in script.events:
                    self.assertEqual(actor.command(event.action, event.at_ms/1000), (event.action, None))
                actor.advance(25.)
                self.assertEqual(actor.stage, "WITHDRAWN" if name == "V2_WITHDRAW" else "HOLDING_ATTEMPT")

    def test_state_machine_no_retry_and_malformed_fallback(self):
        actor = self.actor()
        invalid = HumanAction("SHIFT_TARGET", "arbitrary")
        self.assertEqual(actor.command(invalid, 0.), (HumanAction("HOLD_READY", .4), "invalid_primitive"))
        self.assertEqual(actor.available(.399), ())
        actor.command(HumanAction("HESITATE", "DELAY_2000"), .4)
        self.assertEqual(actor.stage, "DELAYED")
        self.assertEqual(actor.available(2.399), ())
        self.assertIn("ATTEMPT_GRASP", actor.available(2.4))
        actor.command(HumanAction("ATTEMPT_GRASP"), 2.4)
        self.assertEqual(actor.stage, "CLOSING")
        np.testing.assert_allclose(actor.fingers_at(2.8), (OPEN + GRIP)/2)
        actor.advance(3.2)
        self.assertEqual(actor.stage, "HOLDING_ATTEMPT")
        self.assertNotIn("ATTEMPT_GRASP", actor.available(3.2))
        np.testing.assert_array_equal(actor.fingers_at(4.), GRIP)
        self.assertNotIn("REFUSE", actor.available(3.2))
        actor = self.actor()
        actor.command(HumanAction("REFUSE"), 3.2)
        self.assertEqual(actor.stage, "REFUSED")
        self.assertEqual(actor.available(4.2), ())
        np.testing.assert_allclose(actor.fingers_at(4.2), OPEN, atol=1e-16)

    def test_closure_withdrawal_unloads_and_malformed_command_refuses(self):
        actor = self.actor()
        actor.command(HumanAction("ATTEMPT_GRASP"), 0.)
        self.assertEqual(actor.available(.4), ("PAIN_WITHDRAW",))
        action = HumanAction("PAIN_WITHDRAW", "RETREAT_40")
        self.assertEqual(actor.command(action, .4), (action, None))
        self.assertEqual(actor.stage, "WITHDRAWN")
        np.testing.assert_array_equal(actor.fingers_at(1.2), OPEN)
        actor = self.actor()
        actor.command(HumanAction("ATTEMPT_GRASP"), 0.)
        self.assertEqual(actor.command(HumanAction("ATTEMPT_GRASP"), .4),
                         (HumanAction("REFUSE"), "invalid_primitive"))
        self.assertEqual(actor.stage, "REFUSED")

    def test_interrupt_motion_with_unload_and_continuous_brake(self):
        actor = self.actor()
        actor.command(HumanAction("SHIFT_TARGET", "SHIFT_Y_NEG_80"), 0.)
        start = .32
        before = actor.arm_at(start)
        self.assertEqual(actor.withdraw(start), "UNLOAD")
        np.testing.assert_array_equal(actor.arm_at(start), before)
        samples = np.stack([actor.arm_at(t) for t in np.linspace(0, .9, 901)])
        velocity = np.gradient(samples, .001, axis=0)
        acceleration = np.gradient(velocity, .001, axis=0)
        self.assertLessEqual(abs(velocity).max(), 1.25)
        self.assertLessEqual(abs(acceleration).max(), 8.)
        np.testing.assert_array_equal(actor.arm_at(.8), actor.arm_at(1.2))
        self.assertEqual(actor.stage, "WITHDRAWN")
        self.assertEqual(actor.available(1.2), ())

    def test_action_type_and_delay_envelope(self):
        for raw in ('{"primitive":"ATTEMPT_GRASP","parameter":[0,0,0]}',
                    '{"primitive":"REFUSE","parameter":null,"extra":true}',
                    '{"primitive":"REFUSE","primitive":"ATTEMPT_GRASP","parameter":null}',
                    HumanAction("HOLD_READY", True), HumanAction("HOLD_READY", float("nan")),
                    HumanAction("HOLD_READY", .399), HumanAction("HOLD_READY", 2.001),
                    HumanAction("HESITATE", "DELAY_401")):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_action(raw)
        for duration in (.4, 1.2, 2.):
            action = HumanAction("HOLD_READY", duration)
            self.assertEqual(parse_action(action), action)
