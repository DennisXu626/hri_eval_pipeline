import unittest

import mujoco as mj
import numpy as np

from c3_contracts import PRESETS
from c3_mujoco import C3MuJoCo
from c3_robot import pose_error
from hardware_contracts import HANDS, JOINTS, PADS, SIDES


class C3RobotTest(unittest.TestCase):
    def test_fk_against_private_simulator_128_configurations(self):
        with C3MuJoCo(render=False) as env:
            model, data = env._model, env._data
            kin = env.kinematics
            rng = np.random.default_rng(318)
            low, high = kin.limits.T
            qa = env._sensors.qa
            pelvis = model.body("pelvis").id
            maximum = np.zeros(2)
            for _ in range(128):
                q = rng.uniform(low, high)
                for i, side in enumerate(SIDES):
                    q[29+i*22:29+(i+1)*22] = env._hand[side].clip(q[29+i*22:29+(i+1)*22])
                data.qpos[qa] = q
                mj.mj_forward(model, data)
                base_r = data.xmat[pelvis].reshape(3, 3)
                base_p = data.xpos[pelvis]
                self.assertEqual(len(kin.forward(env.joints()).pads), 10)
                for name in kin.chains:
                    private = data.geom(name) if name in PADS else data.body(name)
                    expected = np.eye(4)
                    expected[:3, :3] = base_r.T @ private.xmat.reshape(3, 3)
                    expected[:3, 3] = base_r.T @ (private.xpos - base_p)
                    dp, dr = pose_error(kin._frame(name, q), expected)
                    maximum = np.maximum(maximum, (np.linalg.norm(dp), np.linalg.norm(dr)))
            print(f"C3 FK 128 configs, 14 frames each: {maximum[0]*1000:.12g} mm, "
                  f"{np.rad2deg(maximum[1]):.12g} deg")
            self.assertLessEqual(maximum[0], .0001)
            self.assertLessEqual(np.rad2deg(maximum[1]), .1)

    def test_ik_roundtrip_and_unreachable(self):
        with C3MuJoCo(render=False) as env:
            kin = env.kinematics
            seed = np.array(env.joints().position_rad)
            rng = np.random.default_rng(721)
            maximum = np.zeros(2)
            for side in SIDES:
                indices = kin.arm_indices(side)
                low, high = kin.limits[indices].T
                for _ in range(32):
                    q = seed.copy()
                    q[indices] = np.clip(q[indices] + rng.uniform(-.4, .4, size=7), low, high)
                    target = kin.palm(side, q)
                    answer = kin.inverse(side, target, seed)
                    self.assertIsNotNone(answer.joint_rad)
                    self.assertTrue(np.all(np.array(answer.joint_rad) >= low))
                    self.assertTrue(np.all(np.array(answer.joint_rad) <= high))
                    reached = seed.copy()
                    reached[indices] = answer.joint_rad
                    dp, dr = pose_error(kin.palm(side, reached), target)
                    maximum = np.maximum(maximum, (np.linalg.norm(dp), np.linalg.norm(dr)))
                target[:3, 3] = [.9, 0., .75]
                self.assertIsNone(kin.inverse(side, target, seed).joint_rad)
            print(f"C3 IK 64 targets: {maximum[0]*1000:.9f} mm, {np.rad2deg(maximum[1]):.9f} deg")
            self.assertLessEqual(maximum[0], .002)
            self.assertLessEqual(np.rad2deg(maximum[1]), 1.2)

    def test_22_joint_order_and_firmware_bounds(self):
        with C3MuJoCo(render=False) as env:
            self.assertEqual(env.joints().names, JOINTS)
            for i, side in enumerate(SIDES):
                controller = env._hand[side]
                self.assertEqual(tuple(controller.names), HANDS[i*22:(i+1)*22])
                targets = [env.hand_target(side, preset) for preset in PRESETS]
                self.assertEqual(len({tuple(q) for q in targets}), 6)
                for target in targets:
                    self.assertEqual(target.shape, (22,))
                    self.assertTrue(np.all(controller.low <= target))
                    self.assertTrue(np.all(target <= controller.high))
                    np.testing.assert_array_equal(env.hand_target(side, tuple(target)), target)
                with self.assertRaises(ValueError):
                    env.hand_target(side, [20.] * 22)
                coupled = targets[0].copy()
                coupled[0] = controller.high[0]
                coupled[1] = controller.high[1]
                self.assertFalse(np.array_equal(coupled, controller.clip(coupled)))
                with self.assertRaises(ValueError):
                    env.hand_target(side, coupled)
