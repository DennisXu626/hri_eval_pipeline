import hashlib
import json
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from c3_contracts import AtomicCall, Pose
from c3_mujoco import C3MuJoCo
from c3_runner import SyntheticC3Agent, run_episode
from c3_tools import CIMockVision, CISGBMVision, C3Tools, _TactileEvents
from hardware_contracts import PADS, FingertipWrench


def call(tools, tool, **arguments):
    return tools.dispatch(AtomicCall(str(tools.calls + 1), tool, json.dumps(arguments)))


class C3ToolsTest(unittest.TestCase):
    def test_tools_with_calibrated_stereo_and_missing_tactile(self):
        with C3MuJoCo() as env:
            fixture = Pose((.32, -.3, .087), (1., 0., 0., 0.))
            tools = C3Tools(env, CIMockVision(fixture), vision_limit=1)
            state = call(tools, "get_robot_state")
            self.assertEqual(state.data.pad_wrenches, ())
            self.assertIsNone(state.data.pad_sample_s)
            self.assertIsNone(state.data.recent_wrench_summary)
            stereo = call(tools, "observe_rgbd")
            self.assertEqual(stereo.status, "ok")
            self.assertEqual(len(stereo.data.left_rgb), 1280 * 960 * 3)
            self.assertEqual(len(stereo.data.depth_mm), 1280 * 960 * 2)
            self.assertEqual(stereo.data.baseline_m, .05)
            self.assertNotEqual(stereo.data.left_rgb, stereo.data.right_rgb)
            obj = call(tools, "locate_object", asset="fork_v1", prompt="a fork.")
            self.assertTrue(obj.data.visual_valid)
            self.assertEqual(obj.data.pose, fixture)
            self.assertEqual(obj.data.source, "vision")
            human = call(tools, "locate_human_hand")
            self.assertEqual(human.status, "not_found")
            self.assertIsNone(human.data.palm)
            base = call(tools, "move_base", x=.2, y=.1, yaw=1.)
            self.assertEqual(base.status, "unsupported")
            self.assertEqual(base.error.code, "BASE_FIXED")
            self.assertEqual(base.elapsed_sim_s, 0.)
            self.assertFalse(base.data.executed)
            self.assertEqual(env.timestamp_s, 0.)
            moved = call(tools, "move_ee", arm="right", frame="ee", pose_6d=[-.02, 0., 0., 1., 0., 0., 0.])
            self.assertEqual(moved.status, "ok")
            self.assertGreater(moved.elapsed_sim_s, 0.)
            self.assertLessEqual(moved.elapsed_sim_s, 4.)
            hand = call(tools, "set_hand", arm="right", command="open")
            self.assertEqual(hand.status, "ok")
            self.assertEqual(len(hand.data.achieved_joint_rad), 22)
            self.assertEqual(hand.elapsed_sim_s, 2.)
            wait = call(tools, "wait_for_contact_or_release", arm="right", event="timeout", timeout_s=.073)
            self.assertEqual(wait.status, "timeout")
            self.assertEqual(wait.elapsed_sim_s, .06)
            sampled = call(tools, "get_robot_state")
            self.assertEqual(len(sampled.data.pad_wrenches), 10)
            self.assertLessEqual(sampled.data.pad_sample_s, sampled.timestamp_s - .02 + 1e-10)
            self.assertEqual(call(tools, "observe_rgbd").error.code, "PERCEPTION_BUDGET")

    def test_sgbm_is_an_abstaining_stub(self):
        with C3MuJoCo() as env:
            tools = C3Tools(env, CISGBMVision())
            rgbd = call(tools, "observe_rgbd")
            self.assertEqual(rgbd.status, "partial")
            self.assertIsNone(rgbd.data.depth_mm)
            self.assertEqual(call(tools, "locate_object", asset="fork_v1", prompt="a fork.").status, "unavailable")
            self.assertEqual(env.timestamp_s, 0.)

    def test_bad_calls_consume_budget_and_do_not_move(self):
        with C3MuJoCo(render=False) as env:
            tools = C3Tools(env, CIMockVision(), tool_limit=3)
            self.assertEqual(call(tools, "set_hand", arm="right", command=[20.] * 22).error.code, "HAND_LIMIT")
            self.assertEqual(call(tools, "move_ee", arm="right", frame="base_link",
                                  pose_6d=[10., 0., 0., 1., 0., 0., 0.]).error.code, "WORKSPACE")
            bad = tools.dispatch(AtomicCall("bad", "observe_rgbd", '{"extra":0}'))
            self.assertEqual(bad.status, "rejected")
            self.assertEqual(call(tools, "get_robot_state").status, "budget_exhausted")
            self.assertEqual(env.timestamp_s, 0.)

    def test_sim_budget_is_precharged(self):
        with C3MuJoCo(render=False) as env:
            tools = C3Tools(env, CIMockVision(), sim_tick_limit=3)
            rejected = call(tools, "set_hand", arm="left", command="open")
            self.assertEqual(rejected.status, "budget_exhausted")
            self.assertEqual(rejected.elapsed_sim_s, 0.)
            wait = call(tools, "wait_for_contact_or_release", arm="right", event="timeout", timeout_s=.15)
            self.assertEqual(wait.status, "budget_exhausted")
            self.assertEqual(wait.elapsed_sim_s, .06)
            self.assertEqual(env.ticks, 3)

    def test_contact_and_release_use_distinct_samples_and_hysteresis(self):
        events = _TactileEvents()

        def packet(t, force):
            return tuple(FingertipWrench(pad, t, (force if pad == PADS[5] else 0., 0., 0.),
                                        (0., 0., 0.)) for pad in PADS)

        events.sample(packet(t, .22) for t in (.02, .04))
        self.assertFalse(events.events["right"])
        events.sample((packet(.06, .22), packet(.08, .15)))
        self.assertEqual(tuple(events.events["right"]), (("contact", .06),))
        events.sample(packet(t, .08) for t in (.10, .12, .14))
        self.assertEqual(len(events.events["right"]), 1)
        events.sample((packet(.16, .08),))
        self.assertEqual(tuple(events.events["right"]), (("contact", .06), ("release", .16)))
        self.assertFalse(events.events["left"])

    def test_development_operator_grasps_and_lifts_fork(self):
        evidence = development_grasp()
        self.assertGreaterEqual(evidence["retained_lift_mm"], 25., evidence)
        self.assertEqual(evidence["lifted_fork_support_pairs"], 0, evidence)
        self.assertTrue(evidence["lifted_fork_robot_pairs"], evidence)
        self.assertEqual(evidence["motion_statuses"], ["ok"] * 6, evidence)
        self.assertEqual(evidence["hold_status"], "timeout", evidence)
        self.assertEqual(evidence["hold_ticks"], 100, evidence)
        self.assertGreater(evidence["min_hold_rise_mm"], 100., evidence)
        self.assertEqual(evidence["max_hold_support_pairs"], 0, evidence)
        self.assertEqual(evidence["robot_external_pairs"], 0, evidence)
        self.assertGreater(min(evidence["min_neck_force_n"]), .05, evidence)
        self.assertLess(evidence["max_normal_cosine"], -.9, evidence)

    def test_three_identical_seeded_public_traces(self):
        traces, stereo = [], []
        for _ in range(3):
            with C3MuJoCo(seed=43) as env:
                stereo.append(env.capture().rgb)
                record = run_episode(C3Tools(env, CIMockVision()), SyntheticC3Agent(), seed=43)
                self.assertEqual(record.stop, "agent_done")
                trace = json.loads(record.to_json())
                for key in ("left_rgb", "right_rgb"):
                    attachment = trace["turns"][1][1]["data"][key]
                    index = ("left_rgb", "right_rgb").index(key)
                    self.assertEqual(attachment.pop("sha256"), hashlib.sha256(stereo[-1][index]).hexdigest())
                traces.append(json.dumps(trace, sort_keys=True).encode())
        self.assertEqual(traces, [traces[0]] * 3)
        max_delta, max_mean = 0, 0.
        for pair in stereo[1:]:
            for expected, observed in zip(stereo[0], pair):
                delta = np.abs(np.frombuffer(expected, np.uint8).astype(np.int16)
                               - np.frombuffer(observed, np.uint8))
                max_delta = max(max_delta, int(delta.max()))
                max_mean = max(max_mean, float(delta.mean()))
        self.assertLessEqual(max_delta, 3)
        self.assertLessEqual(max_mean, .001)
        print(f"C3 determinism 3/3 equal numeric traces, 8 turns, {record.elapsed_sim_s:.2f} s, "
              f"RGB max {max_delta} code, max MAE {max_mean:.9f}, "
              f"SHA-256 {hashlib.sha256(traces[0]).hexdigest()}")


def development_grasp(frame=None):
    """Fixed nominal operator trial. Private scoring never drives a command."""
    with C3MuJoCo(render=False) as env:
        tools = C3Tools(env, CIMockVision())
        data, model = env._data, env._model
        fork = model.body("fork").id
        neck = model.geom("fork_neck").id
        pads = [model.geom(f"right_{digit}_elastomer").id for digit in ("thumb", "index")]
        robot = model.body_rootid[model.geom_bodyid] == model.body("pelvis").id
        initial_z = float(data.xpos[fork, 2])
        samples = []
        step = env._advance_tick

        def measure_tick(*args):
            result = step(*args)
            # Read the completed control tick. Sum normal forces on the fork,
            # accounting for either geom order and multiple points per pad.
            normal = np.zeros((2, 3))
            robot_pairs = support_pairs = external_pairs = 0
            for i, contact in enumerate(data.contact):
                a, b = contact.geom
                if model.geom_bodyid[b] == fork:
                    a, b = b, a
                if model.geom_bodyid[a] != fork:
                    if robot[a] != robot[b]:
                        external_pairs += 1
                elif not robot[b]:
                    support_pairs += 1
                else:
                    robot_pairs += 1
                    if a == neck and b in pads:
                        wrench = np.zeros(6)
                        mj.mj_contactForce(model, data, i, wrench)
                        sign = 1 if a == contact.geom2 else -1
                        normal[pads.index(b)] += sign * wrench[0] * contact.frame[:3]

            force = np.linalg.norm(normal, axis=1)
            cosine = (normal[0] @ normal[1]) / np.prod(force) if force.all() else 1.
            samples.append({
                "rise_mm": (float(data.xpos[fork, 2]) - initial_z) * 1000,
                "robot": robot_pairs, "support": support_pairs, "external": external_pairs,
                "force": force, "cosine": float(cosine),
            })
            return result

        # Absolute palm pose in base_link. Approach 65 mm above the pinch
        # with the thumb and index pads facing across the narrow sides.
        orientation = Rotation.from_euler("ZYX", [119.05, 61.27, -150.28], degrees=True)
        target = np.array([.3375, -.212, .2133])
        # Spread the unused fingers clear of the index. Keep thumb CMC
        # flexion fixed and preload both pads through finite joint targets.
        rest = [0., .14, 0., 0., 0., .13, 0., 0., 0., 0., .14, 0., 0.]
        pre = [1.78, .12, .015, .29, 0., .415, .15, .80, .30, *rest]
        close = [1.78, .178, .06, .29, .074, .5, .155, 1.01, .36, *rest]

        def move(position):
            return call(tools, "move_ee", arm="right", frame="base_link",
                        pose_6d=[*position, *orientation.as_quat(scalar_first=True)])

        with patch.object(env, "_advance_tick", new=measure_tick):
            left = call(tools, "get_robot_state").data.palm_poses[0]
            approach = move(target + [0., 0., .065])
            # Park the idle hand above the board before the right arm descends.
            park = call(tools, "move_ee", arm="left", frame="base_link",
                        pose_6d=[*left.position_m[:2], left.position_m[2] + .06, *left.quaternion_wxyz])
            preshape = call(tools, "set_hand", arm="right", command=pre)
            descend = move(target)
            pinch = call(tools, "set_hand", arm="right", command=close)
            if frame:
                frame(model, data)
            lift_start = len(samples) - 1
            lift = move(target + [0., 0., .12])
            hold_start = len(samples) - 1
            wait = call(tools, "wait_for_contact_or_release", arm="right", event="timeout", timeout_s=2.)

        # Include both endpoints in the force and height checks.
        loaded = samples[lift_start:]
        hold = samples[hold_start:]
        evidence = {
            "calls": tools.calls,
            "sim_s": env.timestamp_s,
            "motion_statuses": [r.status for r in (approach, park, preshape, descend, pinch, lift)],
            "lift_status": lift.status,
            "palm_error_mm": lift.data.position_error_m * 1000,
            "hold_status": wait.status,
            "hold_ticks": len(hold) - 1,
            "peak_fork_rise_mm": max(s["rise_mm"] for s in samples),
            "retained_lift_mm": hold[-1]["rise_mm"],
            "min_hold_rise_mm": min(s["rise_mm"] for s in hold),
            "lifted_fork_support_pairs": hold[-1]["support"],
            "lifted_fork_robot_pairs": hold[-1]["robot"],
            "max_hold_support_pairs": max(s["support"] for s in hold),
            "robot_external_pairs": sum(s["external"] for s in samples),
            "min_neck_force_n": np.min([s["force"] for s in loaded], axis=0).tolist(),
            "max_normal_cosine": max(s["cosine"] for s in loaded),
        }
        print("C3 grasp development " + json.dumps(evidence, sort_keys=True))
        return evidence
