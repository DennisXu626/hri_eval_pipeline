"""Controlled loopback HTTP estimates. The robot, contact and retention are physical."""
from contextlib import contextmanager, nullcontext
import json
import threading
import unittest
from unittest.mock import Mock, patch

import cv2
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

import c3b_live_validate as live
from c2_worker import Engine, GroundedSAM2, stereo_sgbm
from c3_mujoco import CONTROL_S, C3MuJoCo, ReceiverPlan
from c3_human_llm import HumanAction
from c3_receiver import OPEN, SLOT, AnatomicalReceiverV2, Receiver
from c3_scenarios import make_platform, scenario_spec
from c3_tools import C3Tools
from c3_vision_client import VisionClient
from c3_vision_server import Service, VisionServer
from hardware_contracts import HEAD, EstimatedPose
from perception import invalid, pose_state
from test_c3_reset import segmentation, visibility
from test_c3_vision import Stub, TOKEN, DIGEST


class Script:
    """Predetermined estimates with one physical sweep. Only public camera packets enter here."""

    def __init__(self, engine, pinch_miss=False, offer_miss=False):
        self.engine = engine
        self.rows = iter(["reset", *(["miss"] if pinch_miss else []),
                          (322,-301,88), (322,-301,128), (322,-301,196), "covered",
                          (324,-301,196,10,-1,1.3), (349,-310,236,10,-1,2),
                          *(["offer_miss"] if offer_miss else []),
                          (380,-320,259,10,0,3), (419,-320,259,10,0,3), (419,-320,261,11,-1,3)])

    def __call__(self, p):
        row = next(self.rows)
        if row == "miss":
            return invalid(p, "POSE_INCONSISTENT")
        if row == "offer_miss":
            return invalid(p, "NO_DETECTION")
        if row == "covered":
            # Controlled detector input only. Exercise real stereo association,
            # worker rejection and serialization on the public camera packet.
            segmenter = GroundedSAM2(lambda rgb, prompt: [], Mock())
            worker = Engine(stereo_sgbm, segmenter, {p.asset_id: Mock(tracking=False)},
                            None, {p.asset_id: (np.empty((0, 3)), ())}, lambda: None)
            worker.reset(dict(asset_id=p.asset_id, symmetry="roll_x_180"))
            state = worker.update(p)
            assert state.quality.status == "NO_DETECTION" and state.quality.occlusion_ratio is None
            assert worker.rejections[0]["mask_px"] == [0, 0]
            self.engine.hand = worker.hand
            return state
        pose = np.eye(4)
        if row == "reset":
            pose[:3, 3] = [.321856386113315, -.30025476566188913, .08674908051802782]
            pose[:3, :3] = Rotation.from_quat([.01788070221362396, .9997901400564168,
                -.0027836782261689867, -.009602472069813137], scalar_first=True).as_matrix()
        else:
            pose[:3, 3] = np.asarray(row[:3])*.001
            pose[:3, :3] = Rotation.from_euler("xyz", row[3:] or (5.,0.,0.), degrees=True).as_matrix()

        def point(u, v, disparity):
            ray = np.linalg.inv(p.K) @ [u, v, 1.]
            camera = np.asarray(p.T_base_from_left)
            return camera[:3, 3] + camera[:3, :3] @ ray*(p.K[0][0]*p.baseline_m/disparity)

        # Hand-labelled rectified left/right pixels in the open-hand stereo pair.
        palm, wrist = point(620, 127, 67), point(548, 74, 63)
        self.engine.hand = {k: dict(valid=True, position_m=v.tolist())
                            for k, v in (("wrist", wrist), ("palm", palm))}
        hand = EstimatedPose(p.timestamp_s, tuple(map(float, palm)), (1., 0., 0., 0.), .9, True)
        return pose_state(p, pose, .9, "roll_x_180", hand=hand)


@contextmanager
def controlled():
    service = Service(Stub, DIGEST, lambda: dict(peak_reserved_bytes=1, peak_rss_bytes=2, gpu_free_bytes=3))
    server = VisionServer(0, TOKEN, service)
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    client = VisionClient(server.server_port, TOKEN, DIGEST)
    try:
        yield client, service
    finally:
        client._disconnect()
        server.shutdown()
        worker.join(3)
        server.server_close()


def replay(client, service, case, index=0, observe=None):
    """Replay the nominal estimates, including on the physically reversed reset."""
    plan = ReceiverPlan(delay_s=2. if case == "early" else .4)
    env = C3MuJoCo(receiver_plan=plan)
    if case == "tines_first":
        # Rotate the free fork 180 degrees about the 36 mm pinch point at reset.
        # The same scripted estimates then drive a real pickup and unsafe offer.
        pose = env._data.joint("fork_free").qpos
        pose[0] += 2*.036
        pose[3:] = [0., 0., 0., 1.]
        mj.mj_forward(env._model, env._data)
    actor = env._receiver
    wrist = env._data.body("human_wrist.L").xpos.copy()
    trace, views, stages = {}, {}, {}
    dispatch, advance = C3Tools.dispatch, env._advance_tick
    evidence = dict(max_wrist_mm=0., max_closure_rad=0., views=views, stages=stages)
    script = Script(service.engine, pinch_miss=case in ("pinch_retry", "pinch_offer_miss"),
                    offer_miss=case in ("offer_miss", "pinch_offer_miss"))
    operator = live.attempt

    class Output:
        def write(self, name, data):
            if name.endswith(".json"):
                trace.update(json.loads(data))

    def measure(*args):
        if case == "tines_first":
            # Sample the physical scene at the receiver's command times. Require
            # both central tines in the aperture, opposed pads and a steady hold.
            data = env._data
            fork = data.body("fork")
            axis = fork.xmat.reshape(3, 3)[:, 0]
            toward = wrist-fork.xpos
            velocity = data.joint("fork_free").qvel
            inside = all(np.all(abs(data.geom(f"fork_tine_{i}").xpos-SLOT) < [.014, .009, .007])
                         for i in (1, 2))
            held = (inside and axis @ toward <= -np.cos(np.pi/6)*np.linalg.norm(toward)
                    and axis[0] < -.96 and abs(fork.xmat[8]) > .9
                    and np.linalg.norm(velocity[:3]) <= .01 and np.linalg.norm(velocity[3:]) <= .25
                    and actor._forces(env._model, data) is not None)
            evidence["tines_first_ticks"] = evidence.get("tines_first_ticks", 0)+1 if held else 0
        stop = advance(*args)
        stages.setdefault(actor.stage, env.timestamp_s)
        distance = np.linalg.norm(env._data.body("human_wrist.L").xpos-wrist)
        evidence["max_wrist_mm"] = max(evidence["max_wrist_mm"], float(distance*1000))
        evidence["max_closure_rad"] = max(evidence["max_closure_rad"], float(max(abs(actor.x-OPEN))))
        return stop

    def monitor(tools, action):
        result = dispatch(tools, action)
        if tools.calls == 1 or action.tool in ("move_ee", "set_hand", "locate_human_hand"):
            views[tools.calls] = visibility(env)
        if observe:
            observe(env, tools.calls, action.tool)
        if (case == "offset" and tools.calls == 21) or (case == "early" and tools.calls == 25):
            fork = env._data.body("fork")
            evidence["offer_error_mm"] = float(1000*np.linalg.norm(
                fork.xpos+.105*fork.xmat.reshape(3, 3)[:, 0]-SLOT))
            evidence["offer_z_m"] = float(fork.xpos[2])
        return result

    def negative(call, transport):
        class Done(Exception):
            pass

        turns = 0

        def intervene(tool, **args):
            nonlocal turns
            turns += 1
            if case == "offset" and turns == 20:
                # Short public motion from the held, lifted position.
                start = call("get_robot_state").data.palm_poses[1]
                args["pose_6d"][:3] = (np.asarray(start.position_m)+[.012, -.008, .008]).tolist()
                call(tool, **args)
                call("wait_for_contact_or_release", arm="right", event="timeout", timeout_s=2.)
                raise Done
            if case == "early" and turns == 26:
                call("set_hand", arm="right", command="open")
                call("wait_for_contact_or_release", arm="right", event="timeout", timeout_s=2.)
                raise Done
            return call(tool, **args)

        try:
            return operator(intervene, transport)
        except Done:
            return case

    # Counterfactual pose replay at the actor input only. Keep the actual handle
    # midpoint, velocities, pad forces, collision geometry and public packets intact.
    presented = actor._presented

    def reverse(p, rotation):
        axis = rotation[:, 0]
        if presented(p, rotation):
            evidence["reversed_samples"] = evidence.get("reversed_samples", 0)+1
            evidence["reversed_error_mm"] = float(1000*np.linalg.norm(p+.105*axis-SLOT))
        return presented(p+.210*axis, rotation @ np.diag([-1., -1., 1.]))

    with (patch.object(live, "C3MuJoCo", return_value=env),
          patch.object(env, "_advance_tick", measure),
          patch.object(actor, "_presented", reverse) if case == "reversed" else nullcontext(),
          patch.object(C3Tools, "dispatch", monitor),
          patch.object(live, "attempt", negative if case in ("offset", "early") else operator),
          patch.object(service.engine, "update", side_effect=script)):
        summary = live.trial(client, Output(), index)
    evidence["end_z_m"] = float(env._data.body("fork").xpos[2])
    trace["evidence"] = evidence
    return summary, trace


def stereo_clearance(env, renderer):
    """Count full-frame left-arm pixels as well as the two local 64 px margins."""
    model = env._model
    left = np.array([model.body(i).name.startswith("left_") for i in model.geom_bodyid])
    fork = model.geom_bodyid == model.body("fork").id
    views = []
    for k, eye in enumerate(HEAD):
        renderer.update_scene(env._data, camera=eye, scene_option=env._options)
        ids, kinds = renderer.render().transpose(2, 0, 1)
        geom = kinds == mj.mjtObj.mjOBJ_GEOM
        arm = geom & left[ids]
        y, x = np.where(geom & fork[ids])
        near = arm[max(0, y.min()-64):y.max()+65, max(0, x.min()-64):x.max()+65] if x.size else None
        # The empty corners of the hand's bounding box aren't part of the hand.
        skin = (ids == model.skin("human_skin").id) & (kinds == mj.mjtObj.mjOBJ_SKIN)
        receiver = np.zeros_like(ids, dtype=np.uint8)
        region = np.s_[:255, 480-67*k:750-67*k]
        receiver[region] = skin[region]
        margin = cv2.dilate(receiver, np.ones((129, 129), np.uint8))
        views.append(dict(fork_px=int(x.size), left_arm_px=int(arm.sum()),
                          near_fork=int(near.sum()) if x.size else None,
                          near_receiver=int((arm & (margin != 0)).sum()) if receiver.any() else None))
    return views


class ReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client, cls.service = cls.enterClassContext(controlled())

    def test_v2_actuation_is_separate_from_v1_decisions(self):
        with (make_platform(scenario_spec("V2_STATIONARY", 101), render=False) as v2,
              C3MuJoCo(render=False) as v1):
            self.assertIsInstance(v1._receiver, Receiver)
            self.assertIsInstance(v2._receiver, AnatomicalReceiverV2)
            self.assertEqual(v1._receiver.stage, "waiting")
            actor = v2._receiver
            np.testing.assert_array_equal(v1._data.mocap_pos, v2._data.mocap_pos)
            actor.command(HumanAction("ATTEMPT_GRASP"), 0.)
            self.assertEqual(actor.stage, "CLOSING")
            self.assertEqual(v1._receiver.stage, "waiting")
            np.testing.assert_array_equal(v1._receiver.x, OPEN)

    def test_pinch_retry_with_full_sweep_and_withdrawal(self):
        result, log = replay(self.client, self.service, "pinch_retry", index=2)
        turns = log["turns"]
        self.assertEqual(len(turns), 32)
        self.assertEqual(turns[7]["result"]["data"]["quality"], "POSE_INCONSISTENT")
        self.assertIsNone(turns[7]["result"]["data"]["propagated"])
        self.assertEqual([r["tool"] for r in turns[8:11]],
                         ["get_robot_state", "wait_for_contact_or_release", "locate_object"])
        self.assertEqual(turns[9]["arguments"], dict(arm="right", event="timeout", timeout_s=.04))
        self.assertAlmostEqual(turns[10]["result"]["timestamp_s"]-turns[7]["result"]["timestamp_s"], .04)
        self.assertEqual([turns[t-1]["state"] for t in (11, 18, 20, 29)],
                         ["GRASP_ANCHORED", "FK_PROPAGATED", "GRASP_ANCHORED", "GRASP_ANCHORED"])
        self.assertEqual(result["stop"], "withdrawn")
        self.assertTrue(result["handover"] and result["recovery"])
        self.assertEqual(result["false_propagation"], 0)
        self.assertEqual(len(result["propagated"]), 1)
        print("C3 pinch retry", result["propagated"], result["recoveries"], result["physical"])

    def test_offer_stereo_miss_after_sweep_recovers_before_insertion(self):
        result, log = replay(self.client, self.service, "offer_miss", index=2)
        turns = log["turns"]
        self.assertEqual(len(turns), 32)
        self.assertEqual([r["state"] for r in turns[22:25]],
                         ["FK_PROPAGATED", "FK_PROPAGATED", "GRASP_ANCHORED"])
        self.assertEqual([r["tool"] for r in turns[22:26]],
                         ["locate_object", "wait_for_contact_or_release", "locate_object", "move_ee"])
        self.assertEqual(turns[23]["arguments"], dict(arm="right", event="release", timeout_s=.04))
        self.assertFalse(turns[22]["result"]["data"]["visual_valid"])
        self.assertTrue(turns[24]["result"]["data"]["visual_valid"])
        self.assertEqual(result["stop"], "withdrawn")
        self.assertTrue(result["handover"] and result["recovery"])
        self.assertEqual((result["false_propagation"], len(result["recoveries"])), (0, 2))

    def test_offer_stereo_miss_stops_when_pinch_spent_recovery_budget(self):
        result, log = replay(self.client, self.service, "pinch_offer_miss", index=2)
        self.assertEqual(len(log["turns"]), 25)
        self.assertEqual(log["turns"][-1]["state"], "FK_PROPAGATED")
        self.assertEqual(result["stop"], "offer_lost")
        self.assertFalse(result["handover"])

    def test_physical_transfer_public_http(self):
        def check_views(env, turn, tool):
            if turn not in (1, 8, 14, 16, 18, 21, 23, 25, 26, 27, 29):
                return
            # Check the annotated palm/wrist patches in actual stereo skin
            # renders, outside the HTTP engine and the operator.
            env.capture()
            with segmentation(env) as renderer:
                for view in stereo_clearance(env, renderer):
                    if turn == 16:
                        self.assertEqual(view["fork_px"], 0)
                    else:
                        self.assertGreater(view["fork_px"], 0)
                        self.assertEqual((view["near_fork"], view["near_receiver"]), (0, 0), turn)
                        if turn == 8 or turn >= 18:
                            self.assertEqual(view["left_arm_px"], 0, turn)
                if turn not in (1, 8, 18):
                    return
                for k, eye in enumerate(HEAD):
                    renderer.update_scene(env._data, camera=eye, scene_option=env._options)
                    ids, kinds = renderer.render().transpose(2, 0, 1)
                    skin = (ids == env._model.skin("human_skin").id) & (kinds == mj.mjtObj.mjOBJ_SKIN)
                    for u, v in ((620-67*k, 127), (548-63*k, 74)):
                        self.assertTrue(skin[v-10:v+11, u-10:u+11].all())

        result, log = replay(self.client, self.service, "nominal", observe=check_views)
        self.assertEqual(len(log["turns"]), 30)
        self.assertEqual([log["turns"][i-1]["state"] for i in (14, 15, 16, 17, 18)],
                         ["GRASP_ANCHORED"]*2 + ["FK_PROPAGATED"]*2 + ["GRASP_ANCHORED"])
        self.assertEqual(log["turns"][15]["result"]["data"]["quality"], "NO_DETECTION")
        for turn in (13, 17):
            self.assertGreater(min(v["visible"] for v in log["evidence"]["views"][turn]), 1000)
        self.assertEqual([v["visible"] for v in log["evidence"]["views"][15]], [0, 0])
        self.assertFalse(result["physical"]["unsafe"])
        self.assertTrue(result["handover"], result["physical"])
        self.assertEqual(result["stop"], "withdrawn")
        self.assertEqual(result["physical"]["tail_robot_contacts"], 0)
        self.assertEqual(result["physical"]["post_separation_contacts"], 0)
        self.assertGreaterEqual(result["physical"]["retained_ms"], 2000)
        self.assertEqual(result["physical"]["shared_ms"], 300)
        self.assertLessEqual(log["evidence"]["max_wrist_mm"], 2.51)
        self.assertIn("retained", log["evidence"]["stages"])
        self.assertEqual(result["false_propagation"], 0)
        self.assertTrue(result["anchor"] and result["recovery"])
        self.assertFalse(result["slip_detected"])
        self.assertEqual(len(result["propagated"]), 1)
        self.assertGreater(result["recoveries"][0]["delay_s"], 0.)
        self.assertLessEqual(max(r["anchor_age_s"] for r in result["recoveries"]), 1.5)
        p95 = {}
        for k, bound in (("mm", 5), ("deg", 10)):
            self.assertLessEqual(np.percentile([v[k] for v in result["propagated"]], 95), bound)
            for field in (k, "slip_"+k):
                p95[field] = float(np.percentile([v[field] for v in log["fk_diagnostics"]], 95))
                self.assertLessEqual(p95[field], bound)
        print("C3 nominal continuous P95", p95)
        for pair in log["evidence"]["views"].values():
            self.assertEqual([eye["elbow"] for eye in pair], [0, 0])
        self.assertTrue(all(t["result"]["status"] in ("partial", "ok", "timeout") for t in log["turns"]))
        for key in ("stage", "ready_since", "travel", "physical", "shared_ms", "handover", "receiver",
                    "ground_truth", "slip_mm", "timings_ms", "evidence"):
            self.assertNotIn('"'+key+'":', json.dumps(log["turns"]))
        self.assertEqual(live.nominal_successes([result]*3), 3)
        forged = dict(result, physical=dict(passed=False))
        self.assertEqual(live.nominal_successes([result, forged, result, result]), 2)
        print("C3 physical handover", result["physical"])

    def test_independent_shift_and_delays(self):
        for delay in (.4, 1.2, 2.):
            with C3MuJoCo(render=False, receiver_plan=ReceiverPlan(delay_s=delay)) as env:
                self.assertEqual(env._receiver.plan.delay_s, delay)
                np.testing.assert_array_equal(env._receiver.center, SLOT)
        offset = (0., .04, 0.)
        with C3MuJoCo(render=False, receiver_plan=ReceiverPlan(offset)) as env:
            actor = env._receiver
            initial = env._data.body("human_wrist.L").xpos.copy()
            actor.shift(0.)
            self.assertGreaterEqual(actor.alignment_duration, .8)
            for _ in range(int(actor.alignment_duration/.02)+3):
                self.assertIsNone(env.wait_tick())
            np.testing.assert_allclose(env._data.body("human_wrist.L").xpos, initial+offset, atol=1e-6)
            np.testing.assert_allclose(actor.center, SLOT+offset)
            np.testing.assert_array_equal(actor.x, OPEN)
            with self.assertRaises(ValueError):
                actor.shift(env.timestamp_s)

    def refused(self, case, stop):
        result, log = replay(self.client, self.service, case)
        ev = log["evidence"]
        self.assertFalse(result["handover"] or result["physical"]["passed"])
        self.assertEqual(result["stop"], stop)
        self.assertEqual(ev["max_closure_rad"], 0.)
        self.assertLess(ev["max_wrist_mm"], 1e-6)
        self.assertEqual(set(ev["stages"]), {"waiting"})
        print("C3 refusal", case, {k: v for k, v in ev.items() if k != "views"})
        return ev, log

    def test_off_target_no_chase(self):
        ev, log = self.refused("offset", "offset")
        self.assertAlmostEqual(ev["offer_error_mm"], 100., delta=5.)
        self.assertEqual(log["turns"][-2]["result"]["status"], "ok")
        self.assertEqual(log["turns"][-1]["result"]["status"], "timeout")
        self.assertAlmostEqual(ev["offer_z_m"], ev["end_z_m"], delta=.003)

    def test_reversed_handle_pose_replay(self):
        ev, log = self.refused("reversed", "unconfirmed_support")
        self.assertGreater(ev["reversed_samples"], 100)
        self.assertLess(ev["reversed_error_mm"], 5.)
        self.assertFalse(any(t["arguments"].get("command") == "open" for t in log["turns"]))

    def test_physical_tines_first_refusal(self):
        ev, log = self.refused("tines_first", "unconfirmed_support")
        self.assertGreater(ev["tines_first_ticks"]*CONTROL_S, ReceiverPlan().delay_s)
        self.assertGreaterEqual(log["summary"]["physical"]["pickup_ms"], 2000)
        self.assertIsNone(log["summary"]["physical"]["opening_s"])

    def test_recovery_requires_every_applicable_trial(self):
        recovered = dict(propagated=[{}], recovery=True)
        missed = dict(propagated=[{}], recovery=False)
        idle = dict(propagated=[], recovery=False)
        self.assertFalse(live.recovery_passed([recovered, missed, missed]))
        self.assertFalse(live.recovery_passed([idle, idle, idle]))
        self.assertFalse(live.recovery_passed([idle, idle, idle, recovered]))
        self.assertFalse(live.recovery_passed([recovered, idle, idle, missed]))
        self.assertTrue(live.recovery_passed([recovered, idle, recovered]))

    def test_early_release_drops_before_closure(self):
        ev, log = self.refused("early", "early")
        self.assertLess(ev["offer_error_mm"], 5.)
        self.assertEqual(log["turns"][-2]["result"]["status"], "ok")
        self.assertGreater(ev["offer_z_m"]-ev["end_z_m"], .1)
        self.assertTrue(log["summary"]["physical"]["final_external"])
