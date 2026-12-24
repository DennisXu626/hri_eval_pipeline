import json
from dataclasses import replace
from pathlib import Path
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from c3_contracts import AtomicCall
from c3_mujoco import C3MuJoCo
from c3_tools import C3Tools
from c3_vision_client import PerceptionInfraFailure, VisionClient, frame, public_packet, unframe
from c3_vision_server import Service, VisionServer, packet
from hardware_contracts import HEAD, WIDTH, HEIGHT, CameraCalibration, HardwareObservation, RobotJointState
from perception import K, SyntheticPerceptionBackend, invalid, pose_state, robot_links, robot_masks

TOKEN, DIGEST = "a"*64, "b"*64


def fixture():
    right = np.eye(4)
    right[0, 3] = .05
    cameras = tuple(CameraCalibration(n, K, tuple(map(tuple, t.tolist())))
                    for n, t in zip(HEAD, (np.eye(4), right)))
    zeros = (0.,)*73
    return HardwareObservation("hidden", "private", 0., cameras, (b"\x02"*(WIDTH*HEIGHT*3),)*2,
                               RobotJointState(zeros, zeros, zeros), ())


class Stub(SyntheticPerceptionBackend):
    def __init__(self):
        self.seen = []
        self.depth = np.ones((HEIGHT, WIDTH), np.float32)
        self.hand = {"wrist": dict(valid=True, position_m=[0., .1, .2])}
        self.timings = {}

    def update(self, p):
        self.seen.append((p.sequence_id, p.frame_index, p.asset_id, p.robot_state))
        return super().update(p)


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.obs = fixture()
        cls.service = Service(Stub, DIGEST, lambda: dict(peak_reserved_bytes=1, peak_rss_bytes=2,
                                                        gpu_free_bytes=3))
        cls.service.fixtures = {k*64: dict(status="NO_DETECTION", confidence=0., pose=None)
                                for k in ("1", "2")}
        cls.server = VisionServer(0, TOKEN, cls.service)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.worker.join(3)
        cls.server.server_close()

    def setUp(self):
        self.client = VisionClient(self.server.server_port, TOKEN, DIGEST)
        self.addCleanup(self.client._disconnect)
        self.client.reset()
        self.seen = self.service.engine.seen
        self.seen.clear()

    def body(self, t=0., rid="1"):
        return public_packet(replace(self.obs, timestamp_s=t), "fork_v1", self.client.session, rid*32)

    def test_native_png6_and_shared_depth_after_locate(self):
        from base64 import b64encode
        from io import BytesIO
        from PIL import Image
        import c3b_live_validate as live
        from perception import encode, sha256

        # This is the original stereo pair consumed by r5, not a JPEG overlay.
        name = json.loads((live.PUBLIC / "manifest.json").read_bytes())["tasks"][0]
        asset, obs = live.fixture(name)
        r5 = live.DESTINATION / "c3b_20261221_r5"
        original = json.loads((r5 / "consistency.json").read_bytes())[0]
        self.assertEqual(sha256((live.PUBLIC / name).read_bytes()), original["packet"])
        old = original["rpc"][1]
        body = public_packet(obs, asset, self.client.session, "3"*32)
        legacy = {k: v for k, v in body.items() if k not in
                  ("left", "right", "capture_id", "codec", "include_depth")}
        legacy["schema"] = "hri.vision.rpc.v1"
        decoded = packet(unframe(frame(body)))
        for raw, eye, field in zip(obs.rgb, HEAD, ("left_png_b64", "right_png_b64")):
            array = getattr(decoded, eye)
            self.assertTrue(np.array_equal(array, np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3)))
            expected = BytesIO()
            Image.fromarray(array).save(expected, format="PNG", compress_level=6)
            legacy[field] = b64encode(expected.getvalue()).decode("ascii")
        self.assertEqual(len(encode(legacy)), old["request_bytes"])
        half = live.ARCHIVE / "c2c_r2_results/predictions_c2c_r2_half"
        with Image.open(half / (Path(name).stem+"_mm.png")) as image:
            mm = np.asarray(image, dtype="<u2")
        self.client.drain_telemetry()
        with (C3MuJoCo(render=False) as env, patch.object(env, "capture", return_value=obs),
              patch.object(self.service.engine, "depth", mm.astype(np.float32)/1000)):
            tools = C3Tools(env, self.client, evaluation=True)
            result = tools.dispatch(AtomicCall("1", "locate_object", '{"asset":"fork_v1","prompt":"a fork."}'))
            self.assertTrue(result.data.visual_valid)
            tools.dispatch(AtomicCall("2", "locate_human_hand", "{}"))
            depth = tools.dispatch(AtomicCall("3", "observe_rgbd", "{}")).data
            self.assertTrue(np.array_equal(mm, np.frombuffer(depth.depth_mm, "<u2").reshape(mm.shape)))
            self.assertEqual(tools.vision_updates, 1)
            self.assertEqual(len(self.seen), 1)
        locate, fetch = self.client.drain_telemetry()
        self.assertEqual(locate["wire_request_bytes"], len(frame(body)))
        self.assertEqual(locate["depth_bytes"], 0)
        self.assertFalse(locate["include_depth"])
        self.assertTrue(fetch["include_depth"])
        self.assertGreater(fetch["depth_bytes"], 0)
        self.assertEqual(fetch["server_timings_ms"], {})
        self.assertEqual(fetch["codec"], "cache")
        self.assertLess(fetch["wire_request_bytes"], 512)
        before = old["request_bytes"] + old["response_bytes"]
        after = locate["wire_request_bytes"] + locate["wire_response_bytes"]
        print("C3 r5 archived stereo, original vs local HTTP bodies", before, after, locate)
        self.assertLessEqual(after, 1800000 if body["codec"] == "png" else 900000)

    def test_binary_framing_delta_and_fallback(self):
        base = self.body()
        original = packet(unframe(frame(base)))
        rgb = tuple(bytes([255-i, 0])+v[2:] for i, v in enumerate(self.obs.rgb))
        obs = replace(self.obs, timestamp_s=.2, rgb=rgb)
        delta = public_packet(obs, "fork_v1", self.client.session, "2"*32,
                              previous=(base["capture_id"], self.obs.rgb))
        self.assertEqual(delta["codec"], "delta_png")
        raw = frame(delta)
        prior = (base["capture_id"], (original.robot_head_left, original.robot_head_right))
        recovered = packet(unframe(raw), prior)
        for eye, data in zip(HEAD, rgb):
            self.assertTrue(np.array_equal(getattr(recovered, eye).ravel(), np.frombuffer(data, np.uint8)))
        for bad in (raw[:3], raw[:-1], raw+b"x", b"\xff"*4+raw):
            with self.assertRaises(ValueError):
                unframe(bad)
        for bad in (dict(delta, base_id="wrong"), dict(delta, capture_id="wrong"),
                    dict(delta, include_depth=1), dict(delta, left=delta["right"])):
            with self.assertRaises(ValueError):
                packet(unframe(frame(bad)), prior)
        with patch("c3_vision_server.WEBP", False):
            self.client.reset()
        self.client.drain_telemetry()
        self.client.hand(obs)
        row, = self.client.drain_telemetry()
        self.assertEqual((row["codec"], row["depth_bytes"]), ("png", 0))
        self.assertEqual(self.service.previous[1][0].tobytes(), rgb[0])
        self.client.depth(obs)
        self.assertEqual(len(self.seen), 1)
        self.client.reset()
        with self.assertRaises(ValueError):
            self.client._send("infer", dict(delta, session_id=self.client.session))

    def test_persistent_connection_and_single_stale_retry(self):
        import http.client

        self.client.drain_telemetry()
        first = self.client._connection.sock
        self.client.health()
        self.assertIs(self.client._connection.sock, first)
        # Lose the reply after inference on the reused connection. The next
        # connection must replay the same ID, even when the first call ran.
        conn = self.client._connection
        receive = conn.getresponse

        def stale():
            with receive() as response:
                response.read()
            raise http.client.RemoteDisconnected()

        with patch.object(conn, "getresponse", side_effect=stale):
            self.assertTrue(self.client.infer(self.obs)[1].pose)
        health, infer = self.client.drain_telemetry()
        self.assertTrue(health["reused_connection"] and infer["reused_connection"])
        self.assertEqual(infer["attempts"], 2)
        self.assertEqual(len(self.seen), 1)
        self.assertIsNot(first, self.client._connection.sock)
        with patch.object(self.client, "_send", side_effect=http.client.RemoteDisconnected()) as send:
            with self.assertRaises(PerceptionInfraFailure):
                self.client.infer(replace(self.obs, timestamp_s=.2))
            self.assertEqual(send.call_count, 2)
        self.assertIsNone(self.client._connection)

    def test_sparse_latency_records_inference_and_not_cache_hits(self):
        import c3b_live_validate as live

        self.client.drain_telemetry()
        env = C3MuJoCo(render=False)
        with (patch.object(live, "C3MuJoCo", return_value=env),
              patch.object(env, "capture", side_effect=lambda: replace(self.obs, timestamp_s=env.timestamp_s)),
              patch.object(self.service.engine, "timings", {"stereo": 42.})):
            latency = live.sparse(self.client)
        rows = [item for item in latency["rpc"] if item["path"] == "infer"]
        self.assertEqual(len(rows), len(latency["seconds"]))
        self.assertEqual(len(rows), 12)
        self.assertTrue(all(r["timings_ms"] == {"stereo": 42.} and r["reused_connection"] for r in rows))
        for r in rows:
            self.assertEqual(r["server_timings_ms"], r["timings_ms"])
            self.assertEqual(r["estimated_transfer_ms"], r["http_roundtrip_ms"]-r["server_total_ms"])
            self.assertEqual(r["depth_bytes"], 0)
            self.assertGreater(r["server_total_ms"], 0)
        self.assertIsNone(self.client._connection)

    def test_rejected_worker_metrics_are_evaluator_only(self):
        import c2_worker as worker
        from c3_runner import _log_value
        from test_c2c import asymmetric, SHAPE, Z

        mesh = asymmetric()
        pose = np.eye(4)
        pose[:3, 3] = [-.06, -.029, Z]
        masks = [np.isfinite(worker.cad_depth(mesh, pose, K, i*.05, SHAPE)) for i in range(2)]
        depth = np.where(masks[0], Z, 0.)
        segment = Mock(spec=worker.GroundedSAM2)
        segment.hand_pair = segment.robot = None
        segment.association = {}
        p = packet(unframe(frame(self.body())))
        segment.update.return_value = worker.associate(
            p, depth, [(masks[0], .49)], [(masks[1], .84)], mesh[0], segment.association)
        tracker = Mock(tracking=False)
        tracker.update.return_value = pose
        engine = worker.Engine(None, segment, {"fork_v1": tracker}, None, {"fork_v1": mesh}, lambda: None)
        self.client.drain_telemetry()
        with (C3MuJoCo(render=False) as env, patch.object(env, "capture", return_value=self.obs),
              patch.object(self.service, "engine", engine), patch("c2_worker.stereo_depth", return_value=depth),
              patch("c2_worker.receiving_hand", return_value=({}, None))):
            tools = C3Tools(env, self.client, evaluation=True)
            result = tools.dispatch(AtomicCall("1", "locate_object", '{"asset":"fork_v1","prompt":"a fork."}'))
            self.assertEqual(result.data.quality, "POSE_INCONSISTENT")
            self.assertIsNone(result.data.pose)
            self.assertEqual(result.data.confidence, 0.)
            payloads = [result, tools.dispatch(AtomicCall("2", "observe_rgbd", "{}")),
                        tools.dispatch(AtomicCall("3", "locate_human_hand", "{}"))]
        row, fetch = self.client.drain_telemetry()
        self.assertEqual(fetch["codec"], "cache")
        self.assertEqual(fetch["rejections"], [])
        self.assertEqual(row["timings_ms"], engine.timings)
        for key in ("encode_ms", "http_roundtrip_ms", "decode_ms", "request_bytes", "response_bytes"):
            self.assertGreater(row[key], 0)
        rejected, = row["rejections"]
        self.assertEqual(rejected["reason"], "CONFIDENCE")
        self.assertEqual(rejected["mask_px"], [int(mask.sum()) for mask in masks])
        self.assertGreater(rejected["association_support"], .95)
        self.assertEqual(rejected["confidence"], .49)
        self.assertGreater(min(rejected["iou"]), .99)
        self.assertEqual(rejected["depth_fit"], 1.)
        self.assertGreaterEqual(rejected["reversal_margin"], .035)
        from c3_vision_client import validate_diagnostics
        for bad in (dict(rejected, pose=[1.]*7), dict(rejected, reason="canary"),
                    dict(rejected, iou=[1., float("nan")])):
            with self.assertRaises(ValueError):
                validate_diagnostics([bad], False)
        for public in payloads:
            encoded = json.dumps(_log_value(public))
            for forbidden in ("timings_ms", "rejections", "mask_px", "association_support", "0.49",
                              "CONFIDENCE", "depth_fit", "reversal_margin", "http_roundtrip_ms"):
                self.assertNotIn(forbidden, encoded)

    def test_http_roundtrip_shared_dispatch(self):
        self.assertEqual(self.client.health()["engine_digest"], DIGEST)
        with C3MuJoCo(render=False) as platform, patch.object(platform, "capture", return_value=self.obs):
            tools = C3Tools(platform, self.client, evaluation=True)
            depth, obj, hand = [tools.dispatch(AtomicCall("a", key, json.dumps(args))) for key, args in (
                ("observe_rgbd", {}), ("locate_object", dict(asset="fork_v1", prompt="a fork.")),
                ("locate_human_hand", {}))]
            self.assertEqual(depth.data.depth_mm[:2], b"\xe8\x03")
            self.assertTrue(obj.data.visual_valid)
            self.assertEqual(hand.data.wrist.position_m, (0., .1, .2))
        self.client.infer(replace(self.obs))
        self.assertEqual(len(self.seen), 1)
        self.client.close()
        with self.assertRaises(PerceptionInfraFailure):
            self.client.infer(self.obs)

    def test_sparse_then_dense_and_target_switch(self):
        for i in range(12):
            obs = replace(self.obs, timestamp_s=float(i))
            self.assertEqual(self.client.object(obs, "fork_v1").quality, "VALID")
        self.assertEqual(len({s[0] for s in self.seen}), 12)
        self.assertEqual([s[1] for s in self.seen], [0]*12)
        self.client.object(obs, "cup_v1")
        self.assertEqual(self.seen[-1][1:3], (0, "cup_v1"))
        for i in range(1, 9):
            self.client.infer(replace(obs, timestamp_s=11+i*.04))
        self.assertEqual([s[1] for s in self.seen[-9:]], [*range(8), 0])

    def test_same_tick_asset_budget_and_cached_views(self):
        from perception_assets import PROMPTS
        with C3MuJoCo(render=False) as env, patch.object(env, "capture", return_value=self.obs):
            for limit in (1, 2):
                self.client.reset()
                self.seen.clear()
                tools = C3Tools(env, self.client, evaluation=True, vision_limit=limit)
                def locate(asset):
                    args = json.dumps(dict(asset=asset, prompt=PROMPTS[asset]))
                    return tools.dispatch(AtomicCall(str(tools.calls+1), "locate_object", args))
                first = locate("fork_v1")
                self.assertEqual(first.status, "ok")
                second = locate("cup_v1")
                if limit == 1:
                    self.assertEqual(second.error.code, "PERCEPTION_BUDGET")
                else:
                    self.assertEqual(second.status, "ok")
                self.assertEqual(locate("fork_v1").data, first.data)
                for key in ("observe_rgbd", "locate_human_hand"):
                    self.assertIsNotNone(tools.dispatch(AtomicCall(key, key, "{}")).data)
                self.assertEqual(tools.vision_updates, limit)
                self.assertEqual(len(self.seen), limit)

    def test_cached_dispatch_switch_breaks_sequence(self):
        from perception_assets import PROMPTS
        with C3MuJoCo(render=False) as env, patch.object(env, "capture", return_value=self.obs) as capture:
            tools = C3Tools(env, self.client, evaluation=True, vision_limit=3)

            def locate(asset):
                args = json.dumps(dict(asset=asset, prompt=PROMPTS[asset]))
                result = tools.dispatch(AtomicCall(str(tools.calls+1), "locate_object", args))
                self.assertEqual(result.status, "ok")
                return result.data

            fork = locate("fork_v1")
            locate("cup_v1")
            self.assertEqual(locate("fork_v1"), fork)
            self.assertEqual((tools.vision_updates, len(self.seen)), (2, 2))
            env.wait_tick()
            capture.return_value = replace(self.obs, timestamp_s=env.timestamp_s)
            locate("cup_v1")
            self.assertEqual((tools.vision_updates, len(self.seen)), (3, 3))
            self.assertEqual(self.seen[-1][1:3], (0, "cup_v1"))
            self.assertNotEqual(self.seen[1][0], self.seen[-1][0])

    def test_closed_control_responses(self):
        health = self.client.health()
        fixtures = health["fixtures"]
        for bad in (dict(health, scenario="canary"), dict(health, peak_rss_bytes=True),
                    dict(health, fixtures=dict(fixtures, **{"1"*64: dict(fixtures["1"*64], gt=1)})),
                    dict(health, fixtures={"private": {}, "2"*64: fixtures["2"*64]})):
            with patch.object(self.client, "_send", return_value=bad), self.assertRaises(PerceptionInfraFailure):
                self.client.health()
            self.client.health()
        for operation in (self.client.close, self.client.reset):
            with patch.dict(self.service.identity, scenario="canary"), self.assertRaises(PerceptionInfraFailure):
                operation()

    def test_equivalent_public_worker_and_service_inputs(self):
        from c3b_live_validate import PUBLIC, fixture as archived, verify_public
        from perception_assets import build
        tasks = verify_public(PUBLIC)
        for i in (0, 45):
            asset, obs = archived(tasks[i])
            p = packet(unframe(frame(public_packet(obs, asset, self.client.session, "2"*32))))
            worker = Stub()
            worker.reset(json.loads(build(asset)["asset.json"]))
            direct = worker.update(p)
            _, estimate, _ = self.client.infer(obs, asset)
            self.assertEqual(estimate.pose.position_m, direct.estimated_object.position_m)
            self.assertEqual(estimate.pose.quaternion_wxyz, direct.estimated_object.quaternion_wxyz)
            self.assertEqual(self.seen[-1][3], p.robot_state)

    def test_wrong_session_order_and_duplicate_conflict(self):
        b = self.body()
        self.client._send("infer", self.body(1.))
        for bad in (dict(b, session_id="0"*32), b, dict(b, request_id="2"*32)):
            with self.assertRaises(ValueError):
                self.client._send("infer", bad)
        self.assertEqual(len(self.seen), 1)

    def test_stale_capture_resets_sequence_and_preserves_dedup(self):
        first = self.body(.100)
        reply = self.client._send("infer", first)
        for rid, t in (("2", .080), ("3", .090)):
            with self.assertRaises(ValueError):
                self.client._send("infer", self.body(t, rid))
        self.assertEqual(self.client._send("infer", first, lookup=True), reply)
        self.client._send("infer", self.body(.120, "4"))
        self.assertEqual([s[1] for s in self.seen], [0, 0])
        self.assertNotEqual(self.seen[0][0], self.seen[1][0])

    def test_packet_allowlist_and_encoder_fk(self):
        b = unframe(frame(self.body()))
        self.assertNotIn("hidden", str(b))
        for key in ("gt", "scenario", "task", "seed", "path", "model", "api_key", "object_gt"):
            with self.assertRaises(ValueError):
                packet(dict(b, **{key: "canary"}))
        for field, value in (("object_prompt", "a cup."), ("robot_state", [0]*72),
                             ("T_base_from_left", np.zeros((4, 4)).tolist()), ("robot_state", [float("nan")]*73),
                             ("left", b"AAAA"), ("timestamp_s", float("inf"))):
            with self.assertRaises(ValueError):
                packet(dict(b, **{field: value}))
        with C3MuJoCo(render=False) as env:
            obs = replace(self.obs, cameras=env._sensors.calibration(env.joints()), joints=env.joints())
            p = packet(unframe(frame(public_packet(obs, "fork_v1", "0"*32, "1"*32))))
            self.assertEqual(p.robot_state, obs.joints.position_rad)
            point = next(robot_links(p.robot_state))[0]
            camera = np.eye(4)
            camera[:3, 3] = point-[0., 0., .6]
            p = replace(p, T_base_from_left=camera.tolist())
            depth = np.zeros((HEIGHT, WIDTH))
            depth[480, 640] = .6
            left, right = robot_masks(p, depth)
            self.assertTrue(left[480, 640] and right.any())
            self.assertFalse(robot_masks(p, depth*0)[0].any())

    def test_ambiguous_lost_reply_dedup(self):
        send = self.client._send
        def lost(path, body, lookup=False):
            result = send(path, body, lookup)
            if not lookup:
                raise TimeoutError()
            return result
        with patch.object(self.client, "_send", side_effect=lost) as calls:
            self.client.infer(self.obs)
            self.assertEqual(calls.call_count, 2)
            self.assertTrue(calls.call_args.kwargs["lookup"])
        self.assertEqual(len(self.seen), 1)
        with self.assertRaises(ValueError):
            send("infer", self.body(), lookup=True)
        self.assertEqual(len(self.seen), 1)

    def test_identity_rejection_and_infra_breaker(self):
        for key, v in (("backend", "ci_mock"), ("stereo_scale", 1.), ("engine_digest", "c"*64)):
            with patch.dict(self.service.identity, {key: v}), self.assertRaises(PerceptionInfraFailure):
                self.client.health()
        with patch.object(self.client, "_send") as send, self.assertRaises(PerceptionInfraFailure):
            self.client.reset()
        send.assert_not_called()

    def test_reordered_reply_and_bounded_reconnect(self):
        with patch.object(self.client, "_send", side_effect=ConnectionRefusedError()) as failed:
            with self.assertRaises(PerceptionInfraFailure):
                self.client.infer(self.obs)
            self.assertEqual(failed.call_count, 2)
        stale = self.client._send("infer", self.body())
        with patch.object(self.client, "_send", return_value=stale), self.assertRaises(PerceptionInfraFailure):
            self.client.infer(self.obs)

    def test_launcher_lf(self):
        data = (Path(__file__).resolve().parents[1]/"ops/c3/serve.sh").read_bytes()
        self.assertNotIn(b"\r", data)
        self.assertIn(b"--no-requeue", data)
        self.assertIn(b"--time=00:30:00", data)

    def test_private_packet_and_request_size_rejected_over_http(self):
        import http.client
        with self.assertRaises(ValueError):
            self.client._send("infer", dict(self.body(), scenario="canary"))
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=3)
        try:
            conn.request("POST", "/v1/infer", b"", {"Authorization": "Bearer "+TOKEN,
                         "Content-Type": "application/octet-stream", "Content-Length": str(13*2**20)})
            self.assertEqual(conn.getresponse().status, 400)
        finally:
            conn.close()
        self.assertFalse(self.seen)

    def test_failure_classification_and_new_session_isolation(self):
        previous = self.body()
        self.client.infer(self.obs)
        self.client.reset()
        with self.assertRaises(ValueError):
            self.client._send("infer", previous)
        self.client.infer(self.obs)
        self.assertNotEqual(self.seen[0][0], self.seen[1][0])
        with C3MuJoCo(render=False) as env, patch.object(env, "capture", return_value=replace(self.obs)):
            tools = C3Tools(env, self.client)
            with patch.dict(self.service.identity, backend="ci_sgbm"):
                result = tools.dispatch(AtomicCall("1", "observe_rgbd", "{}"))
            self.assertEqual(result.error.code, "PERCEPTION_INFRA_FAILURE")
            self.assertFalse(result.error.recoverable)

    def test_live_harness_public_fixtures_and_forced_occlusion(self):
        from io import BytesIO
        from PIL import Image
        import c3b_live_validate as live
        tasks = live.verify_public(live.PUBLIC)
        for i, asset in ((0, "fork_v1"), (45, "cup_v1")):
            target, obs = live.fixture(tasks[i])
            self.assertEqual(target, asset)
            self.assertEqual(len(obs.joints.position_rad), 73)

        class Output:
            def write(self, name, data):
                if name.endswith(".jpg"):
                    Image.open(BytesIO(data)).load()
                else:
                    self.trace = json.loads(data)["turns"]

        captures = []

        def controlled(p):
            captures.append(p.timestamp_s)
            # The elbow-out approach takes longer. Occlude every capture
            # after reset and pinch, independent of the exact motion duration.
            if len(captures) > 2:
                return invalid(p, "OCCLUDED")
            obj = np.eye(4)
            obj[:3, 3] = [.32, -.30, .087]
            return pose_state(p, obj, .9, "roll_x_180")

        output = Output()
        with patch.object(self.service.engine, "update", side_effect=controlled):
            summary = live.trial(self.client, output, 0)
        self.assertTrue(summary["anchor"])
        self.assertFalse(summary["handover"])
        self.assertEqual(summary["stop"], "tracking_lost")
        self.assertEqual(len(summary["propagated"]), 2)
        result = output.trace[-1]["result"]["data"]
        self.assertEqual(result["source"], "fk_propagated")
        self.assertTrue(result["requires_visual_reconfirmation"])
        self.assertFalse(result["visual_valid"])

    def test_live_harness_pinch_visibility_and_controlled_recovery(self):
        import c3b_live_validate as live
        from perception import pose_matrix
        from test_c3_reset import visible_masks

        # Replay an archived prediction, then script the vision responses independently
        # of physics. No evaluator pose or mask is available to the stub engine.
        name = json.loads((live.PUBLIC / "manifest.json").read_bytes())["tasks"][0]
        half = live.ARCHIVE / "c2c_r2_results/predictions_c2c_r2_half"
        prediction = json.loads((half / Path(name).name).read_bytes())["estimated_object"]
        sequence = iter((0., 0., "OCCLUDED", .04, "POSE_INCONSISTENT"))

        def controlled(p):
            rise = next(sequence)
            if isinstance(rise, str):
                return invalid(p, rise)
            pose = pose_matrix(prediction)
            pose[2, 3] += rise
            return pose_state(p, pose, prediction["confidence"], "roll_x_180")

        class Output:
            def write(self, name, data):
                if name.endswith("_call08.jpg"):
                    self.visible = [int(m.sum()) for m in visible_masks(env)]
                if name.endswith(".json"):
                    self.turns = json.loads(data)["turns"]

        output = Output()
        env = C3MuJoCo()
        with (patch.object(live, "C3MuJoCo", return_value=env),
              patch.object(self.service.engine, "update", side_effect=controlled)):
            summary = live.trial(self.client, output, 0)
        self.assertEqual(summary["reset_quality"], "VALID")
        self.assertTrue(summary["anchor"])
        self.assertGreater(min(output.visible), 1000, output.visible)
        self.assertEqual(len(summary["propagated"]), 1)
        self.assertLessEqual(summary["propagated"][0]["deg"], 10.)
        self.assertLessEqual(summary["propagated"][0]["mm"], 5.)
        self.assertTrue(summary["recovery"])
        self.assertEqual(summary["stop"], "tracking_lost")
        self.assertFalse(summary["handover"])
        located = [t for t in output.turns if t["tool"] == "locate_object"]
        self.assertEqual([t["state"] for t in located], [
            "VISUAL", "GRASP_ANCHORED", "FK_PROPAGATED", "GRASP_ANCHORED", "INVALID"])
        self.assertAlmostEqual(located[3]["result"]["timestamp_s"] - located[2]["result"]["timestamp_s"], .04)
        self.assertIsNone(located[-1]["result"]["data"]["pose"])
        print("C3 controlled recovery, pinch visibility L/R", output.visible, "FK errors", summary["propagated"])

    def test_outward_pinch_hold_and_transport_recovery(self):
        from scipy.spatial.transform import Rotation
        import c3b_live_validate as live
        from hardware_contracts import EstimatedPose
        from test_c3_reset import visibility

        # Fixed public r4 trial00 reset estimate, then an independent scripted
        # visual trajectory. The stub has no access to the simulator or scorer.
        reset = np.eye(4)
        reset[:3, 3] = [.321856386113315, -.30025476566188913, .08674908051802782]
        reset[:3, :3] = Rotation.from_quat([.01788070221362396, .9997901400564168,
            -.0027836782261689867, -.009602472069813137], scalar_first=True).as_matrix()
        receiver = np.array([.7062, -.4731, .232])
        direction = receiver - [.4145, -.301, .196]
        direction /= np.linalg.norm(direction)
        script = iter(["reset", 0., None, .040, .108, .108, None, .048, .084])

        def controlled(p):
            value = next(script)
            if value is None:
                return invalid(p, "OCCLUDED")
            if value == "reset":
                return pose_state(p, reset, .8, "roll_x_180")
            hand = EstimatedPose(p.timestamp_s, tuple(map(float, receiver)), (1., 0., 0., 0.), .9, True)
            pose = np.eye(4)
            pose[:3, :3] = Rotation.from_euler("x", 5., degrees=True).as_matrix()
            pose[:3, 3] = [.322, -.301, .088]
            if value in (.048, .084, .111):
                pose[:3, 3] += [.0, .0, .108] + value*direction
            else:
                pose[2, 3] += value
            return pose_state(p, pose, .9, "roll_x_180", hand=hand)

        class Output:
            def write(self, name, data):
                if name.endswith(".json"):
                    self.record = json.loads(data)

        output = Output()
        env = C3MuJoCo()
        dispatch, advance = C3Tools.dispatch, env._advance_tick
        views, heights, supported = {}, {}, {}
        initial = live.truth_pose(env)[2, 3]

        def measure(*args):
            stop = advance(*args)
            heights[env.ticks] = float((live.truth_pose(env)[2, 3]-initial)*1000)
            model = env._model
            fork = model.body("fork").id
            robot = model.body("pelvis").id
            pairs = [model.body_rootid[b if a == fork else a] for c in env._data.contact
                     for a, b in [model.geom_bodyid[c.geom]] if fork in (a, b)]
            supported[env.ticks] = bool(pairs) and all(root == robot for root in pairs)
            return stop

        def monitor(tools, action):
            result = dispatch(tools, action)
            if tools.calls in (1, 3, 6, 7) or action.tool == "move_ee" and tools.calls > 7:
                views[tools.calls] = (env.timestamp_s, visibility(env))
            return result

        with (patch.object(live, "C3MuJoCo", return_value=env),
              patch.object(env, "_advance_tick", side_effect=measure),
              patch.object(C3Tools, "dispatch", monitor),
              patch.object(self.service.engine, "update", side_effect=controlled)):
            summary = live.trial(self.client, output, 0)
        turns, samples = output.record["turns"], output.record["fk_diagnostics"]
        self.assertTrue(summary["anchor"] and summary["recovery"])
        self.assertFalse(summary["slip_detected"] or summary["false_propagation"])
        self.assertEqual(len(summary["propagated"]), 2)
        self.assertEqual([r["visible"] for r in views[1][1]], [4115, 3984])
        for turn, (_, eyes) in views.items():
            for eye in eyes:
                self.assertEqual(eye["elbow"], 0, turn)
                if turn in (6, 7):
                    self.assertGreaterEqual(eye["visible"], .75*eye["projected"])
        self.assertEqual(turns[7]["state"], "GRASP_ANCHORED")
        self.assertEqual(turns[7]["result"]["timestamp_s"], turns[6]["result"]["timestamp_s"])
        recovered = []
        for i, turn in enumerate(turns):
            if turn["tool"] != "locate_object" or turn["state"] != "FK_PROPAGATED":
                continue
            fk = turn["result"]["data"]["propagated"]
            fresh = turns[i+2]["result"]
            self.assertTrue(fresh["data"]["grasp_anchored"] and fresh["data"]["visual_valid"])
            self.assertGreater(fresh["timestamp_s"], fk["propagated_s"])
            recovered.append(round(fresh["timestamp_s"]-fk["anchor_capture_s"], 9))
        self.assertEqual(len(recovered), 2)
        self.assertLessEqual(max(recovered), 1.5)
        hold_end = round(turns[15]["result"]["timestamp_s"]/.02)
        minimum = min(heights[tick] for tick in range(hold_end-100, hold_end+1))
        self.assertTrue(all(supported[tick] for tick in range(hold_end-100, hold_end+1)))
        self.assertGreater(minimum, 100.)
        stats = {key: np.percentile([s[key] for s in samples], [50, 95]).tolist()
                 for key in ("mm", "deg", "slip_mm", "slip_deg")}
        for key, limit in (("mm", 5.), ("deg", 10.), ("slip_mm", 5.), ("slip_deg", 10.)):
            self.assertLessEqual(stats[key][1], limit)
        self.assertTrue(all(r["mm"] <= 5 and r["deg"] <= 10 for r in summary["propagated"]))
        # Two recoveries leave two verified reaches before the release reserve.
        self.assertEqual(len([r for r in summary["rpc"] if r["path"] == "infer"]), 9)
        self.assertEqual(len(turns), 24)
        self.assertNotIn("timings_ms", json.dumps(turns))
        # A frozen out-of-reach receiver must never trigger an unsupported release.
        self.assertFalse(any(t["arguments"].get("command") == "open" for t in turns))
        self.assertFalse(summary["handover"])
        self.assertEqual(summary["stop"], "offer_incomplete")
        print("C3 outward replay", json.dumps(dict(views=views, min_hold_mm=minimum, p50_p95=stats,
              estimates=summary["propagated"], recovery_s=recovered, stop=summary["stop"])))
