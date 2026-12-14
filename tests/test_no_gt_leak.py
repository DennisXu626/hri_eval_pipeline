import base64
from contextlib import redirect_stderr
from dataclasses import replace
from io import BytesIO, StringIO
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from agents import strict_vlm_payload
from c1_probe import Output, save_public
from hardware_contracts import HEAD, HEIGHT, WIDTH, EstimatedPose, PerceptionState, validate_cameras
from mujoco_sensors import RobotSensors, stereo_mount
from runner import main
from test_hardware_contract import packet

CANARY = "priv-8f05645c-c1"
DENIED = set("""bodies fork robot_holds handle_points_to_receiver object_weight_n shared_support_s
qpos qvel contacts contact geom_ids object_id object_ids depth segmentation native passed failed
success info evidence evaluator transfer phase receiver_config""".split())


def inspect_fields(test, item):
    if isinstance(item, dict):
        for key, value in item.items():
            test.assertNotIn(key, DENIED)
            test.assertFalse(key.startswith(("human_", "mocap_", "native_", "contact_", "oracle")))
            inspect_fields(test, value)
    if isinstance(item, list):
        for value in item:
            inspect_fields(test, value)


class LeakTests(unittest.TestCase):
    def test_outbound_capture(self):
        obs = packet()
        state = PerceptionState(EstimatedPose(.98, (0., 0., .6), (1., 0., 0., 0.), .8, True))
        body = json.loads(json.dumps(strict_vlm_payload(obs, state)))
        content = body["messages"][0]["content"]
        self.assertEqual([x["type"] for x in content], ["text", "image_url", "image_url"])
        public = json.loads(content[0]["text"])
        self.assertEqual(public["estimates"], state.to_public_dict())
        for obj in (public, obs.to_public_dict(), body):
            inspect_fields(self, obj)
        for img, pixels in zip(content[1:], obs.rgb):
            with Image.open(BytesIO(base64.b64decode(img["image_url"]["url"].split(",")[1]))) as image:
                self.assertEqual(image.tobytes(), pixels)

    def test_private_mutation_real_sensor_to_disk_and_payload(self):
        # Synthetic native buffers with seven free-joint and two actor channels interleaved.
        robot = object.__new__(RobotSensors)
        robot.qa = np.arange(7, 80)
        robot.da = np.arange(6, 79)
        robot.aids = np.arange(73)
        robot.gear = np.full(73, 2.)
        mounts = stereo_mount(np.zeros(3), [1, 0, 0, 0, 1, 0])
        template = packet()
        robot.mounts = {n: ([], m, template.cameras[0].K) for n, m in zip(HEAD, mounts)}
        d = SimpleNamespace(time=6.84, qpos=np.arange(82.), qvel=np.arange(81.), actuator_force=np.arange(74.),
                            mocap_pos=np.zeros(3), bodies={"fork": 0, "human_wrist.L": 1},
                            human_supports=False, robot_holds=True, passed=False, info={})
        def capture():
            names = []
            def render(name):
                names.append(name)
                return bytes([HEAD.index(name)]) * (WIDTH*HEIGHT*3)
            obs = robot.observe(d, render, template.fingertips)
            self.assertEqual(tuple(names), HEAD)
            self.assertEqual(obs.joints.torque_nm[-1], 144.)
            self.assertEqual(obs.joints.position_rad[0], d.qpos[7])
            with tempfile.TemporaryDirectory() as tmp:
                # Use the actual public writer, without a MuJoCo installation or an output root on D:.
                class Sink:
                    def write(self, key, data):
                        dest = Path(tmp) / key
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(data)
                    json = Output.json
                save_public(Sink(), 342, obs)
                files = {str(p.relative_to(tmp)): p.read_bytes() for p in Path(tmp).rglob("*") if p.is_file()}
                for name, raw in files.items():
                    self.assertNotIn(CANARY.encode(), raw)
                    if name.endswith(".json"):
                        inspect_fields(self, json.loads(raw))
            payload = json.dumps(strict_vlm_payload(obs)).encode()
            self.assertNotIn(CANARY.encode(), payload)
            return json.dumps(obs.to_public_dict()).encode(), obs.rgb, obs.feedback, files, payload

        before = capture()
        d.qpos[:7] += 9
        d.qpos[80:] += 4
        d.qvel[:6] *= -1
        d.qvel[79:] += 7
        d.actuator_force[-1] = 888.
        d.mocap_pos[:] = 99.
        d.bodies = {"fork": [44, 55, 66], "human_wrist.L": CANARY}
        d.human_supports, d.robot_holds, d.passed = True, False, True
        d.info = {"reason": CANARY, "native": CANARY}
        self.assertEqual(before, capture())
        d.qpos[7] += 1
        self.assertNotEqual(before[0], capture()[0])

    def test_reject_private_fields_and_unapproved_views(self):
        obs = packet()
        for name in ("overview", "front", "human", "robot_head", "hand_closeup", "left_wrist"):
            with self.assertRaises(ValueError):
                replace(obs, cameras=(replace(obs.cameras[0], name=name), obs.cameras[1]))
        with self.assertRaises(ValueError):
            validate_cameras(HEAD + ("overview",))
        with self.assertRaises(ValueError):
            replace(obs, feedback=CANARY)
        with self.assertRaises(TypeError):
            strict_vlm_payload(obs, {"human_wrist.L": CANARY})
        with self.assertRaises(ValueError):
            strict_vlm_payload(SimpleNamespace(bodies={}))
        with self.assertRaises(ValueError):
            strict_vlm_payload(replace(obs, cameras=obs.cameras + (replace(obs.cameras[0], name="left_wrist"),),
                                       rgb=obs.rgb + obs.rgb[:1]))

    def test_no_agent_fallback(self):
        with patch("runner.load_class") as load, redirect_stderr(StringIO()), patch("builtins.print"):
            for name in ("dummy", "gpt", "FullForkPolicy"):
                with self.assertRaises(SystemExit):
                    main(["--env", "mujoco_fork_strict", "--agent", name])
            load.assert_not_called()
            with patch("c1_probe.Output"), patch("c1_probe.playback", return_value={"max_error": 0.}) as play:
                self.assertEqual(main(["--env", "mujoco_fork_strict"]), 0)
                load.assert_called_once_with("mujoco_env:StrictStereoProbe")
                self.assertEqual(tuple(load.return_value.call_args.kwargs["camera_names"]), HEAD)
                play.assert_called_once()

    def test_storage_rejects_redirect_and_overflow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            out = object.__new__(Output)
            out.root = root
            with self.assertRaises(ValueError):
                out.write("../escape", b"")
            with self.assertRaises(OSError):
                out.check(512*2**20+1)
            with patch("c1_probe.shutil.disk_usage", return_value=SimpleNamespace(free=10*2**30-1)):
                with self.assertRaises(OSError):
                    out.write("log", b"x")
            self.assertFalse(any(root.iterdir()))
