"""C2.9.4 public boundary, causal prefix and transfer tests."""
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from c2_worker import read_packet, run
from hardware_contracts import (HEAD, HEIGHT, WIDTH, CameraCalibration, EstimatedPose,
                                PerceptionQuality, PerceptionState)
from perception import (Budget, K, SCHEMA, SyntheticPerceptionBackend, VisionPacket, encode,
                        png, public_manifest, verify_public)
from perception_assets import build, verified_assets
from test_hardware_contract import packet


def observation():
    right = np.eye(4)
    right[0, 3] = .05
    return replace(packet(), cameras=tuple(CameraCalibration(n, K, tuple(tuple(map(float, row)) for row in t))
                   for n, t in zip(HEAD, (np.eye(4), right))),
                   rgb=(bytes([11, 72, 210])*(WIDTH*HEIGHT), bytes([37, 53, 42])*(WIDTH*HEIGHT)))


def vision(index=0):
    return VisionPacket.from_observation(observation(), "fork_v1", "f"*16, index)


def bundle(root, last=211):
    output = Budget(root, fresh=True)
    for name, data in verified_assets():
        output.write("public/"+name, data)
    tasks = []
    for i in range(3):
        paths = {eye: f"frames/{i:016x}_{eye}.png" for eye in HEAD}
        for eye, path in paths.items():
            array = getattr(vision(), eye).copy()
            if i == 1:
                array[:] = last
            output.write("public/"+path, png(array))
        p = replace(vision(), **paths, timestamp_s=i*.04, sequence_id=("a" if i < 2 else "b")*16,
                    frame_index=i if i < 2 else 0)
        tasks.append(f"packets/{i:016x}.json")
        output.json("public/"+tasks[-1], p.wire())
    output.json("public/manifest.json", dict(schema=SCHEMA, tasks=tasks))
    output.json("public/transfer_manifest.json", public_manifest(root / "public"))
    return root / "public"


class Contracts(unittest.TestCase):
    def test_legacy_and_nonfork(self):
        self.assertEqual(PerceptionState().to_public_dict(), {})
        pose = EstimatedPose(0., (0., 0., .6), (1., 0., 0., 0.), .8, True)
        self.assertEqual(PerceptionState(pose).to_public_dict(), {"estimated_fork": pose.to_public_dict()})
        state = PerceptionState(estimated_object=pose, asset_id="fork_v1")
        self.assertIs(state.estimated_fork, pose)
        cup = PerceptionState(estimated_object=pose, asset_id="cup_v1")
        self.assertNotIn("estimated_fork", cup.to_public_dict())
        with self.assertRaises(ValueError):
            replace(cup, estimated_fork=pose)
        with self.assertRaises(ValueError):
            replace(cup, quality=PerceptionQuality(False, .8, "OCCLUDED", 0.))

    def test_closed_recursive_schema(self):
        p = vision()
        self.assertFalse(p.robot_head_left.flags.writeable)
        q = replace(p, **{eye: "frames/"+"1"*16+"_"+eye+".png" for eye in HEAD})
        self.assertEqual(set(q.wire()), set(HEAD) | set("K T_base_from_left baseline_m asset_id "
                         "object_prompt timestamp_s sequence_id frame_index".split()))
        with self.assertRaises(TypeError):
            VisionPacket(**q.wire(), depth={"gt": True})
        for change in (dict(K=({"private": 1},)*3), dict(T_base_from_left=[[True]*4]*4),
                       dict(object_prompt="canary"), dict(timestamp_s=float("nan")),
                       dict(robot_head_left="frames/010_left_wrist.png"),
                       dict(robot_head_right="../private/robot_head_right.png")):
            with self.assertRaises(ValueError):
                replace(q, **change)

    def test_private_mutation_and_rgb_roundtrip(self):
        obs = observation()
        canary = "secret-gt-0234"
        mutated = replace(obs, instruction=canary, task_id=canary, fingertips=(),
                          joints=replace(obs.joints, torque_nm=(42.,)*73))
        def result(o):
            backend = SyntheticPerceptionBackend()
            backend.reset(json.loads(build("fork_v1")["asset.json"]))
            p = VisionPacket.from_observation(o, "fork_v1", "a"*16, 0)
            wire = replace(p, **{eye:"frames/"+"1"*16+"_"+eye+".png" for eye in HEAD})
            return encode(wire.wire()) + b"".join(png(getattr(p, e)) for e in HEAD) + encode(
                backend.update(p).to_public_dict())

        with patch.object(type(obs), "to_public_dict", side_effect=AssertionError):
            original = result(obs)
            self.assertEqual(original, result(mutated))
            self.assertNotIn(canary.encode(), original)
        with self.assertRaises(ValueError):
            VisionPacket.from_observation(replace(obs, cameras=(obs.cameras[0], obs.cameras[0])),
                                          "fork_v1", "0"*16, 0)

    def test_transfer_and_escapes(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            root = bundle(Path(tmp))
            tasks = verify_public(root)
            p = read_packet(root, tasks[0])
            self.assertEqual(p.robot_head_left.tobytes(), observation().rgb[0])
            self.assertEqual(p.robot_head_right.tobytes(), observation().rgb[1])
            leaked = root / "private.json"
            leaked.write_bytes(b"canary")
            with self.assertRaises(ValueError):
                public_manifest(root)
            leaked.unlink()
            frame = next((root / "frames").glob("*.png"))
            # A redirected ancestor must fail even when Windows denies symlink creation.
            original = Path.resolve
            with patch.object(Path, "resolve", lambda p, *a, **kw:
                              leaked if p == frame else original(p, *a, **kw)):
                with self.assertRaises(ValueError):
                    verify_public(root)
            frame.write_bytes(png(np.zeros((HEIGHT, WIDTH, 3), np.uint8)))
            with self.assertRaises(ValueError):
                verify_public(root)

    def test_future_mutation_and_sequence_reset(self):
        class Counter(SyntheticPerceptionBackend):
            def reset(self, asset):
                super().reset(asset)
                self.hidden = 0
            def update(self, p):
                self.hidden += 1
                history.append(self.hidden)
                return super().update(p)

        predictions = []
        for future in (0, 227):
            history = []
            with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
                root = Path(tmp)
                public = bundle(root, future)
                report = run(public, root, engine=Counter())
                self.assertEqual((report["updates"], report["sequences"]), (3, 2))
                self.assertEqual(history, [1, 2, 1])
                predictions.append(json.loads((root / "predictions/manifest.json").read_bytes()))
        first, second = predictions
        self.assertNotEqual(first["0000000000000001.json"], second["0000000000000001.json"])
        for filename in first:
            if filename.startswith(("0000000000000000", "0000000000000002")):
                self.assertEqual(first[filename], second[filename])

    def test_budget_prewrite(self):
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as tmp:
            sink = Budget(tmp)
            sink.used["public"] = 352*2**20
            with self.assertRaises(OSError):
                sink.write("public/overflow", b"x")
            self.assertFalse((Path(tmp) / "public").exists())
            with self.assertRaises(ValueError):
                sink.write("../escape", b"x")
