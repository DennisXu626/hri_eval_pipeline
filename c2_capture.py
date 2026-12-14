"""Private 48-exposure C2 acquisition. No policy, remote I/O or model inference."""
import argparse
from contextlib import ExitStack
from unittest.mock import patch
import json
import os
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import h5py
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from c1_probe import B2
from hardware_contracts import DIGITS, HEAD, HEIGHT, REGIME, WIDTH, BASELINE
from mujoco_env import StrictStereoProbe
from mujoco_sensors import CV, overlay_xml, transform
from perception import Budget, FOCAL, SCHEMA, VisionPacket, png, public_manifest, require, verify_public
from perception_assets import PROMPTS, SECTORS, cup_ring, sha256, verified_assets

RESETS = (("nominal", 0, 0, 0), ("x+3", 3, 0, 0), ("yaw+2", 0, 0, 2), ("dim", 0, 0, 0),
          ("x+20", 20, 0, 0), ("x-20", -20, 0, 0), ("y+15", 0, 15, 0), ("y-15", 0, -15, 0),
          ("yaw+15", 0, 0, 15), ("yaw-15", 0, 0, -15), ("marker_free", 0, 0, 0),
          ("recolored", 0, 0, 0))
CLIPS = {180: "pre_contact", 332: "pickup", 646: "presentation", 870: "pre_release"}
CUPS = ((.31, -.18), (.41, -.18), (.32, -.43), (.42, -.43))
BODIES = {"fork_v1": "fork", "cup_v1": "returned_cup"}


def opaque(label):
    return sha256(("stereo.v1/" + label).encode())[:16]


def fixture_xml(scene):
    """Private movable supports and 24 convex wall sectors. Never used for replay."""
    root = ET.fromstring(scene)
    world = root.find("worldbody")
    for i in range(2):
        geom = world.find(f"geom[@name='fixture_fork_rest_{i}']")
        world.remove(geom)
        body = ET.SubElement(world, "body", name=f"rest{i}", mocap="true", pos=geom.get("pos"))
        geom.set("pos", "0 0 0")
        body.append(geom)
    cup = ET.SubElement(world, "body", name="returned_cup", mocap="true", pos=".4 -.18 .849")
    color = ".04 .38 .51 1"
    for i in range(SECTORS):
        name = f"wall{i}"
        points = cup_ring(i) + cup_ring(i+1)
        ET.SubElement(root.find("asset"), "mesh", name=name,
                      vertex=" ".join(str(x) for p in points for x in p))
        ET.SubElement(cup, "geom", type="mesh", mesh=name, rgba=color)
    ET.SubElement(cup, "geom", type="cylinder", size=".028 .0015", pos="0 0 .0015", rgba=color)
    ET.SubElement(world, "geom", name="distractor", type="box", pos=".39 -.21 .851",
                  size=".018 .0071 .002", rgba=".025 .15 .9 0", contype="0", conaffinity="0")
    return ET.tostring(root)


def landmarks(env):
    d, human = env.data, env.human
    points = {"wrist": d.body("human_wrist.L").xpos.copy()}
    for i, digit in enumerate(DIGITS, 1):
        points[digit+"_base"] = d.body(f"human_finger{i}-1.L").xpos.copy()
        bone = f"finger{i}-3.L"
        distal = d.body("human_"+bone)
        points[digit+"_tip"] = distal.xpos + distal.xmat.reshape(3, 3) @ (human.tail[bone]-human.head[bone])
    points["palm"] = np.mean([points[k+"_base"] for k in DIGITS[1:]], axis=0)
    return points


def visible(points, cam, skin, depth):
    result = []
    for name, xyz in points.items():
        x, y, z = cam.xmat.reshape(3, 3).T @ (xyz-cam.xpos)
        if z >= 0:
            continue
        u, v = round(639.5-FOCAL*x/z), round(479.5+FOCAL*y/z)
        if 0 <= u < WIDTH and 0 <= v < HEIGHT:
            roi = np.s_[max(0, v-4):v+5, max(0, u-4):u+5]
            if np.any(skin[roi] & (abs(depth[roi]+z) < .030)):
                result.append(name)
    return result


def render(probe, camera, targets, visibility, points):
    r, d, m = probe.renderer, probe.env.data, probe.env.model
    r.update_scene(d, camera=camera.name, scene_option=probe.options)
    rgb = r.render()
    try:
        r.enable_segmentation_rendering()
        ids, types = r.render().transpose(2, 0, 1)
        r.enable_depth_rendering()
        depth = r.render()
    finally:
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
    masks = {}
    for asset in targets:
        geoms = np.flatnonzero(m.geom_bodyid == m.body(BODIES[asset]).id)
        masks[asset] = (types == mj.mjtObj.mjOBJ_GEOM) & np.isin(ids, geoms)
        require(masks[asset].any(), f"Missing {asset} in {camera.name}")
    skin = (types == mj.mjtObj.mjOBJ_SKIN) & (ids == m.skin("human_skin").id)
    if visibility in ("partial", "complete"):
        # A fronto-parallel opaque card at 35 cm. Same plane in both eyes.
        center = np.array([.357, -.30, .88])
        cam = d.camera(camera.name)
        xyz = CV @ cam.xmat.reshape(3, 3).T @ (center-cam.xpos)
        k = np.asarray(camera.K)
        u, v, _ = k @ xyz / xyz[2]
        if camera.name == HEAD[1]:
            u -= k[0, 0]*BASELINE*(1/.35-1/xyz[2])
        y, x = np.ogrid[:HEIGHT, :WIDTH]
        card = (abs(x-u) <= 240) & (abs(y-v) <= 230) & (depth > .35)
        if visibility == "partial":
            card &= y >= v
        rgb[card] = [148, 125, 103]
        depth[card] = .35
        skin[card] = False
        mask = masks["fork_v1"]
        ratio = float(mask[card].sum() / mask.sum())
        require(ratio == 1 if visibility == "complete" else .05 < ratio < .95, f"Card coverage {ratio}")
        mask[card] = False
    seen = visible(points, d.camera(camera.name), skin, depth)
    mm = np.where(np.isfinite(depth) & (depth > 0) & (depth < 65.535), np.rint(depth*1000), 0)
    return rgb, mm.astype(np.uint16), masks, seen


class Capture:
    def __init__(self, output):
        self.out = output
        self.rows = []
        self.frames = 0
        self.start = time.monotonic()

    def pair(self, probe, phase, case, index=0, visibility="clear", split="evaluation", tick=None):
        require(self.frames < 48 and time.monotonic()-self.start < 900, "Capture bound")
        d, robot = probe.env.data, probe.robot
        cameras = robot.calibration(robot.read(d))
        base = d.body("pelvis")
        rotation = base.xmat.reshape(3, 3).T
        targets = tuple(PROMPTS) if phase == "mixed" else ("fork_v1",)
        points = landmarks(probe.env)
        hand = {k: (rotation @ (x-base.xpos)).tolist() for k, x in points.items()}
        pair_id = opaque(f"pair/{self.frames}")
        self.frames += 1
        paths, seen = [], set(points)
        gt = "private/ground_truth/"
        for cam in cameras:
            actual = d.camera(cam.name)
            ref = transform(rotation @ actual.xmat.reshape(3, 3) @ CV, rotation @ (actual.xpos-base.xpos))
            require(np.allclose(ref, cam.T_base_from_cam, atol=1e-9, rtol=0), "Encoder FK mismatch")
            rgb, depth, masks, found = render(probe, cam, targets, visibility, points)
            seen.intersection_update(found)
            stem = f"{pair_id}_{cam.name}"
            paths.append("frames/"+stem+".png")
            self.out.write("public/"+paths[-1], png(rgb))
            self.out.write(gt+stem+"_mm.png", png(depth))
            for asset, mask in masks.items():
                self.out.write(gt+stem+"_"+asset+".png", png(mask))
        for asset in targets:
            task = opaque(f"{pair_id}/{asset}")
            seq = opaque(f"{phase}/{case if phase in ('reset', 'mixed') else ''}/{asset}")
            packet = VisionPacket(*paths, cameras[0].K, BASELINE, cameras[0].T_base_from_cam,
                                  PROMPTS[asset], asset, float(d.time), seq, index)
            self.out.json(f"public/packets/{task}.json", packet.wire())
            body = d.body(BODIES[asset])
            pose = transform(rotation @ body.xmat.reshape(3, 3), rotation @ (body.xpos-base.xpos))
            self.out.json(gt+task+".json", dict(frame_id="base_link", pose=pose.tolist(),
                                               landmarks=hand, visible=sorted(seen)))
            self.rows.append(dict(task=task, pair=pair_id, asset=asset, phase=phase, case=case,
                                  visibility=visibility, split=split, tick=tick, index=index))

    def fixtures(self, probe):
        m, d = probe.env.model, probe.env.data
        frozen = d.qpos[probe.robot.qa].copy()
        self.joint_hash = sha256(frozen.tobytes())
        marker = m.geom("fork_handle_marker")
        color = marker.rgba.copy()
        cup = m.body("returned_cup").id
        cup_geoms = np.flatnonzero(m.geom_bodyid == cup)
        lights = [m.light_diffuse, m.light_specular, m.vis.headlight.diffuse,
                  m.vis.headlight.ambient, m.vis.headlight.specular]
        original = [a.copy() for a in lights]
        fork = m.body("fork").id
        rests = [m.body(f"rest{i}").mocapid[0] for i in range(2)]
        q = d.joint("fork_free").qpos
        origin = q[:3].copy()
        offsets = d.mocap_pos[rests] - origin
        for i, (name, x, y, yaw) in enumerate(RESETS + (("clean", 0, 0, 0),)):
            rot = Rotation.from_euler("z", yaw, degrees=True)
            q[:3] = origin + np.array([x, y, 0])/1000
            q[3:] = np.roll(rot.as_quat(), 1)
            d.mocap_pos[rests] = rot.apply(offsets) + q[:3]
            d.mocap_quat[rests] = q[3:]
            marker.rgba[:] = color
            if name == "marker_free":
                marker.rgba[3] = 0
            if name == "recolored":
                marker.rgba[:3] = [.85, .12, .06]
            m.geom("distractor").rgba[3] = int(name == "recolored")
            m.geom_rgba[cup_geoms, 3] = 0
            for light, source in zip(lights, original):
                light[:] = source * (.45 if name == "dim" else 1)
            mj.mj_forward(m, d)
            require(np.array_equal(frozen, d.qpos[probe.robot.qa]), "Changed robot reset")
            for c in d.contact:
                if fork in m.geom_bodyid[c.geom] and c.dist < -1e-6:
                    raise ValueError(f"Initial penetration {name} {c.dist}")
            if i < 12:
                self.pair(probe, "reset", name, split="dev" if i < 4 else "held_out")
        for i, visibility in enumerate(("clear", "partial", "complete", "recovery")):
            for j in range(2):
                d.time = (2*i+j)/25
                self.pair(probe, "occlusion", visibility, 2*i+j, visibility)
        d.time = 0
        m.geom_rgba[cup_geoms, 3] = 1
        for i, (x, y) in enumerate(CUPS):
            d.mocap_pos[m.body_mocapid[cup]] = [x, y, .849]
            mj.mj_forward(m, d)
            self.pair(probe, "mixed", f"mixed{i}")

    def replay(self, probe):
        actions, inputs = [json.loads((B2 / (key+".json")).read_bytes()) for key in ("actions", "human_inputs")]
        require(len(actions) == len(inputs) == 1187, "Unexpected B2 command count")
        keys = ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "time")
        with h5py.File(B2 / "trajectory.h5", "r") as saved:
            traces = {k: saved["ctrl_before_command" if k == "ctrl" else k][:] for k in keys}
            for tick in range(len(actions)+1):
                require(time.monotonic()-self.start < 900, "Playback timeout")
                for k in keys:
                    expected = traces[k][tick] if tick < len(actions) else saved["terminal_"+k][()]
                    require(np.array_equal(expected, getattr(probe.env.data, k)), f"B2 drift {tick} {k}")
                for first, phase in CLIPS.items():
                    if tick in range(first, first+11, 2):
                        self.pair(probe, phase, phase, (tick-first)//2, "physical", tick=tick)
                if tick < len(actions):
                    probe.advance(actions[tick], inputs[tick])

    def finish(self, summary_dir):
        require((self.frames, len(self.rows)) == (48, 52), "Workload mismatch")
        rows = sorted(self.rows, key=lambda row: (row["phase"] in ("occlusion", "mixed"),
                                                  row["phase"] == "mixed"))
        tasks = [f"packets/{r['task']}.json" for r in rows]
        self.out.json("private/capture_manifest.json", dict(rows=rows, frozen_robot_sha256=self.joint_hash,
                      depth="optical Z uint16 mm, zero invalid", masks="visible binary", frame_id="base_link"))
        self.out.json("public/manifest.json", dict(schema=SCHEMA, tasks=tasks))
        root = self.out.root / "public"
        transfer = public_manifest(root)
        self.out.json("public/transfer_manifest.json", transfer)
        require(verify_public(root) == tasks, "Transfer mismatch")
        results = dict(pairs=48, rgb_pngs=96, updates=52, reset_cases=12, dev=4, held_out=8,
                       clip_frames=24, occlusion_frames=8, mixed_pairs=4, mixed_tasks=8,
                       replay_commands=1187, max_replay_error=0, frozen_robot_resets=12,
                       public_files=len(transfer)+1, bytes_by_category=self.out.used,
                       bytes=sum(self.out.used.values()), elapsed_s=round(time.monotonic()-self.start, 3))
        self.out.summary(summary_dir, "capture_summary.json", results)
        self.out.summary(summary_dir, "asset_manifest.json", {k:v for k,v in transfer.items() if k.startswith("assets/")})
        self.out.summary(summary_dir, "transfer_manifest.json", transfer)
        return results


def capture(out_dir, summary_dir=None):
    out = Budget(out_dir, fresh=True)
    for name, data in verified_assets():
        out.write("public/"+name, data)
    probe = StrictStereoProbe(REGIME, HEAD)
    for name in ("scene.xml", "execution.json"):
        require((probe.prepared / name).read_bytes() == (B2 / name).read_bytes(), "Nominal B2 only")
    scene = overlay_xml((B2 / "scene.xml").read_bytes())
    run = Capture(out)
    for name, xml, operation in (("fixtures", fixture_xml(scene), run.fixtures), ("replay", scene, run.replay)):
        path = out.write(f"tmp/{name}/scene.xml", xml)
        config = out.write(f"tmp/{name}/execution.json", (B2 / "execution.json").read_bytes())
        # The pinned rig loader omits encoding on its UTF-8 MakeHuman and controller files.
        # Limit the override to rig reads during setup on GBK Windows hosts.
        read = Path.read_text

        def read_rig(file, encoding=None, **kwargs):
            if file.suffix in (".mhskel", ".mhw", ".py") and encoding is None:
                encoding = "utf-8"
            return read(file, encoding=encoding, **kwargs)

        with ExitStack() as stack:
            stack.enter_context(patch.object(sys, "dont_write_bytecode", True))
            with patch.object(Path, "read_text", read_rig):
                stack.enter_context(probe.open(path, json.loads(config.read_bytes())))
            operation(probe)
        print(name, run.frames, "pairs", sum(out.used.values()), "bytes", flush=True)
    return run.finish(summary_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path)
    args = parser.parse_args()
    print(json.dumps(capture(args.out_dir, args.summary_dir)))
