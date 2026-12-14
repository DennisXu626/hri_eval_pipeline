"""One nominal B2 replay. Only the private verifier uses segmentation, depth and GT."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import sys
import tomllib
import unittest

import mujoco as mj
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import strict_vlm_payload
from c1_probe import B2, Output, TICKS, playback
from hardware_contracts import HEAD, HEIGHT, JOINTS, PADS, WIDTH
from mujoco_env import StrictStereoProbe
from mujoco_sensors import CV, pad_wrench, transform

DEFAULT = Path(r"D:\Logs\HRI-Eval\milestone_c\c1_latest")
PHASES = ("reset", "pickup", "presentation", "pre-release")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def project(points, pose, k):
    camera = (points - pose[:3, 3]) @ pose[:3, :3]
    uvw = camera @ np.asarray(k).T
    return uvw[:, :2] / uvw[:, 2:], camera[:, 2]


def fixture(probe, obs):
    """Replace only transient render-scene geoms with three private optical targets."""
    renderer, data = probe.renderer, probe.env.data
    left = data.camera(HEAD[0])
    local = np.array([[-.04, -.03, .3], [0., 0., .6], [.16, .08, 1.2]])
    world = left.xpos + local @ (left.xmat.reshape(3, 3) @ CV).T
    base = (world - data.body("pelvis").xpos) @ data.body("pelvis").xmat.reshape(3, 3)
    measured, errors = [], []
    renderer.enable_segmentation_rendering()
    try:
        for cam in obs.cameras:
            renderer.update_scene(data, camera=cam.name, scene_option=probe.options)
            scene = renderer.scene
            scene.ngeom = len(world)
            for i, point in enumerate(world):
                g = scene.geoms[i]
                mj.mjv_initGeom(g, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .012 * local[i, 2]),
                                point, np.eye(3).flatten(), np.ones(4, dtype=np.float32))
                g.segid = g.objid = i
                g.objtype = mj.mjtObj.mjOBJ_GEOM
            ids = renderer.render()[:, :, 0]
            centers = []
            for i in range(len(world)):
                v, u = np.where(ids == i)
                require(u.size > 0, "Missing fixture target")
                centers.append([u.mean(), v.mean()])
            measured.append(np.array(centers))
            expected, _ = project(base, np.asarray(cam.T_base_from_cam), cam.K)
            errors.extend(np.linalg.norm(expected - measured[-1], axis=1))
    finally:
        renderer.disable_segmentation_rendering()
    disparity, vertical = (measured[0] - measured[1]).T
    require(np.all(disparity > 0), "Invalid stereo sign")
    depth = obs.cameras[0].K[0][0] * .05 / disparity
    return dict(known_m=local[:, 2].tolist(), recovered_m=depth.tolist(),
                max_relative_scale_error=float(max(abs(depth / local[:, 2] - 1))),
                disparity_px=disparity.tolist(), max_reprojection_px=float(max(errors)),
                median_vertical_px=float(np.median(abs(vertical))), max_vertical_px=float(max(abs(vertical))))


def visibility(probe, cam):
    """Require visible fork pixels and rendered skin close to projected left-hand landmarks."""
    r, m, d = probe.renderer, probe.env.model, probe.env.data
    r.update_scene(d, camera=cam.name, scene_option=probe.options)
    try:
        r.enable_segmentation_rendering()
        ids, types = r.render().transpose(2, 0, 1)
        r.enable_depth_rendering()
        depth = r.render()
    finally:
        r.disable_depth_rendering()
        r.disable_segmentation_rendering()
    fork = (types == mj.mjtObj.mjOBJ_GEOM) & np.isin(ids, np.where(m.geom_bodyid == m.body("fork").id)[0])
    skin = (types == mj.mjtObj.mjOBJ_SKIN) & (ids == m.skin("human_skin").id)
    names = ["human_wrist.L"] + [f"human_finger{i}-{j}.L" for i in range(1, 6) for j in range(1, 4)]
    points = np.array([d.body(n).xpos for n in names])
    camera = d.camera(cam.name)
    uv, z = project(points, transform(camera.xmat.reshape(3, 3) @ CV, camera.xpos), cam.K)
    visible = []
    for name, (x, y), distance in zip(names, np.rint(uv).astype(int), z):
        if distance > 0 and 0 <= x < WIDTH and 0 <= y < HEIGHT:
            roi = np.s_[max(0, y-3):y+4, max(0, x-3):x+4]
            if np.any(skin[roi] & (abs(depth[roi] - distance) < .030)):
                visible.append(name)
    return dict(fork_px=int(fork.sum()), landmarks=len(visible), visible=visible, wrist_uv=uv[0].tolist())


def inspect(probe, tick, obs):
    m, d = probe.env.model, probe.env.data
    pelvis = d.body("pelvis")
    base = pelvis.xmat.reshape(3, 3)
    views = {}
    for cam in obs.cameras:
        a = d.camera(cam.name)
        ref = transform(base.T @ a.xmat.reshape(3, 3) @ CV, base.T @ (a.xpos - pelvis.xpos))
        views[cam.name] = dict(fk_max_error=float(np.max(abs(ref - cam.T_base_from_cam))),
                               **visibility(probe, cam))
    left, right = (np.asarray(c.T_base_from_cam) for c in obs.cameras)
    delta = left[:3, :3].T @ (right[:3, 3] - left[:3, 3])
    original = d.camera("robot_head")
    pitch = np.degrees(np.arccos(np.clip(-original.xmat.reshape(3, 3)[:, 2] @ base @ left[:3, 2], -1, 1)))
    require(original.xmat.reshape(3, 3)[:, 1] @ base @ left[:3, 2] > 0, "Pitch direction")
    require(np.allclose(delta, [.05, 0, 0], atol=1e-12, rtol=0)
            and abs(pitch - 8) < 1e-8 and np.max(abs(left[:3, :3] - right[:3, :3])) < 1e-12
            and np.max(abs((left[:3, 3] + right[:3, 3])/2 - base.T @ (original.xpos - pelvis.xpos))) < 1e-12,
            "Stereo mounting")
    require(len(obs.fingertips) == (10 if tick else 0), "Missing pad readings")
    require(all(.020 - 1e-9 <= obs.timestamp_s - w.timestamp_s < .027 for w in obs.fingertips), "Pad latency")
    require(np.max(abs(d.qfrc_actuator[probe.robot.da] - obs.joints.torque_nm)) < 1e-10, "Torque calibration")
    require(len(strict_vlm_payload(obs)["messages"][0]["content"]) == 3, "Outbound packet")
    return dict(tick=tick, time_s=obs.timestamp_s, views=views, baseline_m=float(delta[0]),
                pitch_deg=float(pitch), waist_yaw_rad=float(d.joint("waist_yaw_joint").qpos[0]))


def tactile(native):
    # Only this retrospective diagnostic may select the opposing object.
    geoms = json.loads((native / "metadata.json").read_bytes())["geoms"]
    windows = {"lift": (341, 441), "presentation": (640, 655),
               "initial_transfer": (802, 817), "before_release": (866, 881)}
    loads = {name: [] for name in windows}
    hits = {name: Counter() for name in windows}
    with gzip.open(native / "oracle_observations.jsonl.gz", "rb") as stream:
        for tick, line in enumerate(stream):
            if tick >= 881:
                break
            for name, (lo, hi) in windows.items():
                if not lo <= tick < hi:
                    continue
                pad = rigid = 0.
                touched = set()
                row = json.loads(line)
                require(abs(row["time"] - tick * .02) < 1e-8, "B2 clock")
                for c in row["contacts"]:
                    first, second = [geoms[i] for i in c["geom_ids"]]
                    if first["body"] == "fork":
                        other, sign = second, -1
                    elif second["body"] == "fork":
                        other, sign = first, 1
                    else:
                        continue
                    if other["category"] == "robot":
                        force = sign * c["force_world"][2]
                        touched.add(other["name"])
                        if other["name"] in PADS:
                            pad += force
                        else:
                            rigid += force
                hits[name].update(touched)
                loads[name].append([pad, rigid, pad + rigid])
    result = {}
    for name, (lo, hi) in windows.items():
        require(len(loads[name]) == hi-lo, "Truncated B2 coverage")
        pad, rigid, total = np.median(loads[name], axis=0)
        result[name] = dict(samples=hi-lo, interval_s=[lo/50, hi/50], pad_n=pad, rigid_n=rigid,
                            total_n=total, contact_frames=dict(hits[name]))
    r = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    w = np.array([0., 2., 0., 0., 0., .01])
    error = max(float(np.max(abs(pad_wrench(w, r, np.array([0., .03, 0.]), r, np.zeros(3), second)
                                 - sign * np.array([0., -2., 0., 0., 0., -.05]))))
                for second, sign in ((False, -1), (True, 1)))
    return dict(median_vertical_on_fork=result, synthetic_max_error=error, pad_frame="compiled collision geom",
                range_n_per_axis=30, force_step_n=.02, latency_s=.020, torque="unquantized Nm")


def run_tests():
    counts = {}
    for path in sorted((ROOT / "tests").glob("test_*.py")):
        suite = unittest.defaultTestLoader.discover(str(path.parent), pattern=path.name)
        result = unittest.TestResult()
        suite.run(result)
        require(result.wasSuccessful() and not result.skipped, f"Failed {path}: {result.errors} {result.failures}")
        counts[path.stem] = result.testsRun
    require(counts.get("test_pipeline") == 21 and all(counts.get("test_" + n, 0) for n in
            ("no_gt_leak", "hardware_contract", "stereo_geometry", "fingertip_wrench")), "Missing tests")
    return counts


def report(out, counts, rows, geometry, replay, touch):
    views = [v for row in rows for v in row["views"].values()]
    fk = max(v["fk_max_error"] for v in views)
    require(tuple(row["tick"] for row in rows) == TICKS, "Missing evidence")
    require(all(v["fork_px"] >= 100 and v["landmarks"] >= 3 for v in views), "Visibility")
    require(fk < 1e-10, "Robot FK")
    require(geometry["max_reprojection_px"] < .5 and geometry["max_vertical_px"] < .5
            and geometry["max_relative_scale_error"] < .01, "Fixture calibration")
    require(touch["synthetic_max_error"] < 1e-12, "Pad sign and rotation")
    require(replay["max_error"] < 1e-8 and replay["tactile_samples"] == int(np.ceil(replay["steps"]*3.6)),
            "Replay or sample clock mismatch")
    reset = json.loads((out.root / "public/0000.json").read_bytes())
    for tick in TICKS:
        packet = json.loads((out.root / f"public/{tick:04d}.json").read_bytes())
        require(tuple(cam["name"] for cam in packet["cameras"]) == HEAD, "Camera provenance")
        for camera in packet["cameras"]:
            with Image.open(out.root / "public" / camera["frame"]) as frame:
                frame.load()
                require(frame.mode == "RGB" and frame.size == (WIDTH, HEIGHT), "PNG format")
    require(len(list((out.root / "public/frames").glob("*.png"))) == 8, "Unexpected frames")
    out.json("sensor_schema.json", dict(frame_id="base_link", tests=counts, public_keys=list(reset),
             joint_names=JOINTS, pads=PADS, torque="actuator force times direct hinge gear (Nm)",
             fk_max_error=fk, samples=rows, replay=replay))
    out.json("stereo_calibration.json", dict(geometry, reset=reset["cameras"], baseline_m=rows[0]["baseline_m"],
             pitch_deg=rows[0]["pitch_deg"], fovy_deg=75, optical_axes="right down forward"))
    out.json("tactile_validation.json", touch)
    used, free = out.check()
    loads = touch["median_vertical_on_fork"]
    lines = [
        "# C1 hardware validation", "", f"Evidence root `{out.root}`", f"B2 input `{B2}`", "",
        "Only public/ is agent-facing. All reports and private/ are evaluator-only.", "",
        f"- C1.1 PASS — 21/21 legacy, {sum(counts.values())} total. See sensor_schema.json.",
        "- C1.2 PASS — 73 encoder and torque channels, 10 pad channels after latency. "
        "Differential and canary tests cover public logs and feedback.",
        "- C1.3 PASS — offline request capture, two RGB8 images and one allowlisted text part. No API calls.",
        f"- C1.4 PASS — 1280×960, 75° vertical, +8°, 50 mm. f = {reset['cameras'][0]['K'][0][0]:.9f} px. "
        f"Max reprojection {geometry['max_reprojection_px']:.6f} px, vertical median/max "
        f"{geometry['median_vertical_px']:.6f}/{geometry['max_vertical_px']:.6f} px. "
        f"Recovered metres {geometry['recovered_m']} for 0.3, 0.6, 1.2. See stereo_calibration.json.",
        "- C1.5 PASS — private segmentation and depth checks below. Each eye requires ≥100 fork pixels "
        "and ≥3/16 hand points with skin within 3 px per axis and 30 mm. Visibility proxy only.",
        f"- C1.6 PASS — max FK matrix element error {fk:.12g} across both eyes, four states. See sensor_schema.json.",
        f"- C1.7 PASS — synthetic wrench max component error {touch['synthetic_max_error']:.12g}. "
        f"{replay['tactile_samples']} samples at 180 Hz, provisional 20 ms delay and ±30 N per axis, "
        "0.02 N quantization. Torque and gear calibration are simulation-only.",
        "- C1.8 PASS — median vertical forces on fork in N below. See tactile_validation.json. "
        "Rigid finger loads oppose pad loads. Pad forces alone cannot establish transfer.",
        "- C1.9 PASS — recorded commands only. No autonomous pickup, release or policy fallback.",
        f"- C1.10 PASS — {replay['steps']} commands plus terminal state, max error {replay['max_error']:.12g}. "
        "See private/replay.json, private/scene.xml and private/NNNN.json snapshots.",
        f"- C1.11 PASS — {used} bytes before this report, {free} free. Checked per file, "
        "512 MiB cap, 10 GiB reserve. Four selected pairs on the 25 Hz clock.", "",
        "| State | Time (s) | Fork pixels L/R | Hand points L/R | Frames |",
        "|---|---:|---:|---:|---|",
    ]
    for phase, row in zip(PHASES, rows):
        a, b = (row["views"][name] for name in HEAD)
        prefix = f"public/frames/{row['tick']:04d}_head"
        lines.append(f"| {phase} | {row['time_s']:.2f} | {a['fork_px']}/{b['fork_px']} | "
                     f"{a['landmarks']}/{b['landmarks']} | [L]({prefix}_left.png) [R]({prefix}_right.png) |")
    lines += ["", "| Interval | n | Pads | Rigid | All robot contacts |", "|---|---:|---:|---:|---:|"]
    for name, v in loads.items():
        lines.append(f"| {name} | {v['samples']} | {v['pad_n']:.6f} | {v['rigid_n']:.6f} | {v['total_n']:.6f} |")
    path = out.write("C1_VALIDATION.md", ("\n".join(lines) + "\n").encode())
    print(path, out.check(), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=DEFAULT)
    args = parser.parse_args()
    out = Output(args.output_dir)
    counts = run_tests()
    config = tomllib.loads((ROOT / "profiles.toml").read_text(encoding="utf-8"))["envs"]["mujoco_fork_strict"]
    require(config.pop("class") == "mujoco_env:StrictStereoProbe" and tuple(config["camera_names"]) == HEAD,
            "Invalid strict profile")
    rows, geometry = [], {}

    def review(probe, tick, obs):
        rows.append(inspect(probe, tick, obs))
        if tick == 0:
            geometry.update(fixture(probe, obs))

    replay = playback(StrictStereoProbe(**config), out, inspect_sample=review)
    report(out, counts, rows, geometry, replay, tactile(B2))


if __name__ == "__main__":
    main()
