"""Private, bounded C3b evaluator. Only AtomicResult crosses into the development operator."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw

from c2_worker import read_packet
from c3_audit import ARCHIVE, PINS, attest, evidence
from c3_contracts import AtomicCall
from c3_mujoco import C3MuJoCo, SCENE
from c3_operator import attempt
from c3_runner import _log_value, load_vision
from c3_tools import C3Tools
from c3_tracking import MAX_PROPAGATION_S, difference, geometry, matrix
from c3_vision_client import PerceptionInfraFailure, decode_pose, engine_digest
from hardware_contracts import HEAD, CameraCalibration, HardwareObservation, RobotJointState
from perception import encode, pose_matrix, require, sha256, verify_public

DESTINATION = Path(os.environ.get("C3_OUTPUT_ROOT", "D:/Logs/HRI-Eval/milestone_c3"))
PUBLIC = Path(os.environ.get("C3_PUBLIC_ROOT", ARCHIVE / "c2_latest/public"))
SCORING = b"development-v2: 1kHz pickup 2s, shared 300ms, release, retention 2s, retreat >120mm"


def check_storage(destination):
    require(destination.is_absolute() and destination.resolve() == destination, "Redirected destination")
    if os.name == "nt":
        require(destination.drive == "D:", "Physical D: required")
    while not destination.exists():
        require(destination.parent != destination, "Missing destination mount")
        destination = destination.parent
    require(destination.is_dir() and shutil.disk_usage(destination).free >= 10*2**30+500*2**20,
            "Storage reserve")


class Artifacts:
    def __init__(self, run_id):
        require(re.fullmatch("[A-Za-z0-9_-]{1,64}", run_id), "Invalid run ID")
        self.root = DESTINATION/run_id
        require(self.root.resolve() == self.root, "Redirected run")
        check_storage(DESTINATION)
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root/"tmp").mkdir()
        for key in ("TMP", "TEMP", "TMPDIR"):
            os.environ[key] = str(self.root/"tmp")

    def write(self, name, content):
        path = self.root/name
        require(path.parent == self.root and path.resolve() == path, "Redirected artifact")
        used = sum(p.stat().st_size for p in self.root.rglob("*") if p.is_file())
        require(used+len(content) < 500*2**20 and
                shutil.disk_usage(self.root).free >= 10*2**30+len(content)+65536, "Storage guard")
        with path.open("xb") as stream:
            stream.write(content)


class TrialStop(Exception):
    """A public tool or clock limit ends this attempt without affecting later trials."""


def fixture(name):
    # These reset and mixed fixtures share the frozen C1 encoder sample.
    packet = read_packet(PUBLIC, name)
    record = json.loads((ARCHIVE/"c1_latest/public/0000.json").read_bytes())
    enc = record["joints"]
    joints = RobotJointState(*(tuple(enc[k]) for k in ("position_rad", "velocity_rad_s", "torque_nm", "names")))
    require(sha256(np.asarray(joints.position_rad, "<f8").tobytes()) ==
            "f05c4223b034f83fffe3f1bfe804a04d0160a41581d975b289173ea0dd29545c", "Frozen encoder mismatch")
    cameras = tuple(CameraCalibration(c["name"], tuple(map(tuple, c["K"])),
                    tuple(map(tuple, c["T_base_from_cam"]))) for c in record["cameras"][:2])
    require(packet.timestamp_s == 0 and packet.K == cameras[0].K and
            cameras[0].T_base_from_cam == packet.T_base_from_left, "Calibration mismatch")
    return packet.asset_id, HardwareObservation("", "", packet.timestamp_s, cameras,
            tuple(getattr(packet, eye).tobytes() for eye in HEAD), joints, ())


def errors(reference, measured, asset):
    d, r = difference(reference, measured, geometry(asset)[0])
    return dict(mm=float(d*1000), deg=r)


def compare(client, tasks, warmups, smoke):
    rows = []
    half = ARCHIVE/"c2c_r2_results/predictions_c2c_r2_half"
    for i in ([0] if smoke else [*range(12), *range(44, 52)]):
        name = tasks[i]
        asset, obs = fixture(name)
        client.reset()
        _, visual, hand = client.infer(obs, asset)
        original = json.loads((half/Path(name).name).read_bytes())
        key = sha256((PUBLIC/name).read_bytes())
        row = dict(asset=asset, packet=key, rgbd=original["quality"]["status"],
                   encoder_fk=visual.quality, palm=bool(hand.palm), wrist=bool(hand.wrist))
        if i in (0, 45):
            worker = warmups[key]
            row["worker_replay"] = worker["status"]
            if worker["pose"] and original.get("estimated_object"):
                row["worker_delta"] = errors(pose_matrix(original["estimated_object"]),
                                             matrix(decode_pose(worker["pose"])), asset)
        if visual.pose:
            measured = matrix(visual.pose)
            if original.get("estimated_object"):
                row["exclusion_delta"] = errors(pose_matrix(original["estimated_object"]), measured, asset)
            truth = np.array(json.loads((ARCHIVE/"c2_latest/private/ground_truth"/Path(name).name)
                                        .read_bytes())["pose"])
            row["error"] = errors(truth, measured, asset)
            row["flip"] = bool(geometry(asset)[0] == "roll_x_180" and truth[:3, 0] @ measured[:3, 0] < 0)
        rows.append(row)
        client.close()
        row["rpc"] = client.drain_telemetry()
    return rows


def sparse(client):
    client.reset()
    times, statuses = [], []
    with C3MuJoCo() as env:
        for index in range(12):
            if index:
                for _ in range(10):
                    require(env.wait_tick() is None, "Sparse physics stop")
            obs = env.capture()
            start = time.monotonic()
            visual = client.object(obs, "fork_v1")
            times.append(time.monotonic()-start)
            statuses.append(visual.quality)
    client.close()
    p50, p95 = np.percentile(times, [50, 95])
    return dict(seconds=times, p50_s=float(p50), p95_s=float(p95), statuses=statuses,
                rpc=client.drain_telemetry(),
                stale=statuses.count("STALE"), passed=bool(p50 <= 5 and p95 <= 8 and "STALE" not in statuses))


def truth_pose(env):
    base, obj = env._data.body("pelvis"), env._data.body("fork")
    result = np.eye(4)
    rotation = base.xmat.reshape(3, 3).T
    result[:3, :3] = rotation @ obj.xmat.reshape(3, 3)
    result[:3, 3] = rotation @ (obj.xpos-base.xpos)
    return result


class Transfer:
    """Score contacts at 1 kHz, independently of the actor and public sensors."""

    def __init__(self, env):
        m, d = env._model, env._data
        self.fork = m.body("fork").id
        self.weight = -m.opt.gravity[2]*m.body_mass[self.fork]
        self.robot = m.body_rootid == m.body("pelvis").id
        self.names = [m.body(i).name for i in range(m.nbody)]
        self.wrist = d.body("human_wrist.L").xpos.copy()
        self.initial = d.xpos[self.fork, 2]
        self.release = self.palm = None
        self.rows = []
        self.unsafe = False

    def opening(self, env):
        self.release = len(self.rows)
        self.palm = env._data.body("right_hand_C_MC").xpos.copy()

    def sample(self, m, d):
        obj = self.fork
        origin = d.xpos[obj]
        rotation = d.xmat[obj].reshape(3, 3)
        wrist = d.body("human_wrist.L").xpos
        rel = wrist-origin
        safe = rotation[:, 0] @ rel >= np.cos(np.pi/6)*np.linalg.norm(rel)
        v = d.joint("fork_free").qvel
        speed = np.linalg.norm(v[:3]-(wrist-self.wrist)/m.opt.timestep)
        self.wrist = wrist.copy()
        fingers, pads = set(), set()
        up, robot, external = 0., 0, False
        force = np.empty(6)
        for i, c in enumerate(d.contact):
            a, b = m.geom_bodyid[c.geom]
            if obj not in (a, b):
                if self.robot[a] != self.robot[b]:
                    self.unsafe = True
                continue
            other = b if a == obj else a
            name = self.names[other]
            mj.mj_contactForce(m, d, i, force)
            if self.robot[other]:
                robot += 1
                if force[0] > .05 and name in ("right_thumb_DP", "right_index_DP"):
                    pads.add(name)
            elif name.startswith("human_finger") and name.endswith(".L"):
                x, y, z = rotation.T @ (c.pos-origin)
                if not (safe and .053 <= x <= .132 and abs(y) <= .009 and abs(z) <= .0035):
                    self.unsafe = True
                if force[0] > .05:
                    fingers.add(name.split("-")[0])
                up += (1 if b == obj else -1)*(c.frame.reshape(3, 3)[:, 2] @ force[:3])
            else:
                external = True
                if name.startswith("human_"):
                    self.unsafe = True
        support = ("human_finger1" in fingers and len(fingers) >= 2 and safe
                   and up >= .7*self.weight and speed < .05 and not external)
        rise = origin[2]-self.initial
        pickup = len(pads) == 2 and not external and not fingers and rise > .100
        shared = support and len(pads) == 2
        retained = support and not robot and speed < .025 and np.linalg.norm(v[3:]) < .5
        self.rows.append((pickup, shared, retained, external, robot, up, rise, speed))

    def report(self, env):
        if not self.rows:
            return dict(passed=False, physical_samples=0)
        rows = np.asarray(self.rows)
        rel = self.release or 0
        retreat = (np.linalg.norm(env._data.body("right_hand_C_MC").xpos-self.palm)
                   if self.palm is not None else 0.)
        # Contiguous airborne pickup, load before the first opening command,
        # then continuous exclusive support throughout the final two seconds.
        edges = np.diff(np.r_[0., rows[:self.release, 0], 0.])
        pickup = max(np.flatnonzero(edges < 0)-np.flatnonzero(edges > 0), default=0)
        before = rows[max(0, rel-300):rel]
        tail = rows[-2000:]
        complete = (len(rows) == env.ticks*20 and rel >= 300 and len(rows)-rel >= 2000)
        separated = np.flatnonzero(rows[rel:, 4] == 0)
        clear = rows[rel+separated[0]:] if rel and separated.size else rows[:0]
        physical = (complete and not self.unsafe and pickup >= 2000 and before[:, 1].all()
                    and len(clear) >= 2000 and not clear[:, 4].any()
                    and tail[:, 2].all() and rows[-1, 5] > .8*self.weight
                    and not rows[rel:, 3].any() and rows[rel:, 6].min() > .025 and retreat > .12)
        return dict(passed=bool(physical), physical_samples=len(rows), unsafe=self.unsafe,
                    weight_n=float(self.weight), pickup_ms=int(pickup), opening_s=rel*.001 if rel else None,
                    shared_ms=int(before[:, 1].sum()), retained_ms=int(tail[:, 2].sum()),
                    min_shared_n=float(before[:, 5].min()) if rel else None,
                    min_retained_n=float(tail[:, 5].min()), final_up_n=float(rows[-1, 5]),
                    final_rise_mm=float(rows[-1, 6]*1000), retreat_mm=float(retreat*1000),
                    tail_robot_contacts=int(tail[:, 4].sum()), tail_max_speed=float(tail[:, 7].max()),
                    separated_ms=len(clear), post_separation_contacts=int(clear[:, 4].sum()),
                    final_robot_contacts=int(rows[-1, 4]), final_external=bool(rows[-1, 3]))


def overlay(obs, truth, predicted):
    from io import BytesIO
    image = Image.frombytes("RGB", (1280, 960), obs.rgb[0])
    draw = ImageDraw.Draw(image)
    camera = obs.cameras[0]
    projection = np.asarray(camera.K) @ np.linalg.inv(camera.T_base_from_cam)[:3]
    for pose, color, width in ((truth, "lime", 7), (predicted, "magenta", 3)):
        if pose is None:
            continue
        uv = projection @ pose @ np.array([[-.065, 0, 0, 1], [.139, 0, 0, 1]]).T
        if (uv[2] > .001).all():
            draw.line([tuple(v) for v in (uv[:2]/uv[2]).T], fill=color, width=width)
    draw.rectangle((14, 14, 482, 52), fill="#101722")
    for x, label, color in ((26, "Evaluator only", "white"), (186, "Reference", "lime"),
                            (335, "Estimate", "magenta")):
        draw.text((x, 21), label, fill=color, font_size=20)
    output = BytesIO()
    image.save(output, "JPEG", quality=88)
    return output.getvalue()


def trial(client, output, index):
    client.reset()
    rpc = client.drain_telemetry()
    with C3MuJoCo() as env:
        tools = C3Tools(env, client, evaluation=True)
        tracker = tools.tracker
        transfer = Transfer(env)
        env._physics_listener = transfer.sample
        trace, samples = [], []
        anchor_truth = None
        tick = env.sensor_listener

        def measure():
            nonlocal anchor_truth
            tick()
            if tracker.anchor is not None:
                actual = truth_pose(env)
                if anchor_truth is None:
                    anchor_truth = np.linalg.inv(tracker.wrist) @ actual
                prediction = tracker.wrist @ tracker.anchor
                drift, slip = difference(tracker.wrist @ anchor_truth, actual, "roll_x_180")
                samples.append(dict(t=env.timestamp_s, slip_mm=float(1000*drift), slip_deg=slip,
                                    **errors(actual, prediction, "fork_v1")))

        env.sensor_listener = measure

        def call(tool, **args):
            nonlocal anchor_truth
            action = AtomicCall(str(tools.calls+1), tool, json.dumps(args))
            if tool == "set_hand" and args["command"] == "open" and args["arm"] == "right":
                transfer.opening(env)
            result = tools.dispatch(action)
            rpc.extend(dict(item, turn=tools.calls) for item in client.drain_telemetry())
            if result.error and result.error.code == "PERCEPTION_INFRA_FAILURE":
                raise PerceptionInfraFailure()
            if result.error and result.error.code == "PHYSICS_FAULT":
                raise RuntimeError("Physics fault")
            row = dict(tool=tool, arguments=args, result=_log_value(result), state=tracker.state,
                       invalidation=tracker.reason)
            if tool == "locate_object" and result.data:
                actual = truth_pose(env)
                if tracker.anchor is not None and anchor_truth is None:
                    anchor_truth = np.linalg.inv(tracker.wrist) @ actual
                predicted = matrix(result.data.pose) if result.data.pose else None
                if predicted is not None:
                    row["error"] = errors(actual, predicted, "fork_v1")
                if anchor_truth is not None:
                    row["slip_deg"] = difference(tracker.wrist @ anchor_truth, actual, "roll_x_180")[1]
                output.write(f"trial{index:02d}_call{tools.calls:02d}.jpg",
                             overlay(env.capture(), actual, predicted))
            trace.append(row)
            if result.status == "budget_exhausted":
                raise TrialStop(result.error.code)
            return result

        try:
            stop = attempt(call, index < 3)
        except TrialStop as exc:
            stop = str(exc)
        located = [r for r in trace if r["tool"] == "locate_object"]
        # A failed tool can leave the previous tracker state in place. Score
        # only estimates actually returned to the operator on distinct captures.
        propagated = [r["error"] for r in located if (r["result"]["data"] or {}).get("propagated")]
        recoveries = []
        for prior, current in zip(located, located[1:]):
            fk = (prior["result"]["data"] or {}).get("propagated")
            visual = current["result"]["data"] or {}
            if fk and visual.get("grasp_anchored") and visual["visual_valid"]:
                t = current["result"]["timestamp_s"]
                recoveries.append(dict(delay_s=round(t-fk["propagated_s"], 9),
                                       anchor_age_s=round(t-fk["anchor_capture_s"], 9)))
        recovered = (bool(propagated) and len(recoveries) == len(propagated)
                     and all(r["delay_s"] > 0 and r["anchor_age_s"] <= MAX_PROPAGATION_S for r in recoveries))
        physical = transfer.report(env)
        success = stop == "withdrawn" and physical["passed"]
        reset = located[0]["result"]["data"] or {}
        summary = dict(stop=stop, reset_quality=reset.get("quality"), anchor=anchor_truth is not None,
                       propagated=propagated, recoveries=recoveries, physical=physical,
                       recovery=recovered, handover=bool(success), sim_s=env.timestamp_s,
                       max_slip_deg=max((r.get("slip_deg", 0.) for r in samples+located), default=0.),
                       slip_detected=any(r["invalidation"] in ("visual_disagreement", "wrench",
                                         "redistribution") for r in trace),
                       false_propagation=sum((r.get("slip_deg", 0.) > 10 or r.get("error", {}).get("deg", 0.) > 10
                                             or r.get("error", {}).get("mm", 0.) > 5) and
                                             bool((r["result"]["data"] or {}).get("propagated")) for r in located))
    client.close()
    rpc.extend(client.drain_telemetry())
    summary["rpc"] = rpc
    output.write(f"trial{index:02d}.json", encode(dict(summary=summary, turns=trace, fk_diagnostics=samples)))
    return summary


def nominal_successes(trials):
    return sum(t["handover"] and t["stop"] == "withdrawn" and t["physical"]["passed"]
               for t in trials[:3])


def recovery_passed(trials):
    # Demonstrate recovery during nominal transport. Each trial already checks
    # every returned propagation against its next visual capture and deadline.
    return (any(t["propagated"] for t in trials[:3])
            and all(t["recovery"] for t in trials if t["propagated"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory-digest", required=True)
    parser.add_argument("--port", type=int, default=18763)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--run-id")
    args = parser.parse_args()
    output = None if args.smoke else Artifacts(args.run_id or "")
    client = load_vision("c2c_gpu", evaluation=True, connection=dict(port=args.port,
                         token=os.environ.pop("C3_VISION_TOKEN"), expected_digest=engine_digest(args.inventory_digest)))
    health = client.health()
    startup = client.drain_telemetry()
    tasks = verify_public(PUBLIC)
    require(sha256((PUBLIC/"transfer_manifest.json").read_bytes()) == PINS[0], "Wrong fixtures")
    if output:
        report = evidence(args.inventory_digest, SCENE.read_bytes(), SCORING)
    rows = compare(client, tasks, health["fixtures"], args.smoke)
    if args.smoke:
        print(json.dumps(rows))
        require(rows[0]["encoder_fk"] == "VALID", "Smoke abstention")
        return
    output.write("consistency.json", encode(rows))
    latency = sparse(client)
    output.write("latency.json", encode(latency))
    trials = [trial(client, output, i) for i in range(10)]
    propagated = [e for row in trials for e in row["propagated"]]
    stats = {k: np.percentile([e[k] for e in propagated], [50, 95]).tolist()
             for k in ("mm", "deg")} if propagated else None
    summary = dict(run_id=args.run_id, source_digest=report["source_digest"], source_commit=report["source_commit"],
                   health=health, startup_rpc=startup, comparison_rpc=[row["rpc"] for row in rows],
                   trials=trials, latency=latency, propagation_p50_p95=stats,
                   anchors=sum(t["anchor"] for t in trials), nominal_successes=nominal_successes(trials),
                   anti_leak_verified=False)
    summary["checks"] = dict(
        latency=latency["passed"], anchors=summary["anchors"] >= 9,
        valid_sparse=latency["statuses"].count("VALID"),
        valid_live_resets=sum(t["reset_quality"] == "VALID" for t in trials),
        valid_reset_and_mixed=sum(r["encoder_fk"] == "VALID" for r in rows),
        direction_flips=sum(r.get("flip", False) for r in rows),
        worker_status_match=all(r["worker_replay"] == r["rgbd"] for r in rows if "worker_replay" in r),
        propagation=bool(stats and stats["mm"][0] <= 5 and stats["mm"][1] <= 5 and stats["deg"][1] <= 10),
        false_propagations=sum(t["false_propagation"] for t in trials),
        recovery=recovery_passed(trials), handovers=summary["nominal_successes"] == 3)
    runtime = encode(summary)
    output.write("report.json", runtime)
    output.write("audit.json", attest(dict(report, runtime_sha256=sha256(runtime))))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
