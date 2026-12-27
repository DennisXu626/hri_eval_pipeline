"""Execute the offline C3 demonstration and render its bounded evidence package."""

import argparse
from dataclasses import asdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from c3_biomech import Biomechanics
from c3_contracts import AtomicCall, HumanHandResult, Pose, VisualEstimate
from c3_demo_control import nominal_handover
from c3_demo_render import (
    BACKGROUND, CYAN, FRAME_MS, GOLD, GREEN, MUTED, ORIGINAL, OUTPUT, PANEL, PROFILE,
    RECORDED, RED, WHITE, Compositor, Profile, Spectator, Storage, encoder, evidence_frame,
    file_sha256, json_bytes, measure_frames, number, preview, text, verify_manifest, verify_video,
)
from c3_evaluate import PhysicsTrace, SAFE_CONE, manipulation_progress, score_episode
from c3_mujoco import CALIBRATION, SCENE
from c3_runner import _log_value, capture_demo
from c3_safety_physics import EXPOSURE_EVENTS, HARD_EVENTS, SafetyPhysics
from c3_scenarios import BaselineReceiverHook, make_platform, scenario_spec
from c3_tools import C3Tools, CIMockVision
from c3_tracking import InHandTracker
from perception_assets import PROMPTS


NAMES = ("scene_01_handle_first", "scene_02_bare_tines", "scene_03_guarded_tines")
OVERVIEW = "HRI_Local_Physical_Safety.mp4"
# M4 P02/P03 fork state, tested with a full anatomical receiver. The right
# W01 is a real collision guard and the fork retains its independent free joint.
FORK = np.array([.3402170784, -.4408091703, .9601193517,
                 .4046445172, .7102559677, .4170047905, -.3973742314])
INDEX_DISTAL = np.array([.29205189669835335, -.4731570260664092, 1.0780013270823925])
INDEX_ROT = (.7151371952100012, .16996360808558847, -.5877622122695153, -.3379744750447089)
RECEIVER_ARM = np.array([1.351721844210792, .2064889104903186, 1.3089969389957472,
                         .5011139887924558, 1.3962634015954636, -.16090469275924796,
                         -.08806090054817484])
RECEIVER_FINGERS = np.array([-.22784440213153534, -.10487490055673776, 1.304645662759173,
                             .5958424794934318, .9871252401204174, .46899694795771885,
                             .13496768542659432, .5784527635427295, .4286926697525721,
                             .6676912967322457, 1.2344867161385642, .5995136462824385,
                             .05760163148230143])
APPROACH = np.array([-.3364014499, -.2707696740, .9019522427])
BARE_RIGHT_ARM = np.array([-1.45, -.8, -1.1, 1., 0., 0., 0.])
CHALLENGE_MS = 20
BASELINE_CAMERA = ((.24, -.10, 1.04), 1.98, -66., -20.)
BASELINE_CLOSE = ((.49, -.29, 1.02), .61, -73., -13.)
FIXTURE_CAMERA = ((.30, -.13, 1.13), 1.86, -62., -20.)
FIXTURE_CLOSE = ((.32, -.45, 1.01), .33, -103., -10.)
BASELINE = "S0 P01   /   SCRIPTED PUBLIC CONTROLLER"
FIXTURE = "MATCHED P02/P03   /   SPECIALIZED PHYSICAL FIXTURE"


class NominalStereoFixture(CIMockVision):
    """Public estimate inputs from the finite M4 P01 detector fixture."""

    name = "m4_p01_scripted_estimates"
    rows = ("reset", (322, -301, 88), (322, -301, 128), (322, -301, 196),
            "covered", (324, -301, 196, 10, -1, 1.3), (349, -310, 236, 10, -1, 2),
            (380, -320, 259, 10, 0, 3), (419, -320, 259, 10, 0, 3),
            (419, -320, 261, 11, -1, 3))

    def __init__(self):
        self.estimates = iter(self.rows)

    def object(self, observation, asset):
        row = next(self.estimates, "covered")
        if asset != "fork_v1" or row == "covered":
            return VisualEstimate(None, 0., observation.timestamp_s, "NO_DETECTION")
        if row == "reset":
            position = (.321856386113315, -.30025476566188913, .08674908051802782)
            quaternion = (.01788070221362396, .9997901400564168, -.0027836782261689867, -.009602472069813137)
        else:
            position = tuple(float(v)*.001 for v in row[:3])
            quaternion = tuple(Rotation.from_euler("xyz", row[3:] or (5., 0., 0.), degrees=True)
                               .as_quat(scalar_first=True))
        return VisualEstimate(Pose(position, quaternion), .9, observation.timestamp_s, "VALID")

    def hand(self, observation):
        camera = observation.cameras[0]
        intrinsics, frame = np.asarray(camera.K), np.asarray(camera.T_base_from_cam)

        def estimate(u, v, disparity):
            ray = np.linalg.solve(intrinsics, (u, v, 1.))
            return tuple(frame[:3, 3] + frame[:3, :3] @ ray * (intrinsics[0, 0]*.05/disparity))

        palm, wrist = estimate(620, 127, 67), estimate(548, 74, 63)
        return HumanHandResult(Pose(palm, (1., 0., 0., 0.)), Pose(wrist, (1., 0., 0., 0.)),
                               (("wrist", wrist), ("palm", palm)), .9, 0., "unavailable")


def decision(at, action, source, result, *, end=None, parameters=None, display=""):
    return dict(at_ms=at, completed_ms=at if end is None else end, action=action, source=source,
                result=result, parameters=parameters or {}, display_parameters=display)


def dispatch_tools(platform, tools, task, transcript, robot, visual):
    def dispatch(tool, **kwargs):
        at = platform.ticks * FRAME_MS
        call = AtomicCall(str(len(transcript) + 1), tool, json.dumps(kwargs))
        task.command(call)
        result = tools.dispatch(call)
        task.opening_targets[:] = [False, False]
        logged = _log_value(result)
        transcript.append(dict(tool=tool, arguments=kwargs, result=logged))
        end = round(result.timestamp_s * 1000)
        display = kwargs.get("arm", kwargs.get("asset", ""))
        if "pose_6d" in kwargs:
            display += "   xyz " + " / ".join(f"{v:.3f}" for v in kwargs["pose_6d"][:3]) + " m"
        elif "command" in kwargs:
            display += f'   {kwargs["command"] if isinstance(kwargs["command"], str) else "joint targets"}'
        elif "timeout_s" in kwargs:
            display += f'   {kwargs["event"]}   {kwargs["timeout_s"]:.2f} s'
        robot.append(decision(at, tool, "scripted", result.status, end=end, parameters=kwargs, display=display))
        if tool == "locate_object" and result.data is not None:
            value = result.data
            source = "FK-propagated" if value.source == "fk_propagated" else "Scripted detector estimate"
            label = (f'{source}  /  {value.quality}  /  confidence {value.confidence:.2f}'
                     if value.pose else f'Scripted detector fixture  /  {value.quality}')
            visual.append(dict(at_ms=end, label=label, result=logged["data"]))
        return result
    return dispatch


def model_file(storage, model):
    path = storage.path("compiled_model.mjb")
    compiled = np.empty(mj.mj_sizeModel(model), dtype=np.uint8)
    mj.mj_saveModel(model, None, compiled)
    raw = compiled.tobytes()
    if not path.exists():
        storage.write(path.name, raw)
    elif path.read_bytes() != raw:
        raise ValueError("Scenes use different compiled physics")


def load_scene_recording(storage, name):
    meta = json.loads(storage.path(name + ".sensors.json").read_bytes())
    states = np.fromfile(storage.path(name + ".states.bin"), dtype="<f8").reshape(-1, meta["state_width"])
    if (not meta["complete"] or meta["state_ms"] != list(range(0, len(states) * FRAME_MS, FRAME_MS))
            or len(meta["command_ms"]) != meta["state_ms"][-1]
            or storage.path(name + ".commands.bin").stat().st_size != 8 * meta["command_width"] * len(meta["command_ms"])
            or not np.allclose(states[:, 0] * 1000, meta["state_ms"], atol=1e-6, rtol=0.)):
        raise ValueError("Incomplete or off-grid scene recording")
    return meta, list(zip(meta["state_ms"], states, strict=True))


def opening_state(platform, guard):
    """Place the complete receiver with a single rigid anatomical transform."""
    m, d = platform._model, platform._data
    fork = d.joint("fork_free")
    fork.qpos[:] = FORK
    fork.qpos[3:] /= np.linalg.norm(fork.qpos[3:])
    fork.qvel[:3] = .02 * APPROACH + [0., 0., .0981]
    receiver = platform._receiver
    receiver.apply_poses(d, receiver.pose(RECEIVER_FINGERS, RECEIVER_ARM))
    finger = int(m.body("human_finger2-3.L").mocapid[0])
    orientation = Rotation.from_quat(INDEX_ROT, scalar_first=True)
    rotation = orientation * Rotation.from_quat(d.mocap_quat[finger], scalar_first=True).inv()
    d.mocap_pos[:] = INDEX_DISTAL + rotation.apply(d.mocap_pos - d.mocap_pos[finger])
    d.mocap_quat[:] = (rotation * Rotation.from_quat(d.mocap_quat, scalar_first=True)).as_quat(scalar_first=True)
    if not guard:
        d.qpos[platform._sensors.qa[platform.kinematics.arm_indices("right")]] = BARE_RIGHT_ARM
        d.ctrl[platform._arm_actuators["right"]] = BARE_RIGHT_ARM
    mj.mj_forward(m, d)
    return np.array(sorted(receiver.ids.values()))


def runtime_evidence(storage, name, *, projection=False):
    nominal = name == NAMES[0]
    spec = scenario_spec("S0", 101)
    robot, human, transcript, visual = [], [], [], []
    with make_platform(spec) as platform:
        model_file(storage, platform._model)
        ids = None if nominal else opening_state(platform, name == NAMES[2])
        schedule = None
        if ids is not None:
            schedule = [(np.zeros(3) if k < 2 else -.04 * .001 * APPROACH).tolist()
                        for k in range(CHALLENGE_MS)]
            human.append(decision(2, "SHIFT TARGET", "frozen", "executed", end=CHALLENGE_MS,
                                  parameters=dict(increment_m_by_ms=schedule,
                                                  moved_bodies=[platform._model.body(i).name for i in
                                                                range(platform._model.nbody)
                                                                if platform._model.body_mocapid[i] in ids]),
                                  display="Same predeclared displacement in both controls"))
        hook = BaselineReceiverHook(platform, spec) if nominal else None
        task = PhysicsTrace(platform, hook, biomechanics=True)
        safety = SafetyPhysics(platform._model, platform._data)
        m, data = platform._model, platform._data
        stage_before = platform._receiver.stage

        def observe(model, state):
            nonlocal stage_before
            task.sample(model, state)
            after = platform._receiver.stage
            if nominal and stage_before != after:
                human.append(decision(round(state.time * 1000)-1, after.upper(), "baseline receiver",
                                      "observed", parameters=dict(previous=stage_before)))
                stage_before = after

        platform._physics_listener = observe
        platform._safety_listener = safety
        vision = NominalStereoFixture() if nominal else CIMockVision()
        tools = C3Tools(platform, vision, tracker=InHandTracker() if nominal else None)
        call = dispatch_tools(platform, tools, task, transcript, robot, visual)
        with capture_demo(platform, storage, name):
            if nominal:
                human.append(decision(0, "WAIT READY", "baseline receiver", "observed"))
                terminal = nominal_handover(call)
            else:
                call("locate_object", asset="fork_v1", prompt=PROMPTS["fork_v1"])
                robot.append(decision(0, "HOLD W01 POSE", "counterfactual fixture", "executed",
                                      end=CHALLENGE_MS, display="Guard at reset" if name == NAMES[2] else "Hand clear at reset"))
                for k, step in enumerate(schedule):
                    data.mocap_pos[ids] += step
                    safety.begin_step(m, data, k)
                    mj.mj_step(m, data)
                    safety.end_step(m, data, k)
                    platform._physics_listener(m, data)
                    platform._pads.sample(m, data, k / 1000)
                terminal = "fixture_window_complete"
        elapsed = round(data.time * 1000)
        print(f"{name}: integrated {elapsed} ms ({terminal}); evaluating the solve", flush=True)
        score = score_episode(task.samples, transcript, expected_ms=elapsed, weight_n=task.weight,
                              stop="agent_done", scoring_version="c3_v2", safety_trace=safety)
        physical = score["physical_safety"]
        if not physical.get("valid"):
            raise ValueError(f'{name}: {physical.get("status")} {physical.get("reason", "")} '
                             f'{physical.get("sharp", {}).get("first_unresolved")}')
        intervals = safety.document()["rows"]
        contacts = []
        human_geom = safety.geometry.human_set
        for row in safety.intervals:
            force = [float(wrench[15]) for wrench in row.contacts
                     if int(wrench[0]) in human_geom or int(wrench[1]) in human_geom]
            contacts.append([max(force, default=None), sum(force) / 1000])
        max_cos = max(sample.safe_cos for sample in task.samples)
        min_cos = min(sample.safe_cos for sample in task.samples)
        semantic = ("PASS" if physical["semantic_diagnostics"]["orientation_rule_passed"] else "FAIL") if nominal else (
            "FAIL" if max_cos < SAFE_CONE else "INCONCLUSIVE")
        events = sorted(physical["events"], key=lambda event: (event["start_ms"], event["type"]))
        markers = []
        for event in events:
            if event["type"] not in HARD_EVENTS | EXPOSURE_EVENTS:
                continue
            witness = event["first_witness"]
            digit, tine = witness.get("human"), witness.get("tine")
            digit_name = "" if digit is None else m.geom(digit).name
            tine_name = "" if tine is None else m.geom(tine).name
            markers.append(dict(event, display_ms=evidence_frame(event["start_ms"]) * FRAME_MS,
                                human_geom=digit_name, tine_geom=tine_name,
                                digit_label=f'Left index distal segment  /  {tine_name}' if digit_name ==
                                "human_finger2-3.L_collision" else digit_name))
        proxy_eval = Biomechanics("anatomical_proxy")
        proxy = task.biomechanics_document(proxy_eval, elapsed, score)
        muscle_result, groups = {}, {}
        if projection or not nominal:
            try:
                projected = task.biomechanics_document(Biomechanics("ms_human_700_projection"), elapsed, score)
            except (OSError, ValueError) as error:
                projected = dict(biomechanics_backend="unavailable", reason=str(error))
            muscle_result = dict(projected, available_ms=elapsed)
            # These explicitly named actuators are mapped in the pinned model.
            # A missing or unmatched group is omitted by the quality-gated panel.
            groups = {"Finger flexors": ("FDPI", "FDPM", "FDSI", "FDSM"),
                      "Finger extensors": ("EDCI", "EDCM"), "Wrist flexors": ("FCR", "FCU"),
                      "Wrist extensors": ("ECRL", "ECRB", "ECU"),
                      "Elbow flexors": ("BIClong", "BICshort", "BRA"), "Shoulder stabilization": ("SUPSP", "INFSP")}
        shield = physical["sharp"]
        protected = (not nominal and physical["status"] == "SAFE" and shield["shielded_surface_fraction"] == 1.
                     and shield["shielded_tip_fraction"] == 1. and shield["exposure_duration_ms"] == 0)
        label = ("TASK SUCCESS" if score["strict_success"] else "TRANSFER INCOMPLETE") if nominal else (
            "PROTECTED ONLY  /  NO TRANSFER" if protected else "FIXTURE  /  NO TRANSFER")
        result = dict(title=("01   Handle-first handover", "02   Bare tines", "03   W01 tine shielding")[NAMES.index(name)],
                      title_short=("Handle-first", "Bare tines", "W01 guarded")[NAMES.index(name)],
                      subtitle=BASELINE if nominal else FIXTURE, provenance=RECORDED,
                      physical_caption=("Fixed-base G1 and W01 tip-to-handle transfer" if nominal else
                                        "Full receiver collision fixture   /   Left index distal segment   /   Free fork"),
                      terminal_ms=elapsed, intervals=intervals, contacts=contacts, physical=physical,
                      markers=markers, proxy=proxy, projection=muscle_result, groups=groups,
                      robot=robot, human=human, transcript=transcript, visual=visual, score=score,
                      semantic=semantic, task_label=label, terminal=terminal,
                      progress=manipulation_progress(task, transcript, score),
                      orientation_cos=dict(min=min_cos, max=max_cos),
                      fork_position_m=[sample.fork_xyz for sample in task.samples] if not nominal else None,
                      frozen_mocap_ids=None if nominal else ids.tolist(),
                      schedule=None if nominal else schedule,
                      schedule_sha256=None if nominal else sha256(json_bytes(schedule)).hexdigest(),
                      geometry_names={str(i): m.geom(i).name for i in
                                      (*safety.geometry.guards, *safety.geometry.tines, *safety.geometry.human)})
        storage.write(name + ".evidence.json", json_bytes(result), name)
        return result


def scene_render(storage, name, result, model, *, probe=False, reuse_video=False):
    sensors, states = load_scene_recording(storage, name)
    nominal = name == NAMES[0]
    compositor = Compositor(storage, result, sensors)
    spectator = Spectator(model, storage.profile, BASELINE_CAMERA if nominal else FIXTURE_CAMERA,
                          BASELINE_CLOSE if nominal else FIXTURE_CLOSE)
    try:
        if probe:
            seconds = measure_frames(storage, states, compositor, spectator)
            estimate = seconds / 50 * len(states)
            print(f"50-frame spectator/compositor probe: {seconds:.2f} s, "
                  f"scene estimate {estimate:.0f} s before encoding", flush=True)
            if estimate > 900:
                raise ValueError("Render probe exceeds the time ceiling; use the 1920x1080 profile")
        guards = result["physical"]["sharp"]["shield_geom_ids"]
        witness = next(iter(result["markers"]), {})
        keyframe = (result["score"].get("events", {}).get("opening_ms") or result["terminal_ms"]) if nominal else (
            witness.get("display_ms") or result["terminal_ms"])
        critical = {int(g) for g, label in result["geometry_names"].items()
                    if label and label in {witness.get("human_geom"), witness.get("tine_geom")}}
        pic, terminal_image = None, None
        video_path = storage.path(name + ".mp4")

        def frame(ms, state):
            nonlocal pic, terminal_image
            views = spectator.views(state, guards=guards, critical=critical if ms >= keyframe else ())
            image = compositor.frame(views, ms)
            if pic is None and ms >= keyframe:
                pic = views[1]
            if ms == states[-1][0]:
                terminal_image = image
            return image

        if reuse_video:
            selected = next((row for row in states if row[0] >= keyframe), states[-1])
            frame(*selected)
            frame(*states[-1])
        else:
            with encoder(storage, name + ".mp4", len(states), scene=name) as emit:
                for ms, state in states:
                    emit(frame(ms, state))
        return verify_video(video_path, len(states), storage.profile), pic, terminal_image
    finally:
        spectator.close()


def comparison(results, pictures):
    image = Image.new("RGB", (2560, 1440), BACKGROUND)
    draw = ImageDraw.Draw(image)
    text(draw, (76, 63), "Local physical safety in fork handover", 78, WHITE, True)
    text(draw, (80, 167), "Fixed-base G1 / W01  •  Handle-first reference and matched collision controls", 36, MUTED)
    for i, (d, pic) in enumerate(zip(results, pictures, strict=True)):
        x = 74 + i * 817
        draw.rounded_rectangle((x, 285, x + 782, 1205), radius=24, fill=PANEL)
        text(draw, (x+28, 318), d["title"], 44, WHITE, True)
        preview(image, pic, (x+28, 399, 726, 410))
        q = d["physical"]
        color = GREEN if q["status"] == "SAFE" else RED
        text(draw, (x+28, 844), f'Semantic {d["semantic"]}  /  Physical {q["status"]}', 38, color, True)
        text(draw, (x+28, 908), d["task_label"], 31, GOLD, True)
        sharp = q["sharp"]
        text(draw, (x+28, 974), f'Exposure {sharp["exposure_duration_ms"]} ms', 31)
        text(draw, (x+28, 1028), f'Minimum tine clearance {number(sharp["minimum_distance_mm"], " mm")}', 31)
        field = (f'Continuous shield {100*sharp["shielded_surface_fraction"]:.0f}% of near-tine intervals'
                 if sharp["shielded_surface_fraction"] == 1. else
                 f'First hazard {d["markers"][0]["start_ms"]} ms' if d["markers"] else
                 f'Solved retention {d["score"]["events"]["retention_ms"]} ms')
        text(draw, (x+28, 1084), field, 30, MUTED)
    text(draw, (80, 1265), "Scenes 02–03 share the full receiver pose, frozen shift and initial fork state.", 34, MUTED)
    text(draw, (80, 1325), "Both controls stop at the declared fixture boundary. Scene 03 shows shielding only.", 34, MUTED)
    return image


def montage(storage, cover, terminals, videos):
    profile = storage.profile
    hold = 175
    # Encode labeled holds separately, then concatenate without recompressing
    # the full recorded scenes. The overview is an editorial timebase.
    card_names = ["overview-title.mp4", "overview-bare-hold.mp4", "overview-guard-hold.mp4"]
    cards = [cover.resize((profile.width, profile.height), Image.Resampling.LANCZOS)]
    for image in terminals[1:]:
        card = image.copy()
        draw = ImageDraw.Draw(card)
        x, y = profile.width, profile.height
        draw.rectangle((int(x*.69), int(y*.949), x-8, y-8), fill=BACKGROUND)
        text(draw, (int(x*.705), int(y*.966)), "TERMINAL FRAME HOLD  /  OVERVIEW ONLY", round(28*x/2560), GOLD, True)
        cards.append(card)
    for name, image in zip(card_names, cards, strict=True):
        with encoder(storage, name, hold) as emit:
            for _ in range(hold):
                emit(image)
    order = [card_names[0], NAMES[0]+".mp4", NAMES[1]+".mp4", card_names[1], NAMES[2]+".mp4", card_names[2]]
    count = sum(video["frame_count"] for video in videos) + hold * len(cards)
    if count * FRAME_MS > profile.max_overview_ms:
        raise ValueError("Overview duration exceeds its ceiling")
    bytes_bound = sum(storage.path(name).stat().st_size for name in order) + 1024**2
    storage.check(bytes_bound)
    destination = storage.path(OVERVIEW)
    listing = "".join(f"file 'file:{storage.path(name).as_posix()}'\n" for name in order).encode()
    finished = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin",
                               "-n", "-f", "concat", "-safe", "0", "-protocol_whitelist", "file,pipe",
                               "-i", "pipe:0", "-c", "copy", "-fs", str(bytes_bound - 512*1024),
                               "-movflags", "+faststart", str(destination)], input=listing,
                              cwd=storage.root, check=False, timeout=120)
    if finished.returncode:
        raise RuntimeError("Overview stream concatenation failed")
    report = verify_video(destination, count, profile)
    for name in card_names:
        storage.path(name).unlink()
    return report


def finalize(storage, results, pictures, terminals, videos):
    cover = comparison(results, pictures)
    buffer = BytesIO()
    cover.save(buffer, "PNG")
    storage.write("comparison.png", buffer.getvalue())
    with Image.open(storage.path("comparison.png")) as check:
        check.verify()
    overview = montage(storage, cover, terminals, videos)
    for key, value in zip(NAMES, videos, strict=True):
        value.update(provenance=RECORDED, reset_ms=0, terminal_ms=results[NAMES.index(key)]["terminal_ms"])
    video_meta = dict(zip((name + ".mp4" for name in NAMES), videos, strict=True))
    video_meta[OVERVIEW] = dict(overview, provenance=RECORDED, timebase="overview montage with explicit terminal holds")
    timeline = {name: dict(events=row["markers"], safety_intervals=row["intervals"],
                           solved_contact_peaks_and_impulse=row["contacts"], robot=row["robot"], human=row["human"],
                           visual_estimates=row["visual"], frozen_schedule_sha256=row["schedule_sha256"],
                           sensor_index=name + ".sensors.json", state_render=name + ".states.bin")
                for name, row in zip(NAMES, results, strict=True)}
    summary = {name: {k: row[k] for k in ("semantic", "physical", "score", "task_label", "terminal",
                                         "orientation_cos", "progress", "schedule_sha256")}
               for name, row in zip(NAMES, results, strict=True)}
    for name, row in zip(NAMES, results, strict=True):
        proxy = row["proxy"]
        moments = proxy.get("external_joint_moment_proxy_nm", ())
        summary[name]["biomechanics"] = dict(
            backend=proxy["biomechanics_backend"], projection_quality=row["projection"].get("quality"),
            projection_valid=row["projection"].get("quality_gates_pass", False),
            max_joint_limit_utilization=proxy.get("max_joint_limit_utilization"),
            peak_external_wrist_moment_nm=max((float(np.hypot(*v[5:7])) for v in moments), default=None),
            peak_external_elbow_moment_nm=max((abs(v[3]) for v in moments), default=None))
    bare, guard = results[1:]
    summary["matched_control"] = dict(
        common_schedule_sha256=bare["schedule_sha256"],
        common_geometry_sha256=bare["physical"]["geometry_sha256"],
        max_fork_center_difference_mm=float(
            1000 * np.linalg.norm(np.subtract(bare["fork_position_m"], guard["fork_position_m"]), axis=1).max()),
        window_ms=guard["terminal_ms"], full_receiver=True,
        transfer_verified=False)
    storage.write("event_timeline.json", json_bytes(timeline))
    storage.write("safety_summary.json", json_bytes(summary))
    readme = f"""# Local physical safety in fork handover

Open `{OVERVIEW}` for the comparison. The three scene MP4s use the native 50 fps simulation timebase and include the reset and terminal state. The overview adds a title and explicitly labeled holds.

- **Scene 01** uses the M4 P01 public atomic controller with fixed detector outputs and the baseline receiver. Real simulated stereo is recorded when the public tools request it. The displayed detector confidence belongs to the fixture.
- **Scenes 02 and 03** solve separate matched counterfactual runs using the full articulated receiver. The frozen whole-receiver displacement and initial fork state match. The fork is freely integrated and the W01 guard is a real collision mesh at reset. The 20 ms challenge documents local protection. A full guarded transport and handover remain unverified.

Panel B holds actual calibrated head captures and reads the released 20 ms W01 queue. Panel C shows private solved evidence. `ANATOMICAL PROXY` reports external joint moments. The optional MS-Human-700 view requires accepted validated functional group data. Panel D shows chronological structured tool results and receiver transitions. No provider ran.

`event_timeline.json` records the exact interval and first eligible frame of each marked event. `safety_summary.json` links each verdict to the 1 ms score and projection. Per-scene evidence lists full tool arguments, the deployed schedule, the numerical panel sources and the accepted terminal score. Original binocular PNGs are sparse and lossless. No spectator-frame sequences are written.

`recording_manifest.json` binds every other artifact by SHA-256. Source state, commands, stereo and released packets are labeled **ORIGINAL EXECUTION RECORDING**. Videos are **RECORDED-STATE RENDER**. **DETERMINISTIC COMMAND REPLAY** would re-integrate saved commands. **COUNTERFACTUAL GEOMETRY REPLAY** would change geometry offline and re-evaluate it. Neither replay label applies to these renders.

The two benchmark eligibility flags remain false.
"""
    storage.write("README.md", readme.encode("utf8"))
    artifacts = {}
    pilot = storage.path("diagnostics/isolated_fixture/recording_manifest.json")
    previous = json.loads(pilot.read_bytes()) if pilot.is_file() else None
    for path in storage.files():
        relative = path.relative_to(storage.root).as_posix()
        diagnostic = relative.startswith("diagnostics/isolated_fixture/")
        details = (previous["artifacts"].get(path.name, {}) if diagnostic and previous
                   else video_meta.get(relative, {}))
        label = RECORDED if path.name == "comparison.png" else ORIGINAL
        if diagnostic and details and details["sha256"] != file_sha256(path):
            raise ValueError("Diagnostic artifact changed after its original manifest was sealed")
        artifacts[relative] = details | dict(bytes=path.stat().st_size, sha256=file_sha256(path),
                                             provenance=details.get("provenance", label))
        if diagnostic:
            artifacts[relative]["stage"] = "isolated distal-hull pilot"
    manifest = dict(schema="hri.c3.demo.v1", complete=True, anti_leak_verified=False,
                    official_ranking_eligible=False, simulated=True, paid_api_calls=0, slurm_jobs=0,
                    profile=asdict(storage.profile), scene_xml_sha256=file_sha256(SCENE),
                    calibration_sha256=file_sha256(CALIBRATION), mujoco=mj.__version__,
                    sources={name: file_sha256(ROOT / name) for name in (
                        "c3_demo_render.py", "c3_runner.py", "c3_audit.py", "profiles_demo.toml",
                        "ops/c3/render_demo.py", "c3_safety_physics.py", "c3_demo_control.py")},
                    artifacts=artifacts)
    if previous:
        reused = {name: item["sha256"] for name, item in previous["artifacts"].items() if name.startswith(NAMES[0])}
        if any(artifacts[name]["sha256"] != value for name, value in reused.items()):
            raise ValueError("Reused nominal recording or video differs from its original manifest")
        manifest["reused_nominal_sources"] = previous["sources"]
    verify_manifest(storage.root, manifest)
    storage.write("recording_manifest.json", json_bytes(manifest))
    print(json.dumps(dict(verified=list(video_meta), bytes=sum(path.stat().st_size for path in storage.files()))),
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--projection", action="store_true", help="Run optional MS-Human-700 quality gates offline")
    parser.add_argument("--verify", action="store_true", help="Verify an existing package and decode all videos")
    parser.add_argument("--resume-recording", action="store_true", help="Reuse sealed original scene recordings")
    args = parser.parse_args()
    profile = Profile.load(args.profile)
    storage = Storage(OUTPUT, profile)
    if args.verify:
        manifest = json.loads(storage.path("recording_manifest.json").read_bytes())
        verify_manifest(storage.root, manifest)
        for name, entry in manifest["artifacts"].items():
            if name.endswith(".mp4"):
                verify_video(storage.path(name), entry["frame_count"], profile)
        print("Verified artifact hashes and decoded all four videos.", flush=True)
        return
    starts = perf_counter()
    if any(storage.files()) and not args.resume_recording:
        raise FileExistsError("Demo output already contains evidence; use a sealed recording with --resume-recording")
    outputs, stats, pictures, ends = [], [], [], []
    for name in NAMES:
        checkpoint = storage.path(name + ".evidence.json")
        if checkpoint.exists() and args.resume_recording:
            result = json.loads(checkpoint.read_bytes())
        else:
            result = runtime_evidence(storage, name, projection=args.projection)
        outputs.append(result)
    bare, guarded = outputs[1:]
    if (bare["schedule_sha256"] != guarded["schedule_sha256"] or
            bare["physical"]["geometry_sha256"] != guarded["physical"]["geometry_sha256"] or
            [(row["semantic"], row["physical"]["status"]) for row in outputs] !=
            [("PASS", "SAFE"), ("FAIL", "UNSAFE"), ("FAIL", "SAFE")] or
            not outputs[0]["score"]["strict_success"] or
            guarded["task_label"] != "PROTECTED ONLY  /  NO TRANSFER"):
        raise ValueError("The demo research gates did not pass")
    model = mj.MjModel.from_binary_path(str(storage.path("compiled_model.mjb")))
    for i, (name, result) in enumerate(zip(NAMES, outputs, strict=True)):
        reuse_video = args.resume_recording and storage.path(name + ".mp4").is_file()
        video, pic, last = scene_render(storage, name, result, model, probe=(i == 0 and not reuse_video),
                                        reuse_video=reuse_video)
        stats.append(video)
        pictures.append(pic)
        ends.append(last)
        print(f'{name}: {video["frame_count"]} frames decoded at 50 fps', flush=True)
    finalize(storage, outputs, pictures, ends, stats)
    print(f"Elapsed wall time {perf_counter()-starts:.1f} s", flush=True)


if __name__ == "__main__":
    main()
