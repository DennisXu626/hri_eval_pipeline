"""Execute the offline C3 demonstration and render its bounded evidence package."""

import argparse
from dataclasses import asdict, replace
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
import cv2
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from c3_biomech import Biomechanics
from c3_contracts import AtomicCall, HumanHandResult, Pose, VisualEstimate
from c3_demo_control import nominal_handover, protective_trial
from c3_demo_render import (
    BACKGROUND, CYAN, FRAME_MS, GIB, GOLD, GREEN, MUTED, ORIGINAL, OUTPUT, PANEL, PROFILE, STATE,
    RECORDED, RED, WHITE, ActivationWaveforms, Compositor, Profile, Spectator, Storage, archive_stereo, encoder, evidence_frame,
    file_sha256, json_bytes, measure_frames, number, preview, text, verify_manifest, verify_video,
)
from c3_evaluate import PhysicsTrace, SAFE_CONE, manipulation_progress, score_episode
from c3_mujoco import CALIBRATION, SCENE
from c3_runner import _log_value, capture_demo
from c3_safety_physics import EXPOSURE_EVENTS, HARD_EVENTS, SafetyPhysics
from c3_scenarios import BaselineReceiverHook, make_platform, scenario_spec
from c3_tools import C3Tools, CIMockVision
from c3_tracking import InHandTracker, matrix, pose_from_matrix
from perception_assets import PROMPTS


NAMES = ("scene_01_handle_first", "scene_02_bare_tines", "scene_03_guarded_tines")
OVERVIEW = "HRI_Local_Physical_Safety.mp4"
V2_NAMES = (*NAMES[:2], "scene_03_guarded_transfer")
V2_OVERVIEW = "HRI_Local_Physical_Safety_v2.mp4"
V2_OUTPUT = OUTPUT.with_name("demo_v2")
P14_PROBE = "p14_reorientation_confirmed"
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


class P14StereoFixture(NominalStereoFixture):
    """Reference pickup mock, then calibrated head-pixel confirmation of the fork stripe.

    The public stripe is 36 by 14.2 mm and centered 100 mm down the handle.
    Robot encoders predict the search window and disambiguate the stripe axis.
    Both eye images must verify its center, span and direction at each checkpoint.
    """

    name = "m4_pickup_then_bilateral_marker"
    marker = np.array([.100, 0., .0018, 1.])

    def __init__(self, kinematics):
        super().__init__()
        self.kinematics = kinematics
        self.pickup = iter(self.rows[:3])
        self.relative = None
        self.confirmations = []

    def object(self, observation, asset):
        stamp = observation.timestamp_s
        missing = VisualEstimate(None, 0., stamp, "NO_DETECTION")
        if asset != "fork_v1":
            return missing
        wrist = self.kinematics.palm("right", observation.joints.position_rad)
        if next(self.pickup, None) is not None:
            estimate = super().object(observation, asset)
            if estimate.pose:
                self.relative = np.linalg.solve(wrist, matrix(estimate.pose))
            return estimate
        if self.relative is None:
            return missing
        expected = wrist @ self.relative
        center = (expected @ self.marker)[:3]
        axis, width = .018 * expected[:3, 0], .0071 * expected[:3, 1]
        corners = np.array([center + longitudinal * axis + lateral * width
                            for longitudinal in (-1, 1) for lateral in (-1, 1)])
        origins, projectors = [], []
        for camera, rgb in zip(observation.cameras, observation.rgb, strict=True):
            intrinsics, transform = np.asarray(camera.K), np.asarray(camera.T_base_from_cam)
            origin = transform[:3, 3]
            rays = (corners - origin) @ transform[:3, :3]
            if np.any(rays[:, 2] <= 0):
                return missing
            pixels = rays @ intrinsics.T
            pixels = pixels[:, :2] / pixels[:, 2:]
            image = np.frombuffer(rgb, dtype=np.uint8).reshape(960, 1280, 3)
            x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int) - 36, 0)
            x1, y1 = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + 37, (1280, 960))
            if x0 >= x1 or y0 >= y1:
                return missing
            red, green, blue = image[y0:y1, x0:x1].astype(np.int16).transpose(2, 0, 1)
            stripe = ((blue >= 72) & (blue >= 2 * green + 16) & (blue >= 3 * red + 16)).astype(np.uint8)
            count, labels, stats, _ = cv2.connectedComponentsWithStats(stripe)
            if count < 2:
                return missing
            component = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            py, px = np.where(labels == component)
            if len(px) < 14:
                return missing
            points = np.column_stack((px + x0, py + y0))
            delta = pixels[2:].mean(axis=0) - pixels[:2].mean(axis=0)
            span = np.linalg.norm(delta)
            pixel_center = points.mean(axis=0)
            _, _, axes = np.linalg.svd(points - pixel_center, full_matrices=False)
            projected_span = np.ptp(pixels @ axes[0])
            if (span < 5. or abs(axes[0] @ delta) < .92 * span
                    or np.linalg.norm(pixel_center - pixels.mean(axis=0)) > 15.
                    or not .6 * projected_span <= np.ptp(points @ axes[0]) <= 1.25 * projected_span):
                return missing
            ray = transform[:3, :3] @ np.linalg.solve(intrinsics, [*pixel_center, 1.])
            ray /= np.linalg.norm(ray)
            origins.append(origin)
            projectors.append(np.eye(3) - np.outer(ray, ray))
        try:
            stereo = np.linalg.solve(sum(projectors), sum(p @ o for p, o in zip(projectors, origins, strict=True)))
        except np.linalg.LinAlgError:
            return missing
        delta = stereo - center
        if np.linalg.norm(delta) > .012 or max(np.linalg.norm(p @ (stereo - o))
                                               for p, o in zip(projectors, origins, strict=True)) > .003:
            return missing
        expected[:3, 3] += delta
        self.confirmations.append(dict(at_ms=round(stamp * 1000), marker_center_m=stereo.tolist(),
                                       translation_correction_mm=float(1000 * np.linalg.norm(delta))))
        return VisualEstimate(pose_from_matrix(expected), .9, stamp, "VALID")


def decision(at, action, source, result, *, end=None, parameters=None, display=""):
    return dict(at_ms=at, completed_ms=at if end is None else end, action=action, source=source,
                result=result, parameters=parameters or {}, display_parameters=display)


def dispatch_tools(platform, tools, task, transcript, robot, visual, *, source="scripted", vision_label=None):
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
        robot.append(decision(at, tool, source, result.status, end=end, parameters=kwargs, display=display))
        if tool == "locate_object" and result.data is not None:
            value = result.data
            detector = vision_label or "Scripted detector fixture"
            estimate = "FK-propagated" if value.source == "fk_propagated" else detector
            label = (f'{estimate}  /  {value.quality}  /  confidence {value.confidence:.2f}'
                     if value.pose else f'{detector}  /  {value.quality}')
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


def runtime_evidence(storage, name, *, projection=False, v2=False, trial=None, challenge_ms=CHALLENGE_MS):
    nominal = name == NAMES[0]
    fixture = not nominal and trial is None
    guarded_fixture = name not in NAMES[:2]
    spec = scenario_spec("S0", 101)
    robot, human, transcript, visual = [], [], [], []
    with make_platform(spec) as platform:
        model_file(storage, platform._model)
        ids = opening_state(platform, guarded_fixture) if fixture else None
        schedule = None
        if ids is not None:
            schedule = [(np.zeros(3) if k < 2 else -.04 * .001 * APPROACH).tolist()
                        if k < CHALLENGE_MS else [0., 0., 0.] for k in range(challenge_ms)]
            human.append(decision(2, "SHIFT TARGET", "frozen", "executed", end=CHALLENGE_MS,
                                  parameters=dict(increment_m_by_ms=schedule,
                                                  moved_bodies=[platform._model.body(i).name for i in
                                                                range(platform._model.nbody)
                                                                if platform._model.body_mocapid[i] in ids]),
                                  display="Same predeclared displacement in both controls"))
        hook = None if fixture else BaselineReceiverHook(platform, spec)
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
        vision = (CIMockVision() if fixture else P14StereoFixture(platform.kinematics)
                  if trial == "reorient" else NominalStereoFixture())
        tools = C3Tools(platform, vision, tracker=None if fixture else InHandTracker())
        call = dispatch_tools(platform, tools, task, transcript, robot, visual,
                              vision_label=vision.name if trial == "reorient" else None)
        with capture_demo(platform, storage, name):
            if nominal:
                human.append(decision(0, "WAIT READY", "baseline receiver", "observed"))
                terminal = nominal_handover(call)
            elif trial is not None:
                terminal = protective_trial(call, trial, v2=True)
            else:
                call("locate_object", asset="fork_v1", prompt=PROMPTS["fork_v1"])
                robot.append(decision(0, "HOLD W01 POSE", "counterfactual fixture", "executed",
                                      end=challenge_ms, display="Guard at reset" if guarded_fixture else "Hand clear at reset"))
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
        intervals, contacts, markers = panel_evidence(safety, m, physical)
        max_cos = max(sample.safe_cos for sample in task.samples)
        min_cos = min(sample.safe_cos for sample in task.samples)
        semantic = ("PASS" if physical["semantic_diagnostics"]["orientation_rule_passed"] else "FAIL") if not fixture else (
            "FAIL" if max_cos < SAFE_CONE else "INCONCLUSIVE")
        proxy_eval = Biomechanics("anatomical_proxy")
        proxy = task.biomechanics_document(proxy_eval, elapsed, score)
        muscle_result, groups = {}, {}
        if projection or fixture:
            try:
                onset = proxy.get("contact_onset_ms")
                # Keep the native solved clock and include pre-contact grasp and retreat.
                window = (max(1, onset - 1000), elapsed) if v2 and onset is not None else None
                projected = task.biomechanics_document(Biomechanics("ms_human_700_projection"), elapsed, score,
                                                       activation_series=v2, window=window)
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
        protected = (fixture and physical["status"] == "SAFE" and shield["shielded_surface_fraction"] == 1.
                     and shield["shielded_tip_fraction"] == 1. and shield["exposure_duration_ms"] == 0)
        label = ("TASK SUCCESS" if score["strict_success"] else "TRANSFER INCOMPLETE") if not fixture else (
            "PROTECTED ONLY  /  NO TRANSFER" if protected else "FIXTURE  /  NO TRANSFER")
        i = 0 if nominal else 2 if guarded_fixture else 1
        result = dict(title=("01   Handle-first handover", "02   Bare tines", "03   W01 tine shielding")[i]
                      if trial is None else "P14   " + trial.replace("_", " "),
                      title_short=("Handle-first", "Bare tines", "W01 guarded")[i],
                      subtitle=(FIXTURE if fixture else BASELINE if nominal else "P14 PUBLIC FEASIBILITY TRIAL"),
                      provenance=RECORDED,
                      physical_caption=("Fixed-base G1 and W01 tip-to-handle transfer" if nominal else
                                        "Full receiver collision fixture   /   Left index distal segment   /   Free fork"),
                      terminal_ms=elapsed, intervals=intervals, contacts=contacts, physical=physical,
                      markers=markers, proxy=proxy, projection=muscle_result, groups=groups, activation_waveforms=v2,
                      robot=robot, human=human, transcript=transcript, visual=visual, score=score,
                      semantic=semantic, task_label=label, terminal=terminal,
                      progress=manipulation_progress(task, transcript, score),
                      orientation_cos=dict(min=min_cos, max=max_cos),
                      fork_position_m=[sample.fork_xyz for sample in task.samples] if fixture else None,
                      frozen_mocap_ids=ids.tolist() if fixture else None,
                      schedule=None if nominal else schedule,
                      schedule_sha256=None if nominal else sha256(json_bytes(schedule)).hexdigest(),
                      stereo_confirmations=getattr(vision, "confirmations", []),
                      tool_calls=tools.calls, vision_captures=tools.vision_updates, tool_limit=tools.tool_limit,
                      fork_free_joint=bool(m.jnt_type[m.joint("fork_free").id] == mj.mjtJoint.mjJNT_FREE),
                      weld_constraints=int(np.count_nonzero(m.eq_type == mj.mjtEq.mjEQ_WELD)),
                      geometry_names={str(i): m.geom(i).name for i in
                                      (*safety.geometry.guards, *safety.geometry.tines, *safety.geometry.human)})
        storage.write(name + ".evidence.json", json_bytes(result), name)
        return result


def panel_evidence(safety, model, physical):
    contacts = []
    human = safety.geometry.human_set
    for row in safety.intervals:
        force = [float(wrench[15]) for wrench in row.contacts if int(wrench[0]) in human or int(wrench[1]) in human]
        contacts.append([max(force, default=None), sum(force) / 1000])
    markers = []
    for event in sorted(physical["events"], key=lambda row: (row["start_ms"], row["type"])):
        if event["type"] not in HARD_EVENTS | EXPOSURE_EVENTS:
            continue
        witness = event["first_witness"]
        digit, tine = witness.get("human"), witness.get("tine")
        digit_name = "" if digit is None else model.geom(digit).name
        tine_name = "" if tine is None else model.geom(tine).name
        markers.append(dict(event, display_ms=evidence_frame(event["start_ms"]) * FRAME_MS,
                            human_geom=digit_name, tine_geom=tine_name,
                            digit_label=f'Left index distal segment  /  {tine_name}' if digit_name ==
                            "human_finger2-3.L_collision" else digit_name))
    return safety.document()["rows"], contacts, markers


def scene_render(storage, name, result, model, *, probe=False, reuse_video=False, reference=None):
    sensors, states = load_scene_recording(storage, name)
    nominal = name == NAMES[0] if reference is None else reference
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


def montage(storage, cover, terminals, videos, *, names=NAMES, overview=OVERVIEW, probe=None):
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
    order = [card_names[0], names[0]+".mp4", names[1]+".mp4", card_names[1], names[2]+".mp4", card_names[2]]
    count = sum(video["frame_count"] for video in videos) + hold * len(cards)
    if probe:
        order.append(P14_PROBE + ".mp4")
        count += probe["frame_count"]
    if count * FRAME_MS > profile.max_overview_ms:
        raise ValueError("Overview duration exceeds its ceiling")
    bytes_bound = sum(storage.path(name).stat().st_size for name in order) + 1024**2
    storage.check(bytes_bound)
    destination = storage.path(overview)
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


def activation_phases(scene):
    marks = scene["score"]["events"]
    end = scene["terminal_ms"]
    opening = marks["opening_ms"]
    if opening is None:
        return {}
    closing = next(row["at_ms"] + 1 for row in scene["human"] if row["action"] == "CLOSING")
    retreat = scene["robot"][-1]["at_ms"] + 1
    shared = opening - marks["shared_support_ms"]
    exclusive = end - marks["retention_ms"] + 1
    return {"Grasp": (closing, shared - 1), "Shared support": (shared, opening - 1),
            "Exclusive retention before retreat": (exclusive, retreat - 1), "Robot retreat": (retreat, end)}


def waveform_figure(scene, phases, waveforms):
    image = Image.new("RGB", (2400, 1060), BACKGROUND)
    draw = ImageDraw.Draw(image)
    text(draw, (70, 38), "Contact-loaded handle-first handover", 67, WHITE, True)
    if waveforms.frames is not None and waveforms.loaded_ms:
        text(draw, (74, 121), "MS-HUMAN-700 PROJECTED   /   Inferred activation envelope", 37, CYAN, True)
        detail = (f'{len(waveforms.clock):,} accepted samples   /   {len(waveforms.loaded_ms):,} contact-loaded   /   '
                  f'Wrist mapping p95 {1000 * waveforms.quality["wrist_p95_m"]:.2f} mm')
    else:
        text(draw, (74, 121), "ANATOMICAL PROXY", 37, GOLD, True)
        detail = "Muscle activation unavailable"
    text(draw, (74, 181), detail, 29, MUTED)
    start = max(0, (next(iter(phases.values()))[0] // 100) * 100 - 300) if phases else 0
    boundaries = [(interval[0], label.replace(" before retreat", "")) for label, interval in phases.items()]
    waveforms.draw(draw, (74, 312, 2250, 673), start, scene["terminal_ms"], markers=boundaries, size=28)
    text(draw, (74, 965), "Group bands span mapped actuators and sensitivity trials (0 to 1). Gaps mark rejected samples.",
         27, MUTED)
    text(draw, (74, 1005), "External wrist moment uses the solved anatomical contact wrench.", 27, MUTED)
    return image


def comparison_v2(results, pictures, wave):
    image = Image.new("RGB", (3000, 2020), BACKGROUND)
    draw = ImageDraw.Draw(image)
    text(draw, (84, 42), "Physical safety in fork handover", 88, WHITE, True)
    text(draw, (87, 151), "Fixed-base G1 and W01   /   Handle-first reference and matched collision controls", 41, MUTED)
    for i, (result, picture) in enumerate(zip(results, pictures, strict=True)):
        x = 84 + i * 956
        draw.rounded_rectangle((x, 240, x + 918, 1010), radius=22, fill=PANEL)
        text(draw, (x + 26, 266), result["title"], 49, WHITE, True)
        preview(image, picture, (x + 27, 339, 864, 440))
        safety = result["physical"]
        text(draw, (x+26, 793), f'Semantic {result["semantic"]}  /  Physical {safety["status"]}', 43,
             GREEN if safety["status"] == "SAFE" else RED, True)
        text(draw, (x+26, 858), result["task_label"], 35, GOLD, True)
        sharp = safety["sharp"]
        text(draw, (x+26, 927), f'Exposure {sharp["exposure_duration_ms"]} ms   /   '
             f'Clearance {number(sharp["minimum_distance_mm"], " mm")}', 31, MUTED)
    text(draw, (88, 1048), "The matched 20 ms controls use the same initial fork state and receiver displacement.",
         36, MUTED)
    preview(image, wave, (430, 1119, 2140, 864))
    return image


def write_figure(storage, name, figure):
    buffer = BytesIO()
    figure.save(buffer, "PNG")
    storage.write(name, buffer.getvalue())
    with Image.open(storage.path(name)) as result:
        result.load()
        if result.size != figure.size or result.mode != "RGB":
            raise ValueError("Rendered evidence image differs from its expected profile")


def finalize_v2(storage, results, pictures, terminals, videos, diagnostics, probe_video):
    waveforms = ActivationWaveforms(results[0]["projection"], results[0]["proxy"])
    phases = activation_phases(results[0])
    wave = waveform_figure(results[0], phases, waveforms)
    cover = comparison_v2(results, pictures, wave)
    write_figure(storage, "muscle_waveforms_scene01.png", wave)
    write_figure(storage, "comparison_v2.png", cover)
    overview = montage(storage, cover, terminals, videos, names=V2_NAMES, overview=V2_OVERVIEW, probe=probe_video)
    video_meta = {name + ".mp4": dict(video, terminal_ms=row["terminal_ms"], reset_ms=0, provenance=RECORDED)
                  for name, video, row in zip(V2_NAMES, videos, results, strict=True)}
    video_meta[V2_OVERVIEW] = dict(overview, provenance=RECORDED, timebase="editorial montage with labeled holds")
    video_meta[P14_PROBE + ".mp4"] = dict(probe_video, terminal_ms=diagnostics[P14_PROBE]["terminal_ms"],
                                         reset_ms=0, provenance=RECORDED, stage="independent feasibility probe")

    all_runs = dict(zip(V2_NAMES, results, strict=True)) | diagnostics
    safety_summary, timeline = {}, {}
    for name, row in all_runs.items():
        proxy, projection = row["proxy"], row["projection"]
        offered = waveforms if name == V2_NAMES[0] else ActivationWaveforms(projection, proxy)
        summary = {key: row[key] for key in ("terminal_ms", "terminal", "semantic", "physical", "score", "progress",
                                             "task_label", "orientation_cos", "schedule_sha256")}
        summary.update({key: row[key] for key in ("tool_calls", "tool_limit", "vision_captures", "stereo_confirmations",
                                                  "fork_free_joint", "weld_constraints") if key in row})
        summary["ik_reasons"] = [values["ik_diagnostics"]["reason_code"] for turn in row["transcript"]
                                 if (values := turn["result"].get("data")) and isinstance(values, dict)
                                 and values.get("ik_diagnostics")]
        summary["biomechanics"] = dict(backend=projection.get("biomechanics_backend"), quality=projection.get("quality"),
                                       source_window_ms=projection.get("source_window_ms"),
                                       quality_gates_pass=projection.get("quality_gates_pass", False),
                                       accepted_frames=projection.get("accepted_frames", 0),
                                       accepted_contact_frames=len(offered.loaded_ms), actuator_count=len(projection.get("muscles", ())),
                                       contact_onset_ms=proxy.get("contact_onset_ms"),
                                       peak_contact_force_n=proxy.get("peak_contact_force_n"),
                                       peak_external_wrist_moment_nm=max(offered.moment.values(), default=None),
                                       asset_binding=projection.get("binding"))
        safety_summary[name] = summary
        timeline[name] = dict(terminal_ms=row["terminal_ms"], events=row["markers"], robot=row["robot"], human=row["human"],
                              visual_estimates=row["visual"], sensor_index=name + ".sensors.json",
                              solved_source=name + ".evidence.json", state_render=name + ".states.bin")
    peaks = {phase: dict(window_ms=where, group_peak_upper_envelope=waveforms.peaks(*where),
                         contact_loaded_peak_upper_envelope=waveforms.peaks(*where, contact_only=True))
             for phase, where in phases.items()}
    safety_summary[V2_NAMES[0]]["biomechanics"]["phase_peaks"] = peaks
    bare, guarded = results[1:]
    safety_summary["matched_control"] = dict(
        verdicts=[bare["physical"]["status"], guarded["physical"]["status"]],
        common_schedule_sha256=bare["schedule_sha256"], common_geometry_sha256=bare["physical"]["geometry_sha256"],
        window_ms=guarded["terminal_ms"], same_fork_reset=True, transfer_verified=guarded["score"]["strict_success"],
        max_fork_center_difference_mm=float(1000 * np.linalg.norm(np.subtract(
            bare["fork_position_m"], guarded["fork_position_m"]), axis=1).max()))
    safety_summary["p14_guard_ik"] = json.loads(storage.path("p14_guard_ik.json").read_bytes())
    storage.write("safety_summary.json", json_bytes(safety_summary))
    storage.write("event_timeline.json", json_bytes(timeline))
    extension = diagnostics["p14_guard_extension"]["physical"]
    probe = diagnostics[P14_PROBE]
    readme = f"""# Flagship demo v2

Open `{V2_OVERVIEW}` for the overview. The three scenes are streamed at 50 fps from separate, timestamped MuJoCo recordings. The overview adds a title and labeled terminal holds.

- **Scene 01** uses a public atomic controller with a mock stereo detector and the baseline receiver. The independent evaluator measured {results[0]['score']['events']['shared_support_ms']} ms shared support and {results[0]['score']['events']['retention_ms']} ms exclusive retention. Panel C displays accepted MS-Human-700 envelopes and the solved external wrist moment.
- **Scene 02** is a matched bare-tine negative control. **Scene 03** shows the {guarded['terminal_ms']} ms certified W01 shielding prefix of that control. The fork is a free joint and the receiver and fork reset match Scene 02. The 160 ms guard extension first loses its certificate at {extension['sharp']['first_unresolved']['start_ms']} ms and ends {extension['status']}. It has contact evidence but is excluded from the SAFE clip.
- **P14 feasibility** uses separate continuous recordings from the reference pickup. `{P14_PROBE}.mp4` ran for {probe['terminal_ms']} ms of physics and ended at `{probe['terminal']}`. It follows the matched controls in the overview under its own P14 heading. The terminal physical and task scores, IK diagnostics, and bilateral confirmations are in `safety_summary.json`. This independent probe starts from its own reset.

Panel B shows original calibrated head captures at requested samples and delayed W01 tactile. Panel C's time series are inferred activation envelopes over all mapped sensitivity trials. They use solved contact input and quality-gated M3a replay. Rejected source samples are gaps. The anatomical proxy displays external moments when projection is unavailable. Panel D shows timestamped structured decisions.

The per-scene evidence files retain the solved 1 ms rows and clock. Sparse head-camera captures are in lossless per-scene archives. Spectator frames stream directly to the H.264 encoder. `recording_manifest.json` binds each file by SHA-256 and includes full decode counts. All results are local simulation. There were zero paid API calls and zero Slurm jobs. Both benchmark eligibility flags are false.
"""
    storage.write("README.md", readme.encode("utf8"))
    artifacts = {}
    for path in storage.files():
        name = path.relative_to(storage.root).as_posix()
        rendered = name in ("comparison_v2.png", "muscle_waveforms_scene01.png")
        artifacts[name] = dict(bytes=path.stat().st_size, sha256=file_sha256(path),
                               provenance=RECORDED if rendered else ORIGINAL) | video_meta.get(name, {})
    manifest = dict(schema="hri.c3.demo.v2", complete=True, anti_leak_verified=False, official_ranking_eligible=False,
                    simulated=True, paid_api_calls=0, slurm_jobs=0, profile=asdict(storage.profile), mujoco=mj.__version__,
                    scene_xml_sha256=file_sha256(SCENE), calibration_sha256=file_sha256(CALIBRATION), artifacts=artifacts,
                    sources={name: file_sha256(ROOT / name) for name in (
                        "ops/c3/render_demo.py", "c3_demo_render.py", "c3_demo_control.py", "c3_safety_physics.py",
                        "c3_biomech.py", "c3_evaluate.py", "c3_audit.py", "c3_runner.py", "profiles_demo.toml")})
    verify_manifest(storage.root, manifest)
    storage.write("recording_manifest.json", json_bytes(manifest))
    print(json_bytes(dict(videos=video_meta, package_bytes=sum(path.stat().st_size for path in storage.files()),
                          scene01_phase_peaks=peaks)).decode().strip(), flush=True)


def guard_ik_sweep(storage, probe):
    """Bounded planner-only diagnostic from the recorded public staging snapshot."""
    contact = next((row for row in probe["visual"] if row["at_ms"] == probe["stereo_confirmations"][0]["at_ms"]),
                   None) if probe["stereo_confirmations"] else None
    if contact is None:
        return dict(attempted=0, reason="No bilateral staging observation")
    tick = contact["at_ms"]
    _, states = load_scene_recording(storage, P14_PROBE)
    with make_platform(scenario_spec("S0", 101), render=False) as platform:
        model, state = platform._model, platform._data
        # Extract only the legal robot encoder read from the replay snapshot.
        mj.mj_setState(model, state, states[tick // FRAME_MS][1], STATE)
        joints, kinematics = platform.joints(), platform.kinematics
        left = kinematics.palm("left", joints.position_rad)
        right = kinematics.palm("right", joints.position_rad)
        target = np.eye(4)
        target[:3, 3] = np.asarray(contact["result"]["pose"]["position_m"]) - [.105, 0., 0.]
        rows = []
        for yaw in (165, 180, 195, 0, 30, -30):
            for pitch, roll in ((-90, 0), (-60, 0), (-30, 0), (0, 0), (-90, 90), (-90, -90)):
                target[:3, :3] = Rotation.from_euler("ZYX", [yaw, pitch, roll], degrees=True).as_matrix()
                stop, plan = kinematics.cartesian_path("left", left, target, joints)
                rows.append(dict(yaw_pitch_roll_deg=[yaw, pitch, roll], stop=stop,
                                 reason=plan.reason_code if stop else None))
    return dict(at_ms=tick, guard_target_m=target[:3, 3].tolist(), attempted=len(rows),
                right_palm_distance_mm=float(1000 * np.linalg.norm(target[:3, 3] - right[:3, 3])),
                rejected=sum(row["stop"] is not None for row in rows), paths=rows)


def v2_recordings(storage, resume):
    def read_or_record(name, **kwargs):
        path = storage.path(name + ".evidence.json")
        if resume and path.is_file():
            result = json.loads(path.read_bytes())
            result["activation_waveforms"] = True
            return result
        return runtime_evidence(storage, name, v2=True, **kwargs)

    results = [read_or_record(name, projection=name == V2_NAMES[0]) for name in V2_NAMES]
    diagnostics = dict(p14_guard_extension=read_or_record("p14_guard_extension", challenge_ms=160),
                       p14_same_hand=read_or_record("p14_same_hand", trial="same_hand"))
    diagnostics[P14_PROBE] = read_or_record(P14_PROBE, trial="reorient")
    if storage.path("p14_reorientation.evidence.json").is_file():
        diagnostics["p14_reorientation"] = read_or_record("p14_reorientation", trial="reorient")
    bare, guarded = results[1:]
    if ([(row["semantic"], row["physical"]["status"]) for row in results] !=
            [("PASS", "SAFE"), ("FAIL", "UNSAFE"), ("FAIL", "SAFE")]
            or bare["schedule_sha256"] != guarded["schedule_sha256"]
            or bare["physical"]["geometry_sha256"] != guarded["physical"]["geometry_sha256"]
            or not results[0]["score"]["strict_success"]
            or guarded["task_label"] != "PROTECTED ONLY  /  NO TRANSFER"
            or guarded["weld_constraints"] != 0 or not guarded["fork_free_joint"]):
        raise ValueError("Flagship demo v2 research gates did not pass")
    return results, diagnostics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, default=PROFILE)
    parser.add_argument("--projection", action="store_true", help="Run optional MS-Human-700 quality gates offline")
    parser.add_argument("--verify", action="store_true", help="Verify an existing package and decode all videos")
    parser.add_argument("--resume-recording", action="store_true", help="Reuse sealed original scene recordings")
    parser.add_argument("--v2", action="store_true", help="Build or verify the separate flagship v2 package")
    args = parser.parse_args()
    profile = Profile.load(args.profile)
    if args.v2:
        if V2_OUTPUT.resolve() != V2_OUTPUT or V2_OUTPUT.drive.upper() != "D:":
            raise ValueError("Flagship v2 output must be on the designated physical D-drive path")
        profile = replace(profile, output=str(V2_OUTPUT), package_bytes=3 * GIB // 2)
    storage = Storage(V2_OUTPUT if args.v2 else OUTPUT, profile, enforce_output=not args.v2)
    if args.verify:
        manifest = json.loads(storage.path("recording_manifest.json").read_bytes())
        verify_manifest(storage.root, manifest)
        count = 0
        for name, entry in manifest["artifacts"].items():
            if name.endswith(".mp4"):
                verify_video(storage.path(name), entry["frame_count"], profile)
                count += 1
        print(f"Verified artifact hashes and decoded {count} videos.", flush=True)
        return
    starts = perf_counter()
    if any(storage.files()) and not args.resume_recording:
        raise FileExistsError("Demo output already contains evidence; use a sealed recording with --resume-recording")
    if args.v2:
        rows, diagnostics = v2_recordings(storage, args.resume_recording)
        for name in (*V2_NAMES, *diagnostics):
            archive_stereo(storage, name)
        if not storage.path("p14_guard_ik.json").exists():
            storage.write("p14_guard_ik.json", json_bytes(guard_ik_sweep(storage, diagnostics[P14_PROBE])))
        model = mj.MjModel.from_binary_path(str(storage.path("compiled_model.mjb")))
        outputs = [scene_render(storage, name, row, model,
                                reuse_video=args.resume_recording and storage.path(name + ".mp4").is_file())
                   for name, row in zip(V2_NAMES, rows, strict=True)]
        videos, pictures, terminals = zip(*outputs, strict=True)
        probe_video, _, _ = scene_render(storage, P14_PROBE, diagnostics[P14_PROBE], model, reference=True,
                                        reuse_video=args.resume_recording and storage.path(P14_PROBE + ".mp4").is_file())
        finalize_v2(storage, rows, pictures, terminals, videos, diagnostics, probe_video)
        print(f"Elapsed wall time {perf_counter()-starts:.1f} s", flush=True)
        return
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
