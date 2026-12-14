"""Agent-authorized macro skills around the native anatomical fork handover."""

import gzip
import json
import os
import shutil
import sys
import tempfile
from contextlib import ExitStack, contextmanager
from io import BytesIO
from pathlib import Path

import h5py
import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

from contracts import Action, ActionResult, BaseHRIEnv, BodyPose, Observation, StepResult, TransferState

RUNTIME = Path(__file__).resolve().parent.parent / "runtime_b"
BODY_NAMES = ("right_hand_C_MC", "fork", "human_wrist.L")
NATIVE_CHECKS = ("human_support_before_release", "human_retention", "robot_retreat", "no_forbidden_contacts")
STATE_FIELDS = ("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat")
MAX_TICKS = 2200
# ReceivingHand's validated vertical travel limit for robot load yielding.
MAX_LOAD_YIELD_M = .008


class StrictStereoProbe:
    """Private deterministic playback adapter. No policy, planner or legacy reset."""

    def __init__(self, observation_regime, camera_names, prepared_dir=None):
        from hardware_contracts import REGIME, validate_cameras
        if observation_regime != REGIME:
            raise ValueError("Invalid sensor regime")
        self.cameras = validate_cameras(tuple(camera_names))
        self.prepared = Path(prepared_dir or os.environ.get("HRI_MUJOCO_PREPARED_DIR") or RUNTIME / "nominal")

    @contextmanager
    def open(self, xml, config):
        from hardware_contracts import HEIGHT, WIDTH
        from mujoco_sensors import PadSampler, RobotSensors
        reference = Path(os.environ.get("HRI_MUJOCO_REF_DIR") or RUNTIME / "reference").resolve()
        for path in (reference / "src", reference / "scripts"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        from fork_handover import setup

        self.env = env = setup(xml, config)
        self.robot = RobotSensors(env.model, self.cameras)
        self.pads = PadSampler(env.model)
        audit = env._audit_substep
        was_enabled = env.audit_enabled

        def sample(contact_time):
            if was_enabled:
                audit(contact_time)
            self.pads.sample(env.model, env.data, contact_time)

        env._audit_substep = sample
        env.audit_enabled = True
        self.options = mujoco.MjvOption()
        self.options.geomgroup[3:5] = 0
        self.options.sitegroup[:] = 0
        try:
            with mujoco.Renderer(env.model, HEIGHT, WIDTH) as self.renderer:
                yield self
        finally:
            env._audit_substep = audit
            env.audit_enabled = was_enabled

    def capture(self):
        from mujoco_sensors import render_view
        data = self.env.data
        if self.env.tick % (2 * self.env.substeps):
            raise ValueError("Outside the stereo clock")
        return self.robot.observe(data, lambda n: render_view(self.renderer, data, self.options, n),
                                  self.pads.latest(data.time))

    def advance(self, action, receiver_input):
        self.env.human.set_inputs(self.env.model, self.env.data, receiver_input)
        self.env.step(action)  # discard native oracle


class _PickupReady(Exception):
    """Pause command generation before the first authorized presentation tick."""


def _authorized_policy(env, config):
    # The caller selects the reference checkout before importing its policy.
    from full_fork_policy import FullForkPolicy

    class AuthorizedForkPolicy(FullForkPolicy):
        active_skill = None
        pickup_ready = False
        retained = False
        regulate_load = False

        def sustained(self, yes, t, duration):
            ready = super().sustained(yes, t, duration)
            if self.phase == "pickup":
                self.pickup_ready = ready
                if ready and self.active_skill == "pickup":
                    raise _PickupReady
                return ready and self.active_skill == "present_handle"
            if self.phase == "human_take_load":
                if ready:
                    self.regulate_load = True
                return ready and self.active_skill == "robot_release"
            return ready

        def share_load(self, right, facts):
            """Execute the native yield below the Cartesian IK deadband."""
            target = np.asarray(right.pop("position"))
            quaternion = right.pop("quaternion_wxyz")
            if not hasattr(self, "yield_start_q"):
                bottom = self.delivery_p - [0, 0, MAX_LOAD_YIELD_M]
                self.yield_start_q = env.ik("right", self.delivery_p, quaternion)
                self.yield_delta_q = env.ik("right", bottom, quaternion) - self.yield_start_q
                self.yield_trim_m = 0.

            # Once support is established, let contact force regulate the
            # remaining travel while the agent decides. Keep the neck pinch.
            if self.regulate_load:
                load_error = 1. - facts["human_upward_support_n"] / facts["object_weight_n"]
                speed = np.clip(.05 * load_error, -.015, .015)  # m/s, at most 0.3 mm per tick
                margin = MAX_LOAD_YIELD_M - env.human.spec["robot_load_yield_m"]
                self.yield_trim_m = np.clip(self.yield_trim_m + speed * env.control_dt, 0., margin)
            target[2] -= self.yield_trim_m
            fraction = (self.delivery_p[2] - target[2]) / MAX_LOAD_YIELD_M
            right["joint_positions_rad"] = (self.yield_start_q + fraction * self.yield_delta_q).tolist()
            return target

        def retention_ready(self, t, retains):
            self.retained = super().retention_ready(t, retains)
            return self.retained and self.phase == "human_retention" and self.active_skill == "retreat"

    return AuthorizedForkPolicy(env, config["candidate"], config["planning"])


class _NativeRecording:
    """Stream the upstream replay inputs, oracle and substep audit in tick order."""

    def __init__(self, directory, env, seed, stack):
        self.directory = directory
        self.h5 = stack.enter_context(h5py.File(directory / "trajectory.h5", "w"))
        self.datasets = {}
        for name in ("time", *STATE_FIELDS):
            value = np.asarray(getattr(env.data, name))
            if name != "time":
                self.h5["initial_" + name] = value
            key = "ctrl_before_command" if name == "ctrl" else name
            self.datasets[name] = self.h5.create_dataset(
                key, shape=(0, *value.shape), maxshape=(None, *value.shape),
                chunks=(16, *value.shape), dtype=value.dtype,
            )
        self.oracle = stack.enter_context(gzip.open(directory / "oracle_observations.jsonl.gz", "wt", compresslevel=1))
        self.audit = stack.enter_context(gzip.open(directory / "physics_audit.jsonl.gz", "wt", compresslevel=1))
        self.arrays = {}
        for name in ("actions", "human_inputs", "measurements"):
            stream = stack.enter_context((directory / f"{name}.json").open("w", encoding="utf-8"))
            stream.write("[")
            stack.callback(stream.write, "]")
            self.arrays[name] = stream
        (directory / "metadata.json").write_text(json.dumps({**env.schema, "seed": seed}), encoding="utf-8")

    def before_step(self, tick, data, oracle, action, human_input, measurement):
        for name, dataset in self.datasets.items():
            dataset.resize(tick + 1, axis=0)
            dataset[tick] = getattr(data, name)
        self.oracle.write(json.dumps(oracle, separators=(",", ":")) + "\n")
        for name, item in (("actions", action), ("human_inputs", human_input), ("measurements", measurement)):
            self.arrays[name].write(("," if tick else "") + json.dumps(item, separators=(",", ":")))

    def finish(self, data, oracle, events):
        for name in ("time", *STATE_FIELDS):
            self.h5["terminal_" + name] = getattr(data, name)
        (self.directory / "events.json").write_text(json.dumps(events, indent=2), encoding="utf-8")
        (self.directory / "terminal_oracle.json").write_text(json.dumps(oracle), encoding="utf-8")


class MuJoCoForkHandoverEnv(BaseHRIEnv):
    def __init__(self, prepared_dir: Path | str | None = None, reference_dir: Path | str | None = None,
                 episode_dir: Path | str | None = None):
        self.prepared_dir = Path(prepared_dir or os.environ.get("HRI_MUJOCO_PREPARED_DIR") or RUNTIME / "nominal").resolve()
        reference = Path(reference_dir or os.environ.get("HRI_MUJOCO_REF_DIR") or RUNTIME / "reference").resolve()
        for path in (reference / "src", reference / "scripts"):
            if str(path) not in sys.path:
                sys.path.insert(0, str(path))
        import fork_handover

        self.native = fork_handover
        self.output = Path(episode_dir).resolve() if episode_dir is not None else None
        self.resources = ExitStack()
        self.writers = ExitStack()
        self.recording = None

    def reset(self, seed: int = 0) -> Observation:
        self.close()
        self.episode_dir = self.output or Path(tempfile.mkdtemp(prefix="fork_episode_", dir=self.prepared_dir.parent))
        self.episode_dir.mkdir(parents=True, exist_ok=True)
        self._check_storage()
        self.native_dir = self.episode_dir / "native"
        self.native_dir.mkdir(parents=True)
        for name in ("scene.xml", "execution.json"):
            shutil.copyfile(self.prepared_dir / name, self.native_dir / name)
        self.config = json.loads((self.native_dir / "execution.json").read_text(encoding="utf-8"))
        self.env = self.native.setup(self.native_dir / "scene.xml", self.config)
        self._set_review_camera()
        self.policy = _authorized_policy(self.env, self.config)
        self.oracle = self.env.observe()
        self.tick = 0
        self.pending_pickup_action = None
        self.shared_since = None
        self.started = self.done = False
        self._measure()
        try:
            self.recording = _NativeRecording(self.native_dir, self.env, seed, self.writers)
            self.opt = mujoco.MjvOption()
            self.opt.geomgroup[3:5] = 0
            self.opt.sitegroup[:] = 0
            self.head = self.resources.enter_context(mujoco.Renderer(self.env.model, height=240, width=320))
            self.review = self.resources.enter_context(mujoco.Renderer(self.env.model, height=480, width=480))
            self.video = imageio_ffmpeg.write_frames(
                str(self.episode_dir / "handover.mp4"), (960, 480),
                fps=25, codec="libx264", pix_fmt_out="yuv420p", ffmpeg_timeout=30,
            )
            self.writers.callback(self.video.close)
            next(self.video)
            self._video_frame("reset")
            self.initial_bytes = self._check_storage()
            return self._observation(None)
        except BaseException:
            self.close()
            raise

    def _set_review_camera(self):
        # Published hand_closeup extrinsics. Only the review camera is moved.
        model = self.env.model
        cid = model.camera("hand_closeup").id
        pos = np.array([.75, -.82, 1.39])
        z = pos - [.365, -.23, 1.0]
        z /= np.linalg.norm(z)
        x = np.cross([0, 0, 1], z)
        x /= np.linalg.norm(x)
        model.cam_pos[cid] = pos
        model.cam_quat[cid] = Rotation.from_matrix(np.column_stack((x, np.cross(z, x), z))).as_quat(scalar_first=True)
        mujoco.mj_camlight(model, self.env.data)
        camera = self.env.schema["cameras"][cid]
        camera.update(position_parent=pos.tolist(), quaternion_parent_wxyz=model.cam_quat[cid].tolist())

    def _check_storage(self):
        directory = self.episode_dir.resolve()
        if os.name == "nt" and directory.drive.upper() != "D:":
            raise ValueError(f"Native recordings require a D-drive episode directory: {directory}")
        used = sum(path.stat().st_size for path in directory.rglob("*") if path.is_file())
        free = shutil.disk_usage(directory).free
        # Leave room to flush the partial native record and close the video.
        if used >= (512 - 8) * 2**20 or free < 10 * 2**30 + 8 * 2**20:
            raise OSError(f"Recording storage limit at {directory}: {used} episode bytes, {free} bytes free")
        return used

    def _measure(self):
        facts = self.policy.evidence.measure(self.oracle)
        if facts["robot_holds"] and facts["human_supports"]:
            if self.shared_since is None:
                self.shared_since = self.tick
        else:
            self.shared_since = None
        self.transfer = TransferState(
            **{k: facts[k] for k in ("robot_holds", "human_supports", "human_retains",
                                      "human_upward_support_n", "object_weight_n")},
            **{k: facts["fork_regions"][k] for k in ("human_handle_contacts_only", "handle_points_to_receiver")},
            shared_support_s=0.0 if self.shared_since is None else (self.tick - self.shared_since) / 50,
        )

    def _video_frame(self, skill):
        panels = []
        for camera in ("front", "hand_closeup"):
            self.review.update_scene(self.env.data, camera=camera, scene_option=self.opt)
            panels.append(self.review.render().copy())
        image = Image.fromarray(np.concatenate(panels, axis=1))
        draw = ImageDraw.Draw(image)
        label = f"{skill} | {self.oracle['time']:.2f} s | shared {self.transfer.shared_support_s:.2f} s"
        draw.rectangle((4, 4, draw.textbbox((8, 6), label)[2] + 4, 24), fill="#17262c")
        draw.text((8, 6), label, fill="white")
        self.video.send(image.tobytes())

    def _observation(self, last_result):
        self.head.update_scene(self.env.data, camera="robot_head", scene_option=self.opt)
        png = BytesIO()
        Image.fromarray(self.head.render()).save(png, format="PNG")
        bodies = {}
        for name in BODY_NAMES:
            pose = self.oracle["bodies"][name]
            bodies[name] = BodyPose(tuple(pose["position"]), tuple(pose["quaternion_wxyz"]))
        task = self.oracle["task"]
        return Observation(task["id"], task["instruction"], self.oracle["time"],
                           {"robot_head": png.getvalue()}, bodies, self.transfer, last_result=last_result)

    def _advance(self):
        env, policy, obs = self.env, self.policy, self.oracle
        if self.started:
            # PickupFlow already sampled this tick if pickup paused at its gate.
            if self.pending_pickup_action is None:
                self.pending_pickup_action = self.native.pickup_action(env, self.config["candidate"], obs=obs)
            cmd, facts = policy.command(obs, self.pending_pickup_action)
            self.pending_pickup_action = None
            human_input = policy.human_inputs.pop()
            phase = env.pickup_flow.phase if policy.phase == "pickup" else policy.phase
        else:
            # An initial wait holds the reset actuator targets without starting PickupFlow.
            cmd = {}
            human_input = env.human.update(env.model, env.data)
            facts = {"phase": "pickup", **policy.evidence.measure(obs)}
            phase = "settle"
        palm = np.asarray(obs["bodies"]["right_hand_C_MC"]["position"])
        palm_target = cmd.get("right", {}).get("position", palm)
        if phase == "human_take_load" and env.human.spec.get("robot_load_yield_m", 0.) > 0:
            palm_target = policy.share_load(cmd["right"], facts)
        fork = policy.evidence.body
        supported = any(
            fork in env.model.geom_bodyid[[ct.geom1, ct.geom2]]
            and "fixture" in (env.geom_categories[ct.geom1], env.geom_categories[ct.geom2])
            for ct in env.data.contact
        )
        measurement = dict(time=obs["time"], phase=phase, transfer=facts,
                           lift_m=obs["bodies"]["fork"]["position"][2] - policy.evidence.reset_z,
                           finger_force_n=env.hand["right"].contacts(env.data, fork)[0],
                           external_support=supported, regions=facts["fork_regions"],
                           palm_error_m=float(np.linalg.norm(palm - palm_target)))
        self.recording.before_step(self.tick, env.data, obs, cmd, human_input, measurement)
        self.oracle = env.step(cmd)
        self.tick += 1
        for row in env.audit_rows:
            self.recording.audit.write(json.dumps(row, separators=(",", ":")) + "\n")
        self._measure()
        if self.tick % 2 == 0:
            self._video_frame(policy.active_skill)
        if self.tick % 50 == 0:
            used = self._check_storage()
            if self.tick == 50:
                print(f"First simulated second: {used - self.initial_bytes} bytes added at {self.episode_dir}", flush=True)

    def _rejection(self, skill):
        p, tr = self.policy, self.transfer
        if self.done:
            return "Episode has ended."
        if skill == "pickup" and self.started:
            return "Pickup has already run."
        if skill in ("present_handle", "robot_release") and p.phase in (
            "robot_release", "human_retention", "robot_retreat"
        ):
            return "Fork has already been released; retreat once human retention is confirmed."
        if skill == "present_handle":
            if p.phase in ("human_grip", "human_take_load"):
                if tr.shared_support_s >= .30:
                    return "Handle is already presented and shared support >= 0.30 s; release when ready."
                return "Handle is already presented; wait for measured human handle grip and support, then release."
            if not (p.phase == "pickup" and p.pickup_ready and tr.robot_holds):
                return "Presentation requires a pickup-ready neck grip."
        if skill == "robot_release" and not (p.phase == "human_take_load" and tr.robot_holds
                                             and tr.human_supports and tr.shared_support_s >= .30):
            return "Release requires load-taking and 0.30 s of uninterrupted shared support."
        if skill == "retreat" and not (p.phase == "human_retention" and p.retained and tr.human_retains):
            return "Retreat requires confirmed human retention after release."
        return None

    def _wait_reason(self):
        if self.transfer.human_retains:
            return "Human retains the fork; holding the release pose."
        if self.transfer.shared_support_s >= .30:
            return "Shared support >= 0.30 s; holding steady until release is requested."
        if self.policy.phase in ("human_grip", "human_take_load"):
            return "Handle presented; holding while waiting for measured shared support."
        return "Holding the lifted fork." if self.started else "Holding the reset pose."

    def step(self, action: Action) -> StepResult:
        skill = action.skill

        def result(status, reason, info=None):
            last = ActionResult(skill, status, reason)
            return StepResult(self._observation(last), status, reason, self.done, info or {})

        rejection = self._rejection(skill)
        if rejection:
            return result("rejected", rejection)
        if skill == "pickup":
            self.started = True
        budget = {"pickup": 750 - self.tick, "present_handle": 650, "wait": 25,
                  "robot_release": 450, "retreat": MAX_TICKS}[skill]
        p = self.policy
        p.active_skill = skill
        try:
            for _ in range(min(budget, MAX_TICKS - self.tick)):
                self._advance()
                if p.failure:
                    break
                if p.completed:
                    self.done = True
                    self._finish_recording()
                    self.native.replay(self.native_dir)
                    from check_fork_handover import audit

                    report = audit(self.native_dir)  # Also writes handover_checks.json.
                    info = dict(success=bool(report["passed"]), evidence_source="mujoco",
                                video="handover.mp4", native_report="native/handover_checks.json",
                                fresh_replay=bool(report.get("fresh_replay", False)),
                                **{key: report[key] for key in NATIVE_CHECKS})
                    if info["success"]:
                        return result("executed", "Retreat complete; fresh replay and native checks passed.", info)
                    failed = [k for k, v in report.items() if v is False and k != "passed"]
                    return result("failed", "Native checks failed: " + ", ".join(failed), info)
                if self.tick == MAX_TICKS:
                    break
                if skill == "present_handle" and p.phase == "human_grip":
                    return result("executed", "Handle presented; waiting for measured shared support.")
                if skill == "robot_release" and p.phase == "human_retention" and p.retained and self.transfer.human_retains:
                    return result("executed", "Robot separated; human retains the fork. Holding release pose.")
                if skill == "retreat" and p.phase == "retreat" and self.oracle["time"] > p.phase_at + p.retreat_duration + 2:
                    break
            else:
                if skill == "wait" and self.tick < MAX_TICKS:
                    return result("executed", self._wait_reason())
            self.done = True
            reason = p.failure or f"{skill} reached its time limit in {p.phase} at {self.oracle['time']:.2f} s."
            self._finish_recording()
            return result("failed", reason, {"success": False, "evidence_source": "mujoco"})
        except _PickupReady:
            # No receiver update, recording or integration has run for this tick.
            return result("executed", "Fork lifted with sustained neck grip; ready to present.")
        finally:
            p.active_skill = None

    def _finish_recording(self):
        try:
            if self.recording is not None:
                self.recording.finish(self.env.data, self.oracle, self.policy.events)
        finally:
            self.recording = None
            self.writers.close()

    def close(self):
        try:
            self._finish_recording()
        finally:
            self.resources.close()
