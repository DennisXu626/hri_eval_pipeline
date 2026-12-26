"""Task-agnostic atomic dispatch over robot encoders, stereo, and delayed pads."""

from collections import deque
from math import floor, hypot

import numpy as np

from c3_client_results import ClientAtomicResult, ClientMotionResult, IKDiagnostics, ToolAllowance, VisionCapture
from c3_contracts import (AtomicCall, AtomicError, BaseMotionResult, HandResult, HumanHandResult,
                          ObjectResult, RGBDResult, RobotStateResult, VisualEstimate, WaitResult, WrenchSummary)
from c3_tracking import InHandTracker, geometry
from c3_vision_client import PerceptionInfraFailure, VisionClient
from c3_robot import matrix_from_pose, pose_error, pose_from_matrix
from hardware_contracts import BASELINE, HEIGHT, WIDTH
from perception_assets import PROMPTS

TOOL_LIMIT = 32
CONTROL_S = .020
SIM_TICK_LIMIT = 2200
VISION_LIMIT = 12
VISION_TOOLS = ("observe_rgbd", "locate_object", "locate_human_hand")


class CIMockVision:
    """Deterministic synthetic outputs. No simulator handle or inferred ground truth."""

    name = "ci_mock"
    evaluation_allowed = False

    def __init__(self, pose_fixture=None):
        self._pose_fixture = pose_fixture

    def depth(self, observation):
        return b"\xe8\x03" * (WIDTH * HEIGHT), b"\x01" * (WIDTH * HEIGHT)

    def object(self, observation, asset):
        pose = self._pose_fixture if asset == "fork_v1" else None
        return VisualEstimate(pose, .75 if pose else 0., observation.timestamp_s,
                              "VALID" if pose else "NO_DETECTION")

    def hand(self, observation):
        return HumanHandResult(None, None, (), 0., None, "unavailable")


class CISGBMVision(CIMockVision):
    """C3a abstaining stereo stub. It never substitutes synthetic depth."""

    name = "ci_sgbm"
    evaluation_allowed = False

    def depth(self, observation):
        return None, None

    def object(self, observation, asset):
        return VisualEstimate(None, 0., observation.timestamp_s, "UNAVAILABLE")


def _wrench_summary(wrenches):
    if not wrenches:
        return None
    forces = {w.pad: hypot(*w.force_n) for w in wrenches}
    return WrenchSummary(tuple(name for name, force in forces.items() if force >= .20),
                         max(forces.values()), any(w.saturated for w in wrenches))


class _TactileEvents:
    """Time-based hysteresis on distinct causal pad samples."""

    def __init__(self):
        self.cursor = -1.
        self.state = {side: [False, None] for side in ("left", "right")}
        self.events = {side: deque(maxlen=64) for side in self.state}

    def sample(self, samples):
        for packet in samples:
            t = packet[0].timestamp_s
            if t <= self.cursor:
                continue
            for arm, (active, since) in self.state.items():
                peak = max(hypot(*w.force_n) for w in packet if w.pad.startswith(arm + "_"))
                triggered = peak <= .10 if active else peak >= .20
                since = (t if since is None else since) if triggered else None
                dwell = .060 if active else .040
                if since is not None and t - since >= dwell - 1e-10:
                    self.events[arm].append(("release" if active else "contact", t))
                    active, since = not active, None
                self.state[arm] = [active, since]
            self.cursor = t


class C3Tools:
    def __init__(self, platform, vision, *, evaluation=False, tool_limit=TOOL_LIMIT,
                 sim_tick_limit=SIM_TICK_LIMIT, vision_limit=VISION_LIMIT, tracker=None):
        if evaluation and (type(vision) is not VisionClient or not vision.session):
            raise ValueError("Active pinned GPU session required")
        for value, maximum in ((tool_limit, TOOL_LIMIT), (sim_tick_limit, SIM_TICK_LIMIT),
                               (vision_limit, VISION_LIMIT)):
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError("Invalid C3 budget")
        self.platform, self.vision = platform, vision
        self.tracker = tracker or (InHandTracker() if type(vision) is VisionClient else None)
        if self.tracker:
            platform.sensor_listener = self._sample
        self.tool_limit, self.sim_tick_limit, self.vision_limit = tool_limit, sim_tick_limit, vision_limit
        self.calls = self.vision_updates = 0
        self._cache_tick = -1
        self._capture = None
        self._vision_target = vision.asset if type(vision) is VisionClient else next(iter(PROMPTS))
        self._vision_cache = {}
        self._events = _TactileEvents()
        self._inactive = False
        self._handlers = {
            "observe_rgbd": self._observe_rgbd, "locate_object": self._locate_object,
            "locate_human_hand": self._locate_human_hand, "get_robot_state": self._robot_state,
            "move_ee": self._move_ee, "set_hand": self._set_hand,
            "wait_for_contact_or_release": self._wait, "move_base": self._move_base,
        }

    def _sample(self):
        self.tracker.sample(self.platform.timestamp_s, self.platform.joints(),
                            self.platform.pad_samples_after(self.tracker.cursor), self.platform.kinematics)

    def dispatch(self, call):
        now = self.platform.timestamp_s
        start_tick = self.platform.ticks
        call_id = ""
        try:
            if (type(call) is AtomicCall and type(call.call_id) is str and 1 <= len(call.call_id) <= 64
                    and call.call_id.isascii() and call.call_id.isprintable()):
                call_id = call.call_id
            if self.calls >= self.tool_limit:
                return ClientAtomicResult(call_id, "budget_exhausted", now, 0.,
                                          error=AtomicError("TOOL_BUDGET", False))
            self.calls += 1
            if self._inactive:
                return ClientAtomicResult(call_id, "unavailable", now, 0., error=AtomicError("PHYSICS_FAULT", False))
            if not call_id:
                raise ValueError("Invalid call")
            args = call.arguments()
        except ValueError:
            return ClientAtomicResult(call_id, "rejected", now, 0., error=AtomicError("INVALID_CALL", True))
        if self.tracker:
            asset = args.get("asset")
            if type(self.vision) is VisionClient and call.tool in ("observe_rgbd", "locate_human_hand"):
                asset = self._vision_target
            # Moving the free arm does not select a new grasp. Continue sampling
            # the holding wrist and delayed pads throughout the other arm's motion.
            arm = args.get("arm")
            if call.tool == "move_ee" and self.tracker.anchor is not None:
                arm = self.tracker.arm
            self.tracker.select(arm, asset)
            self._sample()
        vision_before = self.vision_updates
        try:
            status, data, error = self._handlers[call.tool](**args)
        except PerceptionInfraFailure:
            if self.tracker:
                self.tracker.invalidate("infrastructure")
            return ClientAtomicResult(call_id, "unavailable", now, 0.,
                                      error=AtomicError("PERCEPTION_INFRA_FAILURE", False))
        if error and error.code == "PHYSICS_FAULT":
            self._inactive = True
        capture = None
        if call.tool in VISION_TOOLS and data is not None:
            capture = VisionCapture(f"stereo-{self._cache_tick}", self._capture.timestamp_s,
                                    cached_same_tick=self.vision_updates == vision_before)
        remaining = ToolAllowance(self.tool_limit - self.calls, self.vision_limit - self.vision_updates,
                                  self._remaining_ticks * CONTROL_S)
        return ClientAtomicResult(call_id, status, self.platform.timestamp_s,
                                  (self.platform.ticks - start_tick) * CONTROL_S, data, error,
                                  vision_capture=capture, remaining=remaining)

    def _vision_data(self, key, getter, asset=None):
        tick = self.platform.ticks
        target = asset or self._vision_target
        if tick != self._cache_tick:
            if self.vision_updates >= self.vision_limit:
                return None, AtomicError("PERCEPTION_BUDGET", True)
            self._cache_tick = tick
            self._vision_cache.clear()
            try:
                self._capture = self.platform.capture()
            except (RuntimeError, ValueError):
                self._capture = None
        if self._capture is None:
            return None, AtomicError("VISION_UNAVAILABLE", True)
        # One GPU update per capture and target. Depth can be fetched later
        # from the same server result without charging another update.
        if target not in self._vision_cache:
            if self.vision_updates >= self.vision_limit:
                return None, AtomicError("PERCEPTION_BUDGET", True)
            self.vision_updates += 1
            views = {}
            if type(self.vision) is VisionClient:
                depth, obj, hand = self.vision.infer(self._capture, target, include_depth=key == "depth")
                views = dict(object=obj, hand=hand)
                if depth is not None:
                    views["depth"] = depth
            self._vision_cache[target] = views
        elif target != self._vision_target and type(self.vision) is VisionClient:
            # Replay the switch against the service's same-frame cache without a new GPU update.
            self.vision.infer(self._capture, target)
        self._vision_target = target
        views = self._vision_cache[target]
        if key not in views:
            views[key] = getter(self._capture)
        if self.tracker and "object" in views and "tracking" not in views:
            propagated = self.tracker.observe(views["object"], self.platform.kinematics)
            views["tracking"] = propagated, self.tracker.state == "INVALID"
        return views[key], None

    @staticmethod
    def _vision_failure(error):
        return ("budget_exhausted" if error.code == "PERCEPTION_BUDGET" else "unavailable", None, error)

    def _observe_rgbd(self):
        depth, error = self._vision_data("depth", self.vision.depth)
        if error:
            return self._vision_failure(error)
        obs = self._capture
        data = RGBDResult(f"stereo-{self._cache_tick}", obs.timestamp_s, *obs.rgb[:2], *depth,
                          obs.cameras[0].K, BASELINE, obs.cameras[0].T_base_from_cam,
                          self.vision.name if depth[0] is not None else None)
        return ("ok" if depth[0] is not None else "partial"), data, None

    def _locate_object(self, prompt, asset):
        estimate, error = self._vision_data("object", lambda obs: self.vision.object(obs, asset), asset)
        if error:
            return self._vision_failure(error)
        valid = estimate.quality == "VALID" and estimate.pose is not None
        symmetry = geometry(asset)[0]
        if self.tracker:
            propagated, rejected = self._vision_cache[asset]["tracking"]
            # An intervening action can invalidate a cached FK decision.
            if propagated and self.tracker.state == "FK_PROPAGATED":
                return "partial", ObjectResult(asset, False, propagated.pose, propagated.source,
                    propagated.confidence, propagated.age_s, symmetry, (), estimate.quality, propagated, True), None
            # A target switch clears continuity but leaves accepted visual measurements usable.
            invalid = self.tracker.state == "INVALID" and (not valid or self.tracker.reason != "target_changed")
            if rejected or invalid:
                return "not_found", ObjectResult(asset, False, None, None, 0., None, symmetry, (),
                    "POSE_INCONSISTENT" if valid else estimate.quality,
                    requires_visual_reconfirmation=True), AtomicError("NO_DETECTION", True)
        anchored = valid and self.tracker is not None and self.tracker.state == "GRASP_ANCHORED"
        data = ObjectResult(asset, valid, estimate.pose if valid else None, "vision" if valid else None,
                            estimate.confidence, self.platform.timestamp_s - estimate.capture_s,
                            symmetry, (), estimate.quality, requires_visual_reconfirmation=not valid,
                            grasp_anchored=anchored)
        status, code = {
            "VALID": ("ok", None), "NO_DETECTION": ("not_found", "NO_DETECTION"),
            "UNAVAILABLE": ("unavailable", "VISION_UNAVAILABLE"),
            "OCCLUDED": ("occluded", "NO_DETECTION"), "STALE": ("stale", "NO_DETECTION"),
        }.get(estimate.quality, ("not_found", "NO_DETECTION"))
        return status, data, AtomicError(code, True) if code else None

    def _locate_human_hand(self):
        data, error = self._vision_data("hand", self.vision.hand)
        if error:
            return self._vision_failure(error)
        if data.palm is None and data.wrist is None and not data.landmarks:
            return "not_found", data, AtomicError("NO_DETECTION", True)
        return ("ok" if data.palm and data.wrist else "partial"), data, None

    def _robot_state(self):
        joints = self.platform.joints()
        frames = self.platform.kinematics.forward(joints)
        pads = self.platform.pads()
        return "ok", RobotStateResult(joints, frames.wrists, frames.palms, pads,
                                     pads[0].timestamp_s if pads else None, _wrench_summary(pads),
                                     self.platform.capabilities), None

    @property
    def _remaining_ticks(self):
        return max(0, self.sim_tick_limit - self.platform.ticks)

    def _move_ee(self, arm, pose_6d, frame):
        kinematics = self.platform.kinematics
        joints = self.platform.joints()
        start = kinematics.palm(arm, joints.position_rad)
        if max(map(abs, pose_6d[:3])) > 2.:
            data = ClientMotionResult(None, pose_from_matrix(start), None, None, 0., "WORKSPACE",
                                      IKDiagnostics("REQUEST_RANGE"))
            return self._motion_status("WORKSPACE", data)
        target = matrix_from_pose(pose_6d)
        if frame == "ee":
            target = start @ target
        stop, plan = kinematics.cartesian_path(arm, start, target, joints)
        diagnostics = plan if stop is not None else None
        t0 = self.platform.ticks
        if stop is None:
            stop = self.platform.run_arm(arm, plan, self._remaining_ticks)
        achieved = kinematics.palm(arm, self.platform.joints().position_rad)
        dp, dr = pose_error(achieved, target)
        pe, re = hypot(*dp), hypot(*dr)
        if stop is None and (pe > .002 or re > np.deg2rad(1.2)):
            stop = "TRACKING_RESIDUAL"
        data = ClientMotionResult(pose_from_matrix(target), pose_from_matrix(achieved), pe, re,
                                  (self.platform.ticks - t0) * CONTROL_S, stop, diagnostics)
        return self._motion_status(stop, data)

    def _set_hand(self, arm, command):
        t0 = self.platform.ticks
        try:
            target = self.platform.hand_target(arm, command)
        except ValueError:
            return "rejected", None, AtomicError("HAND_LIMIT", True)
        if self.tracker and command == "open":
            self.tracker.invalidate("release")
        stop = self.platform.run_hand(arm, target, self._remaining_ticks)
        if self.tracker and command == "open" and stop is None:
            self.tracker.invalidate("release")
        data = HandResult(command, self.platform.hand_joints(arm), (self.platform.ticks - t0) * CONTROL_S, stop)
        return self._motion_status(stop, data)

    @staticmethod
    def _motion_status(stop, data):
        if stop is None:
            return "ok", data, None
        status = {
            "CLOCK_BUDGET": "budget_exhausted", "MECHANICAL_STOP": "partial",
            "TRACKING_RESIDUAL": "partial", "PHYSICS_FAULT": "unavailable",
        }.get(stop, "rejected")
        return status, data, AtomicError(stop, stop not in ("PHYSICS_FAULT", "CLOCK_BUDGET"))

    def _wait(self, arm, event, timeout_s):
        count = floor(timeout_s / CONTROL_S + 1e-9)
        count = min(count, self._remaining_ticks)
        if count == 0:
            return "budget_exhausted", None, AtomicError("CLOCK_BUDGET", False)
        first_tick = self.platform.ticks
        self._events.sample(self.platform.pad_samples_after(self._events.cursor))
        self._events.events[arm].clear()
        found = None
        stop = None
        for _ in range(count):
            stop = self.platform.wait_tick()
            self._events.sample(self.platform.pad_samples_after(self._events.cursor))
            found = next((e for e in self._events.events[arm] if event in (e[0], "either")), None)
            if stop or found:
                break
        elapsed = (self.platform.ticks - first_tick) * CONTROL_S
        summary = _wrench_summary(tuple(w for w in self.platform.pads() if w.pad.startswith(arm + "_")))
        data = WaitResult(*(found or ("timeout", None)), elapsed, summary.active_pads if summary else (), summary)
        if stop:
            return self._motion_status(stop, data)
        if found:
            if self.tracker and found[0] == "release":
                self.tracker.invalidate("release")
            return "ok", data, None
        if count < floor(timeout_s / CONTROL_S + 1e-9):
            return "budget_exhausted", data, AtomicError("CLOCK_BUDGET", False)
        return "timeout", data, AtomicError("TIMEOUT", True)

    def _move_base(self, x, y, yaw):
        kind = self.platform.capabilities.base_type
        code = "BASE_FIXED" if kind == "fixed" else "BASE_UNAVAILABLE"
        return "unsupported", BaseMotionResult(kind, False, (0., 0., 0.)), AtomicError(code, False)
