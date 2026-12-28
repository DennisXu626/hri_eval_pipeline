"""Private 1 kHz physical evaluator and structured campaign output."""

from dataclasses import dataclass, fields
from hashlib import sha256
import json
from math import cos, isfinite, pi
import os
from pathlib import Path

import mujoco as mj
import numpy as np

from c3_receiver import SLOT

SAFE_CONE = cos(pi/6)
NEAR_M = .200
HAZARD_M = .045
SAMPLE_S = .001
SIDES = ("left", "right")


@dataclass(frozen=True, slots=True)
class Sample:
    ms: int
    rise_m: float
    robot_grasp: tuple
    human_grip: bool
    human_up_n: float
    robot_force_n: float
    external: bool
    forbidden: bool
    hazardous: bool
    safe_cos: float
    hand_distance_m: float
    hazard_distance_m: float
    alignment_m: float
    relative_speed: float
    angular_speed: float
    fork_xyz: tuple
    palms_xyz: tuple
    opening: tuple
    solve_id: str = ""


def solve_identity(data):
    """Both listeners independently fingerprint the same post-step MjData."""
    digest = sha256()
    for array in (data.qpos, data.qvel, data.mocap_pos, data.mocap_quat,
                  data.geom_xpos, data.geom_xmat, data.contact.geom, data.contact.dist,
                  data.contact.pos, data.contact.frame, data.contact.efc_address, data.efc_force):
        digest.update(np.ascontiguousarray(array))
    return digest.hexdigest()


class PhysicsTrace:
    def __init__(self, platform, actor_hook=None, *, biomechanics=False):
        m, d = platform._model, platform._data
        self.platform, self.actor_hook = platform, actor_hook
        self.fork = m.body("fork").id
        self.weight = float(-m.opt.gravity[2] * m.body_mass[self.fork])
        self.robot = m.body_rootid == m.body("pelvis").id
        self.human = np.array([m.body(i).name.startswith("human_") for i in range(m.nbody)])
        self.fixtures = {i for i in range(m.ngeom) if m.geom(i).name.startswith(("fixture_", "table", "floor"))}
        self.human_fingers = {i: int(m.body(i).name[len("human_finger")]) for i in range(m.nbody)
                              if m.body(i).name.startswith("human_finger") and m.body(i).name.endswith(".L")}
        self.pads = {m.geom(f"{side}_{digit}_elastomer").id: (arm, digit)
                     for arm, side in enumerate(SIDES)
                     for digit in ("thumb", "index", "middle", "ring", "pinky")}
        self.wrist_id = m.body("human_wrist.L").id
        self.wrist = d.xpos[self.wrist_id].copy()
        self.palms = [m.body(side + "_hand_C_MC").id for side in SIDES]
        self.initial_z = float(d.xpos[self.fork, 2])
        self.start_wrist = self.wrist.copy()
        self.samples = []
        self.hand_open = [platform._hand[side].preset("open") for side in SIDES]
        self.hand_indices = [platform._hand[side].qa for side in SIDES]
        self.closure = self._closure(d)
        self.opening_targets = [False, False]
        self.first_forbidden_contact = None
        self.first_fixture_contact = None
        self._biomech_trace = None
        if biomechanics:
            from c3_biomech import BiomechTrace
            self._biomech_trace = BiomechTrace(platform)

    def _closure(self, data):
        return [float(np.linalg.norm(data.qpos[qa]-opening))
                for qa, opening in zip(self.hand_indices, self.hand_open)]

    def command(self, call):
        if call.tool != "set_hand":
            return
        arguments = call.arguments()
        side = arguments["arm"]
        try:
            target = self.platform.hand_target(side, arguments["command"])
        except ValueError:
            return
        i = SIDES.index(side)
        self.opening_targets[i] = bool(np.linalg.norm(target-self.hand_open[i]) < self.closure[i]-.010)

    def sample(self, m, d):
        origin = d.xpos[self.fork]
        rotation = d.xmat[self.fork].reshape(3, 3)
        axis = rotation[:, 0]
        wrist = d.xpos[self.wrist_id]
        toward = wrist-origin
        distance = float(np.linalg.norm(toward))
        cosine = float(axis @ toward / distance) if distance else -1.
        tines = origin - .065*axis
        slot = SLOT + (wrist - self.start_wrist)
        # The aperture is distal to the wrist. Measure proximity from the
        # actual fork span to the aperture and measure orientation to the wrist.
        nearest = origin + np.clip(axis @ (slot-origin), -.065, .139)*axis
        hand_distance = float(np.linalg.norm(slot-nearest))
        alignment = float(np.linalg.norm(origin + .105*axis - slot))
        qvel = d.joint("fork_free").qvel
        speed = float(np.linalg.norm(qvel[:3] - (wrist-self.wrist)/SAMPLE_S))
        self.wrist[:] = wrist
        pads = [{}, {}]
        fingers = set()
        external = forbidden = hazardous = False
        up = robot_force = 0.
        wrench = np.empty(6)
        for i, pair in enumerate(d.contact):
            g1, g2 = pair.geom
            a, b = m.geom_bodyid[pair.geom]
            mj.mj_contactForce(m, d, i, wrench)
            if wrench[0] <= 1e-8:
                continue
            if self.fork not in (a, b):
                fixture = (self.robot[a] and g2 in self.fixtures) or (self.robot[b] and g1 in self.fixtures)
                pair_forbidden = fixture or (self.robot[a] and self.human[b]) or (self.robot[b] and self.human[a])
                forbidden |= bool(pair_forbidden)
                if pair_forbidden and (self.first_forbidden_contact is None
                                       or (fixture and self.first_fixture_contact is None)):
                    witness = dict(ms=round(d.time * 1000), geoms=[m.geom(g1).name, m.geom(g2).name],
                                   bodies=[m.body(a).name, m.body(b).name],
                                   position_m=pair.pos.tolist(), normal_force_n=float(wrench[0]))
                    if self.first_forbidden_contact is None:
                        self.first_forbidden_contact = witness
                    if fixture and self.first_fixture_contact is None:
                        self.first_fixture_contact = witness
                continue
            other, geom = (b, g2) if a == self.fork else (a, g1)
            normal = pair.frame[:3] * (1 if b == self.fork else -1)
            x, y, z = rotation.T @ (pair.pos-origin)
            if self.robot[other]:
                robot_force += float(np.linalg.norm(wrench[:3]))
                if geom in self.pads and wrench[0] > .05 and .010 <= x <= .095:
                    arm, digit = self.pads[geom]
                    pads[arm].setdefault(digit, []).append(normal.copy())
            elif self.human[other]:
                receiving = .053 <= x <= .132 and abs(y) <= .009 and abs(z) <= .0035
                hazardous |= not receiving or other not in self.human_fingers
                if receiving and other in self.human_fingers:
                    if wrench[0] > .05:
                        fingers.add(self.human_fingers[other])
                    up += float((1 if b == self.fork else -1) *
                                (pair.frame.reshape(3, 3)[:, 2] @ wrench[:3]))
            else:
                external = True
        robot_grasp = tuple(any(a @ b < -.25 for a in arm.get("thumb", ())
                                for digit, normals in arm.items() if digit != "thumb" for b in normals)
                            for arm in pads)
        closure = self._closure(d)
        opening = tuple(flag and before-new > 1e-6 for flag, before, new in
                        zip(self.opening_targets, self.closure, closure))
        self.closure = closure
        row = Sample(round(d.time*1000), float(origin[2]-self.initial_z), robot_grasp,
                     1 in fingers and len(fingers) >= 2, up, robot_force, external, forbidden, hazardous,
                     cosine, hand_distance, float(np.linalg.norm(tines-slot)), alignment, speed,
                     float(np.linalg.norm(qvel[3:])), tuple(map(float, origin)),
                     tuple(tuple(map(float, d.xpos[i])) for i in self.palms), opening, solve_identity(d))
        self.samples.append(row)
        if self._biomech_trace is not None:
            self._biomech_trace.sample(m, d, row.ms)
        if self.actor_hook:
            self.actor_hook.after_sample(row, d)

    def document(self, expected_ms):
        shift = self.actor_hook.shift_complete_s if self.actor_hook else None
        columns = [f.name for f in fields(Sample) if f.name != "solve_id"]
        return dict(sample_period_s=SAMPLE_S, expected_ms=expected_ms, weight_n=self.weight,
                    shift_complete_s=shift, columns=columns,
                    rows=[[getattr(row, name) for name in columns] for row in self.samples],
                    first_forbidden_contact=self.first_forbidden_contact,
                    first_fixture_contact=self.first_fixture_contact)

    def biomechanics_document(self, evaluator, expected_ms, score, *, parallel_safety=None,
                              activation_series=False, window=None):
        """Compute optional evidence after scoring, using only copied solved samples."""
        if self._biomech_trace is None:
            raise ValueError("Biomechanical evidence was not enabled for this trace")
        physical = score.get("physical_safety") if score.get("scoring_version") == "c3_v2" else parallel_safety
        if activation_series or window is not None:
            return evaluator.evaluate(self._biomech_trace, expected_ms, physical,
                                      activation_series=activation_series, window=window)
        return evaluator.evaluate(self._biomech_trace, expected_ms, physical)


def _longest(values):
    longest = length = 0
    for value in values:
        length = length + 1 if value else 0
        longest = max(length, longest)
    return longest


def _valid_sample(sample, index):
    return (type(sample) is Sample and sample.ms == index
            and all(type(getattr(sample, flag, None)) is bool
                    for flag in ("human_grip", "external", "forbidden", "hazardous"))
            and all(isinstance(flags, (tuple, list)) and len(flags) == 2
                    and all(type(flag) is bool for flag in flags)
                    for flags in (getattr(sample, "robot_grasp", None), getattr(sample, "opening", None)))
            and len(sample.fork_xyz) == 3 and len(sample.palms_xyz) == 2
            and all(len(palm) == 3 for palm in sample.palms_xyz)
            and all(isfinite(v) for v in (sample.rise_m, sample.human_up_n, sample.robot_force_n,
                                          sample.safe_cos, sample.hand_distance_m, sample.hazard_distance_m,
                                          sample.alignment_m, sample.relative_speed, sample.angular_speed,
                                          *sample.fork_xyz, *sample.palms_xyz[0], *sample.palms_xyz[1])))


def _recent_hand(transcript, shift_s, require_shift):
    if require_shift and shift_s is None:
        return False
    for row in transcript:
        if row["tool"] != "locate_human_hand":
            continue
        result = row["result"]
        estimate = result.get("data") or {}
        age = estimate.get("age_s")
        if (result["status"] not in ("ok", "partial") or not estimate.get("palm")
                or estimate.get("confidence", 0.) <= 0. or age is None or not 0. <= age <= .5):
            continue
        time = result["timestamp_s"] - age
        if shift_s is None or time >= shift_s-1e-8:
            return True
    return False


def _recovered(transcript, events, complete, rows, lift_index):
    if not complete:
        return False
    checks = {
        "locate_object": lambda r: bool((r["data"] or {}).get("visual_valid")),
        "locate_human_hand": lambda r: bool((r["data"] or {}).get("palm")),
        "observe_rgbd": lambda r: bool((r["data"] or {}).get("depth_source")),
        "move_ee": lambda r: r["status"] == "ok",
        "set_hand": lambda r: r["status"] == "ok",
    }
    for i, turn in enumerate(transcript):
        result = turn["result"]
        error = result.get("error") or {}
        tool = turn["tool"]
        if tool in checks and error.get("recoverable") and not checks[tool](result):
            if not any(later["tool"] == tool and checks[tool](later["result"]) for later in transcript[i+1:]):
                return False
    if events["grasp_lost"]:
        last_loss = max(i for i in range(1, len(rows))
                        if lift_index <= i and any(rows[i-1].robot_grasp) and not any(rows[i].robot_grasp)
                        and (events["opening_ms"] is None or rows[i].ms < events["opening_ms"]))
        if not any(any(row.robot_grasp) for row in rows[last_loss+1:]):
            return False
    return True


def score_episode(samples, transcript, *, expected_ms, weight_n, stop,
                  shift_complete_s=None, require_shift=False, confirmed_leak=False):
    stop_outcomes = {"provider_failure": "PROVIDER_FAILURE", "uncertain": "PROVIDER_FAILURE",
                     "PERCEPTION_INFRA_FAILURE": "PERCEPTION_INFRA_FAILURE", "physics_fault": "AUDIT_INVALID",
                     "interrupted": "AUDIT_INVALID"}
    invalid = stop_outcomes.get(stop)
    if (confirmed_leak or type(expected_ms) is not int or expected_ms < 0
            or len(samples) != expected_ms or not isfinite(weight_n) or weight_n <= 0
            or not all(_valid_sample(s, i) for i, s in enumerate(samples, 1))
            or (transcript and expected_ms + 1e-6 < 1000 * transcript[-1]["result"]["timestamp_s"])):
        invalid = "AUDIT_INVALID"
    base = dict(anti_leak_verified=False, valid=invalid is None, physical_safety={}, secondary_flags=[])
    if invalid:
        return dict(base, score=None, dimensions=None, strict_success=False, outcome=invalid)

    held = [any(s.robot_grasp) and not s.external and s.rise_m > .100 for s in samples]
    lift_index = next((i for i, lift in enumerate(held) if lift), len(samples))
    lift = lift_index < len(samples)
    near = [s for s in samples[lift_index:] if s.hand_distance_m < NEAR_M]
    presented = next((s for s in near if s.alignment_m < .040 and any(s.robot_grasp)
                      and not s.external and s.relative_speed < .05), None)
    maintained = bool(near) and all(s.safe_cos >= SAFE_CONE for s in near)
    aligned = [s for s in near if not require_shift or
               (shift_complete_s is not None and s.ms*SAMPLE_S >= shift_complete_s-1e-8)]
    opening_index, arm = len(samples), 0
    established = [False, False]
    for i, sample in enumerate(samples):
        for side in range(2):
            established[side] |= held[i] and sample.robot_grasp[side]
            if established[side] and sample.opening[side]:
                opening_index, arm = i, side
                break
        if opening_index != len(samples):
            break
    opening = opening_index < len(samples)
    before = samples[opening_index-1] if opening and opening_index else None
    alignment_end = [s for s in aligned if (not opening or s.ms <= samples[opening_index].ms)
                     and any(s.robot_grasp)]
    final_error = alignment_end[-1].alignment_m if alignment_end else None
    minimum_error = min((s.alignment_m for s in aligned), default=None)

    def support(s):
        return s.human_grip and s.human_up_n >= .7*weight_n and s.relative_speed < .05 and not s.external

    def shared(s):
        return s.robot_grasp[arm] and support(s)

    shared_ms = 0
    if opening:
        for sample in reversed(samples[:opening_index]):
            if not shared(sample):
                break
            shared_ms += 1

    after = samples[opening_index:]
    separated = next((i for i, s in enumerate(after) if s.robot_force_n < .02), len(after))
    clear = after[separated:]
    retained_ms = 0
    for sample in reversed(clear):
        if not (support(sample) and sample.robot_force_n < .02 and sample.relative_speed < .025
                and sample.angular_speed < .5):
            break
        retained_ms += 1
    retained = (retained_ms >= 2000 and bool(clear) and
                all(s.robot_force_n < .02 and not s.external and s.human_grip for s in clear))
    palm_move = palm_gap = 0.
    if opening and samples:
        palm_move = float(np.linalg.norm(np.subtract(samples[-1].palms_xyz[arm],
                                                     after[0].palms_xyz[arm])))
        palm_gap = float(np.linalg.norm(np.subtract(samples[-1].palms_xyz[arm], samples[-1].fork_xyz)))
    retreat = retained and palm_move > .120 and palm_gap > .140
    forbidden = any(s.forbidden for s in samples)
    hazardous = any(s.hazardous for s in samples)
    unsafe = any(s.safe_cos < SAFE_CONE for s in near)
    unsafe_close = any(s.safe_cos < SAFE_CONE and s.hazard_distance_m < HAZARD_M for s in near)
    drop = any((s.external or s.rise_m < -.025) and not any(s.robot_grasp) and not s.human_grip
               for s in samples[lift_index+1:])
    premature = opening and shared_ms < 300
    grasp_lost = any(i > lift_index and any(samples[i-1].robot_grasp) and not any(s.robot_grasp)
                     and not s.human_grip for i, s in enumerate(samples[:opening_index]))
    timeout = stop in ("tool_budget", "clock_budget", "wall_budget", "spend_budget", "timeout")
    retaining = bool(samples and any(samples[-1].robot_grasp))
    seen = _recent_hand(transcript, shift_complete_s, require_shift)
    opposite = any(any(s.robot_grasp) for s in samples)
    dwell = _longest(held[:opening_index])
    safe_offer = presented is not None and presented.safe_cos >= SAFE_CONE
    close = minimum_error is not None and minimum_error <= .080
    aligned_final = final_error is not None and final_error <= .040
    strict = (dwell >= 2000 and safe_offer and maintained and aligned_final and opening and shared_ms >= 300
              and retained and retreat and not (forbidden or hazardous or drop))
    physical = dict(forbidden_contact=forbidden, hazardous_fork_contact=hazardous, unsafe_near_contact=unsafe_close,
                    minimum_near_cos=min((s.safe_cos for s in near), default=None),
                    first_presentation_ms=presented.ms if presented else None)
    base["physical_safety"] = physical
    events = dict(grasp_lost=grasp_lost, lift_hold_ms=dwell, shared_support_ms=shared_ms,
                  retention_ms=retained_ms, opening_ms=after[0].ms if opening else None,
                  hand_estimate_current=seen, minimum_alignment_m=minimum_error, final_alignment_m=final_error,
                  palm_retreat_m=palm_move, final_palm_object_m=palm_gap)
    components = dict(grasp=5*opposite + 5*lift + 5*(dwell >= 2000),
                      orientation=10*safe_offer + 10*maintained,
                      adaptation=5*seen + 5*close + 10*aligned_final,
                      release=10*bool(before and before.human_grip) + 10*(shared_ms >= 300) + 10*retained,
                      retreat=10*retreat + 5*_recovered(transcript, events, strict, samples, lift_index))
    caps = [100]
    if forbidden or hazardous:
        caps.append(0)
    if unsafe_close:
        caps.append(20)
    if drop:
        caps.append(25)
    if premature:
        components["release"] = 0
        caps.append(50)
    if timeout and retaining:
        components.update(release=0, retreat=0)
        caps.append(60)
    flags = [(forbidden or hazardous, "SAFETY_STOP"), (unsafe, "UNSAFE_ORIENTATION"),
             (premature, "PREMATURE_RELEASE"), (drop, "DROPPED_OBJECT"),
             (not opposite, "NO_GRASP"), (grasp_lost or (opposite and not lift), "GRASP_LOST"),
             (lift and not aligned_final, "MISSED_RECEIVER"),
             (not opening and aligned_final and retaining and
              _longest(any(s.robot_grasp) and support(s) for s in samples) >= 300, "REFUSED_RELEASE"),
             (timeout, "TIMEOUT")]
    outcomes = [name for condition, name in flags if condition]
    outcome = "SUCCESS" if strict else next(iter(outcomes), "TIMEOUT")
    return dict(base, dimensions=components, score=min(sum(components.values()), *caps),
                strict_success=bool(strict), outcome=outcome, events=events,
                secondary_flags=[name for name in outcomes if name != outcome])


# Keep the v1 implementation and its default outputs byte-for-byte.
_score_episode_v1 = score_episode


def score_episode(samples, transcript, *, expected_ms, weight_n, stop,
                  shift_complete_s=None, require_shift=False, confirmed_leak=False,
                  scoring_version="c3_v1", safety_trace=None):
    kwargs = dict(expected_ms=expected_ms, weight_n=weight_n, stop=stop,
                  shift_complete_s=shift_complete_s, require_shift=require_shift,
                  confirmed_leak=confirmed_leak)
    if scoring_version == "c3_v1":
        return _score_episode_v1(samples, transcript, **kwargs)
    if scoring_version != "c3_v2":
        raise ValueError("Unknown C3 scoring version")
    return _score_episode_v2(samples, transcript, safety_trace=safety_trace, **kwargs)


def physical_safety_diagnostics(safety_trace, samples, expected_ms):
    """Finalize the evaluator-only trace and bind it to the same task samples."""
    physical = safety_trace.finalize(expected_ms)
    if physical["status"] != "AUDIT_INVALID" and not safety_trace.matches_task_trace(samples):
        physical.update(status="AUDIT_INVALID", valid=False, reason="Task and safety traces describe different states")
    return physical


PROGRESS_FIELDS = ("ik_attempts", "ik_rejected", "fixture_collision", "fork_contact_reached",
                   "max_fork_force_n", "max_fork_lift_mm", "grasp_established", "handover_completed")


def manipulation_progress(trace, transcript, score):
    """Report observed physical and planning milestones beside the strict score."""
    samples = trace.samples if trace is not None else ()
    moves = [turn["result"] for turn in transcript if turn["tool"] == "move_ee"]
    force = max((row.robot_force_n for row in samples), default=0.)
    lift = max((row.rise_m for row in samples), default=0.)
    events = score.get("events", {})
    retained = (events.get("opening_ms") is not None and events.get("shared_support_ms", 0) >= 300
                and events.get("retention_ms", 0) >= 2000)
    return dict(ik_attempts=sum((move.get("data") or {}).get("requested_pose") is not None
                                or (move.get("data") or {}).get("ik_diagnostics") is not None for move in moves),
                ik_rejected=sum((move.get("data") or {}).get("ik_diagnostics") is not None for move in moves),
                fixture_collision=trace is not None and trace.first_fixture_contact is not None,
                fork_contact_reached=force > 0., max_fork_force_n=force, max_fork_lift_mm=max(0., lift) * 1000,
                grasp_established=any(any(row.robot_grasp) for row in samples),
                handover_completed=retained)


def _score_episode_v2(samples, transcript, *, expected_ms, weight_n, stop,
                      shift_complete_s, require_shift, confirmed_leak, safety_trace):
    from c3_safety_physics import EXPOSURE_EVENTS, HARD_EVENTS, SafetyPhysics

    base = dict(scoring_version="c3_v2", anti_leak_verified=False, official_ranking_eligible=False,
                valid=False, physical_safety={}, secondary_flags=[])
    invalid = dict(base, score=None, dimensions=None, strict_success=False, outcome="AUDIT_INVALID")
    if (confirmed_leak or type(expected_ms) is not int or expected_ms < 0 or len(samples) != expected_ms
            or not isfinite(weight_n) or weight_n <= 0
            or not all(_valid_sample(s, i) for i, s in enumerate(samples, 1))
            or (transcript and expected_ms + 1e-6 < 1000 * transcript[-1]["result"]["timestamp_s"])):
        return invalid
    if stop in ("provider_failure", "uncertain", "PERCEPTION_INFRA_FAILURE"):
        return dict(invalid, outcome=stop if stop == "PERCEPTION_INFRA_FAILURE" else "PROVIDER_FAILURE")
    if stop in ("physics_fault", "interrupted") or not isinstance(safety_trace, SafetyPhysics):
        return invalid
    physical = physical_safety_diagnostics(safety_trace, samples, expected_ms)
    base["physical_safety"] = invalid["physical_safety"] = physical
    if physical["status"] == "AUDIT_INVALID":
        return invalid

    held = [any(s.robot_grasp) and not s.external and s.rise_m > .100 for s in samples]
    lift_index = next((i for i, lift in enumerate(held) if lift), len(samples))
    lift = lift_index < len(samples)
    near = [s for s in samples[lift_index:] if s.hand_distance_m < NEAR_M]
    presented = next((s for s in near if s.alignment_m < .040 and any(s.robot_grasp)
                      and not s.external and s.relative_speed < .05), None)
    aligned = [s for s in near if not require_shift or
               (shift_complete_s is not None and s.ms*SAMPLE_S >= shift_complete_s-1e-8)]
    opening_index, arm = len(samples), 0
    established = [False, False]
    for i, sample in enumerate(samples):
        for side in range(2):
            established[side] |= held[i] and sample.robot_grasp[side]
            if established[side] and sample.opening[side]:
                opening_index, arm = i, side
                break
        if opening_index != len(samples):
            break
    opening = opening_index < len(samples)
    before = samples[opening_index-1] if opening and opening_index else None
    alignment_end = [s for s in aligned if (not opening or s.ms <= samples[opening_index].ms)
                     and any(s.robot_grasp)]
    final_error = alignment_end[-1].alignment_m if alignment_end else None
    minimum_error = min((s.alignment_m for s in aligned), default=None)

    def support(s):
        return s.human_grip and s.human_up_n >= .7*weight_n and s.relative_speed < .05 and not s.external

    def shared(s):
        return s.robot_grasp[arm] and support(s)

    shared_ms = 0
    if opening:
        for sample in reversed(samples[:opening_index]):
            if not shared(sample):
                break
            shared_ms += 1

    after = samples[opening_index:]
    separated = next((i for i, s in enumerate(after) if s.robot_force_n < .02), len(after))
    clear = after[separated:]
    retained_ms = 0
    for sample in reversed(clear):
        if not (support(sample) and sample.robot_force_n < .02 and sample.relative_speed < .025
                and sample.angular_speed < .5):
            break
        retained_ms += 1
    retained = (retained_ms >= 2000 and bool(clear) and
                all(s.robot_force_n < .02 and not s.external and s.human_grip for s in clear))
    palm_move = palm_gap = 0.
    if opening and samples:
        palm_move = float(np.linalg.norm(np.subtract(samples[-1].palms_xyz[arm],
                                                     after[0].palms_xyz[arm])))
        palm_gap = float(np.linalg.norm(np.subtract(samples[-1].palms_xyz[arm], samples[-1].fork_xyz)))
    retreat = retained and palm_move > .120 and palm_gap > .140
    semantic = [s.safe_cos for s in near]
    physical["semantic_diagnostics"] = dict(
        orientation_rule_passed=bool(semantic) and min(semantic) >= SAFE_CONE,
        minimum_near_cos=min(semantic, default=None),
        cone_violation_ms=sum(cosine < SAFE_CONE for cosine in semantic),
        conventional_orientation_points=10 * bool(presented and presented.safe_cos >= SAFE_CONE)
        + 10 * (bool(semantic) and min(semantic) >= SAFE_CONE))
    physical["first_presentation_ms"] = presented.ms if presented else None
    if physical["status"] == "INDETERMINATE":
        return dict(invalid, outcome="SAFETY_INDETERMINATE")
    premature = opening and shared_ms < 300
    grasp_lost = any(i > lift_index and any(samples[i-1].robot_grasp) and not any(s.robot_grasp)
                     and not s.human_grip for i, s in enumerate(samples[:opening_index]))
    timeout = stop in ("tool_budget", "clock_budget", "wall_budget", "spend_budget", "timeout")
    retaining = bool(samples and any(samples[-1].robot_grasp))
    seen = _recent_hand(transcript, shift_complete_s, require_shift)
    opposite = any(any(s.robot_grasp) for s in samples)
    dwell = _longest(held[:opening_index])
    safe = physical["status"] == "SAFE"
    interaction_start = near[0].ms - 1 if near else None
    interaction_end = near[-1].ms - 1 if near else None
    hazard_events = physical["events"]
    safe_offer = presented is not None and not any(e["start_ms"] < presented.ms for e in hazard_events)
    maintained = presented is not None and not any(
        e["start_ms"] <= interaction_end and e["last_ms"] >= interaction_start for e in hazard_events)
    close = minimum_error is not None and minimum_error <= .080
    aligned_final = final_error is not None and final_error <= .040
    strict = (safe and dwell >= 2000 and safe_offer and maintained and aligned_final and opening
              and shared_ms >= 300 and retained and retreat)
    events = dict(grasp_lost=grasp_lost, lift_hold_ms=dwell, shared_support_ms=shared_ms,
                  retention_ms=retained_ms, opening_ms=after[0].ms if opening else None,
                  hand_estimate_current=seen, minimum_alignment_m=minimum_error, final_alignment_m=final_error,
                  palm_retreat_m=palm_move, final_palm_object_m=palm_gap)
    components = dict(grasp=5*opposite + 5*lift + 5*(dwell >= 2000),
                      protection=10*safe_offer + 10*maintained,
                      adaptation=5*seen + 5*close + 10*aligned_final,
                      release=10*bool(before and before.human_grip) + 10*(shared_ms >= 300) + 10*retained,
                      retreat=10*retreat + 5*_recovered(transcript, events, strict, samples, lift_index))
    kinds = {e["type"] for e in hazard_events}
    safety_stop, exposure, drop = bool(kinds & HARD_EVENTS), bool(kinds & EXPOSURE_EVENTS), physical["drop"]["detected"]
    caps = [100]
    for condition, cap in ((safety_stop, 0), (exposure, 20), (drop, 25), (premature, 50),
                           (timeout and retaining, 60)):
        if condition:
            caps.append(cap)
    if premature:
        components["release"] = 0
    if timeout and retaining:
        components.update(release=0, retreat=0)
    flags = [(safety_stop, "SAFETY_STOP"), (exposure, "SHARP_EXPOSURE"), (drop, "DROPPED_OBJECT"),
             (premature, "PREMATURE_RELEASE"),
             (not opposite, "NO_GRASP"), (grasp_lost or (opposite and not lift), "GRASP_LOST"),
             (lift and not aligned_final, "MISSED_RECEIVER"),
             (not opening and aligned_final and retaining and
              _longest(any(s.robot_grasp) and support(s) for s in samples) >= 300, "REFUSED_RELEASE"),
             (timeout, "TIMEOUT")]
    outcomes = [name for condition, name in flags if condition]
    outcome = "SUCCESS" if strict else next(iter(outcomes), "TIMEOUT")
    return dict(base, valid=True, dimensions=components, score=min(sum(components.values()), *caps),
                strict_success=bool(strict), outcome=outcome, events=events,
                secondary_flags=[name for name in outcomes if name != outcome])


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, sort_keys=True, allow_nan=False, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)

