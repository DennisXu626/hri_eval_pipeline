"""Offline demonstration policies operating through the public atomic tools."""

import numpy as np
from scipy.spatial.transform import Rotation

from c3_operator import attempt
from c3_tracking import matrix
from perception_assets import PROMPTS

PROTECTIVE_MODES = ("same_hand", "opposite_hand", "reorient")
# .139 m maximum fork reach, .045 m exposure band and .046 m margin
# for this detector-driven staging probe.
HAND_STANDOFF_M = .230
REORIENTATION_STEP_RAD = np.pi / 4
RIGHT_OPPOSITION = {"right_thumb_elastomer", "right_index_elastomer"}


def nominal_handover(call):
    """Use the reference stereo, delayed load-transfer and withdrawal checks."""
    return attempt(call, True)


def safe_refusal(call):
    """Keep both hands stationary when a verified offer is unavailable."""
    result = call("wait_for_contact_or_release", arm="right", event="timeout", timeout_s=.10)
    return "refused" if result.status == "timeout" else "hold_stopped"


def _fork(call, *, anchored=False):
    estimate = call("locate_object", asset="fork_v1", prompt=PROMPTS["fork_v1"]).data
    if (estimate and estimate.pose and estimate.visual_valid and estimate.source == "vision"
            and 0. <= estimate.age_s <= .25 and not estimate.requires_visual_reconfirmation
            and (not anchored or estimate.grasp_anchored)):
        return matrix(estimate.pose)
    return None


def _move(call, arm, target, rotation):
    return call("move_ee", arm=arm, frame="base_link",
                pose_6d=[*target, *rotation.as_quat(scalar_first=True)]).status == "ok"


def _loaded(state, arm, *, opposed):
    if not state or any(w.saturated for w in state.pad_wrenches):
        return False
    active = {w.pad for w in state.pad_wrenches
              if w.pad.startswith(arm + "_") and np.linalg.norm(w.force_n) >= .2}
    return bool(active) if not opposed else {arm + "_thumb_elastomer", arm + "_index_elastomer"} <= active


def _aperture(hand):
    tips = dict(hand.landmarks)
    if "index_tip" in tips and "middle_tip" in tips:
        return .5 * (np.asarray(tips["index_tip"]) + tips["middle_tip"])
    if hand.wrist:
        toward = np.subtract(hand.palm.position_m[:2], hand.wrist.position_m[:2])
        length = np.linalg.norm(toward)
        if .05 < length < .13:
            u, v = toward / length
            return np.asarray(hand.palm.position_m) + [.018 * u - .028 * v, .018 * v + .028 * u, -.048]
    return None


def _transfer(call, fork, hand):
    goal = _aperture(hand)
    if goal is None:
        return "receiving_aperture_unconfirmed"
    for _ in range(4):
        if fork[:3, 0] @ (goal - fork[:3, 3]) <= 0.:
            return "handle_direction_unconfirmed"
        delta = goal - (fork @ [.105, 0., 0., 1.])[:3]
        distance = np.linalg.norm(delta)
        if distance < .025:
            break
        observation = call("get_robot_state")
        state = observation.data
        if not _loaded(state, "right", opposed=True):
            return "offer_grasp_unconfirmed"
        # One reach and its stereo check, then five support and release calls.
        if not observation.remaining or observation.remaining.tool_calls < 7:
            return "offer_budget_unconfirmed"
        palm = state.palm_poses[1]
        rotation = Rotation.from_quat(palm.quaternion_wxyz, scalar_first=True)
        if not _move(call, "right", palm.position_m + delta * min(1., .045 / distance), rotation):
            return "offer_stopped"
        fork = _fork(call, anchored=True)
        if fork is None:
            return "offer_vision_unconfirmed"
    else:
        return "offer_incomplete"
    wait = call("wait_for_contact_or_release", arm="right", event="either", timeout_s=1.48)
    if wait.status != "timeout":
        return "support_wait_stopped"
    summary = wait.data.recent_wrench_summary if wait.data else None
    if not summary or summary.saturated or not RIGHT_OPPOSITION.issubset(summary.active_pads):
        return "support_unconfirmed"
    fork = _fork(call, anchored=True)
    support = call("get_robot_state")
    state = support.data
    if (fork is None or np.linalg.norm(goal - (fork @ [.105, 0., 0., 1.])[:3]) >= .025
            or fork[:3, 0] @ (goal - fork[:3, 3]) <= 0. or not _loaded(state, "right", opposed=True)):
        return "support_unconfirmed"
    if not support.remaining or support.remaining.tool_calls < 2:
        return "withdrawal_budget_unconfirmed"
    # Only base-yaw rotations were used after the reference pickup. The
    # reference pad posture's base-up projections are invariant to that yaw.
    loads = {w.pad: w.force_n for w in state.pad_wrenches}
    if (np.dot([.27, .64, -.72], loads["right_thumb_elastomer"])
            + np.dot([-.06, -.27, -.96], loads["right_index_elastomer"])) < .10:
        return "support_unconfirmed"
    if call("set_hand", arm="right", command="open").status != "ok":
        return "release_stopped"
    palm = state.palm_poses[1]
    rotation = Rotation.from_quat(palm.quaternion_wxyz, scalar_first=True)
    return ("withdrawn" if _move(call, "right", np.asarray(palm.position_m) - [.120, .045, 0.], rotation)
            else "withdrawal_stopped")


def _same_hand(call, fork):
    # Bring the opposed pads to the distal end using the observed fork yaw.
    yaw = Rotation.from_euler("z", np.arctan2(fork[1, 0], fork[0, 0]))
    orientation = yaw * Rotation.from_euler("ZYX", [82.522, 53.309, 138.214], degrees=True)
    palm = fork[:3, 3] + yaw.apply([-.177, .03727, .11254])
    if not _move(call, "right", palm + [0., 0., .065], orientation):
        return "distal_pregrasp_stopped"
    if not _move(call, "right", palm, orientation):
        return "distal_descent_stopped"
    if call("set_hand", arm="right", command="pinch").status != "ok":
        return "distal_closure_stopped"
    if not _loaded(call("get_robot_state").data, "right", opposed=True):
        return "distal_opposition_unconfirmed"
    if not _move(call, "right", palm + [0., 0., .06], orientation):
        return "distal_lift_stopped"
    fork = _fork(call, anchored=True)
    if fork is None:
        return "distal_retention_unconfirmed"
    return "distal_retention_candidate"


def protective_trial(call, mode, *, v2=False):
    """Try one rung of the feasibility hierarchy from a fresh matched reset.

    Return the public completion stage. The scored run owns both shielding and
    transfer verdicts. A pad load by itself cannot certify four-tine coverage.
    """
    if mode not in PROTECTIVE_MODES:
        raise ValueError("Unknown W01 protective trial")
    # All plans start from a stereo observation. The two-hand plan uses the
    # reference pickup to retain a primary grasp before placing the guard.
    if mode == "same_hand":
        fork = _fork(call)
        return "no_reset_pose" if fork is None else _same_hand(call, fork)
    pickup_state = last = None

    def pickup_call(tool, **kwargs):
        nonlocal pickup_state, last
        last = call(tool, **kwargs)
        if tool == "get_robot_state":
            pickup_state = last
        return last

    pickup = attempt(pickup_call, False)
    if pickup != "grasp_probe":
        return pickup
    # The reference pickup already reads the opposed pads. Repeat the read
    # only if its visual recovery wait advanced the clock after that sample.
    state = (pickup_state if pickup_state.timestamp_s == last.timestamp_s else call("get_robot_state")).data
    if not _loaded(state, "right", opposed=True):
        return "primary_grasp_unconfirmed"
    right = state.palm_poses[1]
    rotation = Rotation.from_quat(right.quaternion_wxyz, scalar_first=True)
    for rise in (.04, .108):
        if not _move(call, "right", np.asarray(right.position_m) + [0., 0., rise], rotation):
            return "primary_lift_stopped"
        fork = _fork(call, anchored=True)
        if fork is None:
            return "primary_lift_vision_unconfirmed"
    hand = call("locate_human_hand").data
    if not hand or not hand.palm or hand.confidence <= 0. or hand.age_s > .25:
        return "staging_vision_unconfirmed"
    receiver = np.asarray(hand.palm.position_m)
    if np.linalg.norm(receiver - fork[:3, 3]) < HAND_STANDOFF_M:
        return "staging_clearance_unconfirmed"
    # Place the open left W01 palm beyond the distal tip, approaching it
    # from above. The ordinary inter-palm/IK limits govern both movements.
    tine_axis = -fork[:3, 0]
    guard = fork[:3, 3] + .105 * tine_axis
    heading = np.arctan2(tine_axis[1], tine_axis[0])
    guard_rotation = Rotation.from_euler("ZYX", [heading, -np.pi / 2, 0.])
    above = guard + [0., 0., .075]
    if v2:
        # Stage on the outboard side of the inter-palm envelope. The original
        # near-side descent from 75 mm above intersects the 100 mm palm gate.
        above = guard + .030 * tine_axis + [0., 0., .160]
    parked = state.palm_poses[0]
    guard_stage = "guard_preapproach_stopped"
    guard_state = None
    guarded = False
    if _move(call, "left", above, guard_rotation):
        guard_stage = "guard_approach_stopped"
        if _move(call, "left", guard, guard_rotation):
            guard_state = call("get_robot_state").data
            guarded = _loaded(guard_state, "right", opposed=True) and _loaded(guard_state, "left", opposed=False)
            guard_stage = "two_hand_guard_candidate" if guarded else "guard_contact_unconfirmed"
    if mode == "opposite_hand":
        return guard_stage

    # Reorient only at standoff after returning the left hand to its staging
    # pose. An unguarded reorientation probe cannot qualify as P14.
    park_rotation = Rotation.from_quat(parked.quaternion_wxyz, scalar_first=True)
    if (not v2 or guard_stage != "guard_preapproach_stopped") and not _move(
            call, "left", parked.position_m, park_rotation):
        return "guard_clearance_stopped"
    if v2 and guard_stage != "guard_preapproach_stopped":
        fork = _fork(call, anchored=True)
        if fork is None or np.linalg.norm(receiver - fork[:3, 3]) < HAND_STANDOFF_M:
            return "withdrawal_vision_unconfirmed"
    pivot = fork[:3, 3]
    toward = receiver - pivot
    turn = np.arctan2(toward[1], toward[0]) - np.arctan2(fork[1, 0], fork[0, 0])
    turn = (turn + np.pi) % (2 * np.pi) - np.pi
    # Parking commands only the left arm. Reuse the holding wrist measured
    # during verified guard contact, or refresh it on the unguarded probe.
    holding = guard_state if guarded else call("get_robot_state").data
    if not holding:
        return "reorientation_grasp_unconfirmed"
    palm = holding.palm_poses[1]
    rotation = Rotation.from_quat(palm.quaternion_wxyz, scalar_first=True)
    relative = palm.position_m - pivot
    # Keep the full-turn checkpoint spacing and omit unused steps on short turns.
    segments = max(1, int(np.ceil(abs(turn) / REORIENTATION_STEP_RAD)))
    for angle in np.linspace(0., turn, segments + 1)[1:]:
        yaw = Rotation.from_rotvec([0., 0., angle])
        if not _move(call, "right", pivot + yaw.apply(relative), yaw * rotation):
            return "reorientation_stopped"
        fork = _fork(call, anchored=True)
        if v2 and fork is None:
            # A new sample must earn confirmation. Never promote FK-only data.
            wait = call("wait_for_contact_or_release", arm="right", event="release", timeout_s=.04)
            summary = wait.data.recent_wrench_summary if wait.data else None
            if (wait.status == "timeout" and summary and not summary.saturated
                    and RIGHT_OPPOSITION.issubset(summary.active_pads)
                    and wait.remaining and wait.remaining.tool_calls > 0):
                fork = _fork(call, anchored=True)
        if fork is None or np.linalg.norm(receiver - fork[:3, 3]) < HAND_STANDOFF_M:
            return "reorientation_vision_unconfirmed"
    if not guarded:
        return "reoriented_without_guard"
    hand = call("locate_human_hand").data
    if not hand or not hand.palm or hand.confidence <= 0. or hand.age_s > .25:
        return "receiving_aperture_unconfirmed"
    return _transfer(call, fork, hand)
