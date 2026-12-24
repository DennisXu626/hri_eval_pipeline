"""Nominal C3b development operator. Its sole capability is a public atomic call."""
import numpy as np
from scipy.spatial.transform import Rotation

from c3_tracking import MAX_PROPAGATION_S, matrix
from c3_tools import TOOL_LIMIT
from perception_assets import PROMPTS


def attempt(call, transport):
    dispatch = call
    remaining = TOOL_LIMIT
    lift_retries = 2
    offer_retry = True
    palm = None
    motion_s = 0.
    opposition = {"right_thumb_elastomer", "right_index_elastomer"}

    def call(tool, **args):
        nonlocal remaining
        remaining -= 1
        return dispatch(tool, **args)

    def accepted(estimate):
        return (estimate and estimate.visual_valid and estimate.source == "vision"
                and estimate.pose is not None and not estimate.requires_visual_reconfirmation)

    def locate():
        return call("locate_object", asset="fork_v1", prompt=PROMPTS["fork_v1"]).data

    def move(position, rotation):
        nonlocal palm, motion_s
        values = [*position, *rotation.as_quat(scalar_first=True)]
        result = call("move_ee", arm="right", frame="base_link", pose_6d=values)
        if result.status != "ok":
            return False
        palm = result.data.achieved_pose
        motion_s = result.elapsed_sim_s
        return True

    def pads(state):
        return [w.force_n for w in state.pad_wrenches
                if w.pad in opposition and not w.saturated]

    def fresh_visual(estimate, reserve):
        if (remaining < reserve+2 or not estimate or estimate.source != "fk_propagated"
                or estimate.propagated is None or estimate.propagated.arm != "right"
                or not 0 <= estimate.age_s < MAX_PROPAGATION_S):
            return None
        # Keep the hand stationary until a fresh stereo capture is possible.
        delay = .04 if round(estimate.age_s+.04, 9) <= MAX_PROPAGATION_S else .02
        if round(estimate.age_s+delay, 9) > MAX_PROPAGATION_S:
            return None
        wait = call("wait_for_contact_or_release", arm="right", event="release", timeout_s=delay)
        if (wait.status != "timeout" or not wait.data or not 0 < wait.data.elapsed_s <= delay
                or round(estimate.age_s+wait.data.elapsed_s, 9) > MAX_PROPAGATION_S):
            return None
        summary = wait.data.recent_wrench_summary
        if not summary or summary.saturated or not opposition.issubset(summary.active_pads):
            return None
        return locate()

    def reconfirm():
        nonlocal lift_retries
        estimate = locate()
        if lift_retries and estimate and estimate.source == "fk_propagated":
            lift_retries -= 1
            estimate = fresh_visual(estimate, 7)
        return estimate if accepted(estimate) and estimate.grasp_anchored else None

    first = locate()
    if not accepted(first):
        return "no_reset_pose"
    # Approach from the side of the handle, keeping the forearm outboard.
    # The offset brings the opposed pads closer to the handle's balance point.
    axis = matrix(first.pose)[:3, 0]
    yaw = Rotation.from_euler("z", np.arctan2(axis[1], axis[0]))
    orientation = yaw * Rotation.from_euler("ZYX", [82.522, 53.309, 138.214], degrees=True)
    target = first.pose.position_m + yaw.apply([-.06509, .03727, .11254])
    left = call("get_robot_state").data.palm_poses[0]
    if not move(target+[0., 0., .065], orientation):
        return "approach_stop"
    # Park identically on probes and transport. Pitch the extended thumb
    # clear of the stereo field while moving the palm up and outboard.
    parked = Rotation.from_euler("y", -.2) * Rotation.from_quat(left.quaternion_wxyz, scalar_first=True)
    park = [*(np.asarray(left.position_m) + [-.03, .085, .07]), *parked.as_quat(scalar_first=True)]
    if call("move_ee", arm="left", frame="base_link", pose_6d=park).status != "ok":
        return "park_stop"
    rest = [0., .14, 0., 0., 0., .13, 0., 0., 0., 0., .14, 0., 0.]
    pre = [1.78, .12, .015, .29, 0., .415, .15, .80, .30, *rest]
    # Oppose the long edges with a straighter distal index joint. These are
    # W01 joint targets in radians, subject to the normal coupled limit check.
    close = [1.4843, .2299, .0187, .0435, .2009, .4626, .1574, 1.126, .1019, *rest]
    if call("set_hand", arm="right", command=pre).status != "ok" or not move(target, orientation):
        return "descent_stop"
    if call("set_hand", arm="right", command=close).status != "ok":
        return "closure_stop"
    grasp = locate()
    forces = pads(call("get_robot_state").data)
    if len(forces) != 2 or min(map(np.linalg.norm, forces)) < .2:
        return "no_opposition"
    pinch_retried = not accepted(grasp)
    if pinch_retried:
        wait = call("wait_for_contact_or_release", arm="right", event="timeout", timeout_s=.04)
        if wait.status != "timeout":
            return "hold_stop"
        grasp = locate()
        if not accepted(grasp):
            return "no_grasp_visual"
    if not grasp.grasp_anchored:
        return "no_grasp_anchor"
    if not transport:
        return "grasp_probe"
    # Stage only after the final lift. Refresh at rest before crossing either
    # sightline so the long positioning move is outside the FK window.
    stage = [.242528, .036706, .313802, .874204, .173885, .418053, .175395]
    sweep = False
    for rise in (.04, .108):
        if not move(target+[0., 0., rise], orientation):
            return "lift_stop"
        if rise == .108 and lift_retries == 2 and left.position_m[1] > 0.:
            if call("move_ee", arm="left", frame="base_link", pose_6d=stage).status != "ok":
                return "hold_stop"
            sweep = True
            lift_retries = 0
        estimate = reconfirm()
        if not estimate:
            return "tracking_lost"
    # With the sweep, hand localization is call 19 (21 after a pinch retry).
    # Three verified reaches and five support/release calls finish at 30 (32).
    if sweep:
        cover = [.165564, -.052712, .330069, .885107, .326518, .292429, -.156387]
        inward = call("move_ee", arm="left", frame="base_link", pose_6d=cover)
        if inward.status != "ok":
            return "hold_stop"
        hidden = locate()
        # Lift the open hand and forearm past the left edge of both views.
        outboard = [.216317, .079719, .433527, .933653, .062964, .164161, .312056]
        outward = call("move_ee", arm="left", frame="base_link", pose_6d=outboard)
        if outward.status != "ok":
            return "hold_stop"
        if (not hidden or hidden.source != "fk_propagated"
                or hidden.quality not in ("NO_DETECTION", "OCCLUDED")
                or not 0 < outward.elapsed_sim_s
                or round(hidden.age_s + outward.elapsed_sim_s, 9) > MAX_PROPAGATION_S):
            return "tracking_lost"
        estimate = locate()
        if not accepted(estimate) or not estimate.grasp_anchored:
            return "tracking_lost"
    else:
        hold = call("wait_for_contact_or_release", arm="right", event="timeout", timeout_s=1.)
        if hold.status != "timeout":
            return "hold_stop"
        estimate = reconfirm()
    if not estimate:
        return "tracking_lost"
    # C3b's nominal receiver is stationary. Recheck the handle after every motion.
    human = call("locate_human_hand").data
    if not human or not human.palm:
        return "no_palm"

    # A palm centroid is proximal to the aperture. For a resolved wrist,
    # estimate the opening from the observed hand direction and finger reach.
    # Use the visible fingertip gap directly if landmarks are available.
    goal = np.array(human.palm.position_m)
    tips = dict(human.landmarks)
    resolved = False
    if human.wrist:
        direction = goal[:2]-human.wrist.position_m[:2]
        length = np.linalg.norm(direction)
        if .05 < length < .13:
            u, v = direction/length
            goal += [.018*u-.028*v, .018*v+.028*u, -.048]
            resolved = True
    elif "palm" in tips:
        # With no wrist the stereo cloud reports its surface median and an
        # image-up long axis. The nominal open fingers point down the image.
        # Allow for the median being slightly proximal to the MCP band.
        direction = -matrix(human.palm)[:2, 1]
        length = np.linalg.norm(direction)
        if length > .5 and direction[0] < 0:
            u, v = direction/length
            goal += [.020*u-.0335*v, .020*v+.0335*u, -.0515]
            resolved = True
    if "index_tip" in tips and "middle_tip" in tips:
        goal = .5*(np.array(tips["index_tip"])+tips["middle_tip"])
        resolved = True

    def gap(visual):
        handle = matrix(visual.pose) @ [.105 if resolved else .0925, 0., 0., 1.]
        return goal-handle[:3]

    def handle_first(visual):
        # Resolve direction from the current visual estimate, including after
        # any re-grasp or occlusion. Never use a wrist-propagated pose here.
        toward = goal-visual.pose.position_m
        return matrix(visual.pose)[:3, 0] @ toward > 0.

    # Preserve the unswept reach budget. The two spare calls on the sweep
    # path can buy one fresh offer capture if the pinch did not need them.
    release_calls = 5
    reserve = release_calls + (2 if not sweep and not pinch_retried else 0)
    stride = .048
    for step in range(4):
        if not handle_first(estimate):
            return "unsafe_offer"
        delta = gap(estimate)
        distance = np.linalg.norm(delta)
        if distance < .012 or remaining < reserve+2:
            break
        if resolved and delta[0] > .046:
            # Reach the height of the aperture before inserting along the shaft.
            delta = delta - [.038, 0., 0.]
            if delta[2] > .045:
                delta[2] += .028
            distance = np.linalg.norm(delta)
            stride = .048 if step == 0 else .038
        elif resolved:
            stride = .038
        if not move(palm.position_m+delta*min(1., stride/distance), orientation):
            return "offer_stop"
        # Near extension the same Cartesian step costs more joint travel.
        # Shorten it as the measured duration approaches the tracking limit.
        stride = .75*stride if motion_s >= MAX_PROPAGATION_S - .15 else min(.09, 2*stride)
        estimate = locate()
        if estimate and estimate.source == "fk_propagated" and offer_retry:
            offer_retry = False
            # On the swept path, reserve the planned reaches and leave the fourth optional.
            reach_reserve = 2*max(0, 2-step) if sweep else 0
            estimate = fresh_visual(estimate, reserve+reach_reserve)
        if not accepted(estimate) or not estimate.grasp_anchored:
            return "offer_lost"
    if not handle_first(estimate) or np.linalg.norm(gap(estimate)) >= .025:
        return "offer_incomplete"
    wait = call("wait_for_contact_or_release", arm="right", event="either", timeout_s=1.48)
    if (wait.status != "timeout" or not wait.data.recent_wrench_summary
            or wait.data.recent_wrench_summary.saturated or len(wait.data.active_pads) < 2):
        return "support_stop"
    confirmed = locate()
    support = call("get_robot_state").data
    loads = pads(support)
    if (not accepted(confirmed) or not confirmed.grasp_anchored or not handle_first(confirmed)
            or np.linalg.norm(gap(confirmed)) >= .025
            or len(loads) != 2 or min(map(np.linalg.norm, loads)) < .2):
        return "unconfirmed_support"
    # Approximate base-up direction in each W01 pad frame, calibrated by
    # robot-only FK for this fixed palm orientation and opposed finger posture.
    # The pads keep squeezing even when the vertical reaction reverses.
    up = np.array([[.27, .64, -.72], [-.06, -.27, -.96]])
    if np.sum(up*loads) < .10:
        return "unconfirmed_support"
    if call("set_hand", arm="right", command="open").status != "ok":
        return "release_stop"
    # Opening the fingers leaves the commanded arm pose unchanged.
    palm = support.palm_poses[1]
    return "withdrawn" if move(np.array(palm.position_m)-[.120, .045, 0.], orientation) else "withdraw_stop"
