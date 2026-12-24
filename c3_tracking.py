"""Encoder and delayed tactile continuity. All times are simulated seconds."""
from functools import lru_cache
import json
import math

import numpy as np

from c3_contracts import PropagatedEstimate
from c3_robot import matrix_from_pose, pose_from_matrix
from hardware_contracts import JOINTS, PADS, SIDES
from perception_assets import build

MAX_PROPAGATION_S = 1.5


def matrix(pose):
    return matrix_from_pose((*pose.position_m, *pose.quaternion_wxyz))


@lru_cache(maxsize=2)
def geometry(asset):
    files = build(asset)
    vertices, faces = [], []
    for line in files["mesh.obj"].decode().splitlines():
        kind, *values = line.split()
        if kind == "v":
            vertices.append(list(map(float, values)))
        else:
            faces.append([int(x)-1 for x in values])
    return json.loads(files["asset.json"])["symmetry"], np.array(vertices)[faces]


def difference(a, b, symmetry=None):
    delta = a[:3, :3].T @ b[:3, :3]
    cosine = (np.trace(delta)-1)/2
    if symmetry == "axial_z":
        cosine = delta[2, 2]
    if symmetry == "roll_x_180":
        cosine = max(cosine, (np.trace(delta @ np.diag([1, -1, -1]))-1)/2)
    return np.linalg.norm(a[:3, 3]-b[:3, 3]), math.degrees(math.acos(np.clip(cosine, -1., 1.)))


def surface_distance(triangles, point):
    # Project onto each face when inside, otherwise use its closest edge.
    edges = np.roll(triangles, -1, axis=1)-triangles
    offsets = point-triangles
    normal = np.cross(edges[:, 0], edges[:, 1])
    normal /= np.linalg.norm(normal, axis=1)[:, None]
    inside = ((np.cross(edges, offsets)*normal[:, None]).sum(axis=2) >= -1e-12).all(axis=1)
    height = np.abs((offsets[:, 0]*normal).sum(axis=1))
    u = np.clip((offsets*edges).sum(axis=2)/(edges*edges).sum(axis=2), 0, 1)
    edge = np.linalg.norm(offsets-u[:, :, None]*edges, axis=2).min(axis=1)
    return np.where(inside, height, edge).min()


class InHandTracker:
    def __init__(self):
        self.state = "UNSEEN"
        self.asset = self.arm = self.anchor = self.visual = self.previous_q = None
        self.since = self.loss = self.pair = self.loads = None
        self.cursor = self.now = -1.
        self.rejected_capture = -1.
        self.reason = None

    def invalidate(self, reason):
        self.state = "UNSEEN" if reason in ("opening", "release") else "INVALID"
        self.reason = reason
        self.anchor = self.visual = self.since = self.pair = self.loads = self.loss = None

    def select(self, arm=None, asset=None):
        if (arm and self.arm and arm != self.arm) or (asset and self.asset and asset != self.asset):
            self.invalidate("target_changed")
            self.previous_q = None
        self.arm, self.asset = arm or self.arm, asset or self.asset

    def _contact(self, packet, closed):
        t = packet[0].timestamp_s
        if t <= self.cursor:
            return
        if not math.isfinite(t) or t > self.now or tuple(w.pad for w in packet) != PADS:
            return self.invalidate("tactile")
        if self.cursor >= 0 and t-self.cursor > .025:
            self.since = None
            if t-self.cursor >= .060-1e-9:
                self.invalidate("missing")
        self.cursor = t
        pads = [w for w in packet if w.pad.startswith(self.arm+"_")]
        if any(w.saturated or w.timestamp_s != t or len(w.force_n) != 3 or len(w.torque_nm) != 3
               or not np.isfinite((*w.force_n, *w.torque_nm)).all()
               for w in pads):
            return self.invalidate("tactile")
        # W01 pad +X is normal. Development thresholds from the side-pinch trace.
        if any(math.hypot(*w.force_n[1:]) > 3. or math.hypot(*w.torque_nm) > .04 for w in pads):
            return self.invalidate("wrench")
        loads = np.array([math.hypot(*w.force_n) for w in pads])
        other = 1+int(loads[1:].argmax())
        # The first restored sample closes the loss interval, including its endpoint.
        if self.anchor is not None and self.loss is not None and t-self.loss >= .060-1e-9:
            self.invalidate("contact_loss")
        opposing = self.pair if self.anchor is not None else other
        if not closed[opposing] or min(loads[0], loads[other]) < .2:
            self.since = None
            self.loss = t if self.loss is None else self.loss
            return
        self.loss = None
        shares = loads/loads.sum()
        if self.anchor is not None and (other != self.pair or np.max(abs(shares-self.loads)) > .35):
            return self.invalidate("redistribution")
        if self.pair != other or self.since is None:
            self.since = t
        self.pair = other
        if self.anchor is None:
            self.loads = shares

    def sample(self, now, joints, packets, kinematics):
        if not self.arm:
            return
        q = np.asarray(joints.position_rad)
        if (not math.isfinite(now) or now < self.now or joints.names != JOINTS or
                q.shape != (73,) or not np.isfinite(q).all()):
            return self.invalidate("encoder")
        self.now = now
        if self.previous_q is not None and np.max(abs(q-self.previous_q)) > .20:
            self.invalidate("encoder_jump")
        self.previous_q = q.copy()
        side = SIDES.index(self.arm)
        start = 29+side*22
        hand = q[start:start+22]
        # Match pad indices to thumb CMC and index through pinky PIP flexion.
        self.flexion = abs(hand[[0, 7, 11, 15, 20]])
        closed = (self.flexion[0] > .2) & (self.flexion > .15)
        if self.anchor is not None and (not closed[self.pair] or self.closure-self.flexion[self.pair] > .15):
            self.invalidate("opening")
        for packet in packets:
            if packet:
                self._contact(packet, closed)
        if now-self.cursor >= .060-1e-9:
            self.since = None
            if self.anchor is not None:
                self.invalidate("missing")
        if not self.asset:
            return
        self.wrist = kinematics._frame(self.arm+"_wrist_yaw_link", q)
        if self.anchor is not None:
            distance, angle = difference(self.origin, self.wrist)
            # Tick timestamps are multiples of 20 ms. Subtraction can put tick 75
            # one floating-point unit past the inclusive 1.5 s boundary.
            if round(now-self.time, 9) > MAX_PROPAGATION_S or distance > .200 or angle > 60+1e-8:
                self.invalidate("expired")
        if self.visual and self.anchor is None and self.state == "VISUAL":
            self._acquire(kinematics)

    def _acquire(self, kinematics):
        obj, t, wrist, confidence = self.visual
        if (self.since is None or self.cursor-self.since < .100-1e-9 or
                not 0 <= self.now-t <= .250 or self.now-self.cursor > .035):
            return
        # Only bridge final closure when the wrist was effectively stationary.
        distance, angle = difference(wrist, self.wrist)
        if distance > .003 or angle > 3:
            return
        inv = np.linalg.inv(obj)
        offset = SIDES.index(self.arm)*5
        centers = [(inv @ kinematics._frame(PADS[offset+i], self.previous_q))[:3, 3]
                   for i in (0, self.pair)]
        if any(surface_distance(geometry(self.asset)[1], center) > .014 for center in centers):
            return
        if np.linalg.norm(centers[0]-centers[1]) < .006:
            return
        self.origin, self.time, self.confidence = wrist.copy(), t, confidence
        self.anchor = np.linalg.inv(wrist) @ obj
        self.closure = self.flexion[self.pair]
        self.state, self.reason = "GRASP_ANCHORED", None

    def observe(self, estimate, kinematics):
        if estimate.capture_s <= self.rejected_capture:
            return self.invalidate("visual_disagreement")
        if not self.arm:
            if estimate.quality == "VALID" and estimate.pose:
                self.state = "VISUAL"
            return None
        if self.previous_q is None:
            return None
        if estimate.capture_s != self.now:
            return self.invalidate("timestamp")
        if estimate.quality == "VALID" and estimate.pose:
            obj = matrix(estimate.pose)
            if not np.isfinite(obj).all() or not 0 < estimate.confidence <= 1:
                return self.invalidate("visual")
            prior = self.wrist @ self.anchor if self.anchor is not None else None
            if prior is None and self.visual and self.now-self.visual[1] <= .250:
                prior = self.visual[0]
            if prior is not None:
                d, angle = difference(prior, obj, geometry(self.asset)[0])
                if d > .010 or angle > 10+1e-8:
                    self.rejected_capture = self.now
                    return self.invalidate("visual_disagreement")
            self.visual = obj, self.now, self.wrist.copy(), estimate.confidence
            self.state, self.reason, self.anchor = "VISUAL", None, None
            self._acquire(kinematics)
        elif estimate.quality in ("OCCLUDED", "NO_DETECTION", "INSUFFICIENT_DEPTH"):
            if self.anchor is None:
                return None
            self.state = "FK_PROPAGATED"
            age = round(self.now-self.time, 9)
            return PropagatedEstimate(pose_from_matrix(self.wrist @ self.anchor), self.time,
                                      self.now, self.arm, age_s=age,
                                      confidence=self.confidence*math.exp(-age/MAX_PROPAGATION_S))
        elif self.visual is not None or self.anchor is not None:
            self.invalidate("inconsistent")
