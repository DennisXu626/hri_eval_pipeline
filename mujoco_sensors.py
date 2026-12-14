"""C1 sensor adapter. Only the private sampler touches native simulation state."""

from collections import deque
from math import cos, radians, sin, tan
import xml.etree.ElementTree as ET

import numpy as np

from hardware_contracts import (
    BASELINE, HEAD, HEIGHT, JOINTS, PADS, WIDTH, CameraCalibration,
    FingertipWrench, HardwareObservation, RobotJointState, validate_cameras,
)

FOV = 75.0
PITCH = 8.0
CV = np.diag([1., -1., -1.])
TASK = "DEV-FORK-R2H-001"
INSTRUCTION = ("Pick up the fork by its neck and offer the handle to the receiver, "
               "tines pointing away. Release only when supported, then retreat.")


def intrinsics(fovy=FOV):
    f = HEIGHT / (2 * tan(radians(fovy) / 2))
    return np.array([[f, 0., (WIDTH-1)/2], [0., f, (HEIGHT-1)/2], [0., 0., 1.]])


def transform(rotation, position):
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = rotation, position
    return t


def hinge(axis, angle, pivot):
    x, y, z = axis
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    rotation = np.eye(3) + sin(angle)*skew + (1-cos(angle))*(skew @ skew)
    return transform(rotation, pivot - rotation @ pivot)


def stereo_mount(center, xyaxes):
    x, y = np.asarray(xyaxes, float).reshape(2, 3)
    x = x / np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    # GL looks down -Z. Positive rotation about image-right tilts gaze toward +Y.
    r = np.column_stack((x, np.cross(z, x), z)) @ hinge([1, 0, 0], radians(PITCH), np.zeros(3))[:3, :3]
    return tuple(transform(r, center + side * BASELINE/2 * x) for side in (-1, 1))


def overlay_xml(source):
    """Read only the original mount. Return XML for a new private episode."""
    root = ET.fromstring(source)
    torso = root.find(".//body[@name='torso_link']")
    head = torso.find("camera[@name='robot_head']")
    if float(head.get("fovy")) != FOV or any(root.find(f".//camera[@name='{n}']") is not None for n in HEAD):
        raise ValueError("Unexpected stereo source")
    mounts = stereo_mount(*(np.fromstring(head.attrib[k], sep=" ") for k in ("pos", "xyaxes")))
    for name, t in zip(HEAD, mounts):
        ET.SubElement(torso, "camera", name=name, mode="fixed", fovy=str(FOV), resolution=f"{WIDTH} {HEIGHT}",
                      pos=" ".join(map(str, t[:3, 3])), xyaxes=" ".join(map(str, t[:3, :2].T.flat)))
    return ET.tostring(root, encoding="utf-8")


def _matrix(a):
    return tuple(tuple(map(float, row)) for row in a)


def _fixed(position, quaternion):
    import mujoco
    rotation = np.empty(9)
    mujoco.mju_quat2Mat(rotation, quaternion)
    return transform(rotation.reshape(3, 3), position)


def forward_camera(chain, mount, angles):
    """Pure encoder FK. Fixed mounts and hinge axes are in the local parent chain."""
    t = np.eye(4)
    for fixed, hinges in chain:
        t = t @ fixed
        for index, axis, pivot, zero in hinges:
            t = t @ hinge(axis, angles[index] - zero, pivot)
    return t @ mount @ transform(CV, np.zeros(3))


class RobotSensors:
    """Compile only robot calibration constants. No model or live data retained."""

    def __init__(self, model, cameras=HEAD):
        import mujoco as mj
        pelvis = model.body("pelvis").id
        joints = [model.joint(n).id for n in JOINTS]
        actuators = []
        for j in joints:
            matches = np.flatnonzero((model.actuator_trnid[:, 0] == j) &
                                     (model.actuator_trntype == mj.mjtTrn.mjTRN_JOINT))
            if (len(matches) != 1 or model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE or
                    model.body_rootid[model.jnt_bodyid[j]] != pelvis):
                raise ValueError("Expected one directly driven robot hinge")
            actuators.append(int(matches[0]))
        self.qa = model.jnt_qposadr[joints].copy()
        self.da = model.jnt_dofadr[joints].copy()
        self.aids = actuators
        self.gear = model.actuator_gear[actuators, 0].copy()
        self.mounts = {}
        for name in validate_cameras(tuple(cameras)):
            c = model.camera(name).id
            body = model.cam_bodyid[c]
            chain = []
            while body != pelvis:
                if not body or model.body_mocapid[body] >= 0:
                    raise ValueError("Camera outside robot chain")
                first = model.body_jntadr[body]
                hinges = [(joints.index(j), model.jnt_axis[j].copy(), model.jnt_pos[j].copy(),
                           float(model.qpos0[model.jnt_qposadr[j]]))
                          for j in range(first, first + model.body_jntnum[body])]
                chain.append((_fixed(model.body_pos[body], model.body_quat[body]), hinges))
                body = model.body_parentid[body]
            self.mounts[name] = (chain[::-1], _fixed(model.cam_pos[c], model.cam_quat[c]),
                                 _matrix(intrinsics(model.cam_fovy[c])))

    def read(self, data):
        # Hinge motor torque = scalar actuator output times calibrated transmission gear.
        return RobotJointState(tuple(map(float, data.qpos[self.qa])), tuple(map(float, data.qvel[self.da])),
                               tuple(map(float, data.actuator_force[self.aids] * self.gear)))

    def calibration(self, joints):
        return tuple(CameraCalibration(n, k, _matrix(forward_camera(chain, mount, joints.position_rad)))
                     for n, (chain, mount, k) in self.mounts.items())

    def observe(self, data, render_rgb, fingertips):
        joints = self.read(data)
        cameras = self.calibration(joints)
        pixels = tuple(render_rgb(c.name) for c in cameras)
        return HardwareObservation(TASK, INSTRUCTION, float(data.time), cameras, pixels, joints, fingertips)


def pad_wrench(wrench, contact_frame, point, sensor_rotation, origin, second):
    """MuJoCo frame rows are axes. Wrench is on geom2, about the contact point."""
    force, torque = (1 if second else -1) * (contact_frame.T @ wrench.reshape(2, 3).T).T
    return np.concatenate((sensor_rotation.T @ force,
                           sensor_rotation.T @ (torque + np.cross(point - origin, force))))


def sum_pads(data, pads, contact_force):
    totals = np.zeros((len(pads), 6))
    for i, contact in enumerate(data.contact):
        for second, geom in enumerate((contact.geom1, contact.geom2)):
            if geom in pads:
                totals[pads[geom]] += pad_wrench(
                    contact_force(i), contact.frame.reshape(3, 3), contact.pos,
                    data.geom_xmat[geom].reshape(3, 3), data.geom_xpos[geom], second)
    return totals


def measurement(name, timestamp, wrench):
    # Provisional per-axis range. Torque in Nm is unquantized (no SDK calibration).
    force = np.clip(np.rint(wrench[:3] / .02) * .02, -30., 30.)
    return FingertipWrench(name, timestamp, tuple(map(float, force)), tuple(map(float, wrench[3:])),
                           bool(np.any(np.abs(wrench[:3]) > 30.)))


class PadSampler:
    """Causal 180 Hz sampling on the 1 kHz grid. No future or synthetic reset sample."""

    def __init__(self, model, latency_s=.020):
        if model.opt.timestep != .001 or not 0 <= latency_s <= 1:
            raise ValueError("Unexpected tactile clock")
        self.pads = {model.geom(n).id: i for i, n in enumerate(PADS)}
        if not all(model.geom_contype[g] or model.geom_conaffinity[g] for g in self.pads):
            raise ValueError("Inactive pad")
        self.latency = latency_s
        self.count = 0
        self.queue = deque(maxlen=183)

    def sample(self, model, data, contact_time):
        import mujoco as mj
        if round(contact_time * 1000) * 180 < self.count * 1000:
            return

        def force(i):
            w = np.empty(6)
            mj.mj_contactForce(model, data, i, w)
            return w

        totals = sum_pads(data, self.pads, force)
        self.queue.append((contact_time, tuple(measurement(n, contact_time, w) for n, w in zip(PADS, totals))))
        self.count += 1

    def latest(self, now):
        return next((w for t, w in reversed(self.queue) if t + self.latency <= now + 1e-10), ())


def render_view(renderer, data, options, name):
    renderer.update_scene(data, camera=name, scene_option=options)
    rgb = renderer.render()
    if rgb.shape != (HEIGHT, WIDTH, 3) or rgb.dtype != np.uint8:
        raise ValueError("RGB8 required")
    return rgb.tobytes()
