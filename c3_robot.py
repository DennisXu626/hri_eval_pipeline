"""Immutable G1/W01 calibration and encoder-only Cartesian control."""

import ast
from dataclasses import dataclass
from functools import cache
from math import ceil, isfinite
from types import MappingProxyType

from hri_benchmark.hand_control import ROOT, SUFFIXES, W01Controller

import numpy as np
from scipy.spatial.transform import Rotation

from c3_client_results import IKDiagnostics
from c3_contracts import Pose
from hardware_contracts import ARMS, JOINTS, PADS, SIDES
from mujoco_sensors import _fixed, hinge


def pose_from_matrix(matrix):
    return Pose(tuple(map(float, matrix[:3, 3])),
                tuple(map(float, Rotation.from_matrix(matrix[:3, :3]).as_quat(scalar_first=True, canonical=True))))


def matrix_from_pose(values):
    result = np.eye(4)
    result[:3, 3] = values[:3]
    result[:3, :3] = Rotation.from_quat(values[3:], scalar_first=True).as_matrix()
    return result


def pose_error(current, target):
    return (target[:3, 3] - current[:3, 3],
            Rotation.from_matrix(target[:3, :3] @ current[:3, :3].T).as_rotvec())


def _immutable(array):
    array = np.asarray(array, dtype=float)
    return np.frombuffer(array.tobytes(), dtype=float).reshape(array.shape)


@dataclass(frozen=True, slots=True)
class Mount:
    transform: np.ndarray
    hinges: tuple[tuple[int, np.ndarray, np.ndarray, float], ...]


@dataclass(frozen=True, slots=True)
class RobotFrames:
    wrists: tuple[Pose, Pose]
    palms: tuple[Pose, Pose]
    pads: tuple[Pose, ...]  # sensor origins and axes, ordered as hardware_contracts.PADS


@dataclass(frozen=True, slots=True)
class IKResult:
    joint_rad: tuple[float, ...] | None
    position_error_m: float
    rotation_error_rad: float
    limiting_joints: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class RobotKinematics:
    chains: MappingProxyType
    pad_mounts: MappingProxyType
    limits: np.ndarray

    @classmethod
    def from_model(cls, model):
        """Extract static hinge calibration once. Retain neither model nor addresses."""
        import mujoco as mj

        pelvis = model.body("pelvis").id
        joints = {model.joint(name).id: i for i, name in enumerate(JOINTS)}

        def chain(body):
            mounts = []
            while body != pelvis:
                if body <= 0 or model.body_mocapid[body] >= 0:
                    raise ValueError("Mount outside robot")
                first = model.body_jntadr[body]
                hinges = []
                for j in range(first, first + model.body_jntnum[body]):
                    if j not in joints or model.jnt_type[j] != mj.mjtJoint.mjJNT_HINGE:
                        raise ValueError("Expected calibrated robot hinge")
                    hinges.append((joints[j], _immutable(model.jnt_axis[j]),
                                   _immutable(model.jnt_pos[j]), float(model.qpos0[model.jnt_qposadr[j]])))
                mounts.append(Mount(_immutable(_fixed(model.body_pos[body], model.body_quat[body])),
                                    tuple(hinges)))
                body = model.body_parentid[body]
            return tuple(reversed(mounts))

        chains = {name: chain(model.body(name).id) for side in SIDES
                  for name in (f"{side}_wrist_yaw_link", f"{side}_hand_C_MC")}
        pads = {}
        for name in PADS:
            geom = model.geom(name).id
            chains[name] = chain(model.geom_bodyid[geom])
            pads[name] = _immutable(_fixed(model.geom_pos[geom], model.geom_quat[geom]))
        return cls(MappingProxyType(chains), MappingProxyType(pads),
                   _immutable(model.jnt_range[list(joints)]))

    def palm(self, arm, joints):
        return self._frame(f"{arm}_hand_C_MC", joints)

    def _frame(self, name, joints, axes=None):
        current = np.eye(4)
        for mount in self.chains[name]:
            current = current @ mount.transform
            for i, axis, pivot, zero in mount.hinges:
                if axes is not None and i in axes:
                    axes[i] = (current[:3, :3] @ axis, current[:3, :3] @ pivot + current[:3, 3])
                current = current @ hinge(axis, joints[i] - zero, pivot)
        if name in self.pad_mounts:
            current = current @ self.pad_mounts[name]
        return current

    def forward(self, joints):
        q = joints.position_rad
        return RobotFrames(
            tuple(pose_from_matrix(self._frame(f"{side}_wrist_yaw_link", q)) for side in SIDES),
            tuple(pose_from_matrix(self.palm(side, q)) for side in SIDES),
            tuple(pose_from_matrix(self._frame(name, q)) for name in PADS))

    @staticmethod
    def arm_indices(arm):
        offset = SIDES.index(arm) * 7
        return [JOINTS.index(name) for name in ARMS[offset:offset+7]]

    def inverse(self, arm, target, seed_rad, *, elbow_out=True):
        """Bounded damped least squares, with a geometric arm-only Jacobian."""
        indices = self.arm_indices(arm)
        q = np.array(seed_rad, dtype=float)
        if (q.shape != (len(JOINTS),) or not np.isfinite(q).all()
                or target.shape != (4, 4) or not np.isfinite(target).all()
                or np.max(np.abs(target[:3, 3])) > 1.5):
            return IKResult(None, float("inf"), float("inf"))
        lo, hi = self.limits[indices].T
        q[indices] = np.clip(q[indices], lo, hi)
        pe = re = float("inf")
        for step in range(100):
            axes = dict.fromkeys(indices)
            current = self._frame(f"{arm}_hand_C_MC", q, axes)
            dp, dr = pose_error(current, target)
            pe, re = float(np.linalg.norm(dp)), float(np.linalg.norm(dr))
            if pe <= .00025 and re <= .002:
                return IKResult(tuple(map(float, q[indices])), pe, re)
            direction, pivot = map(np.array, zip(*axes.values()))
            jacobian = np.vstack((np.cross(direction, current[:3, 3] - pivot).T, .20 * direction.T))
            delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .000025 * np.eye(6),
                                                  np.r_[dp, .20 * dr])
            if elbow_out and arm == "right" and step < 10:
                # The fourth hinge is the elbow. Differentiate its lateral
                # position w.r.t. the three shoulder hinges, toward base -Y.
                # Project onto the 7th right singular vector so the secondary
                # motion does not change the palm twist to first order.
                outward = -np.cross(direction[:3], pivot[3] - pivot[:3])[:, 1]
                null = np.linalg.svd(jacobian)[2][-1]
                posture = null * np.clip(3. * outward @ null[:3], -.08, .08)
                # Scale the whole null step near limits. Leave the remaining
                # iterations exclusively to Cartesian error correction.
                room = np.where(posture > 0, hi - q[indices], q[indices] - lo)
                scale = np.min((room - .02) / np.maximum(abs(posture), 1e-10))
                delta += posture * np.clip(scale, 0., 1.)
            proposed = q[indices] + np.clip(delta, -.12, .12)
            next_q = np.clip(proposed, lo, hi)
            if np.max(np.abs(next_q - q[indices])) < 1e-7:
                break
            q[indices] = next_q
        limiting = tuple(JOINTS[i] for i, clipped in zip(indices, proposed != next_q) if clipped)
        return IKResult(None, pe, re, limiting)

    def cartesian_path(self, arm, start, target, joints):
        """Return (stop, path or rejection diagnostics) before committing a physics tick."""
        if arm == "right":
            stop, path = self._path(arm, start, target, joints, elbow_out=True)
            # With some palm rotations additional abduction pins wrist yaw
            # against its stop. Replan from the original encoders in that case.
            low, high = self.limits[self.arm_indices(arm)[-1]]
            if not stop and all(low + .02 < point[-1] < high - .02 for point in path):
                return None, path
        return self._path(arm, start, target, joints, elbow_out=False)

    def _path(self, arm, start, target, joints, *, elbow_out):
        dp, dr = pose_error(start, target)
        pieces = max(1, ceil(np.linalg.norm(dp) / .025), ceil(np.linalg.norm(dr) / .14))
        if pieces > 48:
            return "IK_UNREACHABLE", IKDiagnostics("PATH_LENGTH", requested_waypoint_count=pieces)
        q = np.array(joints.position_rad)
        indices = self.arm_indices(arm)
        other = self.palm(SIDES[1 - SIDES.index(arm)], q)[:3, 3]
        path = []
        for i in range(1, pieces + 1):
            fraction = i / pieces
            waypoint = start.copy()
            waypoint[:3, 3] += fraction * dp
            waypoint[:3, :3] = Rotation.from_rotvec(fraction * dr).as_matrix() @ start[:3, :3]
            x, y, z = waypoint[:3, 3]
            # Conservative base-frame palm envelope and other-palm exclusion.
            if not (.08 <= x <= .75 and abs(y) <= .65 and .03 <= z <= .80):
                return "WORKSPACE", IKDiagnostics("PALM_ENVELOPE", failed_waypoint_index=i,
                                                   requested_waypoint_count=pieces)
            if not np.linalg.norm(waypoint[:3, 3] - other) >= .10:
                return "WORKSPACE", IKDiagnostics("OTHER_PALM_CLEARANCE", failed_waypoint_index=i,
                                                   requested_waypoint_count=pieces)
            solution = self.inverse(arm, waypoint, q, elbow_out=elbow_out)
            if solution.joint_rad is None:
                pe, re = solution.position_error_m, solution.rotation_error_rad
                if not (isfinite(pe) and isfinite(re)):
                    return "IK_UNREACHABLE", IKDiagnostics("SOLVER_INPUT", failed_waypoint_index=i,
                                                           requested_waypoint_count=pieces)
                if solution.limiting_joints:
                    reason = "JOINT_LIMIT_CONSTRAINED"
                elif re <= .002:
                    reason = "POSITION_RESIDUAL"
                elif pe <= .00025:
                    reason = "ORIENTATION_RESIDUAL"
                else:
                    reason = "POSITION_AND_ORIENTATION_RESIDUAL"
                return "IK_UNREACHABLE", IKDiagnostics(
                    reason, failed_waypoint_index=i, requested_waypoint_count=pieces,
                    solver_position_residual_m=pe, solver_rotation_residual_rad=re,
                    limiting_joints=solution.limiting_joints)
            q[indices] = solution.joint_rad
            path.append(solution.joint_rad)
        return None, tuple(path)


_FIRMWARE_DIR = ROOT / "assets/vendor/sharpa/wave_01/W01_firmware_joint_limits"
W01_LOOKUP_TABLES = _FIRMWARE_DIR / "firmware_lookup_tables.py"
W01_SOFT_LIMITS = _FIRMWARE_DIR / "joint_soft_limits.py"


@cache
def _firmware_constants(path):
    result = {}
    for statement in ast.parse(path.read_text(encoding="utf-8-sig")).body:
        if isinstance(statement, ast.AnnAssign):
            try:
                result[statement.target.id] = ast.literal_eval(statement.value)
            except (TypeError, ValueError):
                continue
    return result


class C3HandController(W01Controller):
    """Reference firmware limits and servo, without contact-geometry calibration."""

    def __init__(self, model, side, *, vmax, amax, smooth):
        self.names = [f"{side}_{name}" for name in SUFFIXES]
        self.jids = np.array([model.joint(name).id for name in self.names])
        self.qa = model.jnt_qposadr[self.jids]
        self.aids = np.array([model.actuator(f"{name}_ctrl").id for name in self.names])
        self.tables = _firmware_constants(W01_LOOKUP_TABLES)
        limits = _firmware_constants(W01_SOFT_LIMITS)
        self.low = np.maximum(limits["HAND_SOFT_LIMIT_LOWER"], model.jnt_range[self.jids, 0])
        self.high = np.minimum(limits["HAND_SOFT_LIMIT_UPPER"], model.jnt_range[self.jids, 1])
        self.lookup = [(1, 0, "THUMB_CMC"), (3, 2, "THUMB_MCP"), (6, 5, "INDEX_MCP"),
                       (10, 9, "MIDDLE_MCP"), (14, 13, "RING_MCP"), (19, 18, "PINKY_MCP")]
        self.vmax, self.amax, self.smooth = vmax, amax, smooth
        self.command = None
        self.velocity = np.zeros(22)

    def contacts(self, *_args, **_kwargs):
        raise RuntimeError("Native hand contact guards are disabled in C3")
