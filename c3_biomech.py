"""Private, offline anatomical projection of the original 1 ms C3 solve."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import sys
import tomllib

import mujoco as mj
import numpy as np
from numpy.polynomial import Polynomial
from scipy.interpolate import PchipInterpolator
from scipy.optimize import least_squares, lsq_linear
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent
PROFILE = ROOT / "profiles_biomech.toml"
LOCK = ROOT / "assets_manifests/ms_human_700.lock.json"
STORE = Path("D:/Logs/HRI-Eval/c3_v2/assets/ms_human_700")
DT = .001
MIRROR = np.diag([1., -1., 1.])
COORDINATES = ("shoulder_flexion", "shoulder_abduction", "shoulder_rotation",
               "elbow_flexion", "forearm_rotation", "wrist_flexion", "wrist_deviation")
SEGMENTS = ("upperarm01", "upperarm02", "lowerarm01", "lowerarm02", "wrist",
            *(f"finger{digit}-{joint}" for digit in range(1, 6) for joint in range(1, 4)))
FIXED_PROXIMAL_SEGMENTS = ("clavicle", "shoulder01")
PROXIMAL = np.array([5, 8, 11, 14, 17])
DISTAL = PROXIMAL + 2
MAX_FRAMES = 100_000
MAX_CONTACTS = 200_000
BACKENDS = ("anatomical_proxy", "ms_human_700_projection")


def asset_directory():
    return STORE / json.loads(LOCK.read_bytes())["commit"]


def _file_digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def projection_model(asset_root=None):
    """Check the approved manifest and all original/derived files before loading."""
    lock = json.loads(LOCK.read_bytes())
    path = Path(asset_root) if asset_root is not None else asset_directory()
    if not path.exists():
        raise ValueError(f"MS-Human-700 assets are absent at {path}")
    if sys.version_info[:2] != (3, 13) or mj.__version__ != lock["mujoco"]:
        raise ValueError("MS-Human-700 projection requires Python 3.13 / MuJoCo 3.17.0")
    if path.absolute() != path.resolve():
        raise ValueError("MS-Human-700 asset directory resolves through an alias")
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("MS-Human-700 manifest is missing or linked")
    raw = manifest_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != lock["manifest_sha256"]:
        raise ValueError("MS-Human-700 manifest SHA-256 does not match the evaluator lock")
    manifest = json.loads(raw)
    for field in ("repository", "commit", "entrypoint", "license", "python", "mujoco"):
        if manifest[field] != lock[field]:
            raise ValueError(f"MS-Human-700 manifest disagrees with lock field {field}")
    actual = set()
    for item in path.rglob("*"):
        if item.absolute() != item.resolve() or item.is_symlink() or item.is_junction():
            raise ValueError(f"MS-Human-700 asset path is linked: {item.name}")
        if item.is_file():
            actual.add(item.relative_to(path).as_posix())
    if actual != {"manifest.json", *manifest["files"]}:
        raise ValueError("MS-Human-700 files differ from the pinned manifest")
    for name, expected in manifest["files"].items():
        item = path / name
        if item.stat().st_size != expected["bytes"] or _file_digest(item) != expected["sha256"]:
            raise ValueError(f"MS-Human-700 file SHA-256 mismatch: {name}")
    model = mj.MjModel.from_xml_path(str(path / "derived" / lock["entrypoint"]))
    expected = manifest["inventory"]["derived"]
    if (any(getattr(model, count) != expected[count] for count in ("nq", "nv", "nu", "na", "ntendon", "neq"))
            or model.nu != lock["muscles"] or model.ncam or model.nkey
            or not model.opt.disableflags & mj.mjtDisableBit.mjDSBL_CONTACT):
        raise ValueError("MS-Human-700 compiled projection differs from the approved inventory")
    return model, digest


@dataclass(frozen=True, slots=True)
class Wrench:
    segment: int
    local_point: np.ndarray
    point: np.ndarray
    force: np.ndarray
    torque: np.ndarray
    distance_m: float = 0.


@dataclass(frozen=True, slots=True)
class ArmFrame:
    ms: int
    position: np.ndarray
    rotation: np.ndarray
    shoulder_rotation: np.ndarray
    contacts: tuple[Wrench, ...] = ()


def shifted_torque(torque, force, point, new_point):
    return torque + np.cross(point - new_point, force)


def utilization(q, low, high):
    return np.abs(2 * q - low - high) / (high - low)


def _unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-10:
        raise ValueError("Degenerate anatomical registration")
    return vector / length


def anatomical_basis(forward, lateral):
    x = _unit(forward - lateral * (forward @ lateral) / (lateral @ lateral))
    y = _unit(lateral)
    return np.column_stack((x, y, np.cross(x, y)))


@dataclass(frozen=True, slots=True)
class Registration:
    source_origin: np.ndarray
    source_basis: np.ndarray
    target_origin: np.ndarray
    target_basis: np.ndarray

    @property
    def orthogonal(self):
        return self.target_basis @ MIRROR @ self.source_basis.T

    def point(self, point):
        return self.target_origin + (point - self.source_origin) @ self.orthogonal.T

    def polar(self, vector):
        return self.orthogonal @ vector

    def axial(self, vector):
        return -self.polar(vector)

    def rotation(self, matrix):
        transform = self.orthogonal
        return transform @ matrix @ transform.T


class BiomechTrace:
    """Read-only snapshot collector. Retargeting and dynamics run after C3 terminates."""

    def __init__(self, platform):
        model = platform._model
        self.arm = platform._receiver.arm_model
        self.bodies = [model.body(f"human_{name}.L").id for name in SEGMENTS]
        self.root = model.body("human_root").id
        self.segment = np.full(model.nbody, -1, dtype=int)
        contact_bodies = self.bodies + [model.body(f"human_{name}.L").id for name in FIXED_PROXIMAL_SEGMENTS]
        self.segment[contact_bodies] = np.arange(len(contact_bodies))
        self.rows = []
        self.error = None
        self.contact_count = 0
        tips = []
        for digit in range(1, 6):
            name = f"finger{digit}-3.L"
            direction = _unit(self.arm.human.head[name] - self.arm.human.head[f"finger{digit}-2.L"])
            geom = model.geom(f"human_{name}_collision").id
            mesh = model.geom_dataid[geom]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            local = Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(
                model.mesh_vert[start:start+count]) + model.geom_pos[geom]
            tips.append(local[np.argmax(local @ direction)])
        self.finger_tip_offsets = np.asarray(tips)

    def sample(self, model, data, ms):
        if self.error is not None:
            return
        if len(self.rows) >= MAX_FRAMES or ms != len(self.rows) + 1:
            self.error = "Biomechanical trace exceeds bound or has a discontinuous source clock"
            return
        positions = data.xpos[self.bodies].copy()
        rotations = data.xmat[self.bodies].reshape(-1, 3, 3).copy()
        contacts = []
        wrench = np.empty(6)
        for index, pair in enumerate(data.contact):
            if pair.efc_address < 0:
                continue
            body_ids = model.geom_bodyid[pair.geom]
            first, second = self.segment[body_ids]
            if first < 0 and second < 0:
                continue
            mj.mj_contactForce(model, data, index, wrench)
            if not np.any(wrench):
                continue
            # MuJoCo reports the wrench on geom2. If both sides are human,
            # retain each side so whole-arm resultants cancel internal pairs.
            world_wrench = wrench.reshape(2, 3) @ pair.frame.reshape(3, 3)
            for body, segment, sign in ((body_ids[0], first, -1.), (body_ids[1], second, 1.)):
                if segment >= 0:
                    force, torque = sign * world_wrench
                    local = data.xmat[body].reshape(3, 3).T @ (pair.pos - data.xpos[body])
                    contacts.append(Wrench(int(segment), local, pair.pos.copy(), force, torque, float(pair.dist)))
        self.contact_count += len(contacts)
        if self.contact_count > MAX_CONTACTS:
            self.error = "Biomechanical trace exceeds the solved contact bound"
            return
        root_rotation = data.xmat[self.root].reshape(3, 3).copy()
        if not all(np.isfinite(x).all() for x in (positions, rotations, root_rotation)) or any(
                not np.isfinite(np.r_[c.local_point, c.point, c.force, c.torque, c.distance_m]).all() for c in contacts):
            self.error = "Nonfinite anatomical pose or contact in source trace"
            return
        self.rows.append(ArmFrame(ms, positions, rotations, root_rotation, tuple(contacts)))


def _angle(matrix, axis, perpendicular):
    perpendicular = _unit(perpendicular - axis * (axis @ perpendicular))
    rotated = matrix @ perpendicular
    return np.arctan2(axis @ np.cross(perpendicular, rotated), perpendicular @ rotated)


def _source_coordinates(frame, arm):
    """Decode the existing receiver's exact Euler/hinge sequence from solved poses."""
    upper, lower, forearm, wrist = frame.rotation[[0, 2, 3, 4]]
    flex, abduct, axial = Rotation.from_matrix(upper @ arm.base.T).as_euler("YXZ")
    ry = Rotation.from_rotvec([0., flex, 0.]).as_matrix()
    rx = Rotation.from_rotvec([abduct, 0., 0.]).as_matrix()
    elbow = _angle(upper.T @ lower, arm.hinge, _unit(arm.elbow - arm.shoulder))
    roll = _angle(lower.T @ forearm, arm.forearm, arm.wrist_bend)
    wrist_local = forearm.T @ wrist
    bend = _angle(wrist_local, arm.wrist_bend, arm.palm)
    first_bend = Rotation.from_rotvec(bend * arm.wrist_bend).as_matrix()
    deviation = _angle(first_bend.T @ wrist_local, arm.palm, arm.wrist_bend)
    q = np.array([flex, -abduct, -axial, elbow + arm.bind_elbow, roll, bend, deviation])
    axes = np.array([[0., 1., 0.], -ry[:, 0], -(ry @ rx)[:, 2],
                     upper @ arm.hinge, lower @ arm.forearm, forearm @ arm.wrist_bend,
                     forearm @ first_bend @ arm.palm])
    return q, axes


def proxy_moments(frame, axes):
    moment = np.zeros(7)
    for contact in frame.contacts:
        if contact.segment >= len(SEGMENTS):
            continue  # Fixed proximal bodies have zero Jacobian for these coordinates.
        for joint, anchor, first in ((slice(0, 3), 0, 0), (slice(3, 4), 2, 2),
                                     (slice(4, 5), 3, 3), (slice(5, 7), 4, 4)):
            if contact.segment >= first:
                world = shifted_torque(contact.torque, contact.force, contact.point, frame.position[anchor])
                moment[joint] += axes[joint] @ world
    return moment


def _derivative(values):
    return np.gradient(values, DT, axis=0, edge_order=2 if len(values) > 2 else 1) if len(values) > 1 else np.zeros_like(values)


def _contact_evidence(frames):
    impulse = np.zeros(3)
    cumulative = peak = penetration = 0.
    onset = None
    for frame in frames:
        for load in frame.contacts:
            onset = frame.ms if onset is None else onset
            impulse += DT * load.force
            force = np.linalg.norm(load.force)
            cumulative += DT * force
            peak = max(peak, float(force))
            penetration = max(penetration, -load.distance_m)
    return dict(contact_onset_ms=onset, resultant_impulse_ns=impulse.tolist(),
                scalar_contact_impulse_ns=float(cumulative), peak_contact_force_n=peak,
                maximum_contact_penetration_m=penetration)


def anatomical_proxy(frames, arm, physical_safety=None):
    positions, moments = [], []
    for frame in frames:
        q, axes = _source_coordinates(frame, arm)
        positions.append(q)
        moments.append(proxy_moments(frame, axes))
    position = np.asarray(positions).reshape(-1, 7)
    velocity = _derivative(position)
    acceleration = _derivative(velocity)
    limits = utilization(position, arm.low, arm.high)
    return dict(biomechanics_backend="anatomical_proxy", samples=len(frames), source_hz=1000,
                coordinates=list(COORDINATES), timestamp_ms=[row.ms for row in frames],
                joint_position_rad=position.tolist(), joint_velocity_rad_s=velocity.tolist(),
                joint_acceleration_rad_s2=acceleration.tolist(), joint_limit_utilization=limits.tolist(),
                max_joint_limit_utilization=float(limits.max()) if len(limits) else None,
                external_joint_moment_proxy_nm=np.asarray(moments).tolist(),
                inferred_muscle_activation=None, inferred_tendon_tension_n=None,
                physical_contact_evidence=physical_safety, **_contact_evidence(frames))


class Biomechanics:
    def __init__(self, backend, profile=PROFILE):
        if backend not in BACKENDS:
            raise ValueError("Unknown biomechanics backend")
        self.backend = backend
        config = Path(profile).read_bytes()
        self.config = tomllib.loads(PROFILE.read_text(encoding="utf-8"))
        if tomllib.loads(config.decode()) != self.config:
            raise ValueError("Biomechanics profile differs from the approved M3a profile")
        self.binding = dict(backend=backend, profile_sha256=hashlib.sha256(config).hexdigest())
        self.projector = None
        if backend == "ms_human_700_projection":
            model, digest = projection_model()
            self.projector = Projection(model, self.config)
            self.binding["asset_manifest_sha256"] = digest

    def evaluate(self, trace, expected_ms, physical_safety=None, *, activation_series=False, window=None):
        def unavailable(reason):
            return dict(biomechanics_backend="unavailable", requested_backend=self.backend,
                        reason=reason,
                        inferred_muscle_activation=None, inferred_tendon_tension_n=None)
        if trace.error or len(trace.rows) != expected_ms or not trace.rows:
            return unavailable(trace.error or "Missing or incomplete solved anatomical trace")
        try:
            frames = trace.rows
            if window is not None:
                first, last = window
                if not 1 <= first <= last <= expected_ms:
                    raise ValueError("Projection window is outside the solved source clock")
                frames = frames[first - 1:last]
            if self.projector is None:
                return anatomical_proxy(frames, trace.arm, physical_safety)
            result = self.projector.replay(frames, trace.arm, trace.finger_tip_offsets,
                                           activation_series=activation_series)
            if activation_series:
                result.update(binding=self.binding, source_window_ms=[frames[0].ms, frames[-1].ms])
            return result
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
            return unavailable(f"Biomechanical processing failed: {error}")


class IndependentCoordinates:
    """Exact reduction for the pinned scalar, explicitly coupled joint equalities."""

    def __init__(self, model, tolerance):
        if (model.nq != model.nv or model.njnt != model.nq or
                not np.all(model.jnt_type == mj.mjtJoint.mjJNT_HINGE)
                or not np.all(model.jnt_limited) or not np.all(model.eq_active0)):
            raise ValueError("Projection expects scalar limited joints and active equalities")
        self.tolerance = tolerance
        self.reference = model.qpos0.copy()
        self.range = model.jnt_range.copy()
        self.couplings = {}
        address = model.jnt_qposadr
        for index, (first, second) in enumerate(zip(model.eq_obj1id, model.eq_obj2id)):
            if model.eq_type[index] != mj.mjtEq.mjEQ_JOINT or first < 0 or second < 0:
                raise ValueError("Unsupported compiled equality in projection model")
            dependent, parent = address[[first, second]]
            if dependent in self.couplings or dependent == parent:
                raise ValueError("Ambiguous compiled joint equality")
            self.couplings[dependent] = parent, Polynomial(model.eq_data[index, :5].copy())
        self.free = np.array(sorted(set(range(model.nq)) - self.couplings.keys()))
        self.names = [model.joint(int(i)).name for i in self.free]
        free_index = {joint: i for i, joint in enumerate(self.free)}
        mappings = {}

        def resolve(joint, ancestors):
            if joint in ancestors:
                raise ValueError("Cyclic compiled joint equality")
            if joint not in mappings:
                if joint in free_index:
                    mappings[joint] = free_index[joint], Polynomial([-self.reference[joint], 1.])
                else:
                    parent, relation = self.couplings[joint]
                    column, polynomial = resolve(parent, ancestors | {joint})
                    mappings[joint] = column, relation(polynomial)
            return mappings[joint]

        self.low, self.high = self.range[self.free].T.copy()
        self.relations = []
        for joint in self.couplings:
            column, polynomial = resolve(joint, set())
            polynomial += self.reference[joint]
            lower, upper = self.range[joint]
            lo, hi = self.low[column], self.high[column]
            cuts = [lo, hi]
            for bound in (lower, upper):
                cuts.extend(float(root.real) for root in (polynomial - bound).roots()
                            if abs(root.imag) < 1e-9 and lo < root.real < hi)
            cuts = sorted(set(cuts))
            intervals = []
            for a, b in zip(cuts, cuts[1:]):
                if lower - tolerance <= polynomial((a + b) / 2) <= upper + tolerance:
                    if intervals and intervals[-1][1] == a:
                        intervals[-1][1] = b
                    else:
                        intervals.append([a, b])
            if len(intervals) != 1:
                raise ValueError("Compiled joint equality has a disconnected or empty feasible range")
            self.low[column], self.high[column] = intervals[0]
            self.relations.append((joint, column, polynomial, polynomial.deriv(), polynomial.deriv(2)))
        self.identity = np.zeros((model.nv, len(self.free)))
        self.identity[self.free, np.arange(len(self.free))] = 1.

    def expand(self, independent, velocity=None, acceleration=None):
        q = self.reference.copy()
        q[self.free] = independent
        tangent = self.identity.copy()
        curvature = np.zeros(len(q))
        for joint, column, polynomial, first, second in self.relations:
            value = independent[column]
            q[joint] = polynomial(value)
            tangent[joint, column] = first(value)
            if velocity is not None:
                curvature[joint] = second(value) * velocity[column]**2
        if velocity is None:
            return q, tangent
        return q, tangent, tangent @ velocity, tangent @ acceleration + curvature

    def violations(self, q):
        return int(np.count_nonzero((q < self.range[:, 0] - self.tolerance) |
                                    (q > self.range[:, 1] + self.tolerance)))

    def equality_error(self, q):
        delta = q - self.reference
        return max((abs(delta[joint] - relation(delta[parent]))
                    for joint, (parent, relation) in self.couplings.items()), default=0.)


class MuscleDynamics:
    """Evaluate the isolated, compiled transmissions and inverse dynamics terms."""

    def __init__(self, model, config):
        self.model, self.data = model, mj.MjData(model)
        self.config = config
        self.coordinates = IndependentCoordinates(model, config["equality_rad"])
        self.activation_address = model.actuator_actadr.copy()
        if (model.na != model.nu or not np.array_equal(np.sort(self.activation_address), np.arange(model.na))
                or not np.all(model.actuator_actnum == 1)
                or not np.all(model.actuator_dyntype == mj.mjtDyn.mjDYN_MUSCLE)
                or not np.all(model.actuator_gaintype == mj.mjtGain.mjGAIN_MUSCLE)
                or not np.all(model.actuator_biastype == mj.mjtBias.mjBIAS_MUSCLE)
                or not np.all(model.actuator_trntype == mj.mjtTrn.mjTRN_TENDON)
                or np.any(model.actuator_ctrllimited & ((model.actuator_ctrlrange[:, 0] != 0.)
                                                       | (model.actuator_ctrlrange[:, 1] != 1.)))):
            raise ValueError("Projection expects unit-excitation, single-state muscle tendon transmissions")

    def prepare(self, q, velocity):
        self.data.qpos[:] = q
        self.data.qvel[:] = velocity
        mj.mj_fwdPosition(self.model, self.data)
        mj.mj_fwdVelocity(self.model, self.data)
        if self.data.ncon:
            raise ValueError("Projection model generated an unauthorized contact")

    def generalized_external(self, loads):
        external = np.zeros(self.model.nv)
        for body, point, force, torque in loads:
            mj.mj_applyFT(self.model, self.data, force, torque, point, int(body), external)
        return external

    def required(self, acceleration, external, tangent):
        inertial = np.empty(self.model.nv)
        mj.mj_mulM(self.model, self.data, inertial, acceleration)
        unloaded = inertial + self.data.qfrc_bias - self.data.qfrc_passive
        return tangent.T @ (unloaded - external), tangent.T @ unloaded

    def muscle_terms(self, tangent):
        m, d = self.model, self.data
        transmission = np.zeros((m.nu, m.nv))
        for muscle, (index, count) in enumerate(zip(d.moment_rowadr, d.moment_rownnz)):
            span = slice(index, index + count)
            transmission[muscle, d.moment_colind[span]] = d.actuator_moment[span]
        d.act.fill(0.)
        d.ctrl.fill(0.)
        mj.mj_fwdActuation(m, d)
        bias = d.actuator_force.copy()
        d.act.fill(1.)
        d.ctrl.fill(1.)
        mj.mj_fwdActuation(m, d)
        gain = d.actuator_force - bias
        return tangent.T @ transmission.T, bias, gain

    def activation_bounds(self, previous):
        if previous is None:
            return np.zeros(self.model.nu), np.ones(self.model.nu)
        # Euler reachability over one source millisecond from bounded excitation.
        d, m = self.data, self.model
        d.act[self.activation_address] = previous
        d.ctrl.fill(0.)
        mj.mj_fwdActuation(m, d)
        lower = np.clip(previous + DT * d.act_dot[self.activation_address], 0., 1.)
        d.ctrl.fill(1.)
        mj.mj_fwdActuation(m, d)
        upper = np.clip(previous + DT * d.act_dot[self.activation_address], 0., 1.)
        return lower, upper

    def recruit(self, required, transmission, bias, gain, previous, factor=1.):
        low, high = self.activation_bounds(previous)
        prior = np.zeros(len(low)) if previous is None else previous
        identity = np.eye(len(low))
        regularization = np.sqrt(factor * self.config["activation_regularization"])
        temporal = np.sqrt(self.config["activation_temporal_regularization"])
        matrix = np.vstack((transmission * gain, regularization * identity, temporal * identity))
        rhs = np.r_[required - transmission @ bias, np.zeros(len(low)), temporal * prior]
        mutable = (high - low) > 1e-12
        activation = low.copy()
        success = True
        if mutable.any():
            rhs -= matrix[:, ~mutable] @ activation[~mutable]
            solution = lsq_linear(matrix[:, mutable], rhs, bounds=(low[mutable], high[mutable]),
                                  method="bvls", tol=1e-8, max_iter=100)
            # BVLS can land a few ulps outside a bound after a floating-point update.
            activation[mutable] = np.clip(solution.x, low[mutable], high[mutable])
            success = solution.success
        actuator_force = bias + gain * activation
        return activation, -actuator_force, transmission @ actuator_force - required, bool(success)


TARGET_SEGMENTS = ("humerus_r", "humerus_r", "ulna_r", "radius_r", "capitate",
                   "firstmc", "proximal_thumb", "distal_thumb",
                   *(f"{digit}{part}" for digit in range(2, 6) for part in ("proxph", "midph", "distph")))
TARGET_TIPS = ("distal_thumb_skin_r", *(f"{digit}distph_skin_r" for digit in range(2, 6)))


def _capsule_point(point, center, axis, radius, half_length):
    spine = center + axis * np.clip((point - center) @ axis, -half_length, half_length)
    radial = point - spine
    if np.linalg.norm(radial) <= 1e-12:
        radial = np.eye(3)[np.argmin(abs(axis))]
        radial -= axis * (axis @ radial)
    return spine + radius * _unit(radial)


def _p95(values):
    return float(np.percentile(values, 95)) if len(values) else None


class Projection:
    def __init__(self, model, profile):
        self.model = model
        self.config, self.gates = profile["projection"], profile["gates"]
        self.dynamics = MuscleDynamics(model, self.config)
        self.coords = self.dynamics.coordinates
        self.data = self.dynamics.data
        self.initial = np.minimum(np.maximum(model.qpos0[self.coords.free],
                                            self.coords.low), self.coords.high)
        self.segment_body = np.array([model.body(name).id for name in TARGET_SEGMENTS])
        self.wrist_body = model.body("capitate").id
        self.anchor_body = model.body("proximal_row").id
        self.tip_geom = np.array([model.geom(name).id for name in TARGET_TIPS])
        self.landmark_body = np.r_[self.segment_body[[0, 2]], self.anchor_body,
                                  self.segment_body[PROXIMAL], self.segment_body[DISTAL]]
        capsules = model.geom_type == mj.mjtGeom.mjGEOM_CAPSULE
        skin = capsules & (model.geom_group == 1)
        self.skin = []
        for segment, body in enumerate(self.segment_body):
            bodies = [body]
            if segment == 4:
                bodies.extend(model.body(n).id for n in ("firstmc", "secondmc", "thirdmc", "fourthmc", "fifthmc"))
            self.skin.append(np.flatnonzero(skin & np.isin(model.geom_bodyid, bodies)))
        self.data.qpos[:], _ = self.coords.expand(self.initial)
        mj.mj_kinematics(model, self.data)
        reference = self.landmarks()
        self.shoulder = reference[0].copy()
        up = _unit(-model.opt.gravity)
        lateral = self.shoulder - self.data.xpos[model.body("pelvis").id]
        lateral = _unit(lateral - up * (up @ lateral))
        self.basis = anatomical_basis(np.cross(lateral, up), lateral)
        self.palm_reference = anatomical_basis(reference[5] - reference[2], reference[4] - reference[7])
        self.wrist_local = self.wrist_rotation().T @ self.palm_reference
        self.arm_lengths = np.linalg.norm(np.diff(reference[:3], axis=0), axis=1)
        self.palm_offsets = (reference[3:8] - reference[2]) @ self.palm_reference
        self.finger_lengths = []
        for proximal, tip in zip(PROXIMAL, reference[8:]):
            chain = np.r_[self.data.xpos[self.segment_body[proximal:proximal+3]], tip[None, :]]
            self.finger_lengths.append(np.linalg.norm(np.diff(chain, axis=0), axis=1))
        if np.any(self.arm_lengths < .1) or np.min(self.finger_lengths) <= .001:
            raise ValueError("Degenerate target arm proportions")

    def wrist_rotation(self):
        return self.data.xmat[self.wrist_body].reshape(3, 3)

    def landmarks(self):
        data, model = self.data, self.model
        points = data.xpos[self.landmark_body].copy()
        for i, geom in enumerate(self.tip_geom):
            center = data.geom_xpos[geom]
            direction = data.geom_xmat[geom].reshape(3, 3)[:, 2]
            if direction @ (center - points[8+i]) < 0.:
                direction = -direction
            points[8+i] = center + direction * sum(model.geom_size[geom, :2])
        return points

    def targets(self, frame, arm, tip_offsets):
        positions, rotations = frame.position, frame.rotation
        shoulder, elbow, wrist = positions[[0, 2, 4]]
        source_basis = frame.shoulder_rotation
        registration = Registration(shoulder, source_basis, self.shoulder, self.basis)
        reflected = registration.point(positions)
        tips = positions[DISTAL] + np.einsum("ijk,ik->ij", rotations[DISTAL], tip_offsets)
        raw = np.r_[reflected[[0, 2, 4]], reflected[PROXIMAL], registration.point(tips)]
        bind = arm.human.head
        local_palm = anatomical_basis(bind["finger3-1.L"] - bind["wrist.L"],
                                      bind["finger2-1.L"] - bind["finger5-1.L"])
        # The palm's second axis points from little finger to index on both
        # sides. Reflect its two polar axes and derive the normal by cross product.
        palm_basis = registration.orthogonal @ local_palm @ np.diag([1., 1., -1.])
        palm = registration.rotation(rotations[4]) @ palm_basis
        orientation = palm @ self.wrist_local.T
        normal = raw.copy()
        contact_geometry = {}

        def resize(chain, start, lengths, segments):
            delta = np.diff(chain, axis=0)
            directions = np.array([_unit(vector) for vector in delta])
            ends = start + np.cumsum(lengths[:, None] * directions, axis=0)
            if frame.contacts:
                ratios = lengths / np.linalg.norm(delta, axis=1) - 1.
                for i, segment_ids in enumerate(segments):
                    for segment in segment_ids:
                        contact_geometry[segment] = (chain[i+1], ends[i], directions[i], ratios[i])
            return ends

        normal[1:3] = resize(raw[:3], normal[0], self.arm_lengths, ((0, 1), (2, 3)))
        if frame.contacts:
            contact_geometry[4] = (raw[2], normal[2], np.zeros(3), 0.)
        normal[3:8] = normal[2] + self.palm_offsets @ palm.T
        for digit, proximal in enumerate(PROXIMAL):
            chain = np.r_[reflected[proximal:proximal+3], raw[8+digit:9+digit]]
            segments = ((proximal,), (proximal+1,), (proximal+2,))
            normal[8+digit] = resize(chain, normal[3+digit], self.finger_lengths[digit], segments)[-1]
        return normal, orientation, raw, registration, contact_geometry

    def place(self, independent):
        q, tangent = self.coords.expand(independent)
        self.data.qpos[:] = q
        mj.mj_kinematics(self.model, self.data)
        mj.mj_comPos(self.model, self.data)
        return q, tangent

    def solve(self, target, wrist, previous):
        weights = np.array([1., .8, 3., *([.8] * 5), *([2.] * 5)])
        regularize = self.config["ik_temporal_weight"]
        last = None
        points = tangent = orientation = None

        def update(value):
            nonlocal last, points, tangent, orientation
            if last is None or not np.array_equal(value, last):
                _, tangent = self.place(value)
                points = self.landmarks()
                orientation = Rotation.from_matrix(wrist.T @ self.wrist_rotation()).as_rotvec()
                last = value.copy()

        def residual(value):
            update(value)
            return np.r_[((points - target) * weights[:, None]).ravel(),
                         .07 * orientation, regularize * (value - previous)]

        def jacobian(value):
            update(value)
            point_jac = np.empty((len(points), 3, self.model.nv))
            rotation_jac = np.empty((3, self.model.nv))
            for i, body in enumerate(self.landmark_body):
                mj.mj_jac(self.model, self.data, point_jac[i], None, points[i], int(body))
            mj.mj_jacBody(self.model, self.data, None, rotation_jac, self.wrist_body)
            theta = np.linalg.norm(orientation)
            x, y, z = orientation
            skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
            scale = (1. / 12. if theta < 1e-5 else
                     (1. - .5 * theta / np.tan(.5 * theta)) / theta**2)
            log_jac = np.eye(3) - .5 * skew + scale * (skew @ skew)
            return np.vstack((((point_jac * weights[:, None, None]) @ tangent).reshape(-1, len(value)),
                              .07 * log_jac @ wrist.T @ rotation_jac @ tangent,
                              regularize * np.eye(len(value))))

        result = least_squares(residual, previous, jac=jacobian, bounds=(self.coords.low, self.coords.high),
                               max_nfev=self.config["ik_max_evaluations"], ftol=1e-7,
                               xtol=1e-7, gtol=1e-7)
        return result.x, bool(result.success)

    def transfer(self, frame, registration, contact_geometry=None):
        loads, distances = [], []
        expected, actual = np.zeros((2, 3)), np.zeros((2, 3))
        reference = registration.target_origin
        for load in frame.contacts:
            if load.segment >= len(SEGMENTS):
                return None, distances, None, None  # The fixed source bodies have no target skin mapping.
            source_point = frame.position[load.segment] + frame.rotation[load.segment] @ load.local_point
            point = registration.point(source_point)
            force, torque = registration.polar(load.force), registration.axial(load.torque)
            expected += (force, shifted_torque(torque, force, registration.point(load.point), reference))
            # Resize the anatomical offset before projecting it onto the target skin.
            # Shift the moment from the original reflected point to preserve the wrench.
            surface_target = point
            if contact_geometry is not None:
                source_end, target_end, axis, stretch = contact_geometry[load.segment]
                offset = point - source_end
                surface_target = target_end + offset + stretch * (offset @ axis) * axis
            candidates = []
            for geom in self.skin[load.segment]:
                center = self.data.geom_xpos[geom]
                axis = self.data.geom_xmat[geom].reshape(3, 3)[:, 2]
                mapped = _capsule_point(surface_target, center, axis, *self.model.geom_size[geom, :2])
                candidates.append((np.linalg.norm(surface_target - mapped), int(self.model.geom_bodyid[geom]), mapped))
            if not candidates:
                return None, distances, None, None
            distance, body, mapped = min(candidates, key=lambda candidate: candidate[0])
            torque = shifted_torque(torque, force, point, mapped)
            actual += (force, shifted_torque(torque, force, mapped, reference))
            loads.append((body, mapped, force, torque))
            distances.append(float(distance))
        absolute = np.linalg.norm(actual - expected, axis=1)
        expected_norm = np.linalg.norm(expected, axis=1)
        floor = np.asarray([self.config["near_zero_force_n"], self.config["near_zero_moment_nm"]])
        # In a near-zero component the configured absolute tolerance is the gate.
        relative = np.where(expected_norm < floor, 0., absolute / np.maximum(expected_norm, floor))
        gate = np.where(expected_norm < floor, absolute <= floor,
                        relative <= [self.gates["force_relative"], self.gates["wrench_relative"]])
        return loads, distances, (absolute, relative), bool(gate.all())

    def trajectory(self, targets, stride):
        knots = sorted(set(range(0, len(targets), stride)) | {len(targets)-1})
        values = []
        converged = []
        previous = self.initial
        last_target = None
        for index in knots:
            target, orientation = targets[index][:2]
            if last_target is None or not np.array_equal(last_target[0], target) or not np.array_equal(last_target[1], orientation):
                value, success = self.solve(target, orientation, previous)
                if success:
                    previous = value
                last_target = (target, orientation)
            values.append(value)
            converged.append(success)
        if len(knots) == 1:
            still = np.zeros_like(values)
            return np.asarray(values), still, still.copy(), np.array(converged)
        times = np.asarray(knots) * DT
        trajectory = PchipInterpolator(times, values, axis=0)
        frames = np.arange(len(targets))
        clock = frames * DT
        # PCHIP uses the right segment at interior knots and the last segment
        # at the final knot. Both endpoint slopes use their adjacent secants.
        segment = np.minimum(np.searchsorted(knots, frames, side="right") - 1, len(knots) - 2)
        success = np.asarray(converged)
        supported = success[np.clip(segment[:, None] + np.arange(-1, 3), 0, len(knots) - 1)].all(axis=1)
        return trajectory(clock), trajectory(clock, 1), trajectory(clock, 2), supported

    def _smoothing_error(self, frames, targets, motion):
        onsets = [i for i, row in enumerate(frames)
                  if row.contacts and (i == 0 or not frames[i-1].contacts)]
        windows = []
        for onset in onsets[:5]:
            first, end = max(0, onset-10), min(len(frames), onset+11)
            full_q, _, _, successful = self.trajectory(targets[first:end], 1)
            coarse_q = motion[first:end]
            wrist_errors, fingertip_errors, angle_errors = [], [], []
            impulses = np.zeros((2, 3))
            mapped_onsets = [None, None]
            unmapped = [0, 0]
            for index, (full, coarse) in enumerate(zip(full_q, coarse_q), first):
                self.place(full)
                landmarks, rotation = self.landmarks(), self.wrist_rotation().copy()
                self.place(coarse)
                errors = np.linalg.norm(self.landmarks() - landmarks, axis=1)
                wrist_errors.append(errors[2])
                fingertip_errors.extend(errors[8:])
                angle_errors.append(Rotation.from_matrix(rotation.T @ self.wrist_rotation()).magnitude())
                frame = frames[index]
                registration, contact_geometry = targets[index][3:]
                if frame.contacts:
                    for rate, pose in enumerate((full, coarse)):
                        self.place(pose)
                        loads, _, _, _ = self.transfer(frame, registration, contact_geometry)
                        if loads is None:
                            unmapped[rate] += 1
                        elif loads:
                            if mapped_onsets[rate] is None:
                                mapped_onsets[rate] = frame.ms
                            impulses[rate] += DT * sum(load[2] for load in loads)
            comparable = not any(unmapped) and all(ms is not None for ms in mapped_onsets)
            windows.append(dict(first_ms=frames[first].ms, last_ms=frames[end-1].ms,
                                full_rate_solver_failures=int((~successful).sum()),
                                wrist_disagreement_p95_m=_p95(wrist_errors),
                                fingertip_disagreement_p95_m=_p95(fingertip_errors),
                                orientation_disagreement_p95_deg=float(np.rad2deg(_p95(angle_errors))),
                                independent_coordinate_disagreement_rad=float(np.max(np.abs(full_q - coarse_q))),
                                unmapped_contact_frames_full_and_coarse=unmapped,
                                contact_onset_delta_ms=mapped_onsets[1]-mapped_onsets[0] if comparable else None,
                                contact_impulse_delta_ns=float(np.linalg.norm(impulses[1]-impulses[0]))
                                if comparable else None))
        return windows

    def replay(self, frames, arm, tip_offsets, *, activation_series=False):
        targets = [self.targets(frame, arm, tip_offsets) for frame in frames]
        stride = self.config["source_hz"] // self.config["ik_hz"]
        motion, velocities, accelerations, converged = self.trajectory(targets, stride)
        dynamics, gates = self.dynamics, self.gates
        factors = self.config["sensitivity_factors"]
        previous = [None] * len(factors)
        activation_low = np.full(self.model.nu, np.inf)
        activation_high = -activation_low.copy()
        tension_low = activation_low.copy()
        tension_high = activation_high.copy()
        length_low = activation_low.copy()
        length_high = activation_high.copy()
        residual_squares = np.zeros(len(factors))
        sensitivity_spread = np.zeros(self.model.nu)
        torque_square = 0.
        window_residual_square = window_torque_square = 0.
        window_length = 0
        window_residuals = []
        baseline = factors.index(1.)
        wrist_errors, finger_errors, angles, contact_distances = [], [], [], []
        raw_wrist, raw_fingers = [], []
        absolute_error, relative_error = np.zeros(2), np.zeros(2)
        joint_violations = unmapped_contacts = accepted = solver_failures = 0
        valid_wrenches = True
        output = []
        series = []
        for i, (frame, target) in enumerate(zip(frames, targets)):
            landmarks, orientation, raw, registration, contact_geometry = target
            q, tangent, velocity, acceleration = self.coords.expand(motion[i], velocities[i], accelerations[i])
            violation = self.coords.violations(q)
            joint_violations += violation
            equality_error = self.coords.equality_error(q)
            dynamics.prepare(q, velocity)
            actual = self.landmarks()
            error = np.linalg.norm(actual - landmarks, axis=1)
            raw_error = np.linalg.norm(actual - raw, axis=1)
            angle = float(np.rad2deg(Rotation.from_matrix(orientation.T @ self.wrist_rotation()).magnitude()))
            wrist_errors.append(error[2])
            finger_errors.extend(error[8:])
            raw_wrist.append(raw_error[2])
            raw_fingers.extend(raw_error[8:])
            angles.append(angle)
            loads, distances, conservation, wrench_valid = self.transfer(frame, registration, contact_geometry)
            contact_distances.extend(distances)
            if loads is None:
                unmapped_contacts += 1
                valid_wrenches = False
            else:
                absolute_error = np.maximum(absolute_error, conservation[0])
                relative_error = np.maximum(relative_error, conservation[1])
                valid_wrenches &= wrench_valid
            quality = bool(converged[i] and violation == 0 and equality_error <= self.coords.tolerance
                           and error[2] <= gates["wrist_m"] and max(error[8:]) <= gates["fingertip_m"]
                           and angle <= gates["wrist_deg"] and wrench_valid
                           and max(distances, default=0.) <= gates["contact_point_m"])
            solver_failures += int(not converged[i])
            required = external = None
            residual = None
            if loads is not None:
                generalized = dynamics.generalized_external(loads)
                required, _ = dynamics.required(acceleration, generalized, tangent)
                external = tangent.T @ generalized
            if quality:
                transmission, bias, gain = dynamics.muscle_terms(tangent)
                estimates = [dynamics.recruit(required, transmission, bias, gain, prior, scale)
                             for prior, scale in zip(previous, factors)]
                success = all(estimate[3] for estimate in estimates)
                solver_failures += int(not success)
                quality &= success
                if success:
                    lengths = dynamics.data.actuator_length
                    length_low = np.minimum(length_low, lengths)
                    length_high = np.maximum(length_high, lengths)
                    previous = [estimate[0] for estimate in estimates]
                    if activation_series:
                        bounds = np.column_stack((np.min(previous, axis=0), np.max(previous, axis=0)))
                        series.append([frame.ms, bool(frame.contacts), bounds.tolist()])
                    sensitivity_spread = np.maximum(sensitivity_spread, np.ptp(previous, axis=0))
                    for trial, (activation, tension, difference, _) in enumerate(estimates):
                        activation_low = np.minimum(activation_low, activation)
                        activation_high = np.maximum(activation_high, activation)
                        tension_low = np.minimum(tension_low, tension)
                        tension_high = np.maximum(tension_high, tension)
                        residual_squares[trial] += difference @ difference
                    difference = estimates[baseline][2]
                    residual = float(np.linalg.norm(difference))
                    torque_square += required @ required
                    accepted += 1
                    window_length += 1
                    window_residual_square += difference @ difference
                    window_torque_square += required @ required
            if not quality:
                # The next valid window starts with an unknown initial activation.
                previous = [None] * len(factors)
            if window_length and (not quality or i == len(frames)-1):
                denominator = max(np.sqrt(window_torque_square), self.config["residual_floor_nm"] *
                                  np.sqrt(window_length * len(self.coords.free)))
                window_residuals.append(float(np.sqrt(window_residual_square) / denominator))
                window_residual_square = window_torque_square = 0.
                window_length = 0
            output.append([frame.ms, quality, float(error[2]), float(max(error[8:])), angle,
                           float(equality_error), violation, residual,
                           None if required is None else required.tolist(),
                           None if external is None else external.tolist(),
                           float(utilization(q, *self.coords.range.T).max())])
        denominator = max(np.sqrt(torque_square), self.config["residual_floor_nm"] *
                          np.sqrt(accepted * len(self.coords.free)))
        normalized = np.sqrt(residual_squares) / denominator if accepted else None
        summary = dict(wrist_p95_m=_p95(wrist_errors), fingertip_p95_m=_p95(finger_errors),
                       wrist_orientation_p95_deg=_p95(angles), contact_point_p95_m=_p95(contact_distances),
                       raw_wrist_p95_m=_p95(raw_wrist), raw_fingertip_p95_m=_p95(raw_fingers),
                       force_resultant_relative_error_max=float(relative_error[0]),
                       wrench_moment_relative_error_max=float(relative_error[1]),
                       force_absolute_error_max_n=float(absolute_error[0]),
                       moment_absolute_error_max_nm=float(absolute_error[1]),
                       joint_limit_violations=joint_violations, unmapped_contact_frames=unmapped_contacts,
                       normalized_dynamics_rms=None if normalized is None else float(normalized[baseline]),
                       worst_window_dynamics_normalized_rms=max(window_residuals, default=None),
                       candidate_frames=accepted, solver_failed_frames=solver_failures,
                       solver_failure_rate=solver_failures/len(frames))
        gate_pass = bool(normalized is not None and max(window_residuals) <= gates["dynamics_normalized_rms"]
                         and summary["wrist_p95_m"] <= gates["wrist_m"]
                         and summary["fingertip_p95_m"] <= gates["fingertip_m"]
                         and summary["wrist_orientation_p95_deg"] <= gates["wrist_deg"]
                         and (summary["contact_point_p95_m"] or 0.) <= gates["contact_point_m"]
                         and valid_wrenches)
        excursion = length_high - length_low if gate_pass else None
        def envelope(low, high):
            return np.column_stack((low, high)).tolist()
        result = dict(biomechanics_backend="ms_human_700_projection", samples=len(frames),
                    source_hz=self.config["source_hz"], ik_hz=self.config["ik_hz"],
                    quality_gates_pass=gate_pass, quality=summary,
                    accepted_frames=accepted if gate_pass else 0,
                    independent_coordinates=self.coords.names,
                    muscles=[self.model.actuator(i).name for i in range(self.model.nu)],
                    inferred_muscle_activation=envelope(activation_low, activation_high) if gate_pass else None,
                    inferred_tendon_tension_n=envelope(tension_low, tension_high) if gate_pass else None,
                     muscle_tendon_excursion_m=excursion.tolist() if excursion is not None
                     and np.isfinite(excursion).all() else None,
                    regularization_sensitivity=None if normalized is None else
                    dict(factors=factors, normalized_dynamics_rms=normalized.tolist(),
                         maximum_activation_spread_by_muscle=sensitivity_spread.tolist() if gate_pass else None),
                    smoothing_contact_windows=self._smoothing_error(frames, targets, motion),
                    columns=["ms", "candidate_frame", "wrist_error_m", "max_fingertip_error_m",
                             "wrist_orientation_error_deg", "equality_error_rad", "joint_limit_violations",
                             "dynamics_residual_norm_nm", "required_independent_joint_torque_nm",
                             "external_independent_joint_torque_nm", "max_joint_limit_utilization"],
                    rows=output, **_contact_evidence(frames))
        if activation_series:
            result["activation_envelope_series"] = series if gate_pass else None
        return result
