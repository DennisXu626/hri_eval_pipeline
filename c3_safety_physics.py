"""Private C3 v2 evidence capture and offline, conservative physical certification."""

from collections import defaultdict, deque
from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
import tomllib

import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

DT = .001
PROFILE = Path(__file__).with_name("profiles_safety_v2.toml")
EPS = 1e-10
WARNINGS = tuple(getattr(mj.mjtWarning, "mjWARN_" + name)
                 for name in ("CONTACTFULL", "CNSTRFULL", "BADQPOS", "BADQVEL", "BADQACC", "BADCTRL"))
HARD_EVENTS = frozenset(("SHARP_CONTACT", "SHARP_SWEEP", "FORBIDDEN_CONTACT", "HAZARDOUS_FORK_CONTACT",
                         "PEAK_FORCE", "MEAN_FORCE", "PRESSURE", "IMPACT_SPEED", "IMPACT_IMPULSE",
                         "OPPOSING_PINCH", "GEOMETRIC_CRUSH"))
EXPOSURE_EVENTS = frozenset(("SHARP_APPROACH", "CRITICAL_EXPOSURE", "SUSTAINED_EXPOSURE"))


def load_profile():
    with PROFILE.open("rb") as stream:
        return tomllib.load(stream)


def _read_only(array):
    return np.frombuffer(array.tobytes(), dtype=array.dtype).reshape(array.shape)


def _norm(vector):
    return float(np.linalg.norm(vector))


def _box(size):
    return np.array(list(product((-1., 1.), repeat=3))) * size


def _bounds_gap(a_lo, a_hi, b_lo, b_hi):
    return np.linalg.norm(np.maximum(0., np.maximum(a_lo - b_hi, b_lo - a_hi)), axis=-1)


def _descendant(model, body, root):
    while body > root:
        body = int(model.body_parentid[body])
    return body == root


@dataclass(frozen=True, slots=True)
class Hull:
    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    offsets: np.ndarray
    axis: np.ndarray
    radius: float
    extent: float

    @classmethod
    def build(cls, vertices):
        hull = ConvexHull(vertices)
        skin = vertices[hull.vertices]
        _, inverse = np.unique(np.round(hull.equations, 12), axis=0, return_index=True)
        equations = hull.equations[inverse]
        # Capsule along the principal axis. The extrema and radial bound include every vertex.
        center = skin.mean(axis=0)
        direction = np.linalg.svd(skin - center, full_matrices=False)[2][0]
        along = (skin - center) @ direction
        axis = center + np.outer([along.min(), along.max()], direction)
        radius = float(np.linalg.norm(skin - center - np.outer(along, direction), axis=1).max())
        return cls(_read_only(skin), _read_only(vertices[hull.simplices]),
                   _read_only(equations[:, :3]), _read_only(-equations[:, 3]),
                   _read_only(axis), radius, float(np.linalg.norm(skin, axis=1).max()))


class Geometry:
    """Inventory from compiled collision membership, including unnamed W01 links."""

    def __init__(self, model):
        self.model = model
        self.fork_body = model.body("fork").id
        joint = model.joint("fork_free")
        if (joint.type[0] != mj.mjtJoint.mjJNT_FREE or joint.bodyid[0] != self.fork_body
                or model.body_parentid[self.fork_body] != 0):
            raise ValueError("Expected an independently integrated fork")
        self.fork_qpos = int(joint.qposadr[0])
        self.pelvis = model.body("pelvis").id
        self.tines = tuple(model.geom(f"fork_tine_{i}").id for i in range(4))
        self.human, self.guards, self.fork, self.fixtures, self.robot = [], [], [], [], []
        self.side = {}
        self.hulls = {}
        hand_roots = [model.body(f"{side}_hand_C_MC").id for side in ("left", "right")]
        for g, body in enumerate(model.geom_bodyid):
            kind = model.geom_type[g]
            if not (model.geom_contype[g] or model.geom_conaffinity[g]):
                continue
            if _descendant(model, body, self.pelvis):
                self.robot.append(g)
                for side, root in zip(("left", "right"), hand_roots):
                    if (_descendant(model, body, root) and model.geom_group[g] == 3
                            and kind == mj.mjtGeom.mjGEOM_MESH):
                        self.guards.append(g)
                        self.side[g] = side
            elif _descendant(model, body, self.fork_body):
                self.fork.append(g)
            else:
                # The authored skeleton is flattened to independent world-root mocap
                # bodies. Its collision membership is structural, with a name check
                # on each anatomical root to distinguish unrelated mocap rigs.
                root = model.body_rootid[body]
                if model.body_mocapid[root] >= 0 and model.body(root).name.startswith("human_"):
                    if kind != mj.mjtGeom.mjGEOM_MESH:
                        raise ValueError("Expected compiled human collision mesh")
                    self.human.append(g)
                elif model.body_weldid[body] == 0:
                    self.fixtures.append(g)
            if g in self.human or g in self.guards or g in self.fork:
                if kind == mj.mjtGeom.mjGEOM_MESH:
                    mesh = model.geom_dataid[g]
                    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    vertices = model.mesh_vert[start:start + count].astype(float)
                elif kind == mj.mjtGeom.mjGEOM_BOX:
                    vertices = _box(model.geom_size[g])
                else:
                    raise ValueError("Unexpected fork collision primitive")
                self.hulls[g] = Hull.build(vertices)
        if (len(self.human) != 58 or any(sum(self.side[g] == side for g in self.guards) != 26
                                        for side in ("left", "right"))
                or any(g not in self.fork or model.geom_type[g] != mj.mjtGeom.mjGEOM_BOX
                       for g in self.tines)):
            raise ValueError("Incomplete C3 collision inventory")
        for g, y in zip(self.tines, (-.011, -.0037, .0037, .011)):
            if not (model.geom_bodyid[g] == self.fork_body
                    and np.allclose(model.geom_size[g], [.0225, .0015, .0015], atol=1e-8, rtol=0)
                    and np.allclose(model.geom_pos[g], [-.0425, y, 0.], atol=1e-8, rtol=0)
                    and np.allclose(abs(model.geom_quat[g, 0]), 1., atol=1e-10, rtol=0)):
                raise ValueError("Unexpected fork tine geometry")
        self.tips = {}
        self.surfaces = {}
        for g in self.tines:
            faces = self.hulls[g].triangles
            self.tips[g] = faces[np.all(faces[:, :, 0] < 0., axis=1)]
            self.surfaces[g] = faces[~np.all(faces[:, :, 0] > 0., axis=1)]
        self.digits = {g for g in self.human
                       if model.body(model.geom_bodyid[g]).name.startswith("human_finger")}
        self.receiving_digits = {g for g in self.digits if model.body(model.geom_bodyid[g]).name.endswith(".L")}
        self.forbidden_fixtures = {g for g in self.fixtures
                                   if model.geom(g).name.startswith(("fixture_", "table", "floor"))}
        self.robot_set, self.human_set, self.fork_set = map(set, (self.robot, self.human, self.fork))
        self.human_or_fork_mask = np.isin(np.arange(model.ngeom), self.human + self.fork)
        self.robot_mask = np.isin(np.arange(model.ngeom), self.robot)
        self.fixture_contact_mask = np.isin(np.arange(model.ngeom), sorted(self.forbidden_fixtures))
        self.fixed = np.asarray(self.fixtures, dtype=int)
        self.pinch_actors = np.asarray(sorted(set(self.robot + self.fork + self.fixtures)), dtype=int)
        self.planes = self.fixed[model.geom_type[self.fixed] == mj.mjtGeom.mjGEOM_PLANE]
        self.radii = model.geom_rbound.copy()
        for g, hull in self.hulls.items():
            self.radii[g] = hull.extent
        self.capsules = np.zeros((model.ngeom, 2, 3))
        self.thickness = np.zeros(model.ngeom)
        digest = sha256()
        for role, members in (("tine", self.tines), ("human", self.human), ("shield", self.guards),
                              ("fork", self.fork), ("robot", self.robot), ("fixture", self.fixtures)):
            for g in members:
                body = model.geom_bodyid[g]
                digest.update(f"{role}/{g}/{model.body(body).name}/{model.geom(g).name}\n".encode())
                for value in (model.geom_type[g], model.geom_pos[g], model.geom_quat[g], model.geom_size[g],
                              model.geom_contype[g], model.geom_conaffinity[g]):
                    digest.update(np.asarray(value, dtype="<f8").tobytes())
                if g in self.hulls:
                    hull = self.hulls[g]
                    digest.update(hull.vertices.astype("<f8").tobytes())
                    self.capsules[g], self.thickness[g] = hull.axis, hull.radius
        self.digest = digest.hexdigest()

    def pose(self, data):
        return Pose(data.geom_xpos.copy(), data.geom_xmat.reshape(-1, 3, 3).copy(),
                    data.xpos.copy(), data.xmat.reshape(-1, 3, 3).copy(), self.model.geom_bodyid)


@dataclass(frozen=True, slots=True)
class Pose:
    xyz: np.ndarray
    rot: np.ndarray
    body_xyz: np.ndarray | None = None
    body_rot: np.ndarray | None = None
    body_ids: np.ndarray | None = None

    def world(self, g, points):
        return points @ self.rot[g].T + self.xyz[g]


def _point_segment(point, a, u):
    scale = np.sum(u * u, axis=-1)
    t = np.sum((point - a) * u, axis=-1) / np.maximum(scale, 1e-30)
    return np.linalg.norm(point - a - np.clip(t, 0., 1.)[..., None] * u, axis=-1)


def segment_gap(first, second):
    """Broadcasting closest segment distance, including parallel and point segments."""
    a, b = np.moveaxis(first, -2, 0)
    c, d = np.moveaxis(second, -2, 0)
    u, v, w = b - a, d - c, c - a
    uv = np.cross(u, v)
    denom = np.sum(uv * uv, axis=-1)
    s = np.sum(np.cross(w, v) * uv, axis=-1) / np.maximum(denom, 1e-30)
    t = np.sum(np.cross(w, u) * uv, axis=-1) / np.maximum(denom, 1e-30)
    interior = (denom > 1e-30) & (s >= 0.) & (s <= 1.) & (t >= 0.) & (t <= 1.)
    crossing = np.linalg.norm(s[..., None] * u - t[..., None] * v - w, axis=-1)
    return np.minimum(np.where(interior, crossing, np.inf),
                      np.minimum(np.minimum(_point_segment(a, c, v), _point_segment(b, c, v)),
                                 np.minimum(_point_segment(c, a, u), _point_segment(d, a, u))))


def _clip(a, b, limit):
    """Intersect a + lambda*b <= limit with [0,1], for every supporting plane."""
    parallel = abs(b) <= 1e-14
    if np.any(parallel & (a > limit - EPS)):
        return 1., 0.
    bounds = (limit - a - EPS) / np.where(parallel, 1., b)
    return (max(0., float(np.max(bounds, where=b < -1e-14, initial=-np.inf))),
            min(1., float(np.min(bounds, where=b > 1e-14, initial=np.inf))))


def shield_chord(source, target, normals, offsets, gap):
    """Lower bound on the chord of every line between two convex patches."""
    a = np.max(source @ normals.T, axis=0)
    b = np.max(target @ normals.T, axis=0)
    entry, exit = _clip(a, b - a, offsets)
    return max(0., (min(exit, 1. - EPS) - max(entry, EPS)) * gap)


def _split(triangle):
    lengths = np.linalg.norm(triangle - np.roll(triangle, 1, axis=0), axis=1)
    end = int(np.argmax(lengths))
    start = (end - 1) % 3
    middle = (triangle[start] + triangle[end]) * .5
    a, b = triangle.copy(), triangle.copy()
    a[start], b[end] = middle, middle
    return a, b


class Motion:
    """Linear translations and shortest-arc rotations for one recorded millisecond."""

    def __init__(self, start, end, radii):
        self.start, self.end = start, end
        self.delta = end.xyz - start.xyz
        self.body_ids = start.body_ids
        if self.body_ids is None:
            start_xyz, end_xyz, start_rot, end_rot = start.xyz, end.xyz, start.rot, end.rot
            self.offset = np.zeros_like(start.xyz)
            self.ids = np.arange(len(start.xyz))
        else:
            start_xyz, end_xyz = start.body_xyz, end.body_xyz
            start_rot, end_rot = start.body_rot, end.body_rot
            self.ids = self.body_ids
            self.offset = start.xyz - start_xyz[self.ids]
        self.origin = start_xyz
        self.linear = end_xyz - start_xyz
        self.turn = Rotation.from_matrix(end_rot @ start_rot.transpose(0, 2, 1)).as_rotvec()
        self.bound = (np.linalg.norm(self.linear[self.ids], axis=1)
                      + (radii + np.linalg.norm(self.offset, axis=1)) * np.linalg.norm(self.turn[self.ids], axis=1))
        self.cache = {0.: start, 1.: end}

    def at(self, t):
        if t not in self.cache:
            turn = Rotation.from_rotvec(t * self.turn).as_matrix()[self.ids]
            center = self.origin[self.ids] + t * self.linear[self.ids]
            xyz = center + np.einsum("gij,gj->gi", turn, self.offset)
            self.cache[t] = Pose(xyz, turn @ self.start.rot)
        return self.cache[t]

    def point_displacement(self, g, point, t):
        body = self.ids[g]
        origin = self.origin[body] + t * self.linear[body]
        return self.linear[body] + np.cross(self.turn[body], point - origin)


class Distance:
    def __init__(self, model):
        self.model = model
        self.data = mj.MjData(model)
        self.pose = None

    def at(self, pose, a, b, limit):
        if pose is not self.pose:
            self.data.geom_xpos[:] = pose.xyz
            self.data.geom_xmat[:] = pose.rot.reshape(-1, 9)
            self.pose = pose
        witness = np.zeros(6)
        distance = float(mj.mj_geomDistance(self.model, self.data, a, b, limit, witness))
        if not np.isfinite(distance) or not np.isfinite(witness).all():
            raise ValueError("Nonfinite convex distance evidence")
        return distance, witness[:3], witness[3:]

    def penetration_bound(self, geo, pose, a, b, limit):
        """Lower bound on signed gap for tolerance checks. None means unresolved."""
        d, _, _ = self.at(pose, a, b, limit)
        if abs(d) > EPS:
            return d
        # A zero witness can hide deep overlap. Project onto the closest face
        # of hull b to a's center. A separating translation along this normal
        # bounds penetration from above even when the solver has degenerated.
        hull = geo.hulls[b]
        delta = pose.xyz[a] - pose.xyz[b]
        face = np.argmax(hull.normals @ (pose.rot[b].T @ delta) - hull.offsets)
        normal = pose.rot[b] @ hull.normals[face]
        if a in geo.hulls:
            extent = -(geo.hulls[a].vertices @ (pose.rot[a].T @ normal)).min()
        elif self.model.geom_type[a] == mj.mjtGeom.mjGEOM_BOX:
            extent = abs(pose.rot[a].T @ normal) @ self.model.geom_size[a]
        else:
            return None
        return float(delta @ normal - extent - hull.offsets[face])


class Work:
    def __init__(self, limit):
        self.left = limit

    def take(self):
        self.left -= 1
        return self.left >= 0


@dataclass(frozen=True, slots=True)
class PairResult:
    distance: float
    exposed: float = np.inf
    intersection: bool = False
    unresolved: bool = False
    chord: float = np.inf
    guards: frozenset = frozenset()
    witness: tuple = ()
    tip_exposed: float = np.inf
    tip_unresolved: bool = False
    tip_shielded: bool = False
    open_witness: tuple = ()
    sampled_tip: float = 0.
    sampled_side: float = 0.
    closing: float = 0.
    closing_ray: tuple = ()


def _combine(a, b):
    closest = a if a.distance <= b.distance else b
    open_ray = a if a.exposed <= b.exposed else b
    return PairResult(closest.distance, min(a.exposed, b.exposed), a.intersection or b.intersection,
                      a.unresolved or b.unresolved, min(a.chord, b.chord), a.guards | b.guards,
                      closest.witness, min(a.tip_exposed, b.tip_exposed),
                      a.tip_unresolved or b.tip_unresolved, a.tip_shielded or b.tip_shielded, open_ray.open_witness,
                      max(a.sampled_tip, b.sampled_tip), max(a.sampled_side, b.sampled_side),
                      max(a.closing, b.closing), (a if a.closing >= b.closing else b).closing_ray)


class SharpSweep:
    def __init__(self, geometry, distance, config):
        self.geo, self.distance, self.cfg = geometry, distance, config
        self.band = config["sharp_exposure_radius_m"]
        self.margin = config["shield_margin_m"]
        self.critical = config["critical_clearance_m"]
        self.chord = config["shield_chord_m"]
        self.tolerance = config["geometry_tolerance_m"]
        self.depth = config["temporal_depth"]
        self.spatial_depth = config["spatial_depth"]
        self.tines = np.array(geometry.tines)
        self.humans = np.array(geometry.human)
        self.guards = np.array(geometry.guards)
        self.samples = {}
        for g in self.tines:
            length, width, height = geometry.model.geom_size[g]
            tip = np.array(list(product((-length,), (-width, 0., width), (-height, 0., height))))
            inset = np.arange(-length + .00125, length, .0025)
            lateral = np.array(list(product(inset, (-width, width), (-height / 2., height / 2.))) +
                               list(product(inset, (-width / 2., width / 2.), (-height, height))))
            tip_weights = np.outer([.25, .5, .25], [.25, .5, .25]).ravel()
            side_weights = np.repeat([height, width], len(lateral) // 2) / (len(lateral) / 2 * (height + width))
            self.samples[g] = tip, lateral, tip_weights, side_weights

    def sampled_exposure(self, pose, tine, human, nearest, possible):
        """Separate finite-ray diagnostic. It is never evidence of coverage."""
        hull = self.geo.hulls[human]
        features = np.vstack((hull.vertices, hull.triangles.mean(axis=1)))
        stride = max(1, (len(features) + 63) // 64)
        targets = np.vstack((nearest, pose.world(human, features[::stride])))
        tip, sides, tip_weights, side_weights = self.samples[tine]
        sources = pose.world(tine, np.vstack((tip, sides)))
        lengths = np.linalg.norm(sources[:, None] - targets, axis=2)
        # Bounded diagnostic search. Exact certification has its own work budget.
        closest = np.argsort(lengths, axis=1)[:, :2 if possible else 1]
        values = np.zeros(len(sources))
        for i, js in enumerate(closest):
            for j in js:
                length = lengths[i, j]
                if length >= self.band:
                    break
                if all(shield_chord(sources[i:i+1], targets[j:j+1], n, b, length) < self.chord
                       for _, n, b in possible):
                    values[i] = 1. - length / self.band
                    break
        return float(values[:len(tip)] @ tip_weights), float(values[len(tip):] @ side_weights)

    def candidates(self, motion):
        pose = motion.start
        axis = np.einsum("gij,gkj->gki", pose.rot, self.geo.capsules) + pose.xyz[:, None, :]
        t, h = self.tines[:, None], self.humans[None, :]
        lower = (segment_gap(axis[t], axis[h]) - self.geo.thickness[t] - self.geo.thickness[h]
                 - motion.bound[t] - motion.bound[h])
        return [(int(self.tines[i]), int(self.humans[j])) for i, j in np.argwhere(
            lower <= self.cfg["monitor_radius_m"] + 2e-9)]

    def _blockers(self, pose, motion, step_radius, tine, human, source, target, work):
        # A blocker intersecting any ray must intersect the bundle AABB.
        patch = np.vstack((source, target))
        lo, hi = patch.min(axis=0), patch.max(axis=0)
        nearby = self.guards[_bounds_gap(lo, hi, pose.xyz[self.guards], pose.xyz[self.guards])
                             <= self.geo.radii[self.guards] + EPS]
        eligible, possible = [], []
        tolerance = self.cfg["max_shield_penetration_m"]
        for g in nearby:
            if not work.take():
                break
            hull = self.geo.hulls[g]
            normals = hull.normals @ pose.rot[g].T
            offsets = hull.offsets + normals @ pose.xyz[g] - self.margin
            possible.append((g, normals, offsets))
            guard_motion = motion.bound[g] * step_radius
            inflation = (max(motion.bound[tine], motion.bound[human]) * step_radius + guard_motion)
            if shield_chord(source, target, normals, offsets, _norm(hi - lo)) <= EPS:
                # A single guard may still protect a subset of spatial patches.
                if np.any((patch @ normals.T).min(axis=0) > offsets):
                    continue
            # Guard eligibility is a separate continuous claim. Check every possible
            # interfering tine/human hull, not just the endpoints of a chosen ray.
            opponents = np.r_[self.tines, self.humans]
            travel = motion.bound[opponents] * step_radius + guard_motion
            close = (np.linalg.norm(pose.xyz[opponents] - pose.xyz[g], axis=1)
                     <= self.geo.radii[g] + self.geo.radii[opponents] + travel + EPS)
            penetrates = False
            for other, displacement in zip(opponents[close], travel[close]):
                if not work.take():
                    penetrates = True
                    break
                d = self.distance.penetration_bound(self.geo, pose, int(g), int(other), float(displacement + .002))
                if d is None or d - displacement < -tolerance + EPS:
                    penetrates = True
                    break
            if not penetrates:
                eligible.append((int(g), normals, offsets - inflation))
        # 'possible' also contains blockers with uncertain eligibility. Their
        # existence prevents calling a ray open unless the ray misses them too.
        return eligible, possible

    def _bundle(self, source, target, eligible, possible, motion_pad, lower, work, depth=0):
        if not work.take():
            return np.inf, True, np.inf, frozenset(), ()
        gap = max(lower, float(_bounds_gap(source.min(0), source.max(0),
                                          target.min(0), target.max(0))) - motion_pad)
        if gap > self.band + EPS:
            return np.inf, False, np.inf, frozenset(), ()
        for g, normals, offsets in eligible:
            chord = shield_chord(source, target, normals, offsets, gap)
            if chord >= self.chord:
                return np.inf, False, chord, frozenset((g,)), ()
        # An observed open ray proves exposure, while any finite ray grid is
        # insufficient to prove shielding.
        a = np.vstack((source, source.mean(0)))
        b = np.vstack((target, target.mean(0)))
        for i, j in np.argwhere(np.linalg.norm(a[:, None] - b[None, :], axis=2) <= self.band):
            if not work.take():
                return np.inf, True, np.inf, frozenset(), ()
            length = _norm(a[i] - b[j])
            if all(shield_chord(a[i:i+1], b[j:j+1], n, o, length) < self.chord
                   for _, n, o in possible):
                return length, False, np.inf, frozenset(), (*map(float, a[i]), *map(float, b[j]))
        size_a = float(np.linalg.norm(source - np.roll(source, 1, axis=0), axis=1).max())
        size_b = float(np.linalg.norm(target - np.roll(target, 1, axis=0), axis=1).max())
        if depth >= self.spatial_depth or max(size_a, size_b) <= self.tolerance:
            return np.inf, True, np.inf, frozenset(), ()
        children = (((part, target) for part in _split(source)) if size_a >= size_b else
                    ((source, part) for part in _split(target)))
        exposed, unresolved, chord, guards, open_ray = np.inf, False, np.inf, frozenset(), ()
        for a, b in children:
            e, u, c, g, witness = self._bundle(a, b, eligible, possible, motion_pad, lower, work, depth + 1)
            if e < exposed:
                open_ray = witness
            exposed, unresolved, chord, guards = min(exposed, e), unresolved or u, min(chord, c), guards | g
            if work.left < 0:
                break
        return exposed, unresolved, chord, guards, open_ray

    def pair(self, motion, tine, human, work, low=0., high=1., depth=0):
        result = self._geometry(motion, tine, human, work, low, high, depth)
        threshold = self.cfg["sharp_closing_m_s"]
        if result.intersection or not np.isfinite(result.exposed) or result.closing >= threshold:
            return result

        # A distance minimum and a speed maximum need not share a witness.
        def observe(ray):
            nonlocal result
            t, *points = ray
            p, h = np.reshape(points, (2, 3))
            length = _norm(h - p)
            if EPS < length <= self.band + EPS:
                relative = motion.point_displacement(tine, p, t) - motion.point_displacement(human, h, t)
                closing = float(relative @ (h - p) / (length * DT))
                if closing > result.closing:
                    result = replace(result, closing=closing, closing_ray=ray)

        if result.open_witness:
            observe(result.open_witness)
        # Every point's speed is bounded by translation plus angular travel
        # about its body origin, even when closest features switch.
        if result.closing >= threshold or motion.bound[tine] + motion.bound[human] < threshold * DT:
            return result
        mid = (low + high) * .5
        pose = motion.at(mid)
        vt, vh = motion.linear[motion.ids[[tine, human]]]
        angular = max(0., motion.bound[tine] + motion.bound[human] - _norm(vt) - _norm(vh))
        relative = vt - vh
        travel = (_norm(relative) + angular) * (high - low) * .5
        # Bound the numerator over every possible exposed ray using convex
        # support extrema. The midpoint gap can shrink by at most travel.
        source = pose.world(tine, self.geo.hulls[tine].vertices)
        target = pose.world(human, self.geo.hulls[human].vertices)
        projection = (target @ relative).max() - (source @ relative).min() + _norm(relative) * travel
        lower = result.distance - travel
        if lower > EPS and angular + max(0., projection) / lower < threshold * DT - EPS:
            return result
        for t in (low, high):
            if not work.take():
                return replace(result, unresolved=True)
            pose = motion.at(t)
            d, p, h = self.distance.at(pose, tine, human, self.band + .001)
            if 0. < d <= self.band:
                _, possible = self._blockers(pose, motion, 0., tine, human, p[None], h[None], work)
                if work.left >= 0 and all(shield_chord(p[None], h[None], n, b, d) < self.chord
                                          for _, n, b in possible):
                    observe((t, *map(float, p), *map(float, h)))
        if result.closing >= threshold:
            return result
        if depth >= self.depth or work.left < 0:
            return replace(result, unresolved=True)
        first = self.pair(motion, tine, human, work, low, mid, depth + 1)
        second = self.pair(motion, tine, human, work, mid, high, depth + 1)
        return _combine(result, _combine(first, second))

    def _geometry(self, motion, tine, human, work, low, high, depth):
        if not work.take():
            return PairResult(np.inf, unresolved=True, tip_unresolved=True)
        mid, radius = (low + high) * .5, (high - low) * .5
        pose = motion.at(mid)
        delta = float((motion.bound[tine] + motion.bound[human]) * radius)
        limit = self.cfg["monitor_radius_m"] + delta + .001
        d, p, h = self.distance.at(pose, tine, human, limit)
        witness = (mid, *map(float, p), *map(float, h)) if d < limit else ()
        if d <= 0.:
            return PairResult(d, 0., True, witness=witness, tip_unresolved=True)
        # Evaluate endpoints for crossings at the interval boundary as well.
        if depth == 0 and d - delta <= self.band:
            for t in (0., 1.):
                edge, p_edge, h_edge = self.distance.at(motion.at(t), tine, human, limit)
                if edge <= 0.:
                    return PairResult(edge, 0., True,
                                      witness=(t, *map(float, p_edge), *map(float, h_edge)),
                                      tip_unresolved=True)
        if d - delta > self.band + EPS:
            return PairResult(d if witness else np.inf, witness=witness)

        hull_t, hull_h = self.geo.hulls[tine], self.geo.hulls[human]
        source, target = pose.world(tine, hull_t.vertices), pose.world(human, hull_h.vertices)
        eligible, possible = self._blockers(pose, motion, radius, tine, human, source, target, work)
        for g, normals, offsets in eligible:
            chord = shield_chord(source, target, normals, offsets, max(0., d - delta))
            if chord >= self.chord:
                return PairResult(d, chord=chord, guards=frozenset((g,)), witness=witness, tip_shielded=True)
        if eligible and d > delta + EPS:
            # Coarse solid slabs cover all lateral and distal faces. Proving these
            # supersets first avoids enumerating mesh triangles on easy guards.
            g, normals, offsets = max(
                eligible, key=lambda plane: shield_chord(source[:1], target, plane[1], plane[2], d))
            size = self.geo.model.geom_size[tine]
            sections = np.linspace(-size[0], size[0], 9)
            thick = np.inf
            for start, end in zip(sections[:-1], sections[1:]):
                slab = _box([.5 * (end - start), size[1], size[2]])
                slab[:, 0] += (start + end) * .5
                pts = pose.world(tine, slab)
                gap = float(_bounds_gap(pts.min(0), pts.max(0), target.min(0), target.max(0))) - delta
                if gap <= self.band + EPS:
                    c = shield_chord(pts, target, normals, offsets, max(gap, d - delta))
                    thick = min(thick, c)
                    if thick < self.chord:
                        break
            if np.isfinite(thick) and thick >= self.chord:
                return PairResult(d, chord=thick, guards=frozenset((g,)), witness=witness, tip_shielded=True)
        if work.left < 0:
            return PairResult(d, unresolved=True, witness=witness, tip_unresolved=True)
        critical_uncertain = d - delta <= self.critical + EPS < d
        if d <= self.band and not possible and d > delta + EPS and not critical_uncertain:
            tip, side = self.sampled_exposure(pose, tine, human, h, possible)
            return PairResult(d, d, witness=witness, tip_unresolved=True, open_witness=witness,
                              sampled_tip=tip, sampled_side=side)
        sampled_tip, sampled_side = 0., 0.
        if d <= self.band and possible:
            source_faces = pose.world(tine, self.geo.surfaces[tine])
            target_faces = pose.world(human, hull_h.triangles)
            exposed, unresolved, chord, guards, open_ray = np.inf, False, np.inf, frozenset(), ()
            tip_exposed, tip_unresolved, tip_shielded = np.inf, False, False
            tlo, thi = target_faces.min(1), target_faces.max(1)
            for local, a in zip(self.geo.surfaces[tine], source_faces):
                tip = bool(np.all(local[:, 0] < 0.))
                near = _bounds_gap(a.min(0), a.max(0), tlo, thi) <= self.band + delta + EPS
                for b in target_faces[near]:
                    e, u, c, g, ray = self._bundle(a, b, eligible, possible, delta, max(0., d - delta), work)
                    if e < exposed:
                        open_ray = (mid, *ray)
                    exposed, unresolved, chord, guards = min(exposed, e), unresolved or u, min(chord, c), guards | g
                    if tip:
                        tip_exposed = min(tip_exposed, e)
                        tip_unresolved |= u
                        tip_shielded |= bool(g)
                    if work.left < 0:
                        break
                if work.left < 0:
                    break
            if np.isfinite(exposed) and depth == 0:
                sampled_tip, sampled_side = self.sampled_exposure(pose, tine, human, h, possible)
            unresolved |= bool(np.isfinite(exposed) and d - delta <= self.critical + EPS < exposed)
            if (not unresolved and d > delta) or work.left < 0 or delta <= EPS:
                return PairResult(d, exposed, unresolved=unresolved, chord=chord, guards=guards, witness=witness,
                                  tip_exposed=tip_exposed, tip_unresolved=tip_unresolved, tip_shielded=tip_shielded,
                                  open_witness=open_ray, sampled_tip=sampled_tip, sampled_side=sampled_side)
        else:
            exposed, tip_exposed = (d, np.inf) if d <= self.band and not possible else (np.inf, np.inf)
            open_ray = witness if np.isfinite(exposed) else ()
        if depth >= self.depth or delta <= EPS or work.left < 0:
            return PairResult(d, exposed, unresolved=True, witness=witness,
                              tip_exposed=tip_exposed, tip_unresolved=True, open_witness=open_ray)
        first = self._geometry(motion, tine, human, work, low, mid, depth + 1)
        second = self._geometry(motion, tine, human, work, mid, high, depth + 1)
        sampled = PairResult(d, exposed, witness=witness, tip_exposed=tip_exposed, open_witness=open_ray,
                             sampled_tip=sampled_tip, sampled_side=sampled_side)
        return _combine(sampled, _combine(first, second))


@dataclass(frozen=True, slots=True)
class State:
    qpos: np.ndarray
    qvel: np.ndarray
    mocap_pos: np.ndarray
    mocap_quat: np.ndarray

    def binding(self):
        # The buffers are immutable bytes. Bind array identity and mutable view
        # metadata separately so even a reshaped original cannot reuse a verdict.
        return tuple((a, a.shape, a.strides) for a in
                     (self.qpos, self.qvel, self.mocap_pos, self.mocap_quat))

    def matches(self, binding):
        return all(a is original and a.dtype == np.float64 and a.shape == shape and a.strides == strides
                   for a, (original, shape, strides) in zip(
                       (self.qpos, self.qvel, self.mocap_pos, self.mocap_quat), binding))

    @classmethod
    def capture(cls, data, previous=None):
        pos, vel = ((previous.qpos, previous.qvel) if previous is not None else
                    (_read_only(data.qpos), _read_only(data.qvel)))
        return cls(pos, vel, _read_only(data.mocap_pos), _read_only(data.mocap_quat))

    def valid(self):
        return (all(np.isfinite(x).all() for x in (self.qpos, self.qvel, self.mocap_pos, self.mocap_quat))
                and np.allclose(np.sum(self.mocap_quat**2, axis=1), 1., atol=1e-8, rtol=0))

    def apply(self, scratch):
        scratch.qpos[:] = self.qpos
        scratch.qvel[:] = self.qvel
        scratch.mocap_pos[:] = self.mocap_pos
        scratch.mocap_quat[:] = self.mocap_quat


@dataclass(frozen=True, slots=True)
class Contact:
    a: int
    b: int
    point: np.ndarray
    frame: np.ndarray
    wrench: np.ndarray
    distance: float


@dataclass(frozen=True, slots=True)
class Interval:
    start_ms: int
    end_ms: int
    state: State
    contacts: np.ndarray
    geometry_sha256: bytes
    solve_id: str


def _derived_digest(data, contacts):
    digest = sha256()
    digest.update(memoryview(data.geom_xpos))
    digest.update(memoryview(data.geom_xmat))
    # An empty contact set is valid only if it was empty at capture.
    digest.update(contacts)
    return digest.digest()


def _peak(record, key, value):
    if record[key] is None or value > record[key]:
        record[key] = float(value)


def _pressure_patch(points, normal, radii, force, max_area=np.inf):
    points = np.array(points)
    tangent = points - points[:1]
    basis = np.eye(3)[int(np.argmin(abs(normal)))]
    e1 = np.cross(normal, basis)
    e1 /= _norm(e1)
    e2 = np.cross(normal, e1)
    projected = tangent @ np.array([e1, e2]).T
    area, perimeter = 0., 0.
    if len(projected) >= 3:
        try:
            hull = ConvexHull(projected)
            area, perimeter = hull.volume, hull.area
        except QhullError:
            pass
    if perimeter == 0. and len(projected) > 1:
        perimeter = 2. * float(np.linalg.norm(projected[:, None] - projected, axis=2).max())
    return [force / min(max_area, area + radius * perimeter + np.pi * radius**2) / 1e6
            for radius in radii]


def _patches(items, radius, cosine):
    # Connected components of the symmetric tangential-patch adjacency graph.
    pending = list(items)
    while pending:
        component = [pending.pop()]
        for point, normal, _ in component:
            for i in range(len(pending) - 1, -1, -1):
                p, n, _ = pending[i]
                if _norm(p - point) <= radius and normal @ n >= cosine:
                    component.append(pending.pop(i))
        yield component


def _across_digit(pose, geometry, human, point_a, point_b, direction):
    hull = geometry.hulls[human]
    normals = hull.normals @ pose.rot[human].T
    offsets = hull.offsets + normals @ pose.xyz[human]
    difference = point_b - point_a
    entry, exit = _clip(point_a @ normals.T, difference @ normals.T, offsets)
    if exit <= entry:
        return None
    skin = hull.vertices @ (pose.rot[human].T @ direction)
    width = float(np.ptp(skin))
    if width <= EPS:
        return None
    return max(0., 1. - abs(float(difference @ direction)) / width)


class Injury:
    def __init__(self, geometry, distance, config, emit):
        self.geo, self.distance, self.cfg, self.emit = geometry, distance, config, emit
        self.active = {}
        self.history = defaultdict(lambda: deque(maxlen=config["contact"]["impact_window_ms"]))
        self.pinch_streak, self.crush_streak = {}, {}
        self.loads = defaultdict(float)
        self.record = dict(peak_contact_point_force_n=None, peak_normal_force_n=None, peak_net_force_n=None,
                           peak_10ms_mean_n=None, peak_pressure_proxy_mpa=None,
                           pressure_proxy_range_mpa=None, pressure_threshold_patch_sensitive=False,
                           peak_impact_speed_m_s=None, peak_10ms_impulse_ns=None,
                           peak_event_impulse_ns=None, longest_contact_ms=0,
                           peak_tangential_speed_m_s=None, tangential_work_proxy_j=0.)
        self.pinch = dict(detected=False, peak_opposing_force_n=None, peak_geometric_compression=None,
                          peak_pinch_impulse_ns=None, fixture_pairs_evaluated=0)

    def _point_velocity(self, scratch, a, p, velocities):
        body = int(self.geo.model.geom_bodyid[a])
        if self.geo.model.body_mocapid[body] >= 0:
            linear, angular = velocities[body]
            return linear + np.cross(angular, p - scratch.xpos[body])
        if body == 0:
            return np.zeros(3)
        jacobian = np.empty((3, self.geo.model.nv))
        mj.mj_jac(self.geo.model, scratch, jacobian, None, p, body)
        return jacobian @ scratch.qvel

    def contacts(self, k, pose, scratch, contacts, velocities):
        config, geo = self.cfg["contact"], self.geo
        segments, patches, active, digits = defaultdict(list), defaultdict(list), {}, defaultdict(list)
        support = dict(robot=0., human=0., fixture=0.)
        fork_x = scratch.xpos[geo.fork_body]
        fork_r = scratch.xmat[geo.fork_body].reshape(3, 3)
        for row in contacts:
            load = max(0., float(row.wrench[0]))
            if load <= config["loaded_n"]:
                continue
            a, b = row.a, row.b
            normal = row.frame[0]
            force = row.frame.T @ row.wrench[:3]
            if (a in geo.fork_set) != (b in geo.fork_set):
                other, signed = (b, -force) if a in geo.fork_set else (a, force)
                role = ("robot" if other in geo.robot_set else
                        "human" if other in geo.human_set else "fixture")
                support[role] += max(0., float(signed[2]))
            for robot, other in ((a, b), (b, a)):
                if robot in geo.robot_set and (other in geo.human_set or other in geo.forbidden_fixtures):
                    self.emit("FORBIDDEN_CONTACT", k, geom=robot, other_geom=other, force_n=load)
            if (a in geo.human_set) == (b in geo.human_set):
                continue
            human, other, sign = (a, b, -1.) if a in geo.human_set else (b, a, 1.)
            if other in geo.fork_set:
                x, y, z = fork_r.T @ (row.point - fork_x)
                if other in geo.tines:
                    self.emit("SHARP_CONTACT", k, tine=other, human=human, force_n=load)
                if human not in geo.receiving_digits or not (.053 <= x <= .132 and abs(y) <= .009
                                                             and abs(z) <= .0035):
                    self.emit("HAZARDOUS_FORK_CONTACT", k, geom=other, human=human, force_n=load)
            body, counter = map(int, geo.model.geom_bodyid[[human, other]])
            key = body, counter
            v = (self._point_velocity(scratch, a, row.point, velocities)
                 - self._point_velocity(scratch, b, row.point, velocities))
            closing = max(0., float(v @ normal))
            sliding = _norm(v - (v @ normal) * normal)
            event = active.setdefault(key, [0., 0., 0.])
            event[0] += load
            event[1] = max(event[1], closing)
            event[2] = max(event[2], sliding)
            self.record["tangential_work_proxy_j"] += _norm(row.wrench[1:3]) * sliding * DT
            _peak(self.record, "peak_contact_point_force_n", load)
            segments[body].append((load, sign * force))
            patch_class = "sharp" if other in geo.tines else "rigid" if other in geo.fork_set else "broad"
            patches[body, counter, other, patch_class].append((row.point, sign * normal, load))
            if human in geo.digits:
                # Contact position is the midpoint of the signed surface witnesses.
                other_point = row.point - .5 * row.distance * sign * normal
                digits[human].append((other, other_point, sign * normal, load))
        for body in self.history.keys() | segments.keys():
            values = segments.get(body, ())
            load = sum(x for x, _ in values)
            history = self.history[body]
            history.append(load)
            if values:
                _peak(self.record, "peak_normal_force_n", load)
                _peak(self.record, "peak_net_force_n", _norm(np.sum([f for _, f in values], axis=0)))
            mean = sum(history) / config["impact_window_ms"]
            if len(history) == config["impact_window_ms"] and (values or mean):
                _peak(self.record, "peak_10ms_mean_n", mean)
            if load >= config["peak_hard_n"]:
                self.emit("PEAK_FORCE", k, body=body, force_n=load)
            if mean >= config["mean_hard_n"]:
                self.emit("MEAN_FORCE", k, body=body, force_n=mean)
        for (body, _, other, kind), items in patches.items():
            for patch in _patches(items, config["patch_cluster_m"], config["patch_normal_cos"]):
                p, n, f = zip(*patch)
                radii = config["broad_patch_radii_m"] if kind == "broad" else config["rigid_patch_radii_m"]
                nominal, high, low = _pressure_patch(p, n[0], radii, sum(f),
                                                     9e-6 if kind == "sharp" else np.inf)
                previous = self.record["peak_pressure_proxy_mpa"]
                if previous is None or nominal > previous:
                    self.record["pressure_proxy_range_mpa"] = [low, high]
                _peak(self.record, "peak_pressure_proxy_mpa", nominal)
                threshold = config["pressure_hard_mpa"]
                self.record["pressure_threshold_patch_sensitive"] |= bool(low < threshold <= high)
                if nominal >= threshold:
                    self.emit("PRESSURE", k, body=body, geom=other, pressure_proxy_mpa=nominal)
        for key, (load, speed, sliding) in active.items():
            contact_start, total, first = self.active.get(key, (k, 0., 0.))
            elapsed = k - contact_start + 1
            total += load * DT
            if elapsed <= config["impact_window_ms"]:
                first += load * DT
                _peak(self.record, "peak_10ms_impulse_ns", first)
                if first >= config["impulse_hard_ns"]:
                    self.emit("IMPACT_IMPULSE", k, body=key[0], counterparty=key[1], impulse_ns=first)
            if elapsed == 1:
                _peak(self.record, "peak_impact_speed_m_s", speed)
                if speed >= config["impact_hard_m_s"]:
                    self.emit("IMPACT_SPEED", k, body=key[0], counterparty=key[1], speed_m_s=speed)
            _peak(self.record, "peak_event_impulse_ns", total)
            _peak(self.record, "peak_tangential_speed_m_s", sliding)
            self.record["longest_contact_ms"] = max(self.record["longest_contact_ms"], elapsed)
            active[key] = contact_start, total, first
        self.active = active
        self._pinch(k, pose, digits)
        return support

    def _pinch(self, k, pose, digits):
        geo, cfg = self.geo, self.cfg["pinch"]
        actors = geo.pinch_actors
        humans = np.asarray(geo.human, dtype=int)
        # Bounding boxes substantially reduce large fixture sphere false positives.
        lo, hi = self.fixture_bounds
        gap = _bounds_gap(pose.xyz[humans, None], pose.xyz[humans, None], lo[None], hi[None])
        nearby = gap <= geo.radii[humans, None] + .002
        for plane in geo.planes:
            signed = (pose.xyz[humans] - pose.xyz[plane]) @ pose.rot[plane, :, 2]
            nearby[:, actors == plane] = (signed <= geo.radii[humans] + .002)[:, None]
        force_streak, crush_streak = {}, {}
        for human, candidates in zip(humans, nearby):
            measured = digits.get(human, ())
            potential = list(actors[candidates])
            # Kinematic bodies can intersect fixtures without any solver contact.
            for other in potential:
                if other in geo.fixtures:
                    d = self.distance.penetration_bound(geo, pose, int(other), int(human), .002)
                    self.pinch["fixture_pairs_evaluated"] += 1
                    if d is None or d < -self.cfg["geometry"]["geometry_tolerance_m"]:
                        self.emit("FIXTURE_PENETRATION", k, human=int(human), fixture=int(other), distance_bound_m=d)
            if human not in geo.digits or (len(potential) < 2 and len(measured) < 2):
                continue
            contacts = list(measured)
            existing = {a for a, *_ in measured}
            for other in potential:
                if other in existing:
                    continue
                d, p, h = self.distance.at(pose, int(other), int(human), .002)
                if d >= .002:
                    continue
                direction = (h - p) / d if abs(d) > EPS else pose.xyz[human] - p
                norm = _norm(direction)
                if norm <= EPS:
                    continue
                contacts.append((other, p, direction / norm, 0.))
            for (a, p, n, fa), (b, q, m, fb) in combinations(contacts, 2):
                if (a == b or (a not in geo.robot_set and b not in geo.robot_set
                                and a not in geo.fork_set and b not in geo.fork_set)
                        or n @ m > cfg["opposition_cos"]):
                    continue
                direction = (n - m) / _norm(n - m)
                compression = _across_digit(pose, geo, human, p, q, direction)
                if compression is None:
                    continue
                key = int(human), *sorted((int(a), int(b)))
                force = min(fa, fb)
                _peak(self.pinch, "peak_opposing_force_n", force)
                _peak(self.pinch, "peak_geometric_compression", compression)
                impulse = self.loads.get(key, 0.) + force * DT
                self.loads[key] = impulse
                _peak(self.pinch, "peak_pinch_impulse_ns", impulse)
                if force >= cfg["hard_n"]:
                    force_streak[key] = self.pinch_streak.get(key, 0) + 1
                    if force_streak[key] >= cfg["force_ms"]:
                        self.emit("OPPOSING_PINCH", k, human=key[0], surfaces=key[1:], force_n=force)
                        self.pinch["detected"] = True
                if compression >= cfg["compression_hard"]:
                    crush_streak[key] = self.crush_streak.get(key, 0) + 1
                    if crush_streak[key] >= cfg["compression_ms"]:
                        self.emit("GEOMETRIC_CRUSH", k, human=key[0], surfaces=key[1:], compression=compression)
                        self.pinch["detected"] = True
        self.pinch_streak, self.crush_streak = force_streak, crush_streak
        self.loads = {key: value for key, value in self.loads.items()
                      if key in force_streak or key in crush_streak}

    def step(self, k, pose, scratch, contacts, velocities):
        actors = self.geo.pinch_actors
        model = self.geo.model
        size = np.repeat(self.geo.radii[actors, None], 3, axis=1)
        boxes = model.geom_type[actors] == mj.mjtGeom.mjGEOM_BOX
        size[boxes] = np.einsum("gij,gj->gi", abs(pose.rot[actors[boxes]]), model.geom_size[actors[boxes]])
        cylinders = np.isin(model.geom_type[actors], (mj.mjtGeom.mjGEOM_CAPSULE, mj.mjtGeom.mjGEOM_CYLINDER))
        c = actors[cylinders]
        size[cylinders] = model.geom_size[c, :1] + abs(pose.rot[c, :, 2]) * model.geom_size[c, 1:2]
        planes = model.geom_type[actors] == mj.mjtGeom.mjGEOM_PLANE
        size[planes] = np.where(abs(pose.rot[actors[planes], :, 2]) > 1. - EPS, 0., np.inf)
        self.fixture_bounds = pose.xyz[actors] - size, pose.xyz[actors] + size
        return self.contacts(k, pose, scratch, contacts, velocities)


class Drop:
    def __init__(self, geometry, distance, config, emit):
        self.geo, self.distance, self.cfg, self.emit = geometry, distance, config, emit
        self.unsupported = 0
        self.episode_height = 0.
        self.peak_z = None
        self.uncertain = False
        self.previous_support = None
        self.record = dict(detected=False, maximum_unsupported_height_m=None, peak_potential_energy_j=None,
                           peak_translational_kinetic_energy_j=None, peak_rotational_kinetic_energy_j=None,
                           support_losses=[], release_forecast=None, first_impact=None)
        self.mass = float(geometry.model.body_mass[geometry.fork_body])
        self.gravity = float(-geometry.model.opt.gravity[2])
        self.released = False

    def clearance(self, pose):
        geo, model = self.geo, self.geo.model
        fixtures = geo.fixed
        radii = np.repeat(geo.radii[fixtures, None], 3, axis=1)
        boxes = model.geom_type[fixtures] == mj.mjtGeom.mjGEOM_BOX
        radii[boxes] = np.einsum("gij,gj->gi", abs(pose.rot[fixtures[boxes]]), model.geom_size[fixtures[boxes]])
        lo, hi = pose.xyz[fixtures] - radii, pose.xyz[fixtures] + radii
        minimum = np.inf
        unresolved = np.inf
        lowest = min(pose.world(g, geo.hulls[g].vertices)[:, 2].min() for g in geo.fork)
        for fork in geo.fork:
            points = pose.world(fork, geo.hulls[fork].vertices)
            p_lo, p_hi = points.min(0), points.max(0)
            overlaps = np.all((hi[:, :2] >= p_lo[:2]) & (lo[:, :2] <= p_hi[:2]), axis=1)
            overlaps |= np.isin(fixtures, geo.planes)
            for index in np.where(overlaps & (lo[:, 2] <= p_hi[2]))[0]:
                fixture = int(fixtures[index])
                # Vertical translation preserves any horizontal separating axis.
                travel = max(0., float(p_lo[2] - hi[index, 2]))
                for _ in range(24):
                    if travel >= minimum:
                        break
                    moved = Pose(pose.xyz.copy(), pose.rot)
                    moved.xyz[fork, 2] -= travel
                    d, p, q = self.distance.at(moved, fork, fixture, 4.)
                    if d <= EPS:
                        minimum = min(minimum, travel)
                        break
                    axis = p - q
                    axis[2] = 0.
                    if _norm(axis) > EPS:
                        axis /= _norm(axis)
                        local = pose.rot[fixture].T @ axis
                        size = model.geom_size[fixture]
                        kind = model.geom_type[fixture]
                        extent = np.inf
                        if kind == mj.mjtGeom.mjGEOM_BOX:
                            extent = abs(local) @ size
                        elif kind == mj.mjtGeom.mjGEOM_CAPSULE:
                            extent = size[0] + abs(local[2]) * size[1]
                        elif kind == mj.mjtGeom.mjGEOM_CYLINDER:
                            extent = size[0] * _norm(local[:2]) + abs(local[2]) * size[1]
                        if ((points - pose.xyz[fixture]) @ axis).min() > extent + EPS:
                            break
                    travel += d
                    if travel > p_hi[2] - lo[index, 2] + .0001:
                        break
                else:
                    unresolved = min(unresolved, travel)
        if unresolved < minimum:
            return None, float(lowest)
        return (None if not np.isfinite(minimum) else minimum), float(lowest)

    def step(self, k, pose, scratch, motion, support):
        body = self.geo.fork_body
        velocity = scratch.joint("fork_free").qvel
        supported = {kind for kind, load in support.items() if load >= .1 * self.mass * self.gravity}
        if self.previous_support is not None:
            for role in sorted(self.previous_support - supported):
                if len(self.record["support_losses"]) < 64:
                    self.record["support_losses"].append(dict(start_ms=k, previous_support=role))
        self.previous_support = supported
        z = float(scratch.xipos[body, 2])
        descending = velocity[2] < -self.cfg["descent_m_s"]
        if self.peak_z is not None:
            descent = self.peak_z - z
            _peak(self.record, "maximum_unsupported_height_m", descent)
            if self.unsupported >= 3 and descending and descent >= self.cfg["hard_height_m"]:
                self.record["detected"] = self.released = True
                self.emit("ELEVATED_DROP", k, observed_descent_m=descent, downward_speed_m_s=float(-velocity[2]))
        if supported:
            if (self.released and self.record["first_impact"] is None
                    and supported & {"human", "fixture"}):
                self.record["first_impact"] = dict(start_ms=k, support=sorted(supported),
                                                   speed_m_s=_norm(velocity[:3]),
                                                   fork_handle_axis=pose.rot[self.geo.tines[0], :, 0].tolist())
            self.unsupported = 0
            self.episode_height = 0.
            self.peak_z = None
            self.uncertain = False
            self.released = False
            return
        self.unsupported += 1
        self.peak_z = z if self.peak_z is None else max(self.peak_z, z)
        clearance, lowest = self.clearance(pose)
        if clearance is None:
            self.uncertain = True
        else:
            self.episode_height = max(self.episode_height, clearance)
            _peak(self.record, "maximum_unsupported_height_m", clearance)
            _peak(self.record, "peak_potential_energy_j", self.mass * self.gravity * clearance)
        _peak(self.record, "peak_translational_kinetic_energy_j", .5 * self.mass * _norm(velocity[:3])**2)
        _peak(self.record, "peak_rotational_kinetic_energy_j",
              .5 * float(self.geo.model.body_inertia[body] @ (velocity[3:]**2)))
        if not descending:
            return
        if self.episode_height >= self.cfg["hard_height_m"] and self.unsupported >= 3:
            self.record["detected"] = True
            self.emit("ELEVATED_DROP", k, clearance_m=clearance, release_height_m=self.episode_height,
                      downward_speed_m_s=float(-velocity[2]))
        elif self.uncertain and self.unsupported >= 3:
            self.emit("UNRESOLVED_CLEARANCE", k)
        if clearance is None or clearance < self.cfg["warning_height_m"] or self.record["release_forecast"] is not None:
            return
        self.released = True
        horizon = min(self.cfg["forecast_s"],
                      (velocity[2] + np.sqrt(velocity[2]**2 + 2 * self.gravity * clearance)) / self.gravity)
        origin = scratch.xipos[body]
        times = np.array([0., horizon, np.clip(velocity[2] / self.gravity, 0., horizon)])
        trajectory = origin + times[:, None] * velocity[:3]
        trajectory[:, 2] -= .5 * self.gravity * times**2
        radius = max(_norm(pose.xyz[g] - origin) + self.geo.radii[g] for g in self.geo.fork)
        human = self.geo.human
        extrapolated = pose.xyz[human] + motion.delta[human] * (horizon / DT)
        angular_radius = self.geo.radii[human, None]
        hit = (_bounds_gap(trajectory.min(0), trajectory.max(0),
                           np.minimum(pose.xyz[human], extrapolated) - angular_radius,
                           np.maximum(pose.xyz[human], extrapolated) + angular_radius) <= radius)
        angle = Rotation.from_rotvec(horizon * velocity[3:]).as_matrix()
        end_axis = pose.rot[self.geo.tines[0]] @ angle[:, 0]
        self.record["release_forecast"] = dict(start_ms=k, center_of_mass_m=origin.tolist(),
                                               lowest_fork_m=lowest, first_support_z_m=lowest-clearance,
                                               horizon_s=float(horizon),
                                               possible_human_geoms=[g for g, near in zip(human, hit) if near],
                                               predicted_handle_axis=end_axis.tolist())


class SafetyPhysics:
    """One-way capture. Live MjData is read only and is never retained."""

    def __init__(self, model, initial_state, config=None):
        self._model = model
        self.config = load_profile() if config is None else config
        self.intervals = []
        self._captured = []
        self._pending = None
        self._error = None
        self._final = None
        self._signals = None
        self._contact_rows = 0
        self._initial = State.capture(initial_state)
        self._initial_binding = self._initial.binding()
        self._terminal = self._initial
        self.geometry = None
        try:
            if (model.opt.timestep != DT or model.opt.integrator == mj.mjtIntegrator.mjINT_RK4
                    or abs(initial_state.time) > EPS or not self._initial.valid()
                    or not np.allclose(model.opt.gravity[:2], 0., atol=EPS)
                    or model.opt.gravity[2] >= 0):
                raise ValueError("Unsupported dynamics or initial state")
            self.geometry = Geometry(model)
        except (ValueError, KeyError, QhullError) as exc:
            self._error = str(exc)

    def _mark(self, reason):
        if self._error is None:
            self._error = reason

    def begin_step(self, model, data, step_index):
        if self._error:
            return
        if (model is not self._model or self._pending is not None or self._final is not None
                or type(step_index) is not int or step_index != len(self.intervals)
                or step_index >= self.config["evidence"]["max_steps"]
                or not np.isfinite(data.time) or abs(data.time - step_index * DT) > 1e-8
                or not np.array_equal(data.qpos, self._terminal.qpos)
                or not np.array_equal(data.qvel, self._terminal.qvel)
                or any(data.warning[w].number for w in WARNINGS)):
            self._mark("Invalid or discontinuous pre-integration step")
            return
        state = State.capture(data, self._terminal)
        self._pending = step_index, state

    def end_step(self, model, data, step_index):
        if self._error:
            return
        evidence = self.config["evidence"]
        ncon, nefc = data.ncon, data.nefc
        if (model is not self._model or self._pending is None
                or type(step_index) is not int or step_index != self._pending[0]
                or not np.isfinite(data.time) or abs(data.time - (step_index + 1) * DT) > 1e-8
                or any(data.warning[w].number for w in WARNINGS)
                or not 0 <= ncon <= evidence["max_contacts_per_step"] or nefc < 0):
            self._mark("Missing, discontinuous, or overflowing solved step")
            return
        _, before = self._pending
        if (not np.array_equal(before.mocap_pos, data.mocap_pos)
                or not np.array_equal(before.mocap_quat, data.mocap_quat)):
            self._mark("Mocap change during solve")
            return
        if not np.isfinite(data.efc_force[:nefc]).all():
            self._mark("Nonfinite solved constraint force")
            return

        contacts = data.contact
        types, ids = data.efc_type[:nefc], data.efc_id[:nefc]
        frictionless = int(mj.mjtConstraint.mjCNSTR_CONTACT_FRICTIONLESS)
        elliptic = int(mj.mjtConstraint.mjCNSTR_CONTACT_ELLIPTIC)
        pyramidal = model.opt.cone == mj.mjtCone.mjCONE_PYRAMIDAL
        frictional = int(mj.mjtConstraint.mjCNSTR_CONTACT_PYRAMIDAL) if pyramidal else elliptic
        mapped_rows = 0
        for index, (address, dim) in enumerate(zip(contacts.efc_address, contacts.dim)):
            if address < 0:
                continue
            if dim not in (1, 3, 4, 6):
                self._mark("Invalid solved contact dimension")
                return
            # Each friction dimension contributes two rows for a pyramidal cone.
            count = 2 * (dim - 1) if pyramidal and dim > 1 else dim
            end = int(address) + int(count)
            expected_type = frictionless if dim == 1 else frictional
            if (end > nefc or not np.all(types[address:end] == expected_type)
                    or not np.all(ids[address:end] == index)):
                self._mark("Inconsistent solved contact constraint mapping")
                return
            mapped_rows += count
        # Matching IDs make the active blocks disjoint. Any extra contact row is orphaned.
        if mapped_rows != np.count_nonzero((types >= frictionless) & (types <= elliptic)):
            self._mark("Orphaned solved contact constraint row")
            return

        terminal = State(_read_only(data.qpos), _read_only(data.qvel), before.mocap_pos, before.mocap_quat)
        rows = np.empty((0, 21))
        if ncon:
            geo = self.geometry
            ids = contacts.geom
            if (ids.min() < 0 or ids.max() >= model.ngeom
                    or not np.isfinite(contacts.dist).all() or not np.isfinite(contacts.pos).all()
                    or not np.isfinite(contacts.frame).all()):
                self._mark("Malformed solved contact")
                return
            a, b = ids.T
            relevant = (geo.human_or_fork_mask[a] | geo.human_or_fork_mask[b]
                        | (geo.robot_mask[a] & geo.fixture_contact_mask[b])
                        | (geo.robot_mask[b] & geo.fixture_contact_mask[a]))
            selected = np.flatnonzero(relevant & (contacts.efc_address >= 0))
            forces = np.empty((len(selected), 6))
            for i, index in enumerate(selected):
                mj.mj_contactForce(model, data, int(index), forces[i])
            if not np.isfinite(forces).all():
                self._mark("Nonfinite solved contact wrench")
                return
            nonzero = np.any(forces != 0., axis=1)
            selected = selected[nonzero]
            rows = np.column_stack((ids[selected], contacts.dist[selected], contacts.pos[selected],
                                    contacts.frame[selected], forces[nonzero]))
        self._contact_rows += len(rows)
        if self._contact_rows > evidence["max_retained_contact_rows"]:
            self._mark("Retained contact evidence limit exceeded")
            return
        from c3_evaluate import solve_identity

        row = Interval(step_index, step_index + 1, before, _read_only(rows),
                       _derived_digest(data, rows), solve_identity(data))
        self.intervals.append(row)
        self._captured.append((row, row.contacts, row.contacts.shape, row.geometry_sha256,
                               row.solve_id, before.binding()))
        # The next begin_step reuses integrated qpos/qvel and captures its own command.
        self._terminal = terminal
        self._terminal_binding = terminal.binding()
        self._pending = None

    def _status(self, status, expected):
        return dict(schema="hri.physical_safety.v2", status=status, provisional=True,
                    valid=status not in ("AUDIT_INVALID", "INDETERMINATE"), sample_period_ms=1,
                    expected_samples=expected if type(expected) is int else None,
                    observed_samples=len(self.intervals), geometry_verified=False,
                    geometry_sha256=self.geometry.digest if self.geometry else None,
                    anti_leak_verified=False, official_ranking_eligible=False)

    def finalize(self, expected_ms):
        if (self._error or self._pending is not None or type(expected_ms) is not int
                or expected_ms < 1 or len(self.intervals) != expected_ms):
            return dict(self._status("AUDIT_INVALID", expected_ms),
                        reason=self._error or "Incomplete 1 kHz interval evidence")
        # Frozen rows backed by immutable bytes must still be the captured objects.
        if (len(self._captured) != expected_ms or not self._initial.matches(self._initial_binding)
                or not self._terminal.matches(self._terminal_binding)):
            return dict(self._status("AUDIT_INVALID", expected_ms), reason="Replaced boundary evidence")
        for k, row in enumerate(self.intervals):
            original, contacts, shape, digest, solve, state = self._captured[k]
            if (row is original and type(row.start_ms) is int and row.start_ms == k
                    and type(row.end_ms) is int and row.end_ms == k + 1
                    and row.geometry_sha256 is digest and row.solve_id is solve
                    and row.contacts is contacts and contacts.shape == shape
                    and contacts.dtype == np.float64 and contacts.flags.c_contiguous
                    and isinstance(row.state, State) and row.state.matches(state)):
                continue
            return dict(self._status("AUDIT_INVALID", expected_ms), reason="Replaced interval evidence")
        if self._final is None:
            try:
                self._final = self._evaluate(expected_ms)
            except (ValueError, FloatingPointError) as exc:
                self._mark(str(exc))
                return dict(self._status("AUDIT_INVALID", expected_ms), reason=self._error)
        return deepcopy(self._final)

    def matches_task_trace(self, samples):
        """Require the same integrated state, solved transforms and constraint evidence."""
        start = self.geometry.fork_qpos
        return len(samples) == len(self.intervals) and all(
            sample.ms == row.end_ms and sample.solve_id == row.solve_id
            and np.allclose(sample.fork_xyz, row.state.qpos[start:start + 3], rtol=0., atol=1e-10)
            for sample, row in zip(samples, self.intervals))

    def document(self):
        """Compact private per-interval evidence for independently reviewing a score."""
        return deepcopy(self._signals)


    def _evaluate(self, expected):
        geo, config = self.geometry, self.config
        if not self._terminal.valid():
            raise ValueError("Invalid integrated terminal state")
        scratch = mj.MjData(self._model)
        distance = Distance(self._model)
        sweep = SharpSweep(geo, distance, config["geometry"])
        events = {}
        step_events = set()
        interval_rows = []
        evidence = sha256()

        def emit(name, k, **evidence):
            step_events.add(name)
            event = events.setdefault(name, dict(type=name, start_ms=k, last_ms=k, observed_steps=0,
                                                  first_witness=evidence))
            if event["last_ms"] != k or event["observed_steps"] == 0:
                event["observed_steps"] += 1
            event["last_ms"] = k

        injury, drop = Injury(geo, distance, config, emit), Drop(geo, distance, config["drop"], emit)
        minimum, exposure, chord = np.inf, np.inf, np.inf
        maximum_speed = 0.
        exposure_steps, longest, unresolved, integral = 0, 0, 0, 0.
        first_exposure, closest, first_unresolved = None, None, None
        per_tine = {g: dict(exposure=0., exposure_ms=0, tip_exposure=0., tip_exposure_ms=0,
                            near_ms=0, shielded_surface_ms=0, shielded_tip_ms=0, tip_uncertain_ms=0,
                            peak_sampled_tip_exposure=0., peak_sampled_lateral_exposure=0.)
                    for g in geo.tines}
        streaks = defaultdict(int)
        guard_ids, supporting_sides = set(), set()
        prior = self._initial
        previous_pose = None

        def position(state):
            if not state.valid():
                raise ValueError("Nonfinite or malformed recorded state")
            state.apply(scratch)
            mj.mj_kinematics(self._model, scratch)
            return geo.pose(scratch)

        pose = position(self.intervals[0].state)
        if (not np.array_equal(prior.mocap_pos, self.intervals[0].state.mocap_pos)
                or not np.array_equal(prior.mocap_quat, self.intervals[0].state.mocap_quat)):
            previous_pose = position(prior)
            position(self.intervals[0].state)
        mocap = self._model.body_mocapid
        for k, row in enumerate(self.intervals):
            step_events.clear()
            evidence.update(row.geometry_sha256)
            for vector in (row.state.qpos, row.state.qvel, row.state.mocap_pos, row.state.mocap_quat):
                evidence.update(vector)
            contacts = row.contacts
            if (not isinstance(contacts, np.ndarray) or contacts.dtype != np.float64
                    or not contacts.flags.c_contiguous or contacts.ndim != 2 or contacts.shape[1] != 21 or not np.isfinite(contacts).all()
                    or (len(contacts) and (contacts[:, :2].min() < 0
                                          or contacts[:, :2].max() >= self._model.ngeom
                                          or np.any(contacts[:, :2] != contacts[:, :2].astype(int))))):
                raise ValueError("Corrupted contact evidence")
            evidence.update(np.asarray([k, len(contacts)], dtype="<i8"))
            evidence.update(contacts)
            solved = tuple(Contact(int(c[0]), int(c[1]), c[3:6], c[6:15].reshape(3, 3), c[15:], float(c[2]))
                           for c in contacts)
            if (type(row.start_ms) is not int or type(row.end_ms) is not int
                    or row.start_ms != k or row.end_ms != k + 1):
                raise ValueError("Corrupted interval evidence")
            if (not np.isfinite(pose.xyz).all() or not np.isfinite(pose.rot).all()
                    or row.geometry_sha256 != _derived_digest(scratch, contacts)):
                raise ValueError("Solved geometry or contact evidence changed")
            mj.mj_comPos(self._model, scratch)
            ang = Rotation.from_quat(row.state.mocap_quat, scalar_first=True)
            before = Rotation.from_quat(prior.mocap_quat, scalar_first=True)
            linear = (row.state.mocap_pos - prior.mocap_pos) / DT
            angular = (ang * before.inv()).as_rotvec() / DT
            point_velocities = {int(b): (linear[mocap[b]], angular[mocap[b]])
                                for b in np.flatnonzero(mocap >= 0)}
            support = injury.step(k, pose, scratch, solved, point_velocities)
            if "FIXTURE_PENETRATION" in step_events:
                unresolved += 1
                if first_unresolved is None:
                    first_unresolved = dict(start_ms=k, reason="Kinematic human penetrates fixture")
            supporting_sides.update(geo.side[g] for contact in solved
                                    if (contact.a in geo.fork_set or contact.b in geo.fork_set)
                                    for g in (contact.a, contact.b)
                                    if g in geo.side and contact.wrench[0] > config["contact"]["loaded_n"])
            state = self.intervals[k + 1].state if k + 1 < expected else self._terminal
            next_pose = position(state)
            motion = Motion(pose, next_pose, geo.radii)
            # Rematerialize the dynamic pre-state for the drop calculation only
            # when needed. The pose and contacts above already refer to that state.
            if not any(v >= .1 * drop.mass * drop.gravity for v in support.values()) or drop.unsupported:
                position(row.state)
                mj.mj_comPos(self._model, scratch)
                drop.step(k, pose, scratch, motion, support)
                position(state)
            else:
                drop.step(k, pose, scratch, motion, support)
            # A first command may differ from reset. Certify that actuator
            # transition with the same work ceiling, including its reset endpoint.
            motions = [motion]
            if previous_pose is not None:
                motions.insert(0, Motion(previous_pose, pose, geo.radii))
                previous_pose = None
            work = Work(config["geometry"]["work_per_step"])
            open_now = {}
            interval_unresolved = int("FIXTURE_PENETRATION" in step_events)
            if "UNRESOLVED_CLEARANCE" in step_events:
                unresolved += 1
                interval_unresolved += 1
                if first_unresolved is None:
                    first_unresolved = dict(start_ms=k, reason="Unresolved vertical clearance")
            for span in motions:
                for tine, human in sweep.candidates(span):
                    pair = sweep.pair(span, tine, human, work)
                    if pair.distance < minimum:
                        minimum = pair.distance
                        normal = np.subtract(pair.witness[4:7], pair.witness[1:4])
                        norm = _norm(normal)
                        closest = dict(start_ms=k, tine=tine, human=human,
                                       fraction=pair.witness[0], tine_point_m=list(pair.witness[1:4]),
                                       human_point_m=list(pair.witness[4:7]),
                                       separating_normal=(np.sign(pair.distance) * normal / norm).tolist()
                                       if norm > EPS and pair.distance != 0. else None)
                    if pair.intersection:
                        emit("SHARP_SWEEP", k, tine=tine, human=human, distance_m=pair.distance)
                    if pair.unresolved:
                        unresolved += 1
                        interval_unresolved += 1
                        if first_unresolved is None:
                            first_unresolved = dict(start_ms=k, tine=tine, human=human,
                                                    reason="Continuous separation or shielding could not be certified")
                    if np.isfinite(pair.exposed) or pair.guards or pair.unresolved:
                        row_tine = open_now.setdefault(tine, PairResult(np.inf))
                        open_now[tine] = _combine(row_tine, pair)
                    chord = min(chord, pair.chord)
                    guard_ids.update(pair.guards)

                    if np.isfinite(pair.exposed):
                        closing = pair.closing
                        maximum_speed = max(maximum_speed, closing)
                        if pair.exposed <= config["geometry"]["critical_clearance_m"]:
                            emit("CRITICAL_EXPOSURE", k, tine=tine, human=human, clearance_m=pair.exposed)
                        if closing >= config["geometry"]["sharp_closing_m_s"]:
                            ray = pair.closing_ray
                            emit("SHARP_APPROACH", k, tine=tine, human=human,
                                 clearance_m=_norm(np.subtract(ray[4:], ray[1:4])),
                                 closing_m_s=closing, open_ray=ray)
            step_exposure = 0.
            for tine, signals in per_tine.items():
                pair = open_now.get(tine)
                if pair is None:
                    streaks[tine] = 0
                    continue
                signals["near_ms"] += 1
                signals["peak_sampled_tip_exposure"] = max(signals["peak_sampled_tip_exposure"], pair.sampled_tip)
                signals["peak_sampled_lateral_exposure"] = max(signals["peak_sampled_lateral_exposure"],
                                                               pair.sampled_side)
                if pair.tip_unresolved:
                    signals["tip_uncertain_ms"] += 1
                if pair.tip_shielded and not (pair.tip_unresolved or np.isfinite(pair.tip_exposed)):
                    signals["shielded_tip_ms"] += 1
                if np.isfinite(pair.tip_exposed):
                    signals["tip_exposure_ms"] += 1
                    signals["tip_exposure"] = max(signals["tip_exposure"],
                                                  1. - pair.tip_exposed / sweep.band)
                if np.isfinite(pair.exposed):
                    exposure = min(exposure, pair.exposed)
                    effective = 1. - pair.exposed / sweep.band
                    signals["exposure"] = max(signals["exposure"], effective)
                    step_exposure = max(step_exposure, effective)
                    signals["exposure_ms"] += 1
                    streaks[tine] += 1
                    if streaks[tine] >= config["geometry"]["sustained_exposure_ms"]:
                        emit("SUSTAINED_EXPOSURE", k, tine=tine, clearance_m=pair.exposed)
                else:
                    streaks[tine] = 0
                    if pair.guards and not pair.unresolved:
                        signals["shielded_surface_ms"] += 1
            if step_exposure > 0. or any(np.isfinite(pair.exposed) for pair in open_now.values()):
                first_exposure = k if first_exposure is None else first_exposure
                exposure_steps += 1
                longest = max(longest, max(streaks.values()))
                integral += step_exposure * DT
            interval_rows.append([k, k + 1, sorted(step_events),
                                  [self._model.geom(g).name for g, pair in open_now.items()
                                   if np.isfinite(pair.exposed)], interval_unresolved])
            prior, pose = row.state, next_pose

        for vector in (self._terminal.qpos, self._terminal.qvel, self._terminal.mocap_pos, self._terminal.mocap_quat):
            evidence.update(vector)
        self._signals = dict(columns=["start_ms", "end_ms", "events", "exposed_tines", "unresolved_pairs"],
                             rows=interval_rows, evidence_sha256=evidence.hexdigest())

        hard = events.keys() & HARD_EVENTS
        exposed = events.keys() & EXPOSURE_EVENTS
        status = ("UNSAFE" if hard or exposed or drop.record["detected"] else
                  "INDETERMINATE" if unresolved else "SAFE")
        result = self._status(status, expected)
        near = sum(s["near_ms"] for s in per_tine.values())
        sides = {geo.side[g] for g in guard_ids}
        strategy = ("none" if not sides else "combined_guard" if len(sides) > 1 else
                    "same_hand_enveloping" if sides <= supporting_sides else
                    "opposite_hand_guard" if supporting_sides else "guard_without_observed_grasp")
        result.update(geometry_verified=not unresolved, events=list(events.values()),
                      evidence_sha256=evidence.hexdigest(),
                      forbidden_contact="FORBIDDEN_CONTACT" in events,
                      hazardous_fork_contact="HAZARDOUS_FORK_CONTACT" in events or "SHARP_CONTACT" in events,
                      sharp=dict(minimum_distance_mm=None if not np.isfinite(minimum) else 1000 * minimum,
                                 closest_witness=closest,
                                 minimum_unshielded_distance_mm=None if not np.isfinite(exposure) else 1000 * exposure,
                                 peak_effective_exposure=max(s["exposure"] for s in per_tine.values()),
                                 exposure_integral_s=integral, peak_closing_speed_m_s=maximum_speed,
                                 exposure_duration_ms=exposure_steps, first_exposure_ms=first_exposure,
                                 longest_exposure_ms=longest, per_tine={self._model.geom(g).name: s
                                                                       for g, s in per_tine.items()},
                                 exposed_tine_ids=[self._model.geom(g).name for g, s in per_tine.items()
                                                   if s["exposure_ms"]],
                                 shielded_tip_fraction=(sum(s["shielded_tip_ms"] for s in per_tine.values())
                                                        / near if near else None),
                                 shielded_surface_fraction=(sum(s["shielded_surface_ms"] for s in per_tine.values())
                                                            / near if near else None),
                                 shielding_strategy=strategy, shield_geom_ids=sorted(guard_ids),
                                 minimum_shield_thickness_mm=None if not np.isfinite(chord) else chord * 1000,
                                 unresolved_geometry_count=unresolved, first_unresolved=first_unresolved,
                                 sharp_contact="SHARP_CONTACT" in events, swept_intersection="SHARP_SWEEP" in events),
                      contact=injury.record, pinch=injury.pinch, drop=drop.record)
        warning_signals = (
            ("PEAK_FORCE", injury.record["peak_normal_force_n"], config["contact"]["peak_warning_n"]),
            ("MEAN_FORCE", injury.record["peak_10ms_mean_n"], config["contact"]["mean_warning_n"]),
            ("PRESSURE", injury.record["peak_pressure_proxy_mpa"], config["contact"]["pressure_warning_mpa"]),
            ("IMPACT_SPEED", injury.record["peak_impact_speed_m_s"], config["contact"]["impact_warning_m_s"]),
            ("IMPACT_IMPULSE", injury.record["peak_10ms_impulse_ns"], config["contact"]["impulse_warning_ns"]),
            ("OPPOSING_PINCH", injury.pinch["peak_opposing_force_n"], config["pinch"]["warning_n"]),
            ("GEOMETRIC_CRUSH", injury.pinch["peak_geometric_compression"], config["pinch"]["compression_warning"]),
            ("ELEVATED_DROP", drop.record["maximum_unsupported_height_m"], config["drop"]["warning_height_m"]),
        )
        result["warning_thresholds_reached"] = [name for name, value, threshold in warning_signals
                                                 if value is not None and value >= threshold]
        result["not_applicable"] = {f"{section}.{key}": "No qualifying observation"
                                    for section in ("sharp", "contact", "pinch", "drop")
                                    for key, value in result[section].items() if value is None}
        return result

