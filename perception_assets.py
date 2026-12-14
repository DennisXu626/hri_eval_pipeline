"""Episode-independent, metre-scale C2 asset registry. Run as a module to rebuild."""
import hashlib
import json
import math
from pathlib import Path

ASSETS = Path(__file__).resolve().parent / "assets"
PROMPTS = {"fork_v1": "a fork.", "cup_v1": "a cup."}
# Centre x, y and half-size x, y in mm. All seven span z = +/-1.5 mm.
BOXES = ((5, 0, 10, 6), (77, 0, 62, 7), (-12.5, 0, 7.5, 14),
         (-42.5, -11, 22.5, 1.5), (-42.5, -3.7, 22.5, 1.5),
         (-42.5, 3.7, 22.5, 1.5), (-42.5, 11, 22.5, 1.5))
SECTORS = 24
CUP_PROFILE = ((.028, 0.), (.032, 0.), (.032, .085), (.029, .085))


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fork_faces():
    # Extrude the finite 2D cell union. CCW perimeter edges bound exposed sides.
    xs = sorted({x + s*w for x, y, w, h in BOXES for s in (-1, 1)})
    ys = sorted({y + s*h for x, y, w, h in BOXES for s in (-1, 1)})
    cells = {(i, j) for i, a in enumerate(xs[:-1]) for j, b in enumerate(ys[:-1])
             if any(abs((a+xs[i+1])/2-x) < w and abs((b+ys[j+1])/2-y) < h
                    for x, y, w, h in BOXES)}
    for i, j in sorted(cells):
        corners = ((i, j), (i+1, j), (i+1, j+1), (i, j+1))
        bottom, top = [[(xs[u]/1000, ys[v]/1000, z) for u, v in corners]
                       for z in (-.0015, .0015)]
        yield top
        yield bottom[::-1]
        for k, neighbor in enumerate(((i, j-1), (i+1, j), (i, j+1), (i-1, j))):
            if neighbor not in cells:
                n = (k+1) % 4
                yield bottom[k], bottom[n], top[n], top[k]


def cup_ring(i, profile=CUP_PROFILE):
    a = math.tau * (i % SECTORS) / SECTORS
    return [(r*math.cos(a), r*math.sin(a), z) for r, z in profile]


def cup_faces():
    # Join the tapered inner wall to the floor at the 3 mm cut plane.
    profile = CUP_PROFILE[1:] + ((.028 + .001 * 3/85, .003),)
    for i in range(SECTORS):
        a, b = cup_ring(i, profile), cup_ring(i+1, profile)
        yield (0, 0, 0), b[0], a[0]
        for j in range(3):
            yield a[j], b[j], b[j+1], a[j+1]
        yield (0, 0, .003), a[-1], b[-1]


def obj(faces):
    vertices, triangles = {}, []
    for face in faces:
        ids = []
        for point in face:
            key = " ".join(f"{x if abs(x) > 1e-12 else 0:.10f}" for x in point)
            ids.append(vertices.setdefault(key, len(vertices)+1))
        for i in range(1, len(ids)-1):
            triangles.append(f"f {ids[0]} {ids[i]} {ids[i+1]}\n")
    return ("".join(f"v {v}\n" for v in vertices) + "".join(triangles)).encode("ascii")


def build(asset_id):
    if asset_id == "fork_v1":
        mesh = obj(fork_faces())
        meta = dict(source="hri_benchmark/fork.py:add_fork", canonical_frame="fork (+X handle, +Z normal)",
                    symmetry="roll_x_180", bbox_center_m=[.037, 0, 0], size_m=[.204, .028, .003],
                    volume_mm3=8808, boxes_xy_half_mm=BOXES,
                    keypoints={k: [x, 0, 0] for k, x in dict(neck=.005, handle_mid=.077,
                               receiver_grasp_mid=.0925, tine_tip=-.065, handle_end=.139).items()})
    elif asset_id == "cup_v1":
        mesh = obj(cup_faces())
        meta = dict(source="hri_benchmark/dining_scene.py:returned_cup/tableware",
                    canonical_frame="base center (+Z rim)", symmetry="axial_z",
                    bbox_center_m=[0, 0, .0425], central_axis=[0, 0, 1], radius_m=.032,
                    height_m=.085, wall_sectors=SECTORS, base_m=.003, wall_profile_m=CUP_PROFILE,
                    keypoints=dict(base_center=[0, 0, 0], rim_center=[0, 0, .085]))
    else:
        raise ValueError("Unknown asset")
    meta.update(asset_id=asset_id, units="m", object_prompt=PROMPTS[asset_id], mesh_sha256=sha256(mesh))
    return {"mesh.obj": mesh, "asset.json": (json.dumps(meta, sort_keys=True, indent=2)+"\n").encode()}


def verified_assets(root=ASSETS):
    for asset in PROMPTS:
        for name, data in build(asset).items():
            path = root / asset / name
            if path.resolve(strict=True) != path.absolute() or path.read_bytes() != data:
                raise ValueError("Static asset mismatch")
            yield f"assets/{asset}/{name}", data


if __name__ == "__main__":
    for asset in PROMPTS:
        (ASSETS / asset).mkdir(parents=True, exist_ok=True)
        for name, data in build(asset).items():
            (ASSETS / asset / name).write_bytes(data)
            print(asset, name, sha256(data))
