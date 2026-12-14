"""Private C2 evaluation. Never deploy this module or its output to inference."""
import argparse
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from PIL import Image, ImageDraw

from hardware_contracts import HEAD, WIDTH, HEIGHT, PerceptionQuality
from perception import (Budget, VisionPacket, interior, png, pose_matrix, require, rigid,
                        transform_points, verify_public)
from perception_assets import sha256
from c2_worker import mesh_data, project, run

CASES = ("nominal", "marker_free", "yaw+15", "pre_contact", "pickup", "presentation",
         "pre_release", "complete", "recovery", "mixed0")


def read(path):
    return json.loads(path.read_bytes())


def raster(path, depth=False):
    with Image.open(path) as im:
        require(im.format == "PNG" and im.size == (WIDTH, HEIGHT), "Image size")
        data = np.asarray(im)
    if depth:
        require(data.dtype == np.uint16, "Expected optical depth in uint16 mm")
        return data.astype(np.int32)
    require(data.ndim == 2 and np.all((data == 0) | (data == 1)), "Expected binary mask")
    return data.astype(bool)


def stats(values):
    a = np.asarray([v for v in values if v is not None], float)
    if not a.size:
        return dict(n=0, median=None, p95=None)
    require(np.isfinite(a).all(), "Non-finite measurement")
    median, p95 = np.percentile(a, [50, 95])
    return dict(n=int(a.size), median=float(median), p95=float(p95))


def fraction(n, d):
    return n/d if d else None


def iou(a, b):
    return fraction(int((a & b).sum()), int((a | b).sum()))


def rotation_errors(truth, estimate, symmetry):
    relative = truth[:3, :3].T @ estimate[:3, :3]

    def angle(cosine):
        return float(np.degrees(np.arccos(np.clip(cosine, -1, 1))))

    raw = angle((np.trace(relative)-1)/2)
    if symmetry == "axial_z":
        return raw, angle(relative[2, 2])
    require(symmetry == "roll_x_180", "Unknown symmetry")
    return raw, min(raw, angle((np.trace(relative @ np.diag([1, -1, -1]))-1)/2))


def pose_errors(truth, estimate, asset):
    raw, sym = rotation_errors(truth, estimate, asset["symmetry"])
    errors = dict(translation_mm=float(np.linalg.norm(truth[:3, 3]-estimate[:3, 3])*1000),
                  raw_deg=raw, rotation_deg=sym)
    actual, predicted = (transform_points(t, asset["keypoints"]) for t in (truth, estimate))
    for key, expected in actual.items():
        delta = (np.array(predicted[key])-expected)*1000
        errors[key+"_mm"] = float(np.linalg.norm(delta))
        if key == "neck":
            errors["normal_mm"] = float(abs(delta @ truth[:3, 2]))
            errors["flip"] = bool(truth[:3, 0] @ estimate[:3, 0] < 0)
    return errors


def depth_errors(reference, predicted, mask):
    valid = mask & (predicted > 0) & (reference > 0)
    return abs(reference[valid]-predicted[valid]), int(mask.sum())


def evaluate_frame(root, pred, row, samples, assets):
    task, pair, asset_id = row["task"], row["pair"], row["asset"]
    gt = root / "private/ground_truth"
    truth, record = read(gt / (task+".json")), read(pred / (task+".json"))
    packet = VisionPacket(**read(root / f"public/packets/{task}.json"))
    require(record["asset_id"] == packet.asset_id == asset_id and truth["frame_id"] == "base_link"
            and record["quality"]["frame_id"] == "base_link"
            and record["quality"]["timestamp_s"] == packet.timestamp_s, "Prediction identity")
    q = record["quality"]
    PerceptionQuality(q["valid"], q["confidence"], q["status"], q["timestamp_s"],
                      q["occlusion_ratio"], tuple(q["ambiguity_flags"])).to_public_dict()
    require(("estimated_object" in record) == q["valid"] and
            ("estimated_fork" in record) == (q["valid"] and asset_id == "fork_v1"), "Pose validity")
    result = dict(row, valid=q["valid"], status=q["status"], confidence=q["confidence"])
    ref_masks, masks = [], []
    for side, eye in zip(("left", "right"), HEAD):
        a = raster(gt / f"{pair}_{eye}_{asset_id}.png")
        b = raster(pred / f"{task}_{eye}.png")
        ref_masks.append(a)
        masks.append(b)
        result["iou_"+side] = iou(a, b) if a.any() else None
        result["visible_"+side] = int(a.sum())
    result["detected"] = all((result["iou_"+s] or 0) >= .5 for s in ("left", "right"))
    reference = raster(gt / f"{pair}_{HEAD[0]}_mm.png", True)
    predicted = raster(pred / f"{task}_mm.png", True)
    for key, mask in (("full", ref_masks[0]), ("interior", interior(ref_masks[0]))):
        errors, denominator = depth_errors(reference, predicted, mask)
        samples[key].append(errors)
        result[key+"_depth_mm"] = stats(errors)
        result[key+"_pixels"] = denominator
        result[key+"_coverage"] = fraction(len(errors), denominator)
    target = rigid(truth["pose"])
    estimate = None
    if q["valid"]:
        pose = record["estimated_object"]
        require(pose["valid"] and pose["timestamp_s"] == packet.timestamp_s and pose["frame_id"] == "base_link"
                and np.isclose(np.linalg.norm(pose["quaternion_wxyz"]), 1.), "Bad pose")
        estimate = pose_matrix(pose)
        result.update(pose_errors(target, estimate, assets[asset_id]))
    result["visible_hand"] = truth["visible"]
    hand = {}
    for name, landmark in record["landmarks"].items():
        if landmark["valid"]:
            position = np.asarray(landmark["position_m"])
            require(position.shape == (3,) and np.isfinite(position).all(), "Bad landmark")
            hand[name] = position.tolist()
            if name in truth["visible"]:
                result[name+"_mm"] = float(np.linalg.norm(position-truth["landmarks"][name])*1000)
    result["correct"] = bool(result["detected"] and result["valid"] and
                             result["translation_mm"] <= 10 and result["rotation_deg"] <= 8)
    comparison = None
    if row["case"] in CASES and (row["index"] in (0, 4, 6) if row["phase"] in (
            "reset", "mixed", "occlusion") else row["index"] == 5):
        with Image.open(root / "public" / packet.robot_head_left) as im:
            rgb = im.copy()
        mesh = mesh_data(root / f"public/assets/{asset_id}/mesh.obj")
        args = (rgb, packet, mesh, assets[asset_id])
        label = f"{row['case']}   {asset_id}   {q['status']}   {q['confidence']:.2f}"
        comparison = (panel(*args, estimate, masks[0], predicted, hand, label),
                      panel(*args, target, ref_masks[0], reference, truth["landmarks"], "GT   "+row["case"]))
    return result, comparison


def panel(rgb, packet, mesh, asset, pose, mask, depth, hand, label):
    """RGB with cyan segmentation, wire CAD, functional points, axes and hand plus depth inset."""
    image = rgb.copy()
    overlay = Image.new("RGB", image.size, (0, 200, 210))
    image.paste(overlay, mask=Image.fromarray(mask.astype(np.uint8)*72))
    draw = ImageDraw.Draw(image)
    camera = np.linalg.inv(packet.T_base_from_left)

    def dots(uv, color):
        for x, y in uv:
            draw.ellipse((x-4, y-4, x+4, y+4), color, "black")

    if pose is not None:
        vertices, faces = mesh
        local = camera @ pose
        uv = project(vertices, local, packet.K)
        for face in faces:
            draw.polygon(uv[face].ravel().tolist(), outline="#ffd846")
        axes = project(np.vstack([np.zeros(3), .05*np.eye(3)]), local, packet.K)
        for p, color in zip(axes[1:], ("red", "lime", "blue")):
            draw.line([tuple(axes[0]), tuple(p)], color, 4)
        dots(project(np.array(list(asset["keypoints"].values())), local, packet.K), "white")
    if hand:
        dots(project(np.array(list(hand.values())), camera, packet.K), "#ff65ad")
    z = np.where(depth > 0, np.clip(255-depth/6, 1, 255), 0).astype(np.uint8)
    image.paste(Image.fromarray(z).resize((320, 240)), (0, HEIGHT-240))
    draw.rectangle((0, 0, WIDTH, 41), fill="#102030")
    draw.text((10, 7), label, fill="white", font_size=22)
    return image.resize((800, 600))


def overlays(output, panels, destination):
    decoded = 0
    for case in CASES:
        if case == "recovery":
            continue
        for asset in (("fork_v1", "cup_v1") if case == "mixed0" else ("fork_v1",)):
            keys = [case, "recovery"] if case == "complete" else [case]
            for i, kind in enumerate(("predicted", "gt")):
                composite = Image.new("RGB", (800*len(keys), 600))
                for col, k in enumerate(keys):
                    composite.paste(panels[k, asset][i], (col*800, 0))
                path = output.write(f"{destination}/{case}_{asset}_{kind}.png", png(np.array(composite)))
                with Image.open(path) as image:
                    image.load()
                    require(image.size == composite.size, "Overlay decode")
                decoded += 1
    return decoded


def aggregate(rows):
    keys = ("iou_left", "iou_right", "translation_mm", "raw_deg", "rotation_deg", "neck_mm",
            "handle_mid_mm", "receiver_grasp_mid_mm", "tine_tip_mm", "normal_mm", "palm_mm",
            "wrist_mm", "thumb_tip_mm", "index_tip_mm", "full_coverage", "interior_coverage")
    return dict(n=len(rows), valid=sum(r["valid"] for r in rows),
                **{k: stats(r.get(k) for r in rows) for k in keys})


def summarize(rows, samples, runtime):
    metrics = aggregate(rows)
    for key, arrays in samples.items():
        metrics[key+"_depth_mm"] = stats(np.concatenate(arrays))
    clear = [r for r in rows if r["visibility"] in ("clear", "recovery")]
    held = [r for r in rows if r["split"] == "held_out"]
    resets = [r for r in rows if r["phase"] == "reset"]
    pre = [r for r in rows if r["phase"] == "pre_contact"]
    recovery = [r for r in rows if r["visibility"] == "recovery"]
    palms = [r for r in rows if "palm" in r["visible_hand"]]
    metrics.update(
        held_out_hits=sum(r["detected"] for r in held),
        near_normal_mm=stats(r.get("normal_mm") for r in pre),
        near_rotation_deg=stats(r.get("rotation_deg") for r in pre),
        object_coverage=fraction(sum(r["valid"] for r in clear), len(clear)),
        hand_coverage=fraction(sum("palm_mm" in r for r in palms), len(palms)),
        reset_depth_coverage=fraction(sum(r["full_depth_mm"]["n"] for r in resets),
                                      sum(r["full_pixels"] for r in resets)),
        flips=sum(r.get("flip", False) for r in rows),
        false_valid=sum(r["valid"] for r in rows if r["visibility"] == "complete"),
        recovery_frames=next((i for i, r in enumerate(recovery, 1) if r["correct"]), None),
        cross_object_hits=sum(r["correct"] for r in rows if r["phase"] == "mixed"))
    timings = runtime["timings_ms"]
    metrics["component_ms"] = {
        key: stats(t.get(key) for t in timings)
        for key in ("stereo", "detection", "sam2", "foundationpose", "hand", "serialization")
    }
    for mode in ("tracking", "registration"):
        metrics[mode+"_ms"] = stats(t["total"] for t in timings if t["mode"] == mode)
    gates = {}

    def check(name, value, bound, minimum=False):
        gates[name] = value is not None and bool(value >= bound if minimum else value <= bound)

    for side in ("left", "right"):
        key = "iou_"+side
        check(key, metrics[key]["median"], .8, True)
        partial = stats(r[key] for r in rows if r["visibility"] == "partial")
        metrics["partial_"+key] = partial
        check("partial_"+key, partial["median"], .6, True)
    for key, lo, hi in (("full_depth_mm", 5, 15), ("translation_mm", 5, 10), ("rotation_deg", 3, 8),
                        ("neck_mm", 2, 4), ("handle_mid_mm", 5, 10), ("tine_tip_mm", 5, 10),
                        ("palm_mm", 10, 20), ("wrist_mm", 12, 25), ("thumb_tip_mm", 15, 30),
                        ("index_tip_mm", 15, 30), ("tracking_ms", 250, 500)):
        check(key+"_median", metrics[key]["median"], lo)
        check(key+"_p95", metrics[key]["p95"], hi)
    for key, bound in (("held_out_hits", 7), ("reset_depth_coverage", .6), ("hand_coverage", .85),
                       ("object_coverage", .90), ("cross_object_hits", 7)):
        check(key, metrics[key], bound, True)
    for key, bound in (("flips", 0), ("false_valid", 0), ("recovery_frames", 2)):
        check(key, metrics[key], bound)
    check("near_normal", metrics["near_normal_mm"]["median"], 1)
    check("near_orientation", metrics["near_rotation_deg"]["median"], 2)
    check("registration_p95", metrics["registration_ms"]["p95"], 5000)
    for key, bound in (("peak_gpu_gib", 24), ("peak_rss_gib", 24), ("min_free_gpu_gib", 4),
                       ("retries", 0), ("downloads", 0)):
        check(key, runtime[key], bound, key == "min_free_gpu_gib")
    gates["pre_contact_visible"] = len(pre) == 6 and all(r["valid"] for r in pre)
    gates["real_inference"] = runtime["backend"] == "gpu"
    return metrics, gates


def evaluate(dataset_dir, dry_run_smoke=False, summary_dir=None, anti_leak_verified=False):
    output = Budget(dataset_dir)
    root, pred = output.root, output.root / "predictions"
    tasks = verify_public(root / "public")
    rows = read(root / "private/capture_manifest.json")["rows"]
    require(len(rows) == 52 and len({r["pair"] for r in rows}) == 48 and
            tasks == [f"packets/{r['task']}.json" for r in rows], "Incomplete C2 batch")
    if dry_run_smoke:
        run(root / "public", root)
        output = Budget(root)
    destination = "diagnostics"
    if not dry_run_smoke and (pred / "gpu").is_dir():
        pred = pred / "gpu"
        destination = "diagnostics/gpu"
    if not (pred / "manifest.json").is_file():
        return dict(verdict="BLOCKED", reason="No finished prediction bundle")
    files = read(pred / "manifest.json")
    expected = {"runtime.json"} | {r["task"]+tail for r in rows
                                   for tail in (".json", "_mm.png", "_robot_head_left.png", "_robot_head_right.png")}
    require(set(files) == expected and all(sha256((pred / name).read_bytes()) == files[name]
                                           for name in expected), "Incomplete or corrupt predictions")
    runtime = read(pred / "runtime.json")
    require(runtime["input_sha256"] == sha256((root / "public/transfer_manifest.json").read_bytes())
            and [t["task"] for t in runtime["timings_ms"]] == [r["task"] for r in rows], "Wrong input batch")
    if dry_run_smoke:
        require(runtime["backend"] == "dry_run" and runtime["sequences"] == 25, "Wrong smoke backend")
    assets = {a: read(root / f"public/assets/{a}/asset.json") for a in ("fork_v1", "cup_v1")}
    samples, panels, scored = dict(full=[], interior=[]), {}, []
    for row in rows:
        result, comparison = evaluate_frame(root, pred, row, samples, assets)
        scored.append(result)
        if comparison:
            panels[row["case"], row["asset"]] = comparison
    metrics, gates = summarize(scored, samples, runtime)
    gates["anti_leak_verified"] = anti_leak_verified
    decoded = overlays(output, panels, destination)
    require(decoded == 20, "Incomplete overlay set")
    grouped = {k: {v: aggregate([r for r in scored if r[k] == v]) for v in sorted({r[k] for r in scored})}
               for k in ("asset", "phase", "visibility", "case", "split")}
    verdict = "PASS" if all(gates.values()) else "PARTIAL"
    if (not metrics["valid"] or runtime["downloads"] or runtime["retries"]
            or (runtime["backend"] == "gpu" and (metrics["flips"] or metrics["false_valid"]))):
        verdict = "FAIL"
    report = dict(metrics=metrics, gates=gates, rows=scored, groups=grouped, runtime=runtime,
                  verdict=verdict, failed_cases=[r["task"] for r in scored if
                  (r["valid"] if r["visibility"] == "complete" else not r["correct"])])
    output.json(destination+"/scores.json", report)
    summary = dict(backend=runtime["backend"], pairs=48, updates=len(scored),
                   sequences=runtime["sequences"], scored=len(scored), verdict=verdict,
                   overlay_cases=10, decoded=decoded, bytes=sum(output.used.values()),
                   bytes_by_category=output.used, gates_passed=sum(gates.values()), gates=len(gates))
    if dry_run_smoke:
        summary.update(smoke="PASS", acceptance_eligible=False)
        output.summary(summary_dir, "dry_run_eval_summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--summary-dir", type=Path)
    parser.add_argument("--dry-run-smoke", action="store_true")
    parser.add_argument("--anti-leak-verified", action="store_true", help="Only after independent anti-leak audit")
    args = parser.parse_args()
    try:
        result = evaluate(args.dataset_dir, args.dry_run_smoke, args.summary_dir, args.anti_leak_verified)
    except (ValueError, TypeError, KeyError, OSError) as error:
        print(json.dumps(dict(verdict="FAIL", error=type(error).__name__)))
        raise
    print(json.dumps(result))
    if result["verdict"] in ("BLOCKED", "FAIL"):
        raise SystemExit(1)
