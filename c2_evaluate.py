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
from perception import (Budget, MIB, VisionPacket, encode, interior, png, pose_matrix, regular, require, rigid,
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
    a = values if isinstance(values, np.ndarray) else np.asarray([v for v in values if v is not None], float)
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


def evaluate_frame(root, pred, row, samples, assets, backend):
    task, pair, asset_id = row["task"], row["pair"], row["asset"]
    gt = root / "private/ground_truth"
    truth, record = read(gt / (task+".json")), read(pred / (task+".json"))
    packet = VisionPacket(**read(root / f"public/packets/{task}.json"))
    require(packet.frame_index == row["index"] and packet.robot_head_left == f"frames/{pair}_{HEAD[0]}.png",
            "Mismatched task and ground truth")
    require(record["asset_id"] == packet.asset_id == asset_id and truth["frame_id"] == "base_link"
            and record["quality"]["frame_id"] == "base_link"
            and record["quality"]["timestamp_s"] == packet.timestamp_s, "Prediction identity")
    q = record["quality"]
    PerceptionQuality(q["valid"], q["confidence"], q["status"], q["timestamp_s"],
                      q["occlusion_ratio"], tuple(q["ambiguity_flags"])).to_public_dict()
    require(("estimated_object" in record) == q["valid"] and
            ("estimated_fork" in record) == (q["valid"] and asset_id == "fork_v1"), "Pose validity")
    result = dict(row, sequence=packet.sequence_id, valid=q["valid"], status=q["status"], confidence=q["confidence"])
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
    result["predicted_landmarks"] = sorted(hand)
    result["missing_visible_hand"] = sorted(set(truth["visible"]) - set(hand))
    result["correct"] = bool(result["detected"] and result["valid"] and
                             result["translation_mm"] <= 10 and result["rotation_deg"] <= 8)
    comparison = None
    if row["case"] in CASES and (row["index"] in (0, 4, 6) if row["phase"] in (
            "reset", "mixed", "occlusion") else row["index"] == 5):
        with Image.open(root / "public" / packet.robot_head_left) as im:
            rgb = im.copy()
        mesh = mesh_data(root / f"public/assets/{asset_id}/mesh.obj")
        args = (rgb, packet, mesh, assets[asset_id])
        label = f"{backend}   {row['case']}   {asset_id}   {q['status']}   {q['confidence']:.2f}"
        comparison = (panel(*args, estimate, masks[0], predicted, hand, label),
                      panel(*args, target, ref_masks[0], reference, truth["landmarks"], f"GT   {row['case']}   {asset_id}"))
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


def aggregate(rows):
    keys = ("iou_left", "iou_right", "translation_mm", "raw_deg", "rotation_deg", "neck_mm",
            "handle_mid_mm", "receiver_grasp_mid_mm", "tine_tip_mm", "normal_mm", "palm_mm",
            "wrist_mm", "thumb_tip_mm", "index_tip_mm", "full_coverage", "interior_coverage")
    return dict(n=len(rows), valid=sum(r["valid"] for r in rows),
                detected=sum(r["detected"] for r in rows), correct=sum(r["correct"] for r in rows),
                flips=sum(r.get("flip", False) for r in rows),
                **{k: stats(r.get(k) for r in rows) for k in keys})


def summarize(rows, samples, runtime):
    metrics = aggregate(rows)
    for key, arrays in samples.items():
        metrics[key+"_depth_mm"] = stats(np.concatenate(arrays))
    clear = [r for r in rows if r["visibility"] in ("clear", "recovery")]
    resets = [r for r in rows if r["phase"] == "reset"]
    held = [r for r in resets if r["split"] == "held_out"]
    mixed = [r for r in rows if r["phase"] == "mixed"]
    pre = [r for r in rows if r["phase"] == "pre_contact"]
    recovery = [r for r in rows if r["visibility"] == "recovery"]
    palms = [r for r in rows if "palm" in r["visible_hand"]]
    metrics.update(
        held_out_total=len(held), held_out_recall=fraction(sum(r["detected"] for r in held), len(held)),
        clear_total=len(clear), clear_valid=sum(r["valid"] for r in clear),
        visible_palms=len(palms), valid_palms=sum("palm_mm" in r for r in palms),
        visible_landmarks={name: sum(name in r["visible_hand"] for r in rows)
                           for name in ("palm", "wrist", "thumb_tip", "index_tip")},
        pre_contact_valid=sum(r["valid"] for r in pre),
        complete_total=sum(r["visibility"] == "complete" for r in rows),
        cross_object_total=len(mixed),
        cross_object_by_asset={a: dict(hits=sum(r["correct"] for r in mixed if r["asset"] == a),
                                       total=sum(r["asset"] == a for r in mixed))
                               for a in ("fork_v1", "cup_v1")},
        held_out_hits=sum(r["detected"] for r in held),
        near_normal_mm=stats(r.get("normal_mm") for r in pre),
        near_rotation_deg=stats(r.get("rotation_deg") for r in pre),
        object_coverage=fraction(sum(r["valid"] for r in clear), len(clear)),
        hand_coverage=fraction(sum("palm_mm" in r for r in palms), len(palms)),
        reset_depth_coverage=fraction(sum(r["full_depth_mm"]["n"] for r in resets),
                                      sum(r["full_pixels"] for r in resets)),
        false_valid=sum(r["valid"] for r in rows if r["visibility"] == "complete"),
        recovery_frames=next((i for i, r in enumerate(recovery, 1) if r["correct"]), None),
        cross_object_hits=sum(r["correct"] for r in mixed))
    valid = [r for r in rows if r["valid"] and "translation_mm" in r]
    confidence = [r["confidence"] for r in valid]
    error = [r["translation_mm"] for r in valid]
    metrics["confidence_translation_pearson"] = (
        float(np.corrcoef(confidence, error)[0, 1])
        if len(error) > 1 and np.ptp(confidence) and np.ptp(error) else None)
    metrics["confidence_bins"] = []
    for low, high in ((0, .25), (.25, .5), (.5, .75), (.75, 1)):
        subset = [r for r in rows if low <= r.get("confidence", 0)
                  and (high == 1 or r.get("confidence", 0) < high)]
        metrics["confidence_bins"].append(dict(low=low, high=high, n=len(subset),
                                              valid=sum(r["valid"] for r in subset),
                                              translation_mm=stats(r.get("translation_mm") for r in subset)))
    timings = runtime["timings_ms"]
    metrics["component_ms"] = {
        key: stats(t.get(key) for t in timings)
        for key in ("stereo", "dino", "sam2", "foundationpose", "hand", "serialization", "total")
    }
    for mode in ("tracking", "registration"):
        metrics[mode+"_ms"] = stats(t["total"] for t in timings if t["mode"] == mode)
    gates = {}
    metrics["thresholds"] = {}

    def check(name, value, bound, minimum=False):
        metrics["thresholds"][name] = dict(value=value, operator=">=" if minimum else "<=", limit=bound)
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


class EvaluationBudget(Budget):
    """Charge both returned bundles and GPU diagnostics to the original C2 limits."""
    def charge(self, path, n):
        category = {"predictions_gpu": "predictions", "predictions_sgbm_gpu": "predictions",
                    "diagnostics_gpu": "diagnostics"}.get(path.parts[0], path.parts[0])
        super().charge(Path(category, *path.parts[1:]), n)

    def publish(self, directory, name, data):
        directory = Path(os.path.abspath(directory))
        path = directory / name
        require(os.name != "nt" or path.drive.upper() == "D:", "Physical D: required")
        require(path.resolve() == path and path.is_relative_to(directory), "Unsafe output path")
        if path.is_relative_to(self.root):
            require(path.relative_to(self.root).parts[0] in ("diagnostics", "diagnostics_gpu"),
                    "Refusing to write into dataset inputs")
        # Only replace these fixed evaluator products. Keep other files charged and intact.
        previous = regular(path) if path.exists() or path.is_symlink() else 0
        counted = previous if path.is_relative_to(self.root) else 0
        self.charge(Path("diagnostics", name), len(data) - counted)
        self.reserve(len(data) + 65536)
        path.parent.mkdir(parents=True, exist_ok=True)
        regular(path.parent)
        path.write_bytes(data)
        return path


def overlays(output, directory, panels):
    """Each row shows the same capture across backends. Recovery follows blackout."""
    entries = []
    for case in CASES:
        if case == "recovery":
            continue
        for asset in (("fork_v1", "cup_v1") if case == "mixed0" else ("fork_v1",)):
            keys = [case, "recovery"] if case == "complete" else [case]
            entry = dict(case=case, asset=asset, frames=keys)
            for kind in ("predicted", "comparison"):
                columns = len(panels) + int(kind == "comparison")
                composite = Image.new("RGB", (800*columns, 600*len(keys)))
                for row, key in enumerate(keys):
                    pairs = [branch[key, asset] for branch in panels.values()]
                    images = [pair[0] for pair in pairs]
                    if kind == "comparison":
                        images.append(pairs[0][1])
                    for col, image in enumerate(images):
                        composite.paste(image, (col*800, row*600))
                name = f"overlays/{case}_{asset}_{kind}.png"
                path = output.publish(directory, name, png(np.asarray(composite)))
                with Image.open(path) as image:
                    image.load()
                    require(image.format == "PNG" and image.size == composite.size, "Overlay decode")
                entry[kind] = dict(path=name, size=composite.size, decoded=True,
                                   sha256=sha256(path.read_bytes()))
            entries.append(entry)
    require(len(entries) == 10, "Incomplete overlays")
    return dict(directory=str(directory), cases=entries, overlay_cases=len(entries),
                decoded=2*len(entries), predicted_columns=list(panels),
                comparison_columns=[*panels, "GT"])


def verdict(metrics, gates, runtime):
    # Preserve the C2a hard failures independently of the process exit status.
    if (not metrics["valid"] or runtime["downloads"] or runtime["retries"]
            or (runtime["backend"] == "gpu" and (metrics["flips"] or metrics["false_valid"]))):
        return "FAIL"
    return "PASS" if all(gates.values()) else "PARTIAL"


def validate_runtime(runtime, rows, digest, expected):
    timings = runtime["timings_ms"]
    require(runtime["input_sha256"] == digest and runtime["updates"] == len(rows)
            and runtime["sequences"] == 25
            and [t["task"] for t in timings] == [r["task"] for r in rows], "Wrong input batch")
    if expected:
        require(runtime["backend"] == "gpu" and runtime["stereo"] == expected, "Wrong GPU backend")
    if runtime["backend"] == "gpu":
        for t in timings:
            require(t["mode"] in ("registration", "tracking") and
                    all(np.isfinite(t[k]) and t[k] >= 0 for k in
                        ("stereo", "dino", "sam2", "foundationpose", "hand", "total", "serialization")),
                    "Invalid component timings")
        require(0 <= runtime["peak_allocated_gpu_gib"] <= runtime["peak_gpu_gib"], "Invalid GPU peaks")
    else:
        require(runtime["backend"] == "dry_run", "Unknown backend")


def score_backend(root, pred, rows, assets, expected, anti_leak_verified):
    files = read(pred / "manifest.json")
    required = {"runtime.json"} | {r["task"]+tail for r in rows
                                   for tail in (".json", "_mm.png", "_robot_head_left.png", "_robot_head_right.png")}
    require(set(files) == required and all(sha256((pred / name).read_bytes()) == files[name]
                                           for name in required), "Incomplete or corrupt predictions")
    runtime = read(pred / "runtime.json")
    validate_runtime(runtime, rows, sha256((root / "public/transfer_manifest.json").read_bytes()), expected)
    backend = runtime["stereo"] or runtime["backend"]
    samples, panels, scored = dict(full=[], interior=[]), {}, []
    for row, timing in zip(rows, runtime["timings_ms"]):
        result, comparison = evaluate_frame(root, pred, row, samples, assets, backend)
        if runtime["backend"] == "gpu":
            require(timing["status"] == result["status"] and timing["confidence"] == result["confidence"],
                    "Runtime and prediction disagree")
        scored.append(result)
        if comparison:
            panels[row["case"], row["asset"]] = comparison
    require(len({r["sequence"] for r in scored}) == 25, "Sequence count")
    metrics, gates = summarize(scored, samples, runtime)
    gates["anti_leak_verified"] = anti_leak_verified
    groups = {}
    for key in ("asset", "phase", "visibility", "case", "split", "reset"):
        buckets = {}
        for i, row in enumerate(scored):
            if key == "reset" and row["phase"] != "reset":
                continue
            value = row["case" if key == "reset" else key]
            buckets.setdefault(value, []).append(i)
        groups[key] = {}
        for value, indices in buckets.items():
            subset = [scored[i] for i in indices]
            group = aggregate(subset)
            group["tasks"] = [r["task"] for r in subset]
            for name, arrays in samples.items():
                group[name+"_depth_mm"] = stats(np.concatenate([arrays[i] for i in indices]))
            groups[key][value] = group
    failures = [r["task"] for r in scored if
                (r["valid"] if r["visibility"] == "complete" else not r["correct"])]
    report = dict(metrics=metrics, gates=gates, rows=scored, groups=groups, runtime=runtime,
                  verdict=verdict(metrics, gates, runtime), failed_cases=failures,
                  invalid_cases=[r["task"] for r in scored if not r["valid"]],
                  predictions_dir=str(pred), manifest_sha256=sha256((pred / "manifest.json").read_bytes()))
    return report, panels


def fmt(value):
    return "N/A" if value is None else f"{value:.5g}"


def markdown(reports, primary):
    lines = ["# C2 evaluation", "", f"Primary verdict **{reports[primary]['verdict']}** ({primary}).",
             "", "48 stereo pairs, 52 prompt updates, 25 sequences. Poses and hand points use base_link. "
             "Depth is absolute optical Z error on visible left-eye GT pixels with positive depths. "
             "Missing predictions stay in coverage counts. N/A means no measurement. "
             "Detection requires IoU >= 0.5 in both eyes. A correct task also requires a valid pose "
             "within 10 mm and 8 degrees after symmetry. Recovery counts from the first returning frame.",
             "", "Gates and hard failures follow the C2a evaluator. A missing statistic fails its gate. "
             "Independent anti-leak approval is required for PASS. GPU memory peaks are process "
             "high-water marks shared across sequential passes. Zero component times include skipped work.",
             "", "The overlay manifest lists predicted columns in evaluation order. Comparisons add GT "
             "on the right. Cyan shows masks, gold shows CAD, white shows keypoints and pink shows hands.",
             "", "## Backend comparison", "", "|Measure|" + "|".join(reports) + "|",
             "|---|" + "---|"*len(reports)]

    def compare(label, values):
        lines.append(f"|{label}|" + "|".join(map(str, values)) + "|")

    metrics = [report["metrics"] for report in reports.values()]
    compare("Verdict", [r["verdict"] for r in reports.values()])
    compare("Updates / sequences", [f"{r['runtime']['updates']} / {r['runtime']['sequences']}"
                                    for r in reports.values()])
    compare("Valid poses", [f"{m['valid']}/{m['n']}" for m in metrics])
    for label, key, total in (("Held-out detection", "held_out_hits", "held_out_total"),
                              ("Clear + recovery pose coverage", "clear_valid", "clear_total"),
                              ("Visible palm coverage", "valid_palms", "visible_palms"),
                              ("Complete occlusion false valid", "false_valid", "complete_total"),
                              ("Mixed tasks correct", "cross_object_hits", "cross_object_total")):
        compare(label, [f"{m[key]}/{m[total]}" for m in metrics])
    for asset in ("fork_v1", "cup_v1"):
        compare("Mixed "+asset, ["{hits}/{total}".format(**m["cross_object_by_asset"][asset]) for m in metrics])
    for name in ("wrist", "thumb_tip", "index_tip"):
        compare("Valid visible "+name, [f"{m[name+'_mm']['n']}/{m['visible_landmarks'][name]}" for m in metrics])
    compare("Pre-contact valid", [f"{m['pre_contact_valid']}/6" for m in metrics])
    for key in ("reset_depth_coverage", "flips", "recovery_frames",
                "confidence_translation_pearson"):
        compare(key, [fmt(m[key]) for m in metrics])
    for key in ("peak_allocated_gpu_gib", "peak_gpu_gib", "peak_rss_gib", "min_free_gpu_gib",
                "initialization_ms", "retries", "downloads"):
        compare("peak_reserved_gpu_gib" if key == "peak_gpu_gib" else key,
                [fmt(r["runtime"][key]) for r in reports.values()])
    for key, value in metrics[0].items():
        if isinstance(value, dict) and "median" in value:
            compare(key+" (median / P95, n)", [f"{fmt(m[key]['median'])} / {fmt(m[key]['p95'])}, {m[key]['n']}"
                                               for m in metrics])
    for key in metrics[0]["component_ms"]:
        values = [m["component_ms"][key] for m in metrics]
        compare(key+" ms (P50 / P95)", [f"{fmt(v['median'])} / {fmt(v['p95'])}" for v in values])
    lines.extend(["", "Tracking uses warm tracking updates. Registration includes unsuccessful attempts. "
                  "raw_deg is unadjusted. rotation_deg and near_rotation_deg use symmetry. "
                  "near_normal_mm is the absolute neck displacement along the true fork normal."])
    for backend, report in reports.items():
        m = report["metrics"]
        flips = [f"{r['case']} / {r['index']}" for r in report["rows"] if r.get("flip")]
        lines.extend(["", f"## {backend} / {report['verdict']}", "",
                      "Fork direction flips (hard failure) at " + ", ".join(flips) + "." if flips
                      else "No fork direction flips.", "",
                      f"Input `{report['predictions_dir']}`  ", f"Manifest SHA-256 `{report['manifest_sha256']}`",
                      "", "### Gates", "", "|Gate|Value|Required|Result|", "|---|---:|---|---|"])
        for name, passed in report["gates"].items():
            gate = m["thresholds"].get(name)
            actual = fmt(gate["value"]) if gate else str(passed)
            rule = f"{gate['operator']} {gate['limit']}" if gate else "True"
            lines.append(f"|{name}|{actual}|{rule}|{'PASS' if passed else 'FAIL'}|")
        lines.extend(["", "### Confidence and translation error", "",
                      "|Confidence|Tasks|Valid|Median mm|P95 mm|", "|---|---:|---:|---:|---:|"])
        for b in m["confidence_bins"]:
            interval = f"[{b['low']}, {b['high']}" + ("]" if b["high"] == 1 else ")")
            lines.append(f"|{interval}|{b['n']}|{b['valid']}|{fmt(b['translation_mm']['median'])}|"
                         f"{fmt(b['translation_mm']['p95'])}|")
        lines.extend(["", "### Subsets", "", "|Group|Subset|Valid|Correct|IoU L / R|Median mm|Median deg|",
                      "|---|---|---:|---:|---|---:|---:|"])
        for key in ("phase", "asset", "visibility", "reset"):
            for label, group in report["groups"][key].items():
                lines.append(f"|{key}|{label}|{group['valid']}/{group['n']}|{group['correct']}|"
                             f"{fmt(group['iou_left']['median'])} / {fmt(group['iou_right']['median'])}|"
                             f"{fmt(group['translation_mm']['median'])}|{fmt(group['rotation_deg']['median'])}|")
        lines.extend(["", "### All updates", "", "Missing visible landmarks and all individual pixel and "
                      "keypoint statistics are recorded by task in scores.json. Abstention is expected "
                      "during complete occlusion.", "",
                      "|Case / index|Asset|Task|Status|Outcome|Conf.|IoU L / R|mm|Raw / sym deg|Neck mm|Palm mm|",
                      "|---|---|---|---|---|---:|---|---:|---|---:|---:|"])
        for r in report["rows"]:
            outcome = "miss" if r["task"] in report["failed_cases"] else "ok"
            lines.append(f"|{r['case']} / {r['index']}|{r['asset']}|{r['task']}|{r['status']}|{outcome}|"
                         f"{fmt(r['confidence'])}|{fmt(r['iou_left'])} / {fmt(r['iou_right'])}|"
                         f"{fmt(r.get('translation_mm'))}|{fmt(r.get('raw_deg'))} / {fmt(r.get('rotation_deg'))}|"
                         f"{fmt(r.get('neck_mm'))}|{fmt(r.get('palm_mm'))}|")
    return ("\n".join(lines)+"\n").encode("utf-8")


def evaluate(dataset_dir, dry_run_smoke=False, summary_dir=None, anti_leak_verified=False,
             predictions_dir=None, sgbm_predictions_dir=None, out_dir=None):
    require(not dry_run_smoke or not (predictions_dir or sgbm_predictions_dir), "Smoke cannot score GPU inputs")
    require(not sgbm_predictions_dir or predictions_dir, "Reference requires primary")
    output = EvaluationBudget(dataset_dir)
    root = output.root
    tasks = verify_public(root / "public")
    rows = read(root / "private/capture_manifest.json")["rows"]
    require(len(rows) == 52 and len({r["pair"] for r in rows}) == 48 and
            tasks == [f"packets/{r['task']}.json" for r in rows], "Incomplete C2 batch")
    require(sum(r["phase"] == "reset" and r["split"] == "held_out" for r in rows) == 8
            and all(sum(r["phase"] == "mixed" and r["asset"] == a for r in rows) == 4
                    for a in ("fork_v1", "cup_v1")), "Wrong evaluation splits")
    for case in {r["case"] for r in rows if r["phase"] == "mixed"}:
        mixed = [r for r in rows if r["case"] == case]
        require(len(mixed) == 2 and {r["asset"] for r in mixed} == {"fork_v1", "cup_v1"}
                and mixed[0]["pair"] == mixed[1]["pair"], "Mixed prompts require identical images")
    if dry_run_smoke:
        run(root / "public", root)
        output = EvaluationBudget(root)
    pred = Path(predictions_dir) if predictions_dir else root / "predictions"
    destination = root / ("diagnostics_gpu" if predictions_dir else "diagnostics")
    if not (predictions_dir or dry_run_smoke) and (pred / "gpu").is_dir():
        pred, destination = pred / "gpu", destination / "gpu"
    destination = Path(os.path.abspath(out_dir or destination))
    inputs = [(pred, "foundation_stereo" if predictions_dir else None)]
    if sgbm_predictions_dir:
        inputs.append((Path(sgbm_predictions_dir), "stereo_sgbm"))
    assets = {a: read(root / f"public/assets/{a}/asset.json") for a in ("fork_v1", "cup_v1")}
    reports, panels = {}, {}
    for pred, expected in inputs:
        if not (pred / "manifest.json").is_file():
            return dict(verdict="BLOCKED", reason=f"No finished prediction bundle at {pred}")
        report, images = score_backend(root, pred, rows, assets, expected, anti_leak_verified)
        backend = report["runtime"]["stereo"] or report["runtime"]["backend"]
        reports[backend], panels[backend] = report, images
    primary = next(iter(reports))
    require(not dry_run_smoke or primary == "dry_run", "Wrong smoke backend")
    manifest = overlays(output, destination, panels)
    first = reports[primary]
    scores = (dict(primary=primary, reference="stereo_sgbm" if sgbm_predictions_dir else None,
                   verdict=first["verdict"], frame_id="base_link", backends=reports)
              if predictions_dir else first)
    for name, data in (("C2_EVALUATION.md", markdown(reports, primary)), ("scores.json", encode(scores)),
                       ("overlay_manifest.json", encode(manifest))):
        output.publish(destination, name, data)
        if summary_dir and predictions_dir:
            require(len(data) <= MIB, "Summary too large")
            output.publish(summary_dir, name, data)
    gates = first["gates"]
    summary = dict(backend=first["runtime"]["backend"], pairs=48, updates=len(rows), sequences=25,
                   scored=len(rows), verdict=first["verdict"], overlay_cases=10, decoded=manifest["decoded"],
                   bytes=sum(output.used.values()), bytes_by_category=output.used,
                   gates_passed=sum(gates.values()), gates=len(gates),
                   backends={k: dict(valid=v["metrics"]["valid"], verdict=v["verdict"]) for k, v in reports.items()})
    if dry_run_smoke:
        summary.update(smoke="PASS", acceptance_eligible=False)
        output.summary(summary_dir, "dry_run_eval_summary.json", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--predictions-dir", type=Path)
    parser.add_argument("--sgbm-predictions-dir", type=Path)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--summary-dir", type=Path)
    parser.add_argument("--dry-run-smoke", action="store_true")
    parser.add_argument("--anti-leak-verified", action="store_true", help="Only after independent anti-leak audit")
    result = evaluate(**vars(parser.parse_args()))
    print(json.dumps(result))
    # A completed scientific FAIL is still a successful scoring operation.
    if result["verdict"] == "BLOCKED":
        raise SystemExit(1)
