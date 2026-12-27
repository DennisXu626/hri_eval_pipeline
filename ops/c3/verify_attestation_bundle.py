"""Verify a pulled same-node development bundle against the reviewed checkout."""

import argparse
import hashlib
import json
from math import isfinite
import os
from pathlib import Path
import re
import subprocess
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from c3_vision_client import BACKEND, SCHEMA, engine_digest, strict_json
from perception import encode, regular, require, sha256

INVENTORY = "31eef55e479bee8b5735be8eb67fd9b8a608bfb8319547eaef96b5d6d35b6613"
ENGINE = "864143b27708be71120ea2998166ea776f4453d9101626b34e51660fcc962059"
WORKER_RAW_SHA256 = "bbd86f2d935b984f4e0f4319fa74c747809d65bb7007d5b5e16b1edabe8410fa"
SCHEMA_VERSION = "hri.c3.same_node_execution.v2"
EXECUTION = Path("provenance/execution.json")
SCENE = "provenance/scene_linux.xml"
CALIBRATION = "provenance/calibration/execution.json"
NAMESPACES = ("user", "mnt", "pid", "ipc")
ISOLATION_FLAGS = ("client_hidden", "read_only_inputs", "private_proc", "ram_backed_worker",
                   "no_new_privs", "capabilities_dropped")
TRIALS = tuple(f"validation/trial{i:02d}.json" for i in range(10))
ARTIFACTS = {"worker/ready.json", "worker/application_exit", "worker/worker.log", SCENE, CALIBRATION,
             "provenance/source.sha256", "provenance/isolation.json", "validation/report.json",
             "validation/audit.json", "validation/consistency.json", "validation/latency.json",
             *TRIALS}
EXECUTION_FIELDS = {"schema", "run_id", "job", "hostname", "physical_gpu", "CUDA_VISIBLE_DEVICES",
                    "port", "source_commit", "source_digest", "inventory_digest", "engine_digest",
                    "worker_raw_sha256", "scene_sha256", "calibration_sha256", "isolation",
                    "PREFLIGHT_RC", "VALIDATE_RC", "EXIT", "artifacts_sha256",
                    "anti_leak_verified", "official_ranking_eligible"}


def digest_pin(raw):
    require(re.fullmatch(rb"[0-9a-f]{64}\n?", raw), "Expected one lowercase SHA-256 pin")
    return raw.rstrip(b"\n").decode("ascii")


def artifact_digest(path):
    regular(path)
    require(path.is_file(), f"Missing regular artifact {path.name}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def overlays(directory):
    return {p.name for p in directory.glob("*.jpg")
            if re.fullmatch(r"trial0[0-9]_call[0-9]{2,}\.jpg", p.name)}


def canonical(raw, name):
    value = strict_json(raw)
    require(encode(value) == raw, f"Noncanonical {name}")
    return value


def check_isolation(isolation):
    require(set(isolation) == {"host", "worker", "checks"} and
            set(isolation["checks"]) == set(ISOLATION_FLAGS) and
            all(isolation["checks"][flag] is True for flag in ISOLATION_FLAGS), "Isolation checks incomplete")
    host, worker = isolation["host"], isolation["worker"]
    require(set(host) == set(worker) == set(NAMESPACES), "Namespace evidence incomplete")
    for ns in NAMESPACES:
        pattern = rf"{ns}:\[[1-9][0-9]*\]"
        require(re.fullmatch(pattern, host[ns]) and re.fullmatch(pattern, worker[ns]) and
                host[ns] != worker[ns], f"Namespace not isolated: {ns}")


def read(path, limit=16 * 2**20):
    require(regular(path) <= limit and path.is_file(), f"Invalid artifact size or type: {path.name}")
    return path.read_bytes()


def bundle_execution(root, scene):
    raw = read(root/EXECUTION, 128 * 2**10)
    require(sha256(raw) == digest_pin(read(root/EXECUTION.with_suffix(".sha256"), 65)),
            "SHA-256 mismatch for execution.json")
    record = canonical(raw, "execution.json")
    require(set(record) == EXECUTION_FIELDS and record["schema"] == SCHEMA_VERSION, "Execution schema mismatch")
    require(record["hostname"] in ("lyg0318", "lyg0383") and
            type(record["job"]) is int and record["job"] > 0 and
            type(record["physical_gpu"]) is int and 0 <= record["physical_gpu"] <= 7 and
            re.fullmatch("[0-7]", record["CUDA_VISIBLE_DEVICES"]) and
            type(record["port"]) is int and 1024 <= record["port"] < 65536 and
            re.fullmatch("[A-Za-z0-9_-]{1,64}", record["run_id"]) and
            re.fullmatch("[0-9a-f]{40}", record["source_commit"]), "Invalid execution identity")
    require(all(type(record[key]) is int and record[key] == 0 for key in ("PREFLIGHT_RC", "VALIDATE_RC", "EXIT")),
            "Launcher did not complete successfully")
    require(record["anti_leak_verified"] is False and record["official_ranking_eligible"] is False,
            "Unexpected launcher eligibility")
    require(record["inventory_digest"] == INVENTORY and record["engine_digest"] == ENGINE == engine_digest(INVENTORY)
            and record["worker_raw_sha256"] == WORKER_RAW_SHA256, "Frozen inventory or engine mismatch")
    hashes = record["artifacts_sha256"]
    expected = ARTIFACTS | {f"validation/{name}" for name in overlays(root/"validation")}
    require(type(hashes) is dict and hashes.keys() == expected, "Incomplete or unexpected artifact manifest")
    for name in sorted(expected):
        path = scene if name == SCENE else root/name
        require(artifact_digest(path) == hashes[name], f"SHA-256 mismatch for {name}")
    # An override can supply a missing pull, but cannot mask a changed copy in the bundle.
    if scene != root/SCENE and ((root/SCENE).exists() or (root/SCENE).is_symlink()):
        require(artifact_digest(root/SCENE) == hashes[SCENE], "SHA-256 mismatch for bundled scene")
    require(record["scene_sha256"] == hashes[SCENE] and record["calibration_sha256"] == hashes[CALIBRATION] and
            record["source_digest"] == digest_pin(read(root/"provenance/source.sha256", 65)), "Input digest mismatch")
    require(read(root/"worker/application_exit", 16) == b"0\n", "Worker application exit mismatch")
    isolation = canonical(read(root/"provenance/isolation.json", 4096), "isolation.json")
    require(record["isolation"] == isolation, "Isolation record mismatch")
    check_isolation(isolation)
    return raw, record


def check_ready_runtime(ready, runtime, execution):
    identity = dict(engine_digest=ENGINE, schema=SCHEMA, backend=BACKEND, stereo_scale=.5)
    require(all(ready.get(k) == runtime["health"].get(k) == v for k, v in identity.items()) and
            ready["inventory_digest"] == INVENTORY and type(ready["port"]) is int and
            ready["port"] == execution["port"], "Worker readiness identity mismatch")
    require(all(runtime.get(k) == execution[k] for k in ("run_id", "source_commit", "source_digest")) and
            runtime.get("anti_leak_verified") is False and runtime.get("official_ranking_eligible", False) is False,
            "Runtime identity or eligibility mismatch")


def check_consistency(root, runtime):
    from c3_audit import ARCHIVE

    raw = read(root/"validation/consistency.json")
    try:
        rows = json.loads(raw)
    except ValueError as exc:
        raise ValueError("Invalid consistency.json") from exc
    # A byte-for-byte round trip also rejects duplicate keys at any depth.
    require(encode(rows) == raw, "Noncanonical consistency.json")

    # The audit has already verified the public packets and half-scale predictions.
    public = ARCHIVE/"c2_latest/public"
    half = ARCHIVE/"c2c_r2_results/predictions_c2c_r2_half"
    tasks = json.loads(read(public/"manifest.json"))["tasks"]
    indices = (*range(12), *range(44, 52))
    require(type(rows) is list and len(rows) == len(indices), "Expected 20 consistency rows")
    statuses = ("VALID", "NO_DETECTION", "AMBIGUOUS_IDENTITY", "INSUFFICIENT_DEPTH",
                "POSE_INCONSISTENT", "TRACK_LOST", "OCCLUDED")
    for index, row in zip(indices, rows, strict=True):
        packet = read(public/tasks[index])
        baseline = json.loads(read(half/Path(tasks[index]).name))
        expected = dict(asset=json.loads(packet)["asset_id"], packet=sha256(packet),
                        rgbd=baseline["quality"]["status"])
        replay = index in (0, 45)
        require(type(row) is dict and all(row.get(k) == v for k, v in expected.items()) and
                row.get("encoder_fk") in statuses and
                all(type(row.get(k)) is bool for k in ("palm", "wrist")) and
                (row.get("worker_replay") in statuses if replay else "worker_replay" not in row),
                f"Invalid consistency row for comparison {index}")
        valid = row["encoder_fk"] == "VALID"
        fields = set(expected) | {"encoder_fk", "palm", "wrist", "rpc"}
        if valid:
            require(type(row.get("flip")) is bool, f"Invalid consistency flip for comparison {index}")
            fields.update(("flip", "error"))
            if baseline.get("estimated_object"):
                fields.add("exclusion_delta")
        if replay:
            fields.add("worker_replay")
            if row["worker_replay"] == "VALID" and baseline.get("estimated_object"):
                fields.add("worker_delta")
        require(row.keys() == fields, f"Invalid consistency fields for comparison {index}")
        for key in fields & {"error", "exclusion_delta", "worker_delta"}:
            error = row[key]
            require(type(error) is dict and error.keys() == {"mm", "deg"} and
                    all(type(value) in (int, float) and isfinite(value) and value >= 0 for value in error.values()),
                    f"Invalid consistency {key} for comparison {index}")
        rpc = row["rpc"]
        require(type(rpc) is list and all(type(call) is dict for call in rpc) and
                [call.get("path") for call in rpc] == ["session/reset", "infer", "session/close"] and
                not any(call.get("failed", False) for call in rpc) and rpc[1].get("cache_only") is False and
                rpc[1].get("quality") == row["encoder_fk"], f"Invalid consistency RPC for comparison {index}")

    require(encode([row["rpc"] for row in rows]) == encode(runtime["comparison_rpc"]),
            "Comparison telemetry mismatch")
    checks = runtime["checks"]
    valid_count = sum(row["encoder_fk"] == "VALID" for row in rows)
    flips = sum(row.get("flip", False) for row in rows)
    replay_match = all(row["worker_replay"] == row["rgbd"] for row in rows if "worker_replay" in row)
    require(type(checks["valid_reset_and_mixed"]) is int and checks["valid_reset_and_mixed"] == valid_count and
            type(checks["direction_flips"]) is int and checks["direction_flips"] == flips and
            checks["worker_status_match"] is replay_match, "Comparison metrics mismatch")


def scientific_gates(root, runtime):
    import numpy as np

    from c3b_live_validate import nominal_successes, recovery_passed

    check_consistency(root, runtime)
    latency = canonical(read(root/"validation/latency.json"), "latency.json")
    require(latency == runtime["latency"], "Latency summary mismatch")
    seconds, statuses = latency["seconds"], latency["statuses"]
    require(len(seconds) == len(statuses) == 12 and
            all(type(value) in (float, int) and isfinite(value) and value >= 0 for value in seconds),
            "Expected 12 sparse latency measurements")
    p50, p95 = np.percentile(seconds, [50, 95])
    timestamps = {row["timestamp_s"] for row in latency["rpc"]
                  if row["path"] == "infer" and not row["cache_only"] and not row.get("failed", False)}
    stale = statuses.count("STALE")
    latency_pass = bool(p50 <= 5 and p95 <= 8 and stale == 0)
    require(latency["p50_s"] == p50 and latency["p95_s"] == p95 and latency["stale"] == stale and
            latency["passed"] is latency_pass, "Latency gate mismatch")

    trials = [canonical(read(root/name), Path(name).name)["summary"] for name in TRIALS]
    require(trials == runtime["trials"], "Trial summaries mismatch")
    anchors = sum(trial["anchor"] for trial in trials)
    handovers = nominal_successes(trials)
    false_propagations = sum(trial["false_propagation"] for trial in trials)
    propagated = [sample for trial in trials for sample in trial["propagated"]]
    stats = {k: np.percentile([s[k] for s in propagated], [50, 95]).tolist()
             for k in ("mm", "deg")} if propagated else None
    require(runtime["anchors"] == anchors and runtime["nominal_successes"] == handovers and
            runtime["propagation_p50_p95"] == stats and runtime["checks"]["false_propagations"] == false_propagations,
            "Scientific summary mismatch")
    propagation_pass = bool(stats and stats["mm"][0] <= 5 and stats["mm"][1] <= 5 and stats["deg"][1] <= 10)
    recorded = dict(anchors=anchors >= 9, handovers=handovers == 3, latency=latency_pass,
                    propagation=propagation_pass, recovery=recovery_passed(trials))
    require(all(runtime["checks"].get(k) is v for k, v in recorded.items()), "Scientific gate mismatch")
    gates = dict(recorded, latency=latency_pass and len(timestamps) == 12,
                 propagation=propagation_pass and false_propagations == 0)
    return dict(gates=gates, anchors=anchors, nominal_handovers=handovers, sparse_captures=len(timestamps),
                stale=stale, p50_s=float(p50), p95_s=float(p95), false_propagations=false_propagations,
                propagation_p50_p95=stats)


def verify_bundle(root, scene, pin, approved_path, reviewer_path):
    execution_raw, execution = bundle_execution(root, scene)
    ready = canonical(read(root/"worker/ready.json"), "ready.json")
    runtime_bytes = read(root/"validation/report.json")
    runtime = canonical(runtime_bytes, "report.json")
    check_ready_runtime(ready, runtime, execution)
    audit_bytes = read(root/"validation/audit.json")
    audit = canonical(audit_bytes, "audit.json")
    require(audit["report"]["schema"] == "hri.audit.v1" and audit["approval"] is None and
            audit["anti_leak_verified"] is False and audit.get("official_ranking_eligible", False) is False,
            "Expected unapproved Phase A development audit")

    # The frozen runtime derives scene defaults at import time. The pulled
    # calibration keeps its original basename under provenance/calibration.
    os.environ["C3_SCENE_XML"] = str(scene)
    import c3_mujoco
    c3_mujoco.CALIBRATION = root/CALIBRATION
    from c3_audit import SCENE as AUDIT_SCENE, CALIBRATION as AUDIT_CALIBRATION, verify_attestation
    from c3b_live_validate import SCORING

    require(AUDIT_SCENE == scene and AUDIT_CALIBRATION == root/CALIBRATION, "Use a fresh verifier process")
    scene_bytes = read(scene)
    scope = dict(runtime=runtime_bytes)
    require(verify_attestation(audit_bytes, INVENTORY, scene_bytes, SCORING, **scope) is False,
            "Unexpected development approval")
    # Runtime already agrees with execution. Bind both to the reconstructed audit.
    require(all(execution[k] == audit["report"][k] for k in ("source_commit", "source_digest")),
            "Audit source identity mismatch")
    science = scientific_gates(root, runtime)
    if pin is None:
        return False, science

    approved_bytes = read(approved_path)
    approved = canonical(approved_bytes, "approved attestation")
    reviewer_bytes = read(reviewer_path)
    reviewer = canonical(reviewer_bytes, "reviewer execution evidence")
    scheduler = f'physical={execution["physical_gpu"]} device=cuda:0 job={execution["job"]}'
    require(approved["report"] == audit["report"] and reviewer["bundle_execution_sha256"] == sha256(execution_raw) and
            reviewer["job"] == execution["job"] and reviewer["scheduler"] == scheduler and reviewer["ready"] == ready,
            "Reviewer evidence refers to a different run")
    require(verify_attestation(approved_bytes, INVENTORY, scene_bytes, SCORING,
                               trusted_approval_sha256=pin, execution_evidence=reviewer_bytes, **scope) is True,
            "Independent approval verification failed")
    return True, science


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle-dir", type=Path, required=True)
    parser.add_argument("--scene-xml", type=Path, help="Path to byte-identical execution XML")
    parser.add_argument("--trusted-approval-sha256")
    parser.add_argument("--approved-attestation", type=Path)
    parser.add_argument("--execution-evidence", type=Path)
    args = parser.parse_args(argv)
    external = (args.trusted_approval_sha256, args.approved_attestation, args.execution_evidence)
    if any(value is not None for value in external) and (
            not all(external) or not re.fullmatch("[0-9a-f]{64}", args.trusted_approval_sha256 or "")):
        parser.error("External verification requires all three approval arguments and a lowercase 64-hex trusted pin")
    try:
        root = args.bundle_dir.absolute()
        regular(root)
        require(root.is_dir(), "Bundle directory required")
        scene = args.scene_xml.absolute() if args.scene_xml is not None else root/SCENE
        approved, science = verify_bundle(root, scene, args.trusted_approval_sha256,
                                          args.approved_attestation, args.execution_evidence)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError,
            OverflowError, subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 1
    print("PASS: same-node development bundle verified")
    print("Scientific acceptance: " + ("PASS" if all(science["gates"].values()) else "FAIL"))
    print(encode(science).decode("ascii"), end="")
    if approved:
        print("anti_leak_verified=true (independently approved development execution)")
    else:
        print("anti_leak_verified=false (awaiting independent external reviewer approval pin)")
    print("official_ranking_eligible=false")
    return 0


if __name__ == "__main__":
    sys.exit(main())
