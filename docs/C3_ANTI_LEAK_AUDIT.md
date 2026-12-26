# C3b verification protocol

## Independent evidence

Run offline discovery from the repository with the pinned Windows interpreter and HTTP, HTTPS and ALL proxy variables cleared. Preserve the exact source tree and Git revision. The source digest includes uncommitted module bytes, assets, profile and launchers. Reissue evidence after any change.

* Inspect the import and symbol graph in `c3_audit.static_checks`. Only the private simulator can step physics. The robot calibration adapter reads fixed hinge and pad mounts. Its W01 updates must explicitly disable both native contact options. The operator receives a callable for the eight atomic tools. C3b development runs it in the evaluator process. A hostile agent requires separate process isolation before official scoring.
* Repeat the hidden object, human and metadata mutations with frozen optical buffers. Compare canonical hardware data, the actual inference body and hashed tool responses. Mutate unreleased pad frames, then change a legal encoder as a positive control. No paid provider participates.
* Recompute all 153 public and 209 + 209 prediction hashes, pin the three manifests, compare input digests, scales and worker summaries, and check job 175018 and its exit record. These logs alone cannot prove historical source identity or process isolation.
* The live evaluator emits canonical JSON in `audit.json`. Its SHA-256 covers the report, approval and decision. This checksum detects modification. Authentication requires an independent reviewer pin retained outside the bundle. Keep the original C2 verdict unchanged.
* The completed run binds its audit report to the exact bytes of `report.json`. Keep those bytes as `runtime`. The reviewer independently assembles `raw` using `perception.encode` with its final newline. Include the audit report's `report_sha256` and verified `historical` record, parsed `runtime` and `ready` from report.json and ready.json, integer Slurm `job`, the launcher's physical GPU line as `scheduler`, and stripped `application_exit` text. The independent `isolation` record must bind that job and run_id to runtime_sha256 and ready_sha256 with verdict PASS. See the synthetic record in `tests/test_c3_audit.py`. Review the underlying execution boundaries before issuing that verdict.
* The reviewer pins the canonical approval outside the bundle. It contains reviewer, report_sha256, execution_evidence_sha256 (SHA-256 of raw), execution_provenance and verdict. Both verdict fields must equal PASS. Call `attest(report, approval, external_pin, execution_evidence=raw)` and verify with `verify_attestation(data, inventory_digest, SCENE.read_bytes(), SCORING, external_pin, runtime=runtime, execution_evidence=raw)`. Only fresh verification returning True qualifies. Never take the pin from the report. Missing evidence blocks approval. Unverifiable historical execution requires a separately approved reproduction.

## Cluster Ops handoff

After independent code review and separate resource approval, verify a fresh Monica reading for lyg0318 or lyg0383, free VRAM, shard, hostname, Slurm path, mount, quota and trusted model configuration SHA-256. Use the physical Index in the one-shot command in serve.sh. The run root must be fresh and physically under the specified Ceph milestone_c3 tree. Upload only the following files with their relative paths and verify their hashes.

* c2_worker.py, perception.py, perception_assets.py, hardware_contracts.py, c3_contracts.py, c3_vision_server.py and c3_vision_client.py
* ops/c2/verify_remote_env.py, ops/c3/serve.sh and the exact C2 public directory as public/

Use the job's ready.json to check timing, memory and identity. Retrieve the short-lived token through the approved SSH channel into process-local C3_VISION_TOKEN without printing it. Never copy the token into evidence. Keep tunnel.ps1 in the foreground with the same node and remote port. Stop if forwarding fails. No automatic resubmission.

```powershell
$python = 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe'
.\ops\c3\tunnel.ps1 -Node lyg0318 -RemotePort 18763
# Separate shell with C3_VISION_TOKEN and independently pinned inventory digest
.\ops\c3\preflight.ps1 -InventoryDigest $inventory
& $python -B c3b_live_validate.py --inventory-digest $inventory --run-id $run
```

The runner compares two original RGB-D warm-ups and 20 reset/mixed encoder-FK requests to archived half-scale outputs. The C1 reset encoder SHA-256 matches the C2 frozen fixture hash. Never infer replay encoders from filenames. Check 12 distinct 200 ms captures, zero stale responses, P50 ≤5 s and P95 ≤8 s. Review every abstention and direction flip.

Review ten grasp probes including three nominal transport attempts. Check ≥9 anchors, FK median ≤5 mm, P95 ≤10 mm and ≤10°, no false propagation, visual recovery and three supported handovers. Missing samples cannot pass. Read the green reference and magenta estimate overlays only in the evaluator. The C3a receiver remains stationary. Record missing support honestly.

The provisional side-pinch trace sampled thumb and index transverse force below 1 N and torque below 0.013 Nm at 400 ms intervals around lift. Development guards use 3 N, 0.04 Nm, a 0.35 load-share shift, a 0.20 rad encoder step and 14 mm pad-center proximity to CAD. Confidence decays with age. These limits require live validation. Stop before model evaluation if a scientific gate fails.

## V2 execution evidence

`c3_audit.DOMAINS` classifies every C3 module. Public robot code and the human policy can each reach their permitted accounting adapter. The private runner wires the domains together. The evaluator reads private physics and exposes no live policy feedback. The visualization domain is reserved for an independently reviewed, one-way renderer.

Request `evidence(..., scoring_version="c3_v2", runtime=runtime_bytes, provider_receipt=receipt_bytes)` for the v2 report. The v2 manifest binds both robot schemas, the human schema, frozen schedules and postures, the safety configuration, the compiled collision inventory, the biomechanics mapping and asset lock, the pinned inventory and vision engine, and the exact provider receipt bytes. The external execution record and approval continue to bind the exact runtime bytes and scheduler identity.

The independent reviewer checks that the runtime carries the identical v2 protocol, identifies a live campaign, and has documented robot and human process isolation, evaluator read-only access and one-way visualization. The external approval must pin the canonical execution record. Offline or mock evidence has both eligibility flags false. Campaign code cannot set either flag to true.

For local verification, run the v2 isolation, attestation and resume tests with the pinned interpreter. These exercise the real public serializers, the human clock and anatomical targets, future tactile frames, all five trust domains, and tampered evidence. The external archive and actual isolated execution still require independent verification. See [C3 v2 protocol](C3_V2_PROTOCOL.md).
