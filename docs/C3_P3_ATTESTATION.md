# C3 Priority 3 Phase A runbook

Phase A runs the frozen GPU perception worker in a user, mount, PID and IPC namespace with a chroot. The private simulator and development evaluator run as the host-side client. A successful run provides evidence for independent review of this pair. The launcher retains development eligibility. A live v2 campaign has its own provider receipt and robot, human, evaluator and visualization boundary requirements.

## Stage and submit

1. From the reviewed checkout, compute `c3_audit.source_digest()` with the pinned interpreter and reviewed reference assets. Stage its lowercase digest in `CLIENT/source.sha256` and retain the pin and full client HEAD outside the server. The digest includes the new scripts under `ops/c3/`. Stage the reviewed bytes as-is, including existing CRLF files, and verify the staged file manifest against an independently retained copy. Keep the launcher in the staged client tree.
2. Use fresh sibling directories under `/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline/milestone_c3/`. The worker gets only the eight frozen files and the 52-task public bundle. The client gets the reviewed checkout and `.git`, the historical archives/logs, the rebased Linux scene and its original sibling `execution.json` calibration. Verify `shared_c2`, `shared_c3_client`, the immutable reference assets and the port before submission. The read-only source, worker, inventory and engine checks must pass before starting the worker.
3. Submit once from the selected node. Obtain separate resource/storage approval, a fresh Monica snapshot, the actual free space and approved limits before staging or submitting. This example uses Server4. Set `I` to its freshly approved physical GPU index.

```bash
set -euo pipefail
BASE=/mnt/ceph2/xkl/AutoDemo/runs/hri_eval_pipeline
RUN=p3_20261227_r1
WORKER="$BASE/milestone_c3/${RUN}_worker"
CLIENT="$BASE/milestone_c3/${RUN}_client"
INVENTORY=31eef55e479bee8b5735be8eb67fd9b8a608bfb8319547eaef96b5d6d35b6613
ENGINE=864143b27708be71120ea2998166ea776f4453d9101626b34e51660fcc962059
: "${I:?Set I to the fresh approved Monica physical Index}"
[[ "$I" =~ ^[0-7]$ && $(hostname -s) == lyg0318 ]]
[[ $(command -v sbatch) == /opt/slurm/bin/sbatch ]]
/opt/slurm/bin/sbatch --parsable --export=NONE --gres=gpu:"$I" \
  --cpus-per-task=4 --time=00:30:00 --no-requeue \
  --chdir="$CLIENT" --output="$CLIENT/slurm-%j.log" \
  "$CLIENT/ops/c3/run_same_node_v2.sh" \
  "$WORKER" "$CLIENT" 18763 "$I" "$RUN" "$INVENTORY" "$ENGINE"
```

For Server5, submit from `lyg0383` with that host's fresh index. Pair-Slurm pins the submit host automatically. Omit `--nodelist`, `-w`, `-p`, `--ntasks`, `salloc` and nested `srun`. The launcher requires 11 GiB free at startup and 10 GiB during the run. It retains the 368 MiB worker input, 320 MiB worker scratch, 992 MiB worker total, 500 MiB client output and 15 MiB piped log limits. These limits cover worker and client output directories. Check initial client staging and the separate Slurm log in the approved storage scope. The launcher caps readiness at 180 s and the monitored run at 1,740 s within the 30-minute allocation. Collect scheduler terminal state, job identity and resource release from Slurm.

## Pull and verify

Pull the following unchanged files to a fresh directory under `D:\Logs\HRI-Eval\milestone_c3\<run_id>\`. Compare the remote and local hashes before verification and retain the original checksums separately.

| Remote | Local relative path |
| --- | --- |
| `$WORKER/{ready.json,worker.log,application_exit}` | `worker/` |
| `$CLIENT/output/$RUN/{report.json,audit.json,consistency.json,latency.json,trial*.json,trial*.jpg}` | `validation/` |
| `$CLIENT/output/provenance/` | `provenance/` |
| Slurm log and independently retrieved accounting | `scheduler/` |
| Reviewed staging manifest and independent isolation observations | Reviewer records |

The launcher records canonical `execution.json` and `execution.sha256`. The record binds the worker outputs, validator outputs, scene, calibration, source pin and namespace observations through SHA-256. It captures the selected physical GPU and actual `CUDA_VISIBLE_DEVICES` separately. Host and worker namespace links must differ for user, mount, PID and IPC. The checked worker root uses read-only staged inputs and a RAM-backed writable layer. The worker's loopback service shares the node network namespace. Exclude credentials, scratch directories and environment dumps from the pull.

```powershell
$python = 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe'
$env:HTTP_PROXY = ''
$env:HTTPS_PROXY = ''
$env:ALL_PROXY = ''
& $python -B ops/c3/verify_attestation_bundle.py --bundle-dir 'D:\Logs\HRI-Eval\milestone_c3\p3_20261227_r1'
```

Use the exact source bytes and client HEAD plus the historical audit inputs and reference assets. The XML's embedded paths must resolve on the verifier host. Supply `--scene-xml` only for a byte-identical copy. Use the matching Linux environment if Windows cannot resolve the execution paths. The calibration copy is `provenance/calibration/execution.json`. The documented exit code of 0 means the development evidence verifies. The verifier separately prints a scientific verdict for anchors, handovers, sparse latency, propagation and recovery. A scientific FAIL stops progression to model evaluation.

## Independent approval

A matching checksum establishes byte integrity against the retained manifest. Authentication comes from an external reviewer who independently checks scheduler, mount, process, run and scientific evidence. The reviewer keeps the trusted pin outside the execution bundle and transmits it through an authenticated channel.

For Phase A reviewer verification, supply **all three** arguments in the same verifier invocation:

```text
--trusted-approval-sha256 <externally-supplied-64-hex>
--approved-attestation <reviewer-approved-attestation.json>
--execution-evidence <reviewer-execution-evidence.json>
```

The reviewer record uses the canonical contract in `c3_audit.verify_execution` and includes `bundle_execution_sha256` for the exact pulled `provenance/execution.json`. The original `validation/audit.json` and `validation/report.json` remain unapproved. Without external inputs the verifier reports `anti_leak_verified=false (awaiting independent external reviewer approval pin)`. Genuine external approval of the development execution leaves `official_ranking_eligible=false`. An official v2 campaign requires the separate live v2 protocol and its reviewer sign-off.
