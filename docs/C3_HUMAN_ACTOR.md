# C3 v2 independent human actor

## Running locally

Use the frozen mode for matched comparative experiments. The scenario and seed select one immutable script and its SHA-256 before an episode. Each robot model in a matched block gets the same script. The manifest binds the posture catalog and profile, and the private telemetry records executed commands and causal reflexes separately.

```powershell
& 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe' -B c3_runner.py `
  --mode eval --backend ci_mock --models gpt-4o --seeds 101 `
  --scoring-version c3_v2 --human-mode frozen --scenarios V2_SHIFT `
  --output-dir outputs/m3b-frozen-offline
```

Live mode uses the independent provider adapter with an offline mock Responses transport. The mock checks the request path and exercises nominal accounting while making zero paid calls. Append `--resume` with the same arguments and sources to re-open completed evidence or finalize interrupted episodes.

```powershell
& 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe' -B c3_runner.py `
  --mode eval --backend ci_mock --models gpt-4o --seeds 101 `
  --scoring-version c3_v2 --human-mode live `
  --output-dir outputs/m3b-live-offline
```

The default `legacy` mode retains S0–S3 and the legacy v1 receiver. V2 has five scenarios and three seeds. Its initial clock uses the independently recorded C3b r11c trial01 insertion endpoint at 17.9 s as the timing anchor. The stationary, shifted and awkward schedules request closure at 18 s. The delay schedule adds 0.4, 1.2 or 2.0 s, and the withdrawal schedule retreats at 19 s. The trial ended at an offer loss, so this anchor establishes a nominal approach clock. Matched-run calibration and independent attestation are subsequent work. Both eligibility flags remain false.

## Observation and actuation

The human gets `tick`, `decision_index`, `simulation_time_ms`, `actor_state`, `own_posture`, `own_contact_state`, `available_actions` and `remaining_perturbations`. Scheduled decisions carry the fixed value `NONE` in `own_contact_state`. The host privately classifies solved contact on the actuated anatomy as `NONE`, `TOUCH`, `COMPRESSION` or `PAIN_TRIGGER` using peak normal-load thresholds of 0.05, 5 and 20 N. `PAIN_TRIGGER` drives the deterministic protective reflex. This interface carries no contact identity, direction, forces, robot observations, fork state, future script events, or evaluator or biomechanics data. Robot observations retain their ordinary hardware interface.

The receiver uses calibrated OPEN–GRIP fingers and one 0.8 s closure at its current wrist pose. A failed attempt does not trigger a retry. Optional squeeze and elevation are disabled in M3b. The posture graph permits one move away from READY, either a shift or awkward posture. Seven targets and two retreat primitives yield 17 paths. Pain releases the fingers and uses a fixed positive-X anatomical retreat when prevalidated. During an active shift or posture change it opens and brakes on that path. From shifted endpoints with no retreat edge inside the 80 mm envelope it unloads in place. The private log records reflex time and retreat ID or `UNLOAD`.

Offline catalog checks rerun the reference 41-waypoint IK, validate FK and joint bounds, and sample the PCHIP/quintic paths and calibrated finger corridor against registered self and fixture hulls. Clearance excludes the listed connected hulls that overlap by design at the shoulder, joints and thumb root. Derivative checks include headroom for reflex braking. The catalog is bound to the scene anatomy and fixture geometry. The checks use finite sampling and the registered scene, so they do not certify continuous clearance or arbitrary scene edits.

## Accounting and review

Each live episode uses distinct `<episode>-robot` and `<episode>-human` bindings in a single serialized ledger. The human adapter takes a write capability for its own episode. The mock uses the profile's simulated Terra tariff. The human limit is 4,096 input and 128 output tokens per decision, at most six decisions, 24,576 input and 768 output tokens per episode, and no retries. The human campaign ceiling is USD 0.11 by profile and remains subject to the aggregate cap. Live and replay checks share cumulative limits. Verified usage is retained when a primitive is rejected. Unresolved reservations block further submissions, and an interrupted episode with a recorded submission is finalized without resubmission.

Review `private_telemetry.json` for the script hash, commands, fallback codes and reflexes. `checkpoint.json` and `budget_ledger.jsonl` bind resume to the same configuration and role identities. `public_transcript.json` records only the robot-facing conversation and tool results. The independent static and differential audit is required before either ranking flag can change.
