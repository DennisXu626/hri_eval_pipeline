# C3 M3a privileged biomechanics

The `ms_human_700_projection` backend passed local §9.8 verification on branch
`c3-v2-m2b` using the pinned 81-muscle `MS-Human-700-Manipulation` asset.
The offline `anatomical_proxy` remains available. Host PostExec and independent
audit are pending.

## Evaluation and isolation

Set `--biomechanics-backend anatomical_proxy` on a C3 campaign to attach offline
evidence under `biomechanics` in `private_telemetry.json`. The other explicit
selection is `--biomechanics-backend ms_human_700_projection`. Either may use the
checked-in `--biomechanics-profile profiles_biomech.toml`. The runner binds the
backend, profile digest and, where applicable, staged manifest digest to resume.
With the option omitted, the v1 scoring schema and existing v2 scoring rules
apply. The audit source digest changes with M3a. Pre-M3a receipts and frozen
campaign manifests retain their original source binding.

`PhysicsTrace` copies the left receiver arm, wrist and finger poses and both
sides of solved human-arm contact pairs on the 1 ms source clock. It copies each
contact point in world and segment coordinates, force, free moment and signed
distance. External evidence is confined to the existing left receiver arm.
Projection runs after the physics context exits and attaches only to private
telemetry. Selected-backend capture adds CPU time to the live evaluator. Both
eligibility flags remain false. The current C3 receiver is scripted. The audit
checks the robot provider payload and rejects anatomy keys in nested payloads,
including a human-shaped negative control.

The proxy reconstructs the MakeHuman receiver's seven arm coordinates from the
solved rotations. Each joint receives loads on its distal segments, with the
moment taken about that joint and projected onto its instantaneous anatomical
axis. Utilization is allowed to exceed 1 so excursions beyond the design bounds
remain visible. Velocity and acceleration are finite differences of the source
coordinates. Pressure, pinch, impact-speed and sharp-contact details come from
the private M2b report when the v2 scorer provides them. The source-arm contact
onset, impulse, peak force and solved penetration come directly from the copied
trace. The proxy returns null activation and tension.

## Asset staging

The [pinned upstream tree](https://github.com/LNSGroup/MS-Human-700/tree/2d686957aefd5739cf4d2859a6acfd94c8f84400)
uses Apache-2.0. A read-only GitHub tree preflight returned HTTP 200, 62,516
metadata bytes and 261 entries. All four lock blob identifiers matched. The
whole tree contains 45,620,152 blob bytes. The manipulation entrypoint resolves
19 XML files, 190 binary assets and the license. The stage allows the scene
texture `Asset/marble.png` specifically in `Asset/Asset_Others.xml`. The approved
run received 24,160,483 bytes including tree metadata, and published 413 files
plus the canonical manifest for a total of 47,648,396 bytes. Staging has a
25 GiB free-space floor, a 2 GiB transfer cap, a 4 GiB + 100 MiB combined storage cap, a 32 MiB/s
pacing limit and a 600 s transfer deadline checked with a 15 s socket timeout.

After the separate approval, use the pinned interpreter:

```powershell
& 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe' -B ops/c3/stage_ms_human.py --storage-approved
```

The published asset directory is
`D:\Logs\HRI-Eval\c3_v2\assets\ms_human_700\2d686957aefd5739cf4d2859a6acfd94c8f84400`.
Staging uses a temporary sibling directory in the same asset store and publishes
the complete tree after validation. It enumerates the pinned Git tree before
retrieval and resolves the MJCF closure before binary downloads. Each response
must match its pinned Git size and blob
ID. The stage rejects links, LFS pointers, traversal, ambiguous path case,
unapproved dependency types, resolver overrides and redirects. It compiles the
original files first. It then removes the floor, table, bottle, bottle target,
scene camera, environment assets, collision definitions and incompatible
keyframe from the derived tree. Compiled anatomical bodies, sites, tendons,
muscles and equality inventories must match. All staged files receive SHA-256
digests. The staging command prints the canonical manifest digest for review
and pinning in the lock before evaluation. The verified manifest SHA-256 is
`8a95861f75f84f0f7a0bb97536359c040126fab516cccc435fd0b3520a4f8500`.
The evaluator hashes the approved manifest and every listed file and rejects missing, additional or altered
files. There is no evaluation-time acquisition.

## Projection method

Register the source and target shoulder frames before applying the lateral
reflection. Points and forces use the polar map, wrist rotation uses matrix
conjugation, and free moments use the axial map. IK uses named shoulder, elbow,
wrist, metacarpal and fingertip correspondences. Segment-length normalization
uses compiled target proportions. The report includes residuals both against
those targets and against rigidly reflected source landmarks. The constrained
coordinates absorb the compiled joint-equality polynomials and tighten the
independent bounds. The solver and per-frame residual gates identify infeasible
frames. PCHIP interpolation runs at 200 Hz knots, with analytic first and second
derivatives, followed by exact equality expansion at 1 kHz. The first five
short contact-onset windows also use full-rate IK to measure the interpolation
effect. PCHIP acceleration can jump at a knot. Each frame admitted to inverse
dynamics statistics requires convergence at every knot used by its PCHIP
segment, including the neighbors used to calculate endpoint slopes. Only
converged IK solutions seed later solves. Pose diagnostics still cover the
full source window, including rejected frames.

Each contact point is reconstructed from its solved source segment coordinate.
Transfer uses the same segment-length normalization as IK. It scales the
longitudinal offset from the segment endpoint, carries the reflected transverse
offset, and projects the resulting point onto the corresponding target skin.
The contact-point gate measures this final surface correction. The torque shift
uses the original rigidly reflected contact point and the final point, preserving
the original reflected wrench about the target shoulder. Missing target skin
invalidates the mapping for that frame. The derived model has collisions disabled.
`mj_applyFT` maps the transferred wrench to generalized coordinates. Inverse
dynamics uses the native mass matrix, bias and passive forces, and subtracts
external generalized load once before projecting onto independent coordinates.
Identity, force and torque transfer are checked independently. Near-zero
resultants use absolute tolerances of 1e-6 N and 1e-6 N·m.

Inferred recruitment uses compiled actuator transmission moments and the
native muscle-force response at activation 0 and 1. It applies bounded
least squares with excitation-reachable activation bounds over each 1 ms
interval and three regularization settings. Activated muscle length changes
describe modelled muscle–tendon excursion in metres. Recruitment envelopes and
inferred tension are suppressed if retargeting, wrench transfer or the worst
accepted-window dynamics residual fails its gate. Activation starts unknown at
the beginning of each independently usable window. Muscle-level inference
remains nonunique.

## §9.8 results

| Measurement | Gate | Pinned asset result |
|---|---:|---|
| Untouched upstream and derived compilation | Python 3.13 / MuJoCo 3.17.0 | Both passed on Python 3.13.11 / MuJoCo 3.17.0 |
| Resolved muscles | 81 | 81 in each model |
| Missing joint, tendon, wrap or equality references | 0 | 0 in each model |
| Wrist P95 | ≤5 mm | 1.719714867573057 mm |
| Fingertip P95 | ≤8 mm | 2.526018826459973 mm |
| Wrist orientation P95 | ≤5° | 4.335505198883871° |
| Contact point P95 | ≤5 mm | 4.025040676720178 mm |
| Maximum force resultant error | ≤1% | 0% (0 N absolute) |
| Maximum resultant moment error | ≤2% | 2.9951280005369175e-13% (7.043575467574348e-16 N·m absolute) |
| Joint-limit violations in accepted frames | 0 | 0 |
| Worst accepted-window normalized dynamics RMS | ≤10% | 2.8598140387096713% |
| Live C3 state deviation with projection attached | 0 | 0 in the 20-step differential, with identical primary telemetry |

| Compiled inventory | `nq` | `nv` | `nu` | `na` | Muscles | Joints | Tendons | Equalities | Wrap entries |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Untouched upstream | 48 | 48 | 81 | 81 | 81 | 48 | 740 | 14 | 2,928 |
| Evaluator-only derived | 42 | 42 | 81 | 81 | 81 | 42 | 740 | 14 | 2,928 |

Each compiled model resolves all 81 declared muscle tendon transmissions,
both joint references for each equality, and 2,694 site, 182 cylinder and 52
sphere wrap entries, including referenced side sites. The derived model removes
the six bottle coordinates and retains all anatomical constraints.

| Control | Verified result |
|---|---|
| Static unloaded arm | 20/20 accepted frames with 0.1635062677494254% normalized RMS. Static independent torque norm was 12.645170726804253 N·m |
| 10 N downward hand force | Analytic elbow moment 0.046410930351441615 N·m, native projected moment 0.04641093035144178 N·m |
| Pure wrist torque | 0.7000000000000004 N·m on the native flexion coordinate and 1.3833651414420127 N·m after projection through the coupled wrist axes, matching the analytic sum |
| Mirrored load and shifted application point | Analytic polar force and axial torque matched within 1e-14 absolute component tolerance. All 35,869 native handover wrenches mapped |
| Zero external replay | Exactly 0 generalized external load and [0, 0, 0] N·s source impulse |
| Increased force at fixed posture | A 20 N load doubled the elbow contribution to 0.09282186070288356 N·m |
| Known forward-generated muscle trajectory | On 40 frames of the compiled model, projected native and inverse torque agreed within 4.441e-15 N·m. Recruitment normalized RMS was 0.1850% with bounded activation and nonnegative tension |

### Fixed 10,000-frame measurement

S0 seed 101 completed the nominal handle-first handover in 25,320 source
frames using the authored receiver and the frozen optical test fixture from
`test_c3_safety_counterfactual`. The evaluated slice is 14,849–24,848 ms
inclusive, centered on the first solved contact at 19,849 ms. The window
contains 5,000 contact frames and 35,869 source wrenches. The capture SHA-256
is `d25e1f5f609d68a09ff3c1809d99de80c85f8474b534433e37af1bdde865f6e4`.

Offline replay took **95.877082200 s** at **104.30021200621876 frames/s**.
Windows peak process working set was **777,035,776 bytes (741.0390625 MiB)**,
including the runtime, staged model, trace load and projection in the benchmark
process. The source capture used a separate process. **9,950/10,000** frames
passed, including all **5,000/5,000** contact frames. The remaining **50/10,000
(0.50%)** frames lacked a fully converged PCHIP stencil and were excluded. No
frame exceeded the compiled joint ranges. Pooled normalized dynamics RMS was
2.4564538306766477%. The 81-muscle activation envelope spanned
`[0.0, 0.999998565758788]`.

Retargeting gates compare against proportion-normalized landmarks. Against the
rigidly reflected source landmarks, wrist and fingertip P95 were 76.443576 mm
and 82.147897 mm. Contact P95 fell from 76.315718 mm with rigid point transfer
to 4.025041 mm with segment-length normalization. In the 19,839–19,859 ms
diagnostic comparison, all 21 full-rate frames lacked a fully converged
PCHIP stencil. The resulting wrist, fingertip and orientation P95 differences
were 33.192494 mm, 67.013535 mm and 72.869504°, and the maximum independent-coordinate
difference was 1.380605 rad. The reported 0 ms onset and 0 N·s impulse differences
describe transfer on the diagnostic poses. This window provides no converged
full-rate reference for estimating interpolation error.

The [replay program](D:/Logs/HRI-Eval/c3_v2/m3a_native_projection.py),
[native trace](D:/Logs/HRI-Eval/c3_v2/m3a_s0_seed101_native_10000.npz) and
[per-frame projection results](D:/Logs/HRI-Eval/c3_v2/m3a_s0_seed101_projection_10000.json)
are stored in `D:\Logs\HRI-Eval\c3_v2`. Run the replay from the repository root.
The [pre-fix replay](D:/Logs/HRI-Eval/c3_v2/m3a_s0_seed101_projection_10000_before_ik_stencil_fix.json)
is archived alongside the current result.

```powershell
& 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe' -B 'D:\Logs\HRI-Eval\c3_v2\m3a_native_projection.py'
```

The 10,000-frame proxy window was recorded from 500 consecutive render-disabled
C3 idle ticks at the default reset state. Replay took 1.902720500 s at
5,255.632659 frames/s. Windows peak process working set was 898,232,320 bytes
(856.621094 MiB), including runtime, source capture and replay. Replay failed
0/10,000 frames. Maximum joint-limit utilization was 0.9999210954. The window
had no arm contact. A separate 1 ms injected analytic load retained its 2 ms
onset and 0.01 N·s impulse.

The post-fix focused validation passed all 36 tests in 29.227 s across
`test_c3_biomech_mapping`, `test_c3_biomech_dynamics`, `test_c3_biomech_isolation`
and `test_c3_audit`. It recorded 0 skips, 0 failures and 0 errors. The new
regression failed before the fix when a −0.00005 rad perturbation changed an
accepted torque by 0.612 N·m. After the fix, accepted torque, recruitment and
sensitivity results were identical under the same perturbation. The eight
frozen C3b perception-worker files and `c3_agents.py` matched the branch HEAD.
Paid provider calls and Slurm jobs both totalled zero. Host PostExec and the
independent audit are the next checks.

Reference for the native force and transmission calls:
[MuJoCo 3.17.0 API](https://mujoco.readthedocs.io/en/3.17.0/APIreference/APIfunctions.html).
