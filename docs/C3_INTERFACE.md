# C3a atomic interface

## Layer 0

`hardware_contracts.HardwareObservation` is the frozen sensor packet. It contains calibrated head stereo (1280 × 960 RGB8 per eye, 50 mm baseline), 73 ordered position, velocity and actuator torque channels, and the ten ordered W01 pad wrenches. Pose and camera extrinsics use `base_link`, the anchored pelvis frame. Wrenches use local pad axes. The 180 Hz sampler applies 20 ms simulated latency on the 1 kHz physics grid. At reset the wrench list is empty and the sample time is null. Encoder FK supplies camera, wrist, palm and pad transforms. These simulation limits do not certify a physical robot.

The private MuJoCo platform reads the calibrated C1 scene. Both arms start at fixed neutral joint targets with open hands. The receiver stays in its scene mocap pose. Control uses a 20 ms grid. Stereo captures on demand at the current completed control tick and is cached by tick. The C1 40 ms stereo cadence is not emulated in C3a on-demand capture. Rendering, agent decisions and vision inference consume no simulation time.

## Layer 1

Call envelope fields are `call_id`, `tool`, and UTF-8 `arguments_json`. The canonical schemas come from `tool_schemas()`. Objects reject extra and duplicate keys. Arrays have fixed lengths. Numbers must be finite and exclude booleans. Distances and angles use metres and radians. Quaternions are unit `[w,x,y,z]`; the input norm tolerance is 0.001.

| Tool | Required arguments | Typed result data |
|---|---|---|
| `observe_rgbd` | `{}` | `frame_id`, `capture_s`, `left_rgb`, `right_rgb`, nullable `depth_mm` and `validity_mask`, `K`, `baseline_m`, `T_base_from_left`, nullable `depth_source` |
| `locate_object` | `prompt`, `asset`; registered pairs `a fork.` / `fork_v1` and `a cup.` / `cup_v1` | `asset_id`, `visual_valid`, nullable `pose` and `source`, `confidence`, nullable `age_s`, `symmetry`, `keypoints`, `quality`, nullable `propagated` |
| `locate_human_hand` | `{}` | Nullable `palm` and `wrist`, `landmarks`, `confidence`, nullable `age_s`, `orientation_quality` |
| `get_robot_state` | `{}` | `joints`, left/right `wrist_poses` and `palm_poses`, `pad_wrenches`, nullable `pad_sample_s` and `recent_wrench_summary`, `capabilities` |
| `move_ee` | `arm`, `pose_6d=[x,y,z,qw,qx,qy,qz]`, `frame` | Requested and achieved `Pose`, position and rotation residuals, duration, nullable stop code |
| `set_hand` | `arm`, `command` | Requested command, 22 achieved encoder angles, duration, nullable stop code |
| `wait_for_contact_or_release` | `arm`, `event`, `timeout_s` from 0.04 through 2.00 | Event, nullable event sample time, elapsed time, active pads, nullable wrench summary |
| `move_base` | `x`, `y`, `yaw`; relative to current base | `base_type`, `executed`, achieved `[x,y,yaw]` |

Arms are `left` and `right`. Frame `base_link` defines an absolute palm target. Frame `ee` composes the argument in the current palm frame. A returned pose has `frame_id`, `position_m` and `quaternion_wxyz`. Hand commands are `open`, `relaxed`, `pregrasp`, `pinch`, `tripod`, `power`, or explicit firmware-valid targets in the corresponding 22-channel slice of `hardware_contracts.HANDS`. Explicit out-of-bounds requests are rejected. During motion the W01 controller intersects the coupling bounds at proposed and measured joint positions.

The envelope is `{schema, call_id, status, timestamp_s, elapsed_sim_s, data, error}`. Schema is `hri.atomic.v1`. Status is one of `ok`, `partial`, `not_found`, `occluded`, `stale`, `timeout`, `rejected`, `unsupported`, `unavailable`, `budget_exhausted`. Errors contain a closed `code` and Boolean `recoverable`. Depth is left-aligned row-major little-endian uint16 millimetres with a separate row-major uint8 validity mask. RGB, depth and mask are binary attachments. Episode logs use attachment length and SHA-256. Cross-context trace verification requires byte-identical non-RGB fields and checks raw RGB separately with a maximum 3 RGB8 codes per channel and a mean absolute error of 0.001 codes. Missing estimates are null. Future FK propagation has its own source, anchor time and propagated time. It does not refresh the visual estimate.

Fixed G1 returns `unsupported / BASE_FIXED`, zero achieved displacement and `elapsed_sim_s=0`. Mobile capabilities are `differential` and `omnidirectional`. This milestone supplies no mobile adapter. A future differential adapter may realize lateral displacement by turn-drive-turn, subject to its limits.

## Execution and safety

Each invocation counts toward 32 calls. The default episode has 44 simulated seconds, 12 distinct vision capture ticks and a cooperative 12-minute wall deadline checked between agent turns. Each arm move caps at 4 simulated seconds. Hand and wait caps are 2 seconds. Waits round down to complete control ticks. Contact onset requires at least 0.20 N on a pad for 40 ms, and release requires previously active pads below the 0.10 N threshold for 60 ms. A wait monitors transitions in measured force. It never opens the hand or declares a handover.

Motion preflights Cartesian waypoints with robot-only IK, joint ranges, a base-frame workspace envelope and palm clearance. Actuator targets are rate-limited. Sustained actuator saturation and delayed pad saturation stop motion. Both native W01 contact guards are disabled. Opening remains possible to unload a saturated pad. No human support signal participates in release. A controller residual above 2 mm or 1.2° is reported as partial execution.

`ci_mock` supplies synthetic depth and optional test-fixture object estimates. `ci_sgbm` returns calibrated stereo with unavailable depth and pose. Both have `evaluation_allowed=false`. `c2c_gpu` is a reserved profile which cannot be instantiated by the C3a runner.

Level 1 dispatches one call per turn. A future isolated Level-2 worker can use the same closed JSON envelope, binary attachments and central budget path over RPC, with no model objects, file paths or native handles across the boundary. C3a does not execute submitted Python.

## V2 provider projection

`--scoring-version c3_v2` selects `hri.robot_context.v2` for the robot LLM. The default provider projection retains its v1 fields. The wire tool envelope and head capture contract remain `hri.atomic.v1`.

The v2 `get_robot_state` channel contains only `wrist_poses`, `palm_poses`, `pad_wrenches`, `pad_sample_s`, and `recent_wrench_summary`. FK and motion control continue to use the trusted encoder packet. Tool arguments and achieved motion stay available through action results. Stereo and visual estimates retain their capture time, source, age, and continuity checks. At startup the pad observation is empty until the first delayed sample arrives.

All four robot tiers use the same projection and tool descriptions. V2 requires a preflight receipt for that context schema. Live receipt validation binds the exact source and context digest before budget reservation. Provider failures record allowlisted categories in episode diagnostics, with HTTP and response status when available. Vision cleanup has a separate diagnostic field.

See the benchmark controls and evidence requirements in [C3 v2 protocol](C3_V2_PROTOCOL.md).
