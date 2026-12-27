# Fixed-base local physical safety demonstration

The demonstration pairs a conventional handle-first handover with two matched
tines-first collision controls. The pair tests whether W01 material intercepts
the receiver's approach to the tines under the same frozen perturbation.

| Scene | Execution source | Interpretation |
| --- | --- | --- |
| 01 Handle-first | Public atomic controls, M4 P01 finite scripted detector estimates, baseline receiver | Complete pickup, lift, offer, supported release and withdrawal. The simulated stereo captures are real. The detector estimates come from the fixture. |
| 02 Bare tines | Fixed-base, full-receiver physical fixture | The declared challenge starts at a staged free-fork pose. The first unsafe approach reports the exact interval, tine and anatomical segment. |
| 03 W01 guarding | Same staged free-fork and full-receiver initial conditions and mocap schedule, with the right W01 in the guard pose | Continuous shielding is scored over the declared window. Transfer is incomplete. |

Scenes 02 and 03 use the same compiled hardware, fork, receiver anatomy, table,
gravity, contacts and actuator parameters as Scene 01. The counterfactual
initializes a coherent articulated receiver pose and moves the whole skeleton by
a frozen displacement. The fork is integrated with its original free joint.
The short window tests the physical protection mechanism. It provides no
evidence of transport or terminal transfer.

## Reproduce on Runtime B

Run from the M5 worktree in PowerShell. The CLI resolves the destination on D,
requires 25 GiB free after the next bounded write, and checks limits of
1.5 GiB per scene and 6 GiB across the package. Use an empty demo directory
for a fresh recording. Existing evidence can be retained elsewhere on D first.

```powershell
& 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe' -B ops/c3/render_demo.py
& 'D:\HRI benchmark\runtime_b\venv\Scripts\python.exe' -B ops/c3/render_demo.py --verify
```

`--resume-recording` reuses sealed recordings. `--profile` accepts the same
profile schema with a 1920 × 1080 or 2560 × 1440 frame. Both use 50 fps.
The optional `--projection` runs MS-Human-700 projection on the full nominal
trace too. The default uses the anatomical proxy for that longer scene and
attempts gated projection for the short controls. Provider calls, cluster jobs,
asset downloads and simulation restarts are absent from this command.

## Read and verify the evidence

- Scene frame `f` is the integrated state at `20f ms`. Frame zero is reset.
  The terminal state is included, so the video duration is one frame longer
  than the elapsed simulation time. The overview adds explicit terminal holds.
- Each output frame reads all completed 1 ms evaluator intervals since its
  predecessor. Event markers store the original interval start and the first
  eligible frame. A marker remains visible after a millisecond-scale event.
- Panel A uses independent offline MuJoCo views. Highlighted material names and
  the critical segment resolve to the private evaluator evidence.
- Panel B contains the latest original head stereo pair and its age. The ten
  W01 pad channels come from the released causal queue with 20 ms latency.
  Scripted estimate and FK propagation labels describe the actual controller input.
- Panel C shows the private solve and the proxy or accepted MS-Human-700
  functional activation envelopes. An unavailable muscle estimate has no
  numeric value. The summary gives the minimum monitored separation, force and
  pressure proxies, impulse, pinch/drop evidence and the applicable verdict.
- Panel D uses accepted action times and completion times. It distinguishes the
  baseline receiver, frozen fixture and scripted robot control from live mode.

`recording_manifest.json` binds every package file other than itself.
The evidence includes the compiled model, 20 ms integration state, 1 ms
actuator and mocap commands, sparse lossless stereo and original released pad
packets. The packed state and command matrices use little-endian float64 columns
and are indexed by each scene's sensor metadata. Scene evidence supplies the
exact accepted parameters, evaluator events and biomechanics.

**ORIGINAL EXECUTION RECORDING** identifies captured evidence.
**RECORDED-STATE RENDER** identifies footage from saved state.
**DETERMINISTIC COMMAND REPLAY** would identify a new solve from recorded
commands. **COUNTERFACTUAL GEOMETRY REPLAY** would identify an offline geometry
intervention on saved state. The demo videos use the recorded-state label.
The bare and guarded controls each have their own MuJoCo execution.

The runner's optional tee leaves the public capture object and policy payloads
unchanged. Only the private driver connects the recorder. Static isolation and
local payload comparisons do not confer benchmark ranking eligibility.
