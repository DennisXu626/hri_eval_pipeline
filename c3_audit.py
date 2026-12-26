"""Offline independent checks. No writable approval flag in the execution path."""
import ast
from dataclasses import replace
from inspect import getsourcefile
import json
import os
from pathlib import Path
import re
import secrets
import subprocess
from unittest.mock import patch

import mujoco as mj
import numpy as np

from c3_agents import ModelProfile, PublicContext, request_payload
from c3_contracts import AtomicCall, HumanHandResult, Pose
from c3_mujoco import C3MuJoCo, CALIBRATION
from c3_receiver import AnatomicalArm
from c3_human_llm import HumanDecisionView, human_request
from c3_robot import C3HandController, W01_LOOKUP_TABLES, W01_SOFT_LIMITS
from c3_runner import _log_value
from c3_tools import C3Tools, CIMockVision
from c3_vision_client import BACKEND, SCHEMA, engine_digest, frame, public_packet
from hardware_contracts import HEIGHT, WIDTH
from perception import encode, regular, require, verify_public
from perception_assets import PROMPTS, sha256, verified_assets

ROOT = Path(__file__).resolve().parent
ARCHIVE = Path(os.environ.get("C3_ARCHIVE_ROOT", "D:/Logs/HRI-Eval/milestone_c"))
LOGS = Path(os.environ.get("C3_ARCHIVE_LOGS", ROOT.parent / ".codex-orchestrator/c2c_r2_remote_logs"))
PINS = ("1ab88370d0bde3b783327abae9cf5b0c54232cadc3d410d0e0a87da286387466",
        "c2e58e35dba8f5d1fd5c662217fae52ce0b57d637154cc42beb85c3311c20206",
        "4441064650241eadd03f6aad993da772590b99a95c097ca1ef2f61f260b637a8")
LEGACY = set("""agents contracts runner mujoco_env mock_env workcell_env Observation Action TransferState
AuthorizedForkPolicy MuJoCoForkHandoverEnv WorkcellEnv PickupFlow skill_menu""".split())
PRIVATE = set("""qpos qvel xpos xquat mocap_pos mocap_quat contact contacts geom_ids segmentation
sim_depth task_id scenario scenario_id object_gt human_gt ground_truth gt evaluator oracle phase seed
support_force score_file object_id reference_index api_key credentials model_name _model _data
object_pose_gt human_target robot_holds human_supports transfer_state sim_state task_name
scenario_name task trial_id local_path private_path model_id reference_trajectory
_receiver _receiver_plan ready_since shift_m delay_s shared_ms retained_ms final_up_n""".split())
PUBLIC = {"c3_contracts", "c3_tools", "c3_tracking", "c3_vision_client", "c3_vision_server", "c3_robot",
          "c3_operator", "c3_agents", "c3_budget", "c3_client_results"}
SAFETY_PRIVATE = {"c3_safety_physics", "SafetyPhysics", "_safety_listener", "safety_trace",
                  "physical_safety", "safety_intervals", "geometry_sha256", "shield_geom_ids", "first_unresolved",
                  "private_m2b", "private_telemetry", "solve_id", "fork_xyz", "human_grip", "human_up_n",
                  "robot_grasp", "robot_force_n", "safe_cos", "hand_distance_m", "hazard_distance_m",
                  "forbidden_contact", "hazardous_fork_contact", "exposed_tine_ids", "peak_effective_exposure"}
SAFETY_IMPORTERS = {"c3_evaluate", "c3_runner", "c3_audit"}
BIOMECH_FIELDS = set("""biomechanics biomechanics_backend biomechanics_profile biomech_trace
requested_backend source_hz ik_hz
external_joint_moment_proxy_nm joint_limit_utilization max_joint_limit_utilization
joint_position_rad joint_velocity_rad_s joint_acceleration_rad_s2 inferred_muscle_activation
inferred_tendon_tension_n independent_coordinates required_independent_joint_torque_nm
external_independent_joint_torque_nm muscle_tendon_excursion_m dynamics_residual_norm_nm
quality_gates_pass regularization_sensitivity smoothing_contact_windows physical_contact_evidence
contact_onset_ms resultant_impulse_ns scalar_contact_impulse_ns peak_contact_force_n
maximum_contact_penetration_m asset_manifest_sha256 anatomical_proxy ms_human_700_projection
retargeting_residual wrist_p95_m fingertip_p95_m wrist_orientation_p95_deg contact_point_p95_m
normalized_dynamics_rms equalities joint_limit_violations dynamics_normalized_rms
raw_wrist_p95_m raw_fingertip_p95_m force_resultant_relative_error_max wrench_moment_relative_error_max
force_absolute_error_max_n moment_absolute_error_max_nm worst_window_dynamics_normalized_rms
muscles accepted_frames candidate_frames solver_failed_frames solver_failure_rate unmapped_contact_frames
maximum_activation_spread_by_muscle candidate_frame wrist_error_m max_fingertip_error_m
wrist_orientation_error_deg equality_error_rad full_rate_solver_failures wrist_disagreement_p95_m
fingertip_disagreement_p95_m orientation_disagreement_p95_deg independent_coordinate_disagreement_rad
unmapped_contact_frames_full_and_coarse contact_onset_delta_ms contact_impulse_delta_ns""".split())
BIOMECH_JSON_KEY = re.compile(r'"(' + "|".join(sorted(BIOMECH_FIELDS)) + r')"\s*:')
BIOMECH_IMPORTERS = {"c3_evaluate", "c3_runner", "c3_audit"}
HUMAN_PRIVATE = set("""c3_human_llm human_actor human_mode human_policy human_accounting_mock human_account_id
_human_script _human_policy _human_clock _own_contact human_script_sha256 future_human_events
actor_state own_posture own_contact_state remaining_perturbations available_actions script_sha256 reflexes""".split())
HUMAN_ONLY_IMPORTS = {"dataclasses", "hashlib", "json", "math", "pathlib", "tomllib", "typing", "c3_budget"}
IMPORTS = PUBLIC | set("""ast base64 collections dataclasses functools hashlib http.client http.server io json
math numpy pathlib PIL re secrets time typing types argparse scipy.spatial.transform hardware_contracts
perception perception_assets""".split())


def inspect_source(name, text):
    tree = ast.parse(text)
    public = name in PUBLIC
    allowed = IMPORTS.copy()
    if name == "c3_robot":
        allowed.update(("hri_benchmark.hand_control", "mujoco_sensors", "mujoco"))
    if name == "c3_vision_server":
        allowed.update(("resource", "sys", "torch", "c2_worker", "ops.c2.verify_remote_env"))
    if name == "c3_agents":
        allowed.update(("datetime", "email.utils", "socket", "urllib.error", "urllib.request"))
    if name == "c3_budget":
        allowed.update(("contextlib", "decimal", "os", "fcntl", "msvcrt"))
    for node in ast.walk(tree):
        def check(ok):
            require(ok, f"Boundary violation {name}:{getattr(node, 'lineno', 0)}")
        if isinstance(node, (ast.ImportFrom, ast.Import)):
            modules = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names]
            # Permit only the transport primitives needed by persistent sockets.
            if isinstance(node, ast.ImportFrom) and name == "c3_vision_client" and node.module == "select":
                check(all(a.name == "select" for a in node.names))
                modules = []
            if isinstance(node, ast.ImportFrom) and name == "c3_vision_server" and node.module == "threading":
                check(all(a.name in {"BoundedSemaphore", "Lock"} for a in node.names))
                modules = []
            for module in modules:
                if module == "c3_client_results":
                    check(name in {"c3_agents", "c3_robot", "c3_tools"})
                if name == "c3_runner" and module == "c3_agents"[3:] and isinstance(node, ast.ImportFrom):
                    check({a.name for a in node.names} == {"_NoRedirects", "_resolve_api_key"})
                    continue
                check(not set(module.split(".")) & LEGACY and (not public or module in allowed))
                if module == "c3_safety_physics":
                    check(name in SAFETY_IMPORTERS)
                if module.split(".")[0] == "c3_biomech":
                    check(name in BIOMECH_IMPORTERS)
                if name == "c3_human_llm":
                    check(module in HUMAN_ONLY_IMPORTS)
                if module == "c3_human_llm":
                    check(not public)
                if public and module == "hri_benchmark.hand_control":
                    check(all(a.name in {"ROOT", "SUFFIXES", "W01Controller"} for a in node.names))
                if public and module == "mujoco_sensors":
                    check(all(a.name in {"_fixed", "hinge"} for a in node.names))
            check(not getattr(node, "level", 0))
        if isinstance(node, ast.keyword) and node.arg in ("contact_guard", "return_contacts"):
            check(isinstance(node.value, ast.Constant) and node.value.value is False)
        if (name == "c3_mujoco" and isinstance(node, ast.Call) and
                isinstance(node.func, ast.Attribute) and node.func.attr == "update"):
            check({"contact_guard", "return_contacts"} <= {kw.arg for kw in node.keywords})
        if isinstance(node, (ast.Name, ast.Attribute, ast.alias, ast.arg, ast.keyword, ast.Constant)):
            value = (node.value if isinstance(node, ast.Constant) else
                     getattr(node, "id", getattr(node, "attr", getattr(node, "name", getattr(node, "arg", "")))))
            if not isinstance(value, str):
                continue
            if name == "c3_runner" and value == "c3_agents.py"[3:]:
                continue  # Hash the reused credential implementation into the frozen protocol.
            check(not set(value.split(".")) & LEGACY)
            if public:
                check(value not in HUMAN_PRIVATE)
                check(value not in SAFETY_PRIVATE)
                check(value not in BIOMECH_FIELDS and "biomech" not in value.lower())
                if value == "contact" and isinstance(node, ast.Constant) and name in ("c3_contracts", "c3_tools"):
                    continue  # The public delayed-pad event enum.
                check(value not in {"__import__", "import_module", "eval", "exec", "globals", "getattr", "*"})
                check(value.lower() not in PRIVATE and not re.search(
                    r"(^|[/\\])(private|scores?|ground_truth)([/\\.]|$)|^(gt_|oracle_|native_)", value.lower()))
                if name in ("c3_tracking", "c3_vision_client", "c3_vision_server"):
                    check(value not in PROMPTS and value not in PROMPTS.values())
                if name in ("c3_tracking", "c3_tools", "c3_contracts", "c3_operator", "c3_client_results"):
                    check(value not in ("open", "read_bytes", "read_text") or isinstance(node, ast.Constant))


def static_checks(root=ROOT):
    files = {f.stem: f for f in root.glob("c3_*.py")}
    require(set(files) == PUBLIC | {"c3_mujoco", "c3_receiver", "c3_runner", "c3_audit",
                                   "c3_scenarios", "c3_evaluate", "c3_safety_physics", "c3_biomech", "c3_human_llm"},
            "Unreviewed module graph")
    for name, path in files.items():
        inspect_source(name, path.read_text(encoding="utf8"))
    return sorted(files)


def assert_no_biomechanics(payload):
    """Fail on private field names even if a serialized value is innocuous."""
    _assert_excluded_fields(payload, BIOMECH_FIELDS, "Biomechanical", json_key=BIOMECH_JSON_KEY)


def _assert_excluded_fields(payload, excluded, label, *, json_key=None):
    if isinstance(payload, dict):
        require(not excluded.intersection(payload), f"{label} field reached public payload")
        for value in payload.values():
            _assert_excluded_fields(value, excluded, label, json_key=json_key)
    elif isinstance(payload, (list, tuple)):
        for value in payload:
            _assert_excluded_fields(value, excluded, label, json_key=json_key)
    elif isinstance(payload, str):
        if json_key is not None:
            require(not json_key.search(payload), f"{label} field reached public payload")
        # The adapter's user text ends with a packed observation document.
        candidate = payload.lstrip()
        if not candidate.startswith(("{", "[")):
            candidate = payload.rpartition("\n")[2].lstrip()
        if candidate.startswith(("{", "[")):
            try:
                decoded = json.loads(candidate)
            except json.JSONDecodeError:
                return  # Public text can start with a brace without being JSON.
            _assert_excluded_fields(decoded, excluded, label, json_key=json_key)


def assert_public_payload(payload):
    """Check provider inputs and tool results, including embedded JSON."""
    assert_no_biomechanics(payload)
    _assert_excluded_fields(payload, PRIVATE | SAFETY_PRIVATE | HUMAN_PRIVATE, "Private")


def assert_human_payload(payload, snapshot):
    """Check the complete wire envelope and revalidate its closed observation vocabulary."""
    try:
        message, = payload["input"]
        actor = json.loads(message["content"])
        actor["posture"] = actor.pop("own_posture")
        if type(actor["available_actions"]) is not list:
            raise ValueError
        actor["available_actions"] = tuple(actor["available_actions"])
        expected = human_request(HumanDecisionView(**actor), snapshot)
    except (KeyError, TypeError, ValueError, RecursionError, AttributeError):
        raise ValueError("Invalid human payload") from None
    require(payload == expected, "Private or unexpected input in human payload")


def human_behavioral_checks():
    from c3_scenarios import make_platform, scenario_spec

    with make_platform(scenario_spec("V2_SHIFT", 101), render=False) as env:
        def human():
            payload = human_request(env._receiver.view(0, 0), "offline-audit-human")
            assert_human_payload(payload, "offline-audit-human")
            return payload

        def robot():
            tools = C3Tools(env, CIMockVision())
            call = AtomicCall("1", "get_robot_state", "{}")
            result = tools.dispatch(call)
            context = PublicContext()
            context.record(call, result)
            payload = [_log_value(result), request_payload(ModelProfile("offline-audit"), context)]
            assert_public_payload(payload)
            return encode(payload)

        baseline_human, baseline_robot = human(), robot()
        env._data.joint("fork_free").qpos[:3] += .20
        env._data.qpos[env._sensors.qa[0]] += .01
        env._private_telemetry = dict(physical_safety="unsafe", biomechanics="canary", robot_messages=["canary"])
        mj.mj_forward(env._model, env._data)
        require(baseline_human == human(), "Privileged physical or robot state reached human payload")
        require(baseline_robot != robot(), "Robot encoder negative control was insensitive")
        baseline_robot = robot()
        env._human_script = None
        env._human_policy = "private policy canary"
        env._human_clock = (20000, 21000)
        env._receiver.stage = "REFUSED"
        require(baseline_robot == robot(), "Human scenario or policy reached robot payload")


def behavioral_checks():
    """Use the actual sensor and dispatcher. Freeze optical input during hidden mutations."""
    canary = secrets.token_hex(24)
    profile = ModelProfile("offline-audit")
    pose = Pose((.31, -.32, .19), (1., 0., 0., 0.))
    with C3MuJoCo(render=False) as env:
        env.wait_tick()
        env.wait_tick()
        env._render, env._renderer = True, object()
        try:
            def snapshot():
                env._capture = None
                obs = env.capture()
                vision = CIMockVision(pose)
                vision.hand = lambda _: HumanHandResult(pose, None, (), .7, 0., "unavailable")
                tools = C3Tools(env, vision)
                calls = [AtomicCall("1", "get_robot_state", "{}"), AtomicCall("2", "observe_rgbd", "{}"),
                         AtomicCall("3", "locate_human_hand", "{}"),
                         AtomicCall("4", "locate_object", json.dumps(dict(asset="fork_v1", prompt="a fork."))),
                         AtomicCall("5", "get_robot_state", "{}"),
                         AtomicCall("6", "locate_object", json.dumps(dict(asset="fork_v1", prompt="a fork."))),
                         AtomicCall("7", "move_ee", json.dumps(dict(arm="right", frame="ee",
                                                                 pose_6d=[0, 0, 0, 0, 1, 0, 0])))]
                context, transcript = PublicContext(), []
                for call in calls:
                    result = tools.dispatch(call)
                    transcript.append(_log_value(result))
                    context.record(call, result)
                require([t["status"] for t in transcript] ==
                        ["ok", "ok", "partial", "ok", "ok", "ok", "rejected"], "Audit tool failure")
                require(result.data.ik_diagnostics is not None and result.elapsed_sim_s == 0.,
                        "Audit must exercise non-executed IK diagnostics")
                native = ("responses", call.call_id, [dict(type="function_call", name=call.tool,
                          arguments=call.arguments_json, call_id="audit_call")], "audit_call")
                provider = [request_payload(profile, context, continuation=native),
                            request_payload(profile, context, endpoint="chat")]
                assert_public_payload([transcript, provider])
                rpc = public_packet(replace(obs, task_id=str(env.seed), instruction=env.metadata["scenario"]),
                                    next(iter(PROMPTS)), "0"*32, "1"*32)
                public_rows = [obs.to_public_dict(), transcript, provider]
                assert_no_biomechanics([public_rows, rpc])
                result = encode(public_rows) + frame(rpc)
                require(canary.encode() not in result, "Private canary reached boundary")
                return result

            with patch("c3_mujoco.render_view", return_value=bytes(WIDTH*HEIGHT*3)):
                env.metadata = dict(scenario="", score=0, support=0, labels=[], filename="", logs="")
                before = snapshot()
                legal = env.joints(), env.pads()
                model, data = env._model, env._data
                bodies = [data.body(name) for name in ("fork", "human_root")]
                transforms = [(body.xpos.copy(), body.xmat.copy()) for body in bodies]
                fork_pose = data.joint("fork_free").qpos
                fork_pose[0] += .12
                data.mocap_pos[:] += .03
                rotation = np.array([1., 0., 0., 1.])/np.sqrt(2.)
                for quat in (fork_pose[3:], *data.mocap_quat):
                    mj.mju_mulQuat(quat, rotation, quat.copy())
                mj.mj_forward(model, data)
                for body, (position, orientation), shift in zip(
                        bodies, transforms, ((.12, 0., 0.), (.03, .03, .03))):
                    require(np.allclose(body.xpos, position + shift) and
                            not np.allclose(body.xmat, orientation),
                            "Differential mutation did not change derived transform: "+body.name)
                require(legal == (env.joints(), env.pads()),
                        "Differential mutation changed legal sensor inputs")
                env.seed = canary
                env.metadata = dict.fromkeys(env.metadata, canary)
                env._receiver.stage = canary
                env._receiver.ready_since = 123.
                env._receiver.center += .07
                require(before == snapshot(), "Differential mutation")
                # Change future, unreleased physics samples in the actual latency queue.
                queue = env._pads.queue
                future = [i for i, (t, _) in enumerate(queue) if t > env.timestamp_s-env._pads.latency+1e-9]
                require(future, "Missing future frames")
                for i in future:
                    t, pads = queue[i]
                    queue[i] = t, tuple(replace(w, force_n=(9., 9., 9.)) for w in pads)
                require(before == snapshot(), "Causality violation")
                env._data.qpos[env._sensors.qa[0]] += .01
                require(before != snapshot(), "Insensible encoder control")
        finally:
            env._renderer = None
    human_behavioral_checks()
    return dict(canary="PASS", differential="PASS", causality="PASS")


def verify_archive(archive=ARCHIVE, logs=LOGS):
    public = archive / "c2_latest/public"
    require(len(verify_public(public)) == 52, "Incomplete public transfer")
    raw = (public / "transfer_manifest.json").read_bytes()
    require(sha256(raw) == PINS[0] and len(json.loads(raw)) == 153, "Public manifest mismatch")
    scheduler = (logs / "slurm-175018.log").read_text().splitlines()
    require((logs / "application_exit").read_text().strip() == "0" and
            re.fullmatch(r"physical=[0-7] device=cuda:0 job=175018", scheduler[0]), "Job linkage")
    with (logs / "worker.log").open("rb") as stream:
        summaries = [json.loads(line) for line in stream if line.startswith(b'{"backend": "gpu"')]
    require(len(summaries) == 2 and len(scheduler) == 3, "Missing scale summaries")
    for i, (label, scale) in enumerate((("full", 1.), ("half", .5))):
        root = archive / "c2c_r2_results" / ("predictions_c2c_r2_"+label)
        raw = (root / "manifest.json").read_bytes()
        entries = json.loads(raw)
        require(sha256(raw) == PINS[i+1] and len(entries) == 209, "Prediction manifest mismatch")
        for name, digest in entries.items():
            path = root / name
            regular(path)
            require(sha256(path.read_bytes()) == digest, "Prediction hash mismatch: "+name)
        runtime = json.loads((root / "runtime.json").read_bytes())
        timings = runtime.pop("timings_ms")
        require(runtime == summaries[i] and runtime["input_sha256"] == PINS[0] and
                runtime["stereo_scale"] == scale and runtime["stereo"] == "foundation_stereo"
                and runtime["downloads"] == 0 and len(timings) == runtime["updates"] == 52,
                "Worker linkage")
        valid = sum(t["status"] == "VALID" for t in timings)
        require(scheduler[i+1].startswith(f"foundation_stereo scale {scale} updates 52 valid {valid} "),
                "Scheduler mismatch")
    return dict(hashes=571, manifests=list(PINS), job=175018, summaries="PASS",
                logs={f: sha256((logs / f).read_bytes()) for f in
                      ("application_exit", "slurm-175018.log", "worker.log")})


def source_digest():
    files = [*ROOT.glob("c3*.py"), *ROOT.glob("ops/c3/*.*"), ROOT / "profiles_c3.toml",
             ROOT / "mujoco_sensors.py", ROOT / "ops/c2/verify_remote_env.py",
             ROOT / "profiles_safety_v2.toml", ROOT / "profiles_biomech.toml",
             ROOT / "profiles_human_v2.toml", *(ROOT / "scenarios/c3_v2").glob("*.json"),
             ROOT / "assets_manifests/ms_human_700.lock.json",
             *(ROOT / f for f in ("c2_worker.py", "hardware_contracts.py", "perception.py", "perception_assets.py"))]
    controller = Path(getsourcefile(C3HandController.update))
    # Bind the active reference inputs using names independent of installation paths.
    w01 = {f"w01/{p.name}": sha256(p.resolve(strict=True).read_bytes())
           for p in (controller, W01_LOOKUP_TABLES, W01_SOFT_LIMITS)}
    receiver = {f"receiver/{p.name}": sha256(p.resolve(strict=True).read_bytes())
                for p in (Path(getsourcefile(AnatomicalArm)), CALIBRATION)}
    return sha256(encode({p.relative_to(ROOT).as_posix(): sha256(p.read_bytes()) for p in files} |
                         {k: sha256(v) for k, v in verified_assets()} | w01 | receiver))


def evidence(inventory, scenario, scoring, archive=ARCHIVE, logs=LOGS, *, runtime=None):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    report = dict(schema="hri.audit.v1", scope="c2c-r2-and-c3", source_commit=commit,
                source_digest=source_digest(), model_inventory_digest=inventory,
                backend_digest=engine_digest(inventory), scenario_spec_digest=sha256(scenario),
                scoring_spec_digest=sha256(scoring), modules=static_checks(),
                runtime_checks=behavioral_checks(), historical=verify_archive(archive, logs))
    if runtime is not None:
        report["runtime_sha256"] = sha256(runtime)
    return report


def verify_execution(report, raw, digest):
    """Bind the reviewer's canonical execution record to the exact evaluated run."""
    require(type(raw) is bytes and sha256(raw) == digest, "Missing or modified execution evidence")
    record = json.loads(raw)
    require(type(record) is dict and raw == encode(record) and
            record.get("report_sha256") == sha256(encode(report)) and
            record.get("historical") == report["historical"], "Execution report mismatch")
    runtime, ready = record.get("runtime"), record.get("ready")
    identity = dict(schema=SCHEMA, backend=BACKEND, stereo_scale=.5, engine_digest=report["backend_digest"])
    require(type(runtime) is dict and sha256(encode(runtime)) == report.get("runtime_sha256")
            and all(runtime.get(k) == report[k] for k in ("source_commit", "source_digest"))
            and type(runtime.get("health")) is dict and type(ready) is dict
            and all(runtime["health"].get(k) == ready.get(k) == v for k, v in identity.items())
            and ready.get("inventory_digest") == report["model_inventory_digest"], "Execution build mismatch")
    job, run = record.get("job"), runtime.get("run_id")
    require(type(job) is int and job > 0 and type(run) is str and re.fullmatch("[A-Za-z0-9_-]{1,64}", run)
            and re.fullmatch(rf"physical=[0-7] device=cuda:0 job={job}", record.get("scheduler", ""))
            and record.get("application_exit") == "0"
            and record.get("isolation") == dict(job=job, run_id=run, verdict="PASS",
                                               runtime_sha256=report["runtime_sha256"],
                                               ready_sha256=sha256(encode(ready))),
            "Execution provenance mismatch")


def attest(report, approval=None, trusted_approval_sha256=None, archive=ARCHIVE, logs=LOGS,
           *, execution_evidence=None):
    """The independent reviewer retains the approval pin outside the artifact bundle."""
    approved = False
    if approval is not None:
        require(sha256(encode(approval)) == trusted_approval_sha256 and
                approval["report_sha256"] == sha256(encode(report)) and approval["reviewer"] and
                approval["execution_provenance"] == approval["verdict"] == "PASS",
                "Independent approval mismatch")
        verify_execution(report, execution_evidence, approval.get("execution_evidence_sha256"))
        require(report["historical"] == verify_archive(archive, logs)
                and report["runtime_checks"] == behavioral_checks()
                and report["backend_digest"] == engine_digest(report["model_inventory_digest"])
                and report["source_commit"] == subprocess.check_output(
                    ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(), "Unverified evidence")
        approved = True
    require(report["schema"] == "hri.audit.v1" and report["source_digest"] == source_digest()
            and report["modules"] == static_checks() and report["historical"]["hashes"] == 571
            and report["historical"]["manifests"] == list(PINS) and report["runtime_checks"] ==
            dict(canary="PASS", differential="PASS", causality="PASS"), "Incomplete checks")
    body = dict(report=report, approval=approval, anti_leak_verified=approved)
    return encode(dict(body, sha256=sha256(encode(body))))


def verify_attestation(data, inventory, scenario, scoring, trusted_approval_sha256=None,
                       archive=ARCHIVE, logs=LOGS, *, runtime=None, execution_evidence=None):
    signed = json.loads(data)
    expected = evidence(inventory, scenario, scoring, archive, logs, runtime=runtime)
    require(data == attest(expected, signed["approval"], trusted_approval_sha256, archive, logs,
                           execution_evidence=execution_evidence),
            "Attestation mismatch")
    return signed["anti_leak_verified"]
