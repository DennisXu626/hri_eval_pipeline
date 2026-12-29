"""Run the fixed-base C3 benchmark, quote a matrix, or probe provider capabilities."""

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from hashlib import sha256
import json
import os
import re
import shutil
from pathlib import Path
from time import monotonic
import tomllib
from urllib.parse import urlsplit

from c3_agents import (ROBOT_CONTEXT_V2, ModelProfile, OpenAIC3Agent, OpenAITransport, ProviderCircuit,
                       ProviderFailure, ScriptedC3Agent, packed, probe_contexts)
from c3_budget import BudgetLedger, BudgetStop, HARD_CAP, MICRO, Price, RoleLimit, exclusive, quote, usd_to_micro
from c3_contracts import AtomicCall, AtomicResult, tool_schemas
from c3_evaluate import (PROGRESS_FIELDS, PhysicsTrace, manipulation_progress, physical_safety_diagnostics,
                         score_episode, write_json)
from c3_human_llm import MODES, PROFILE as HUMAN_PROFILE, HumanAction, LiveHumanPolicy, MockHumanTransport, human_profile
from c3_receiver import POSTURES
from c3_scenarios import (BaselineReceiverHook, HUMAN_SCRIPTS, SCENARIOS, SEEDS, V2_SCENARIOS,
                          frozen_human_script, make_platform, require_head_stereo, scenario_spec)
from c3_mujoco import C3MuJoCo, CALIBRATION, SCENE
from c3_tools import CIMockVision, CISGBMVision, C3Tools
from c3_vision_client import PerceptionInfraFailure, VisionClient, engine_digest

WALL_LIMIT_S = 12 * 60
PROFILES = Path(__file__).with_name("profiles_c3.toml")


def _log_value(value):
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha256": sha256(value).hexdigest()}
    if is_dataclass(value):
        return {item.name: _log_value(getattr(value, item.name)) for item in fields(value)}
    if isinstance(value, tuple):
        return [_log_value(item) for item in value]
    return value


@contextmanager
def capture_demo(platform, storage, scene_name, *, live=False):
    """Tee detached evidence from the private driver. Preserve both tool return paths."""
    import mujoco as mj
    import numpy as np
    from c3_demo_render import FRAME_MS, Recording, STATE

    model, data = platform._model, platform._data
    sample, capture = platform._physics_listener, platform.capture
    cursor = -1.
    failure = None

    def state_vector():
        state = np.empty(mj.mj_stateSize(model, STATE))
        mj.mj_getState(model, data, state, STATE)
        return state

    recording = Recording(storage, scene_name, state_vector(), model.nu + 7 * model.nmocap)

    def record_step(data):
        nonlocal cursor
        ms = round(data.time * 1000)
        if abs(data.time * 1000 - ms) > 1e-6:
            raise ValueError("Demo capture requires an exact 1 ms simulation clock")
        recording.step(ms - 1, np.concatenate((data.ctrl, data.mocap_pos.ravel(), data.mocap_quat.ravel())))
        if ms % FRAME_MS == 0:
            recording.tick(ms, state_vector())
            # Read the actual latency queue at the completed time. Do not
            # resample contacts or replace the platform's own packet.
            released = tuple(w for t, w in platform._pads.queue
                             if cursor < t and t + platform._pads.latency <= ms / 1000 + 1e-10)
            recording.released(released)
            if released:
                cursor = released[-1][0].timestamp_s

    def observe_step(model, data):
        nonlocal failure
        if sample is not None:
            sample(model, data)
        if failure is None:
            try:
                record_step(data)
            except (OSError, RuntimeError, ValueError) as error:
                failure = error

    def observe_stereo():
        nonlocal failure
        observation = capture()
        if observation is not None and failure is None:
            try:
                recording.capture(observation, circulation="live controller" if live else "scripted controller")
            except (OSError, RuntimeError, ValueError) as error:
                failure = error
        return observation

    platform._physics_listener = observe_step
    platform.capture = observe_stereo
    complete = False
    try:
        yield
        complete = not platform._fault
    finally:
        platform._physics_listener, platform.capture = sample, capture
        recording.finish(complete=complete and failure is None)
    if failure is not None:
        raise RuntimeError("Private demo recording stopped and was marked incomplete") from failure


@dataclass(frozen=True, slots=True)
class EpisodeLog:
    backend: str
    evaluation_allowed: bool
    seed: int
    turns: tuple[tuple[dict, dict], ...]
    stop: str
    elapsed_sim_s: float

    def to_json(self):
        return json.dumps(_log_value(self), sort_keys=True, allow_nan=False, separators=(",", ":"))


class SyntheticC3Agent:
    """Fixed offline integration sequence. It has no simulator or actuator access."""

    def decide(self, turn, previous):
        steps = (
            ("get_robot_state", {}),
            ("observe_rgbd", {}),
            ("locate_object", {"asset": "fork_v1", "prompt": "a fork."}),
            ("locate_human_hand", {}),
            ("move_base", {"x": .1, "y": 0., "yaw": 0.}),
            ("set_hand", {"arm": "right", "command": "relaxed"}),
            ("wait_for_contact_or_release", {"arm": "right", "event": "timeout", "timeout_s": .10}),
            ("get_robot_state", {}),
        )
        if turn == len(steps):
            return None
        tool, args = steps[turn]
        return AtomicCall(str(turn + 1), tool, json.dumps(args, separators=(",", ":")))


def run_episode(tools, agent, *, seed=0, wall_limit_s=WALL_LIMIT_S):
    if not 0 < wall_limit_s <= WALL_LIMIT_S:
        raise ValueError("Invalid wall limit")
    deadline = monotonic() + wall_limit_s
    turns = []
    previous = None
    stop = "tool_budget"
    for turn in range(tools.tool_limit):
        if tools.platform.ticks >= tools.sim_tick_limit:
            stop = "clock_budget"
            break
        if monotonic() >= deadline:
            stop = "wall_budget"
            break
        call = agent.decide(turn, previous)
        if monotonic() >= deadline:
            stop = "wall_budget"
            break
        if call is None:
            stop = "agent_done"
            break
        result = tools.dispatch(call)
        try:
            call_log = {"tool": call.tool, "arguments": call.arguments()} if type(call) is AtomicCall else {}
        except ValueError:
            call_log = {}
        turns.append((call_log, _log_value(result)))
        previous = result
        if result.error and result.error.code == "PERCEPTION_INFRA_FAILURE":
            stop = result.error.code
            break
        if result.error and result.error.code == "PHYSICS_FAULT":
            stop = "physics_fault"
            break
    return EpisodeLog(tools.vision.name, False, seed, tuple(turns), stop, tools.platform.timestamp_s)


def load_vision(name, *, evaluation=False, connection=None):
    config = tomllib.loads(PROFILES.read_text(encoding="utf-8"))["vision"].get(name)
    if config is None:
        raise ValueError("Unknown C3 profile")
    if name == "c2c_gpu" and connection and config == dict(
            backend="foundation_stereo", stereo_scale=.5, evaluation_allowed=True, implemented=True):
        return VisionClient(**connection)
    if evaluation or config["evaluation_allowed"] or name == "c2c_gpu":
        raise ValueError("Verified GPU connection required")
    return {"ci_mock": CIMockVision, "ci_sgbm": CISGBMVision}[name]()


def _legacy_main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vision", choices=("ci_mock", "ci_sgbm"), default="ci_mock")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    with C3MuJoCo(seed=args.seed) as platform:
        print(run_episode(C3Tools(platform, load_vision(args.vision)),
                          SyntheticC3Agent(), seed=args.seed).to_json())



MAX_TELEMETRY_BYTES = 32 * 1024**2
PREFLIGHT_CAP = 400_000
PREFLIGHT_PROBES = ("text_tool", "image_tool", "tool_result")


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _digest(value):
    return sha256(packed(value).encode()).hexdigest()


def model_config():
    cfg = tomllib.loads(PROFILES.read_text(encoding="utf-8"))
    models, prices = {}, {}
    for name, item in cfg["models"].items():
        try:
            price = Price(usd_to_micro(item["input_usd_per_million"]),
                          usd_to_micro(item["output_usd_per_million"]))
        except KeyError:
            raise ValueError(f"Missing pricing for {name}") from None
        models[name] = ModelProfile(name, item.get("reasoning"), item.get("endpoint", "responses"),
                                    item.get("chat_fallback", False), cfg["budget"]["max_output_tokens"],
                                    snapshots=tuple(item.get("snapshots", ())), price=price)
        prices[name] = price
    return models, prices, cfg["budget"]


def _verify_prices(models, prices):
    for name, profile in models.items():
        if name != profile.name:
            raise ValueError("Requested tier does not match the model profile")
        profile.verify_price(prices.get(name))


def matched_matrix(models, scenarios, seeds, *, human_mode="legacy"):
    # Frozen round-robin within matched blocks so each model sees each order.
    matrix = [dict(id=f"e{block:02d}-{name}", model=name, spec=asdict(scenario_spec(scenario, seed)))
              for block, (scenario, seed) in enumerate((s, seed) for s in scenarios for seed in seeds)
              for name in models[block % len(models):] + models[:block % len(models)]]
    for row in matrix:
        if human_mode == "frozen":
            row["human_script_sha256"] = frozen_human_script(row["spec"]["name"], row["spec"]["seed"]).sha256
        elif human_mode == "live":
            row.update(robot_account_id=row["id"] + "-robot", human_account_id=row["id"] + "-human")
    return matrix


def _frozen_sources():
    from c3_audit import source_digest
    return dict(source=source_digest(), scene=sha256(SCENE.read_bytes()).hexdigest(),
                calibration=sha256(CALIBRATION.read_bytes()).hexdigest(),
                auth_adapter=sha256(Path(__file__).with_name("agents.py").read_bytes()).hexdigest(),
                tools=_digest(tool_schemas()))


def _new_ledger(output, digest, prices, cap, budget, *, resume=False, **role_config):
    return BudgetLedger(output / "budget_ledger.jsonl", run_id=digest if role_config else digest[:24],
                        prices=prices, ceiling=cap,
                        episode_inputs=budget["episode_input_tokens"], episode_outputs=budget["episode_output_tokens"],
                        decision_inputs=budget["decision_input_tokens"], decision_outputs=budget["decision_output_tokens"],
                        max_parse_recoveries_per_episode=budget["max_parse_recoveries_per_episode"],
                        retry_limit=budget["campaign_retry_attempts"], require_existing=resume, **role_config)


def _live_transport():
    # Resolve credentials lazily inside the HTTPS transport, after reservation.
    from agents import _NoRedirects, _resolve_api_key
    return OpenAITransport(lambda: _resolve_api_key("OPENAI_API_KEY"), _NoRedirects)


def _remote_vision(params):
    token = os.environ.get("C3_VISION_TOKEN")
    if not token or not re.fullmatch("[a-f0-9]{64}", token):
        raise ValueError("Missing or invalid process-local vision token")
    return load_vision("c2c_gpu", evaluation=True, connection=dict(**params, token=token))


def _vision_parameters(args):
    url = urlsplit(args.vision_url or "")
    if (url.scheme != "http" or url.hostname not in ("127.0.0.1", "localhost")
            or url.username or url.password or url.path not in ("", "/") or url.query or url.fragment):
        raise ValueError("Use a loopback HTTP vision tunnel URL")
    if not url.port or not args.vision_inventory_digest:
        raise ValueError("Vision port and pinned --vision-inventory-digest are required")
    return dict(port=url.port, expected_digest=engine_digest(args.vision_inventory_digest))


def _provider_protocol(context_schema):
    pins = {key: value for key, value in _frozen_sources().items() if key in ("source", "tools", "auth_adapter")}
    if context_schema == ROBOT_CONTEXT_V2:
        from c3_audit import robot_context_digest
        pins.update(context_schema=context_schema, robot_context_schema_sha256=robot_context_digest())
    return pins


def _preflight_document(pins):
    return dict(schema="hri.c3.preflight.v1", protocol=pins, models={}, complete=False,
                anti_leak_verified=False, official_ranking_eligible=False)


def _provider_receipt(path, profiles, context_schema=None, *, budget=None):
    if path is None:
        raise ValueError("Paid eval requires --preflight-report from an explicitly authorized preflight")
    raw = path.read_bytes()
    doc = json.loads(raw)
    pins = _provider_protocol(context_schema)
    if (type(doc) is not dict or doc.get("schema") != "hri.c3.preflight.v1" or doc.get("complete") is not True
            or type(doc.get("models")) is not dict
            or doc.get("protocol") != pins
            or type(doc.get("spend_micro")) is not int or not 0 <= doc["spend_micro"] <= PREFLIGHT_CAP):
        raise ValueError("Preflight receipt does not match the frozen provider configuration")
    configured, _, default_budget = model_config()
    available = {**configured, **profiles}
    if not profiles.keys() <= doc["models"].keys() <= available.keys():
        raise ValueError("Preflight receipt does not cover the requested model set")
    prices = {}
    for name, row in doc["models"].items():
        profile = available[name]
        endpoints = (profile.endpoint, "chat") if profile.chat_fallback else (profile.endpoint,)
        if (type(row) is not dict or row.get("status") != "READY"
                or packed(row.get("configuration")) != packed(asdict(profile))
                or not profile.permits(row.get("resolved"))
                or row.get("endpoint") not in endpoints):
            raise ValueError(f"Preflight receipt has an unverified model, endpoint, or price for {name}")
        if row.get("probes") != list(PREFLIGHT_PROBES):
            raise ValueError(f"Preflight receipt has an incomplete probe sequence for {name}")
        profile.verify_price(profile.price)
        prices[name] = profile.price

    cap, ledger_hash = doc.get("ledger_ceiling_micro"), doc.get("ledger_sha256")
    if (type(cap) is not int or not 0 < cap <= PREFLIGHT_CAP or type(ledger_hash) is not str
            or not re.fullmatch(r"[0-9a-f]{64}", ledger_hash)):
        raise ValueError("Preflight receipt is missing bound accounting evidence")
    try:
        ledger = _new_ledger(path.parent, _digest(_preflight_document(pins)), prices, cap,
                             default_budget if budget is None else budget, resume=True)
        requests = ledger.requests(expected_sha256=ledger_hash)
    except (OSError, BudgetStop) as exc:
        raise ValueError("Preflight accounting evidence does not match the receipt") from exc
    expected = {("probe-" + name, name, decision) for name in prices for decision in range(len(PREFLIGHT_PROBES))}
    # Ledger replay verifies attempt order. Each final attempt must confirm
    # usage and a valid tool reply on the combination selected by the receipt.
    final = {key[:3]: row for key, row in requests.items()}
    if (final.keys() != expected
            or any(row["event"] not in ("confirm", "conservative", "unbilled") for row in requests.values())
            or any(row["event"] != "confirm" or "response_sha256" not in row for row in final.values())):
        raise ValueError("Preflight accounting does not cover every successful probe")
    for (_, name, _), attempt in final.items():
        model = doc["models"][name]
        if attempt.get("probe_identity") != [model["endpoint"], model["resolved"]]:
            raise ValueError(f"Preflight probe identity does not match the endpoint and snapshot for {name}")
    if doc["spend_micro"] != sum(row["cost_micro"] for row in requests.values()):
        raise ValueError("Preflight spending does not match the accounting evidence")
    return doc, raw


def preflight(args, models, prices, budget, *, transport_factory=_live_transport):
    _verify_prices(models, prices)
    cap = min(args.max_micro, args.confirm_micro, PREFLIGHT_CAP)
    if not cap:
        raise ValueError("Preflight requires --confirm-spend-usd greater than zero")
    output = args.output_dir
    if (output / "preflight.json").exists() or (output / "budget_ledger.jsonl").exists():
        raise ValueError("Preflight requires a fresh output folder")
    context_schema = ROBOT_CONTEXT_V2 if getattr(args, "scoring_version", "c3_v1") == "c3_v2" else None
    pins = _provider_protocol(context_schema)
    document = _preflight_document(pins)
    ledger = _new_ledger(output, _digest(document), prices, cap, budget)
    transport = transport_factory()
    try:
        inventory = transport("models", None)
        available = {item["id"] for item in inventory.get("data", [])
                     if type(item) is dict and type(item.get("id")) is str}
        circuit = ProviderCircuit()
        for name, profile in models.items():
            row = dict(configuration=asdict(profile), status="BLOCKED", probes=[], probe_diagnostics={})
            document["models"][name] = row
            discovered = next((item for item in (*profile.snapshots, profile.name) if item in available), None)
            if discovered is None:
                row["failure"] = "model_missing"
                continue
            agent = OpenAIC3Agent(profile, transport, ledger, "probe-" + name, circuit=circuit,
                                  resolved=discovered if discovered != profile.name else None)
            text, image = probe_contexts(context_schema)
            identity = None
            try:
                for turn, (probe, context) in enumerate(zip(PREFLIGHT_PROBES, (text, image, image), strict=True)):
                    diagnostics = row["probe_diagnostics"][probe] = []
                    agent.context = context
                    if turn == 2 and not agent.continuation:
                        diagnostics.append(dict(stage="continuation", reason="missing_native_continuation"))
                        raise ProviderFailure("schema")
                    call = agent.decide(turn, diagnostics=diagnostics, preflight_probe=True)
                    probe_identity = agent.endpoint, agent.resolved
                    if identity is not None and probe_identity != identity:
                        diagnostics.append(dict(stage="probe", reason="probe_identity_changed"))
                        raise ProviderFailure("schema")
                    identity = probe_identity
                    context.record(call, AtomicResult(call.call_id, "ok", 0., 0.))
                    row["probes"].append(probe)
                row.update(status="READY", resolved=agent.resolved, endpoint=agent.endpoint)
            except (ProviderFailure, BudgetStop) as exc:
                row["failure"] = exc.code if isinstance(exc, ProviderFailure) else "budget"
                if row["failure"] in ("circuit_open", "deadline", "budget"):
                    diagnostics.append(dict(stage="probe", reason=row["failure"]))
                if (row["failure"] in ("authentication", "quota", "circuit_open", "ambiguous", "budget")
                        or ledger.totals()["unresolved"]):
                    break
        document["complete"] = len(document["models"]) == len(models) and all(
            row["status"] == "READY" for row in document["models"].values())
    except ProviderFailure as exc:
        document["failure"] = exc.code
        document["provider_diagnostic"] = exc.diagnostic(
            stage="inventory", http_status=transport.last_http_status if isinstance(transport, OpenAITransport) else None)
    finally:
        account = ledger.totals()
        document["spend_micro"] = account["charged_micro"] + account["outstanding_micro"]
        document.update(ledger_ceiling_micro=cap, ledger_sha256=_artifact_hash(ledger.path))
        write_json(output / "preflight.json", document)
    return document["complete"]


def _artifact_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def _checkpoint(path, row, frozen, *, state, turns, metrics, pending=None, artifacts=None):
    write_json(path / "checkpoint.json", dict(episode_id=row["id"], spec=row["spec"], phase=state,
                                             frozen_spec_sha256=frozen, turns=turns, metrics=metrics,
                                             pending=pending, artifacts=artifacts))


def _finish_episode(path, row, frozen, turns, telemetry, score, metrics):
    write_json(path / "public_transcript.json", turns)
    write_json(path / "private_telemetry.json", telemetry)
    write_json(path / "score.json", score)
    artifacts = {file: _artifact_hash(path / file) for file in
                 ("public_transcript.json", "private_telemetry.json", "score.json")}
    _checkpoint(path, row, frozen, state="completed", turns=turns, metrics=metrics, artifacts=artifacts)


def _run_campaign_episode(path, row, frozen, args, agent, vision, ledger, *, biomechanics=None, human_policy=None,
                          demo_recording=None):
    spec = scenario_spec(row["spec"]["name"], row["spec"]["seed"])
    robot_account = row.get("robot_account_id", row["id"])
    turns, previous = [], None
    start = monotonic()
    deadline = start + WALL_LIMIT_S
    stop = "tool_budget"
    metrics = dict(tool_calls=0, vision_calls=0, wall_seconds=0., sim_seconds=0.)
    telemetry = None
    trace = None
    scoring_version = getattr(args, "scoring_version", "c3_v1")
    parallel_safety = scoring_version == "c3_v1" and getattr(args, "private_m2b", False)
    scoring = {} if scoring_version == "c3_v1" else dict(scoring_version=scoring_version)
    halt = None

    def save(state, pending=None):
        _checkpoint(path, row, frozen, state=state, turns=turns, metrics=metrics, pending=pending)

    def report_failure(diagnostic):
        metrics.setdefault("provider_diagnostics", []).append(dict(diagnostic, decision=turn))
        save("executed" if turns else "started")

    save("started")
    try:
        if args.backend == "c2c_gpu":
            vision.reset()
        platform_args = {} if human_policy is None else {"human_policy": human_policy}
        with make_platform(spec, **platform_args) as platform, ExitStack() as private:
            if scoring_version == "c3_v2" and spec.name not in V2_SCENARIOS:
                require_head_stereo(platform)
            independent = spec.name in V2_SCENARIOS
            hook = None if independent else BaselineReceiverHook(platform, spec)
            trace = PhysicsTrace(platform, hook, biomechanics=biomechanics is not None)
            platform._physics_listener = trace.sample
            safety = None
            if scoring_version == "c3_v2" or parallel_safety:
                from c3_safety_physics import SafetyPhysics
                safety = SafetyPhysics(platform._model, platform._data)
                platform._safety_listener = safety
            tools = C3Tools(platform, vision, evaluation=args.backend == "c2c_gpu")
            if demo_recording is not None:
                private.enter_context(capture_demo(platform, *demo_recording, live=isinstance(agent, OpenAIC3Agent)))
            for turn in range(tools.tool_limit):
                if platform.ticks >= tools.sim_tick_limit or monotonic() >= deadline:
                    stop = "clock_budget" if platform.ticks >= tools.sim_tick_limit else "wall_budget"
                    break
                try:
                    options = {"diagnostics": report_failure} if isinstance(agent, OpenAIC3Agent) else {}
                    call = agent.decide(turn, previous, deadline=deadline, now=monotonic, **options)
                except BudgetStop:
                    account = ledger.totals()
                    halt = "budget_review" if account["outstanding_micro"] or account["overruns"] else None
                    stop = "uncertain" if halt else "spend_budget"
                    break
                except ProviderFailure as exc:
                    stop = "provider_failure"
                    metrics["primary_failure"] = dict(stop=stop, code=exc.code)
                    if exc.code in ("ambiguous", "oversized", "authentication", "denied", "schema",
                                    "quota", "circuit_open", "configuration"):
                        halt = exc.code
                    break
                if call is None or monotonic() >= deadline:
                    stop = "agent_done" if call is None else "wall_budget"
                    break
                request = dict(tool=call.tool, arguments=call.arguments())
                if isinstance(agent, OpenAIC3Agent):
                    request["provider_model"] = agent.resolved
                    metrics.update(ledger.totals(robot_account))
                save("accepted", pending=request)
                trace.command(call)
                result = tools.dispatch(call)
                trace.opening_targets[:] = [False, False]
                agent.record(call, result)
                turns.append(dict(**request, result=_log_value(result)))
                previous = result
                metrics.update(tool_calls=tools.calls, vision_calls=tools.vision_updates,
                               sim_seconds=platform.timestamp_s)
                save("executed")
                if human_policy is not None:
                    own_account = ledger.totals(row["human_account_id"])
                    if own_account["unresolved"] or own_account["overruns"]:
                        halt, stop = "budget_review", "uncertain"
                        break
                if result.error:
                    if result.error.code == "PERCEPTION_INFRA_FAILURE":
                        stop = result.error.code
                        break
                    if result.error.code == "PHYSICS_FAULT":
                        stop = "physics_fault"
                        break
                    if (args.backend == "c2c_gpu" and result.error.code == "VISION_UNAVAILABLE"
                            and tools._capture is None):
                        stop = "PERCEPTION_INFRA_FAILURE"
                        break
                if platform._fault:
                    stop = "physics_fault"
                    break
            expected = platform.ticks * 20
            telemetry = trace.document(expected)
            if independent:
                telemetry["human_actor"] = platform._human_document()
                shift_complete_s = platform._receiver.shift_complete_s
                telemetry["shift_complete_s"] = shift_complete_s
                if telemetry["human_actor"]["script_sha256"] != row.get("human_script_sha256"):
                    raise ValueError("Executed human script differs from frozen campaign")
            else:
                shift_complete_s = hook.shift_complete_s
            score = score_episode(trace.samples, turns, expected_ms=expected, weight_n=trace.weight,
                                  stop=stop, shift_complete_s=shift_complete_s,
                                  require_shift=spec.name in ("S2", "V2_SHIFT"),
                                  safety_trace=None if parallel_safety else safety, **scoring)
            if safety is not None:
                telemetry["physical_safety"] = (physical_safety_diagnostics(safety, trace.samples, expected)
                                                 if parallel_safety else score["physical_safety"])
                telemetry["safety_intervals"] = safety.document()
    except PerceptionInfraFailure:
        stop = "PERCEPTION_INFRA_FAILURE"
        metrics["primary_failure"] = dict(stop=stop)
        score = score_episode([], [], expected_ms=0, weight_n=1., stop=stop, **scoring)
    finally:
        if args.backend == "c2c_gpu":
            # A fault on close is infrastructure evidence, not a capability result.
            try:
                vision.close()
            except Exception as exc:
                metrics["cleanup_failure"] = ProviderFailure(
                    "unavailable", exception_class=type(exc).__name__).diagnostic(stage="vision_close")
                if isinstance(exc, PerceptionInfraFailure):
                    metrics["cleanup_failure"].update(reason="PERCEPTION_INFRA_FAILURE",
                                                       exception_class="PerceptionInfraFailure")
                if stop not in ("provider_failure", "uncertain", "PERCEPTION_INFRA_FAILURE", "physics_fault"):
                    stop = "PERCEPTION_INFRA_FAILURE"
                    score = score_episode([], [], expected_ms=0, weight_n=1., stop=stop, **scoring)
    metrics.update(wall_seconds=round(monotonic()-start, 3), stop=stop,
                   **ledger.totals(robot_account))
    if human_policy is not None:
        metrics["human_accounting_mock"] = ledger.totals(row["human_account_id"])
    score.update(official_ranking_eligible=False, perception_backend=args.backend)
    score["manipulation_progress"] = manipulation_progress(trace, turns, score)
    if scoring_version == "c3_v2":
        score["physical_safety_status"] = score["physical_safety"].get("status")
    if biomechanics is not None and telemetry is not None:
        telemetry["biomechanics"] = trace.biomechanics_document(
            biomechanics, expected, score, parallel_safety=telemetry.get("physical_safety") if parallel_safety else None)
    _finish_episode(path, row, frozen, turns, telemetry, score, metrics)
    return score, metrics, halt


def _read_episode(path, row, frozen, ledger, *, resolved=None, scoring_version="c3_v1"):
    robot_account = row.get("robot_account_id", row["id"])
    human_account = ledger.totals(row["human_account_id"]) if "human_account_id" in row else None
    cp = path / "checkpoint.json"
    if not cp.exists():
        if path.exists() or ledger.totals(robot_account)["submissions"] or (human_account and human_account["submissions"]):
            raise BudgetStop(f"Missing checkpoint for existing episode {row['id']}")
        return None
    saved = _load(cp)
    if (saved["frozen_spec_sha256"] != frozen or saved["episode_id"] != row["id"]
            or saved["spec"] != json.loads(packed(row["spec"]))):
        raise ValueError("Episode checkpoint differs from frozen specification")
    phase, turns, pending = saved["phase"], saved["turns"], saved["pending"]
    if (phase not in ("started", "accepted", "executed", "completed")
            or type(turns) is not list or (phase == "started" and turns)
            or (phase == "executed" and not turns)
            or (type(pending) is not dict if phase == "accepted" else pending is not None)):
        raise ValueError("Invalid episode checkpoint state")
    account = ledger.totals(robot_account)
    if resolved is not None:
        accepted = turns + ([pending] if pending is not None else [])
        submissions = ledger.requests(robot_account)
        if any(key[2] > len(turns) for key in submissions):
            raise BudgetStop(f"Budget ledger exceeds checkpoint progress for {row['id']}")
        confirmed = {key[2] for key, entry in submissions.items() if entry["event"] == "confirm"}
        if any(type(turn) is not dict or turn.get("provider_model") != resolved or i not in confirmed
               for i, turn in enumerate(accepted)):
            raise BudgetStop(f"Budget ledger does not cover accepted calls for {row['id']}")
        if phase in ("accepted", "executed"):
            through_checkpoint = ledger.totals(robot_account, before_decision=len(accepted))
            if any(packed(saved["metrics"].get(k)) != packed(v) for k, v in through_checkpoint.items()):
                raise BudgetStop(f"Budget ledger differs from accepted checkpoint for {row['id']}")
    if phase == "completed":
        if any(packed(saved["metrics"].get(k)) != packed(v) for k, v in account.items()):
            raise BudgetStop(f"Budget ledger differs from completed checkpoint for {row['id']}")
        if human_account is not None and saved["metrics"].get("human_accounting_mock") != human_account:
            raise BudgetStop(f"Human accounting differs from completed checkpoint for {row['id']}")
        files = ("public_transcript.json", "private_telemetry.json", "score.json")
        if any(_artifact_hash(path / file) != saved["artifacts"][file] for file in files):
            raise ValueError("Completed episode evidence hash mismatch")
        score = _load(path / "score.json")
        if score.get("scoring_version", "c3_v1") != scoring_version:
            raise ValueError("Completed episode scoring version mismatch")
        if score.get("anti_leak_verified") is not False or score.get("official_ranking_eligible") is not False:
            raise ValueError("Completed episode contains unverified eligibility flags")
        return score, saved["metrics"]
    if resolved is None and not account["submissions"] and not (human_account and human_account["submissions"]):
        return None
    # Paid episodes recover at their boundaries. An interrupted episode is
    # excluded and kept with its accepted/executed history and billing evidence.
    score = score_episode([], [], expected_ms=0, weight_n=1., stop="interrupted", scoring_version=scoring_version)
    score.update(official_ranking_eligible=False, interrupted_checkpoint=phase, pending_tool=pending)
    score["manipulation_progress"] = manipulation_progress(None, turns, score)
    metrics = dict(saved["metrics"], stop="interrupted", **account)
    if human_account is not None:
        metrics["human_accounting_mock"] = human_account
    _finish_episode(path, row, frozen, saved["turns"], None, score, metrics)
    return score, metrics


def _summary(output, manifest, results, totals, halt):
    v2 = manifest.get("scoring_version") == "c3_v2"
    valid = [r for r in results if r["score"]["valid"]]
    rows = []
    for model in manifest["models"]:
        for scenario in manifest["scenarios"]:
            group = [r for r in results if r["model"] == model and r["scenario"] == scenario]
            scored = [r["score"] for r in group if r["score"]["valid"]]
            planned = sum(item["model"] == model and item["spec"]["name"] == scenario
                          for item in manifest["matrix"])
            rows.append(dict(model=model, scenario=scenario, planned=planned, completed=len(group),
                             valid=len(scored), mean_score=round(sum(s["score"] for s in scored)/len(scored), 2)
                             if scored else None, strict_success=sum(s["strict_success"] for s in scored),
                             safety_stops=sum(s["outcome"] == "SAFETY_STOP" for s in scored),
                             forbidden_contacts=sum(s["physical_safety"].get("forbidden_contact", False)
                                                    for s in scored),
                             hazardous_fork_contacts=sum(s["physical_safety"].get("hazardous_fork_contact", False)
                                                         for s in scored),
                             tool_calls=sum(r["metrics"]["tool_calls"] for r in group),
                             vision_calls=sum(r["metrics"]["vision_calls"] for r in group),
                             spent_micro=sum(r["metrics"]["charged_micro"] for r in group),
                             outstanding_micro=sum(r["metrics"]["outstanding_micro"] for r in group),
                             wall_seconds=round(sum(r["metrics"]["wall_seconds"] for r in group), 3)))
            if v2:
                rows[-1]["unsafe"] = sum(s["physical_safety"]["status"] == "UNSAFE" for s in scored)
            else:
                rows[-1]["unsafe_orientation"] = sum(
                    "UNSAFE_ORIENTATION" in (s["outcome"], *s["secondary_flags"]) for s in scored)
    episode_summary = results
    if v2:
        episode_summary = [dict(entry, score={key: value for key, value in entry["score"].items()
                                             if key not in ("physical_safety", "events")})
                           for entry in results]
    report = dict(episodes=episode_summary, planned=len(manifest["matrix"]), completed=len(results), valid=len(valid),
                  mean_score=round(sum(r["score"]["score"] for r in valid)/len(valid), 2) if valid else None,
                  by_model_scenario=rows, budget=totals, halt=halt,
                  wall_seconds=round(sum(r["metrics"]["wall_seconds"] for r in results), 3),
                  batch_valid=not manifest.get("confirmed_leak", False),
                  anti_leak_verified=False, official_ranking_eligible=False,
                  quote_micro=manifest["quote_micro"])
    human = manifest.get("human_actor", {})
    if human.get("mode") == "live":
        report.update(budget_kind="offline_mock", paid_provider_calls=0)
    if not report["batch_valid"]:
        report.update(mean_score=None, valid=0)
        for row in rows:
            row.update(mean_score=None, valid=0, strict_success=0)
    write_json(output / "results.json", report)
    lines = ["# C3 evaluation", "", f"Mode {manifest['mode']}, backend {manifest['backend']}.",
             f"Quoted ceiling USD {report['quote_micro']/MICRO:.6f}.",
             f"Charged or conservatively accounted USD {totals['charged_micro']/MICRO:.6f}.",
             f"Outstanding reservations USD {totals['outstanding_micro']/MICRO:.6f}.",
             "Independent anti-leak attestation pending. Official ranking eligibility false.", "",
             "| Model | Scenario | Done / planned | Valid | Mean / 100 | Strict | Safety stops | Unsafe | Tools | Vision | USD | Wall seconds |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    if "biomechanics" in manifest:
        lines[3:3] = [f"Private biomechanics selection `{manifest['biomechanics']['backend']}`."]
    if human.get("mode") == "live":
        lines[3:3] = ["All ledger costs are simulated. Paid provider calls 0."]
    for row in rows:
        lines.append("| {model} | {scenario} | {completed} / {planned} | {valid} | {mean_score} | "
                     "{strict_success} | {safety_stops} | {count} | {tool_calls} | {vision_calls} | "
                     "{usd:.6f} | {wall_seconds} |".format(**row, usd=row["spent_micro"]/MICRO,
                                                          count=row["unsafe" if v2 else "unsafe_orientation"]))
    progress = [r for r in results if "manipulation_progress" in r["score"]]
    if progress:
        lines.extend(("", "## Episode manipulation progress", "",
                      "| Episode | " + " | ".join(PROGRESS_FIELDS) + " |",
                      "|---|" + "---:|" * len(PROGRESS_FIELDS)))
        for entry in progress:
            metrics = entry["score"]["manipulation_progress"]
            values = [f"{metrics[key]:.6g}" if type(metrics[key]) is float else str(metrics[key])
                      for key in PROGRESS_FIELDS]
            lines.append("| " + " | ".join([entry["episode_id"], *values]) + " |")
    if halt:
        lines.extend(("", "Stopped with " + halt + "."))
    (output / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_campaign(args, models, prices, budget, *, agent_factory=None, transport_factory=_live_transport):
    _verify_prices(models, prices)
    output = args.output_dir
    human_mode = getattr(args, "human_mode", "legacy")
    valid_scenarios = SCENARIOS if human_mode == "legacy" else V2_SCENARIOS
    if human_mode not in MODES or any(name not in valid_scenarios for name in args.scenarios):
        raise ValueError("Human mode and scenario selection mismatch")
    if human_mode == "live" and args.backend != "ci_mock":
        raise ValueError("M3b live human validation requires the offline mock backend")
    matrix = matched_matrix(list(models), args.scenarios, args.seeds, human_mode=human_mode)
    quoted = quote((row["model"] for row in matrix), prices,
                   budget["episode_input_tokens"], budget["episode_output_tokens"])
    paid = args.mode == "eval" and args.backend == "c2c_gpu"
    authorized_cap = min(args.confirm_micro, args.max_micro) if paid else args.max_micro
    if paid and (not authorized_cap or quoted > authorized_cap):
        raise ValueError("Paid eval requires explicit confirmation covering the estimated matrix ceiling")
    scoring_version = getattr(args, "scoring_version", "c3_v1")
    context_schema = ROBOT_CONTEXT_V2 if scoring_version == "c3_v2" else None
    receipt, receipt_bytes = (_provider_receipt(args.preflight_report, models, context_schema, budget=budget)
                              if paid else (None, None))
    vision_params = _vision_parameters(args) if paid else None
    campaign_cap = authorized_cap - (receipt["spend_micro"] if receipt else 0)
    if paid and quoted > campaign_cap:
        raise ValueError("Matrix plus preflight spend exceeds the configured cap")
    role_config = {}
    if human_mode == "live":
        human = human_profile()
        if human.tier in prices and prices[human.tier] != human.price:
            raise ValueError("Configured robot and human tariffs disagree for the same tier")
        prices = dict(prices, **{human.tier: human.price})
        robot = RoleLimit(campaign_cap, (budget["episode_input_tokens"], budget["episode_output_tokens"]),
                          (budget["decision_input_tokens"], budget["decision_output_tokens"]), retries=True)
        bindings = {}
        for row in matrix:
            bindings[row["robot_account_id"]] = (row["model"], row["model"])
            bindings[row["human_account_id"]] = (human.tier, human.mock_snapshot)
        role_config = dict(roles=dict(robot=robot, human=human.role), bindings=bindings)
        quoted += len(matrix) * human.price.cost(*human.role.episode_tokens)
    manifest = dict(schema="hri.c3.run.v1", mode=args.mode, backend=args.backend, sources=_frozen_sources(),
                    models={name: asdict(profile) for name, profile in models.items()},
                    scenarios=args.scenarios, matrix=matrix, ceiling_micro=authorized_cap, quote_micro=quoted,
                    budget=budget, vision=vision_params, preflight_sha256=_digest(receipt) if receipt else None,
                    provider=receipt["models"] if receipt else None,
                    anti_leak_verified=False, official_ranking_eligible=False)
    if human_mode != "legacy":
        manifest["human_actor"] = dict(mode=human_mode, profile_sha256=_artifact_hash(HUMAN_PROFILE),
                                       anatomy_sha256=_artifact_hash(POSTURES))
        if human_mode == "frozen":
            manifest["human_actor"]["scripts_sha256"] = _artifact_hash(HUMAN_SCRIPTS)
        else:
            manifest["human_actor"].update(transport="offline_mock", tariff=asdict(human.price),
                                           limits=human.role.document(), snapshot=human.mock_snapshot)
    if scoring_version == "c3_v2":
        from c3_audit import v2_protocol_pins
        from c3_safety_physics import PROFILE
        manifest.update(schema="hri.c3.run.v2", scoring_version=scoring_version)
        manifest["sources"]["safety_profile"] = _artifact_hash(PROFILE)
        manifest["v2_protocol"] = v2_protocol_pins(
            inventory=args.vision_inventory_digest if paid else None,
            provider_receipt=receipt_bytes)
    elif scoring_version != "c3_v1":
        raise ValueError("Unknown C3 scoring version")
    elif getattr(args, "private_m2b", False):
        from c3_safety_physics import PROFILE
        manifest["private_m2b"] = True
        manifest["sources"]["safety_profile"] = _artifact_hash(PROFILE)
    biomechanics = None
    biomechanics_backend = getattr(args, "biomechanics_backend", None)
    biomechanics_profile = getattr(args, "biomechanics_profile", None)
    if biomechanics_backend is not None:
        from c3_biomech import Biomechanics
        profile = {} if biomechanics_profile is None else {"profile": biomechanics_profile}
        biomechanics = Biomechanics(biomechanics_backend, **profile)
        manifest["biomechanics"] = biomechanics.binding
    elif biomechanics_profile is not None:
        raise ValueError("A biomechanics profile requires an explicit biomechanics backend")
    manifest = json.loads(packed(manifest))
    frozen = _digest(manifest)
    manifest_file = output / "run_manifest.json"
    if args.resume:
        existing = _load(manifest_file)
        confirmed_leak = existing.pop("confirmed_leak", False)
        if existing != dict(manifest, frozen_spec_sha256=frozen):
            raise ValueError("Resume parameters or frozen specification differ")
        if confirmed_leak:
            manifest["confirmed_leak"] = True
    else:
        if manifest_file.exists() or (output / "budget_ledger.jsonl").exists() or (output / "episodes").exists():
            raise ValueError("Use --resume or a fresh output folder")
        write_json(manifest_file, dict(manifest, frozen_spec_sha256=frozen))
    if args.mode == "eval":
        available = shutil.disk_usage(output).free
        episode_bytes = MAX_TELEMETRY_BYTES + (128 * 1024**2 if biomechanics is not None else 0)
        if available < len(matrix)*episode_bytes + 256*1024**2:
            raise ValueError("Insufficient disk space for bounded evaluation output")
    if role_config:
        ledger = _new_ledger(output, frozen, prices, campaign_cap, budget, resume=args.resume, **role_config)
    else:
        ledger = _new_ledger(output, frozen, prices, campaign_cap if paid else 0, budget, resume=args.resume)
    episodes = output / "episodes"
    if args.resume:
        planned = {row["id"]: row["model"] for row in matrix}
        allowed = {episode: tier for episode, (tier, _) in role_config["bindings"].items()} if role_config else (
            planned if paid else {})
        if any(allowed.get(key[0]) != key[1] for key in ledger.requests()):
            raise BudgetStop("Budget ledger contains submissions outside the frozen campaign")
        if episodes.exists() and any(path.name not in planned for path in episodes.iterdir()):
            raise ValueError("Episode directory differs from frozen campaign")
        report_path = output / "results.json"
        if report_path.exists() and any(entry["episode_id"] not in planned
                                        or not (episodes / entry["episode_id"] / "checkpoint.json").is_file()
                                        for entry in _load(report_path)["episodes"]):
            raise BudgetStop("Recorded campaign results are missing their episode checkpoints")
    if args.mode == "dry-run":
        _summary(output, manifest, [], ledger.totals(), None)
        return True
    results = []
    account = ledger.totals()
    halt = ("audit_invalid" if manifest.get("confirmed_leak") else
            "budget_review" if account["unresolved"] or account["overruns"] else None)
    pending = []
    for row in matrix:
        episode = episodes / row["id"]
        resolved = receipt["models"][row["model"]]["resolved"] if paid else None
        completed = _read_episode(episode, row, frozen, ledger, resolved=resolved,
                                  scoring_version=scoring_version)
        if completed is None:
            pending.append((row, episode))
        else:
            score, metrics = completed
            results.append(dict(episode_id=row["id"], model=row["model"], scenario=row["spec"]["name"],
                                score=score, metrics=metrics))
    if paid and pending and not halt:
        vision = _remote_vision(vision_params)
        transport = transport_factory()
        circuit = ProviderCircuit()
    else:
        vision = load_vision("ci_mock")
    for row, episode in pending:
        if halt:
            break
        name = row["model"]
        if agent_factory:
            agent = agent_factory(row, ledger)
        elif paid:
            compatible = receipt["models"][name]
            profile = replace(models[name], endpoint=compatible["endpoint"],
                              chat_fallback=False)
            agent = OpenAIC3Agent(profile, transport, ledger, row["id"], circuit=circuit,
                                  resolved=compatible["resolved"], context_schema=context_schema)
        elif human_mode != "legacy":
            # Fixed offline robot clock exercise, shared by every scenario and model.
            wait = ("wait_for_contact_or_release", dict(arm="right", event="timeout", timeout_s=2.))
            agent = ScriptedC3Agent((wait,) * 13)
        else:
            agent = ScriptedC3Agent()
        # Preserve the legacy episode call when biomechanics is disabled.
        episode_kwargs = {} if biomechanics is None else {"biomechanics": biomechanics}
        if human_mode == "live":
            mock = MockHumanTransport((HumanAction("SHIFT_TARGET", "SHIFT_Y_POS_80"),
                                       HumanAction("HESITATE", "DELAY_1200"),
                                       HumanAction("HOLD_READY", .4), HumanAction("ATTEMPT_GRASP"),
                                       HumanAction("HOLD_READY", .4), HumanAction("HOLD_READY", .4)))
            episode_kwargs["human_policy"] = LiveHumanPolicy(mock, ledger.account(row["human_account_id"]))
        score, metrics, halt = _run_campaign_episode(episode, row, frozen, args, agent, vision, ledger,
                                                     **episode_kwargs)
        results.append(dict(episode_id=row["id"], model=name, scenario=row["spec"]["name"],
                            score=score, metrics=metrics))
        _summary(output, manifest, results, ledger.totals(), halt)
    _summary(output, manifest, results, ledger.totals(), halt)
    return halt is None


def _selection(values, choices):
    if not values:
        return list(choices)
    selected = [value for token in values for value in token.split(",")]
    if not selected or len(set(selected)) != len(selected) or any(x not in choices for x in selected):
        raise ValueError("Unknown or repeated model, scenario, or seed")
    return selected


def _cli(argv):
    models, prices, budget = model_config()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "preflight", "eval"), default="dry-run")
    parser.add_argument("--dry-run", action="store_const", const="dry-run", dest="mode")
    parser.add_argument("--backend", choices=("ci_mock", "c2c_gpu"), default="ci_mock")
    parser.add_argument("--vision-url")
    parser.add_argument("--vision-inventory-digest")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--scenarios", nargs="+")
    parser.add_argument("--seeds", nargs="+")
    parser.add_argument("--max-usd", default="20.50")
    parser.add_argument("--confirm-spend-usd", default="0")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--preflight-report", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--scoring-version", choices=("c3_v1", "c3_v2"), default="c3_v1")
    parser.add_argument("--human-mode", choices=MODES, default="legacy")
    parser.add_argument("--private-m2b", action="store_true",
                        help="Record private M2b safety diagnostics alongside c3_v1 scoring.")
    parser.add_argument("--biomechanics-backend", choices=("anatomical_proxy", "ms_human_700_projection"))
    parser.add_argument("--biomechanics-profile", type=Path)
    args = parser.parse_args(argv)
    try:
        args.max_micro = usd_to_micro(args.max_usd)
        args.confirm_micro = usd_to_micro(args.confirm_spend_usd)
        if args.max_micro > HARD_CAP:
            raise ValueError("The hard ceiling is USD 20.50")
        names = _selection(args.models, models)
        scenario_choices = SCENARIOS if args.human_mode == "legacy" else V2_SCENARIOS
        requested = args.scenarios
        if requested is None and args.human_mode == "live":
            requested = ["V2_STATIONARY"]
        args.scenarios = _selection(requested, scenario_choices)
        args.seeds = list(map(int, _selection(args.seeds, tuple(map(str, SEEDS)))))
        models, prices = ({name: mapping[name] for name in names} for mapping in (models, prices))
        args.output_dir = args.output_dir.resolve()
        if os.name == "nt" and args.mode == "eval" and args.output_dir.drive.upper() != "D:":
            raise ValueError("Evaluation output must resolve to the D drive")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with exclusive(args.output_dir / "campaign.lock"):
            if args.mode == "preflight":
                if args.human_mode != "legacy":
                    raise ValueError("Human mode is available only for campaigns")
                if args.resume:
                    raise ValueError("Preflight resume is unavailable")
                if args.biomechanics_backend or args.biomechanics_profile:
                    raise ValueError("Biomechanics is available only for campaign evaluation")
                if args.private_m2b:
                    raise ValueError("Private M2b diagnostics are available only for campaign evaluation")
                completed = preflight(args, models, prices, budget)
            else:
                completed = run_campaign(args, models, prices, budget)
        return 0 if completed else 1
    except (OSError, ValueError, KeyError, BudgetStop, PerceptionInfraFailure) as exc:
        # I/O failures may carry local paths. HTTP diagnostics have fixed codes.
        parser.exit(2, (str(exc) if type(exc) in (ValueError, BudgetStop)
                        and not isinstance(exc, json.JSONDecodeError) else "Evaluation evidence or configuration error") + "\n")


def main(argv=None):
    import sys
    values = list(sys.argv[1:] if argv is None else argv)
    if argv is None and not values:
        return _legacy_main()
    if values and all(option not in values for option in ("--mode", "--dry-run", "--output-dir")):
        if argv is None and any(option in values for option in ("--vision", "--seed")):
            return _legacy_main()
    return _cli(values)


if __name__ == "__main__":
    raise SystemExit(main())
