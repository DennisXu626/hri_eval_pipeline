"""Record one Mode B dual-provider episode and render its private four-panel replay."""

import argparse
import re
from dataclasses import asdict, replace
from pathlib import Path
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import mujoco as mj

from c3_agents import ROBOT_CONTEXT_V2, MockProviderTransport, OpenAIC3Agent, ProviderFailure, packed
from c3_audit import assert_human_payload, assert_public_payload
from c3_biomech import Biomechanics
from c3_budget import BudgetStop, RoleLimit, usd_to_micro
from c3_demo_render import GIB, ORIGINAL, RECORDED, Profile, Storage, archive_stereo, file_sha256, json_bytes, verify_manifest
from c3_evaluate import PhysicsTrace, physical_safety_diagnostics, score_episode
from c3_human_llm import HumanAction, LiveHumanPolicy, MockHumanTransport, human_profile
from c3_mujoco import CALIBRATION, SCENE
from c3_runner import WALL_LIMIT_S, _live_transport, _new_ledger, _remote_vision, _vision_parameters, capture_demo, model_config
from c3_safety_physics import SafetyPhysics
from c3_scenarios import make_platform, scenario_spec
from c3_tools import C3Tools, CIMockVision
from ops.c3.render_demo import decision, dispatch_tools, model_file, panel_evidence, scene_render


SCENE_NAME = "mode_b_dual_llm"
OUTPUT_ROOT = Path("D:/Logs/HRI-Eval/c3_v2")
ROBOT, HUMAN = "e01-robot", "e01-human"


def budget_plan(tier):
    models, prices, budget = model_config()
    robot = models[tier]
    human = human_profile()
    if prices[human.tier] != human.price:
        raise ValueError("Human and robot tariff profiles disagree")
    robot_tokens = (budget["episode_input_tokens"], budget["episode_output_tokens"])
    robot_cost = prices[tier].cost(*robot_tokens)
    human_cost = human.price.cost(*human.role.episode_tokens)
    robot_limit = RoleLimit(robot_cost, robot_tokens,
                            (budget["decision_input_tokens"], budget["decision_output_tokens"]), retries=True)
    quote = dict(currency="USD", units="integer microdollars", robot_tier=tier,
                 robot_episode_ceiling_micro=robot_cost, human_episode_ceiling_micro=human_cost,
                 combined_episode_ceiling_micro=robot_cost + human_cost,
                 three_episode_robot_ceiling_micro=3 * robot_cost, three_episode_human_ceiling_micro=3 * human_cost,
                 human_allocation_micro=human.role.ceiling,
                 three_episode_allocated_ceiling_micro=3 * robot_cost + human.role.ceiling)
    budget = dict(budget, campaign_retry_attempts=budget["max_parse_recoveries_per_episode"])
    return robot, human, prices, budget, robot_limit, quote


def mock_transports(tier):
    actions = [("observe_rgbd", {}), ("get_robot_state", {}),
               *(("wait_for_contact_or_release", dict(arm="right", event="timeout", timeout_s=2.))
                 for _ in range(12))]
    replies = [dict(status="completed", model=tier, usage=dict(input_tokens=600, output_tokens=40),
                    output=[dict(type="function_call", call_id=f"mock_{i}", name=tool, arguments=packed(args))])
               for i, (tool, args) in enumerate(actions)]
    receiver = [HumanAction("HOLD_READY", .4), HumanAction("SHIFT_TARGET", "SHIFT_Y_POS_80"),
                HumanAction("HESITATE", "DELAY_400"), HumanAction("AWKWARD_POSTURE", "WRIST_FLEX_10"),
                HumanAction("HOLD_READY", .4), HumanAction("REFUSE")]
    return MockProviderTransport(replies), MockHumanTransport(receiver), len(actions)


def decision_mode(mock, robot_count, human_count):
    if mock:
        return "MOCK DUAL-LLM"
    return "LIVE DUAL-LLM" if robot_count and human_count else "LIVE RECORDING INCOMPLETE"


class RobotLedger:
    """The robot adapter can query and reconcile only its own account."""

    def __init__(self, ledger, tier):
        self.__ledger, self.__tier = ledger, tier
        self.prices = {tier: ledger.prices[tier]}
        self.max_parse_recoveries_per_episode = ledger.max_parse_recoveries_per_episode
        self.episode_limits = ledger.roles["robot"].episode_tokens

    def requests(self, episode):
        if episode != ROBOT:
            raise ValueError("Foreign robot ledger account")
        return self.__ledger.requests(ROBOT)

    def reserve(self, episode, tier, *args, **kwargs):
        if (episode, tier) != (ROBOT, self.__tier):
            raise ValueError("Foreign robot ledger account")
        if kwargs.get("retry") and not kwargs.get("parse_recovery"):
            raise BudgetStop("Mode B only permits parse recovery")
        return self.__ledger.reserve(episode, tier, *args, **kwargs)

    def reconcile(self, key, **kwargs):
        if key[:2] != (ROBOT, self.__tier):
            raise ValueError("Foreign robot ledger account")
        return self.__ledger.reconcile(key, **kwargs)


def record_episode(storage, robot_profile, ledger, robot_transport, human_transport, *, mock, turns, remote=None):
    """The provider wrappers validate wire payloads and only pass them downhill."""
    snapshot = ledger.account(HUMAN).snapshot

    def public_transport(endpoint, payload):
        assert_public_payload(payload)
        return robot_transport(endpoint, payload)

    def actor_transport(payload):
        assert_human_payload(payload, snapshot)
        return human_transport(payload)

    agent = OpenAIC3Agent(robot_profile, public_transport, RobotLedger(ledger, robot_profile.name), ROBOT,
                          resolved=ledger.account(ROBOT).snapshot, context_schema=ROBOT_CONTEXT_V2)
    actor = LiveHumanPolicy(actor_transport, ledger.account(HUMAN))
    robot, human, visual, transcript = [], [], [], []
    source = "mock" if mock else "live"
    spec = scenario_spec("V2_STATIONARY", 101)
    stop = "tool_budget"
    deadline = monotonic() + WALL_LIMIT_S
    with make_platform(spec, human_policy=actor) as platform:
        model, data = platform._model, platform._data
        model_file(storage, model)
        task = PhysicsTrace(platform, biomechanics=True)
        safety = SafetyPhysics(model, data)
        platform._physics_listener, platform._safety_listener = task.sample, safety
        gpu = remote is not None
        tools = C3Tools(platform, remote if gpu else CIMockVision(), evaluation=gpu)
        dispatch = dispatch_tools(platform, tools, task, transcript, robot, visual, source=source,
                                  vision_label="Remote C2c GPU" if gpu else "Local stereo / no semantic detector")
        previous = None
        with capture_demo(platform, storage, SCENE_NAME, live=not mock):
            for turn in range(min(tools.tool_limit, turns)):
                if monotonic() >= deadline or platform.ticks >= tools.sim_tick_limit:
                    stop = "wall_budget" if monotonic() >= deadline else "clock_budget"
                    break
                try:
                    call = agent.decide(turn, previous, deadline=deadline, now=monotonic)
                except BudgetStop:
                    stop = "spend_budget"
                    break
                except ProviderFailure:
                    stop = "provider_failure"
                    break
                previous = dispatch(call.tool, **call.arguments())
                if previous.call_id != call.call_id:
                    raise ValueError("Robot provider and tool clocks disagree")
                if previous.error and previous.error.code == "PERCEPTION_INFRA_FAILURE":
                    raise RuntimeError(previous.error.code)
                if gpu and previous.error and previous.error.code == "VISION_UNAVAILABLE" and tools._capture is None:
                    raise RuntimeError("Remote perception unavailable")
                agent.record(call, previous)
                account = ledger.totals(HUMAN)
                if account["unresolved"] or account["overruns"]:
                    raise RuntimeError("Human ledger needs reconciliation")
                if platform._fault:
                    raise RuntimeError("Physics fault in Mode B recording")
            else:
                if mock:
                    stop = "agent_done"
        elapsed = round(platform.timestamp_s * 1000)
        if elapsed == 0:
            raise RuntimeError("Mode B provider did not advance the physical clock")
        actor_events = platform._human_document()
        for event in actor_events["decisions"]:
            action = event["action"]
            if action is None:
                continue
            human.append(decision(event["at_ms"], action["primitive"], source,
                                  event["fallback"] or "executed", parameters=action,
                                  display=str(action["parameter"] or "")))
        for event in actor_events["reflexes"]:
            human.append(decision(event["at_ms"], "PAIN WITHDRAW", "local reflex", "executed"))
        human.sort(key=lambda row: row["at_ms"])
        score = score_episode(task.samples, transcript, expected_ms=elapsed, weight_n=task.weight,
                              stop=stop, scoring_version="c3_v2", safety_trace=safety)
        # Provider failure leaves the episode unscored. Render the recorded prefix only.
        if score["outcome"] == "PROVIDER_FAILURE":
            score["physical_safety"] = physical_safety_diagnostics(safety, task.samples, elapsed)
        physical = score["physical_safety"]
        if not physical.get("valid"):
            raise RuntimeError("Mode B has no valid solved M2b stream")
        intervals, contacts, markers = panel_evidence(safety, model, physical)
        proxy = task.biomechanics_document(Biomechanics("anatomical_proxy"), elapsed, score)
        onset = proxy.get("contact_onset_ms")
        # A contact-free demonstration still evaluates a bounded terminal motion window.
        window = (max(1, (onset if onset is not None else elapsed) - 1000), elapsed)
        try:
            projection = task.biomechanics_document(Biomechanics("ms_human_700_projection"), elapsed, score,
                                                    activation_series=True, window=window)
        except (OSError, ValueError) as error:
            projection = dict(biomechanics_backend="unavailable", reason=str(error))
        accounts = {role: ledger.totals(role) for role in (ROBOT, HUMAN)}
        badge = decision_mode(mock, len(ledger.requests(ROBOT)), len(ledger.requests(HUMAN)))
        if not mock and stop in ("provider_failure", "spend_budget"):
            badge = "LIVE RECORDING INCOMPLETE"
        evidence = dict(title="Mode B   Robot and adversarial receiver", subtitle="Independent provider roles",
                        perception_backend="c2c_gpu" if gpu else "ci_mock",
                        anti_leak_verified=False, official_ranking_eligible=False,
                        provenance=RECORDED, decision_mode=badge, terminal_ms=elapsed,
                        physical_caption="Fixed-base G1 and independent anatomical receiver",
                        task_label="TASK SUCCESS" if score["strict_success"] else "TRANSFER INCOMPLETE",
                        semantic="N/A" if stop == "provider_failure" else (
                            "PASS" if physical["semantic_diagnostics"]["orientation_rule_passed"] else "FAIL"),
                        activation_waveforms=True, projection=projection, proxy=proxy, score=score,
                        physical=physical, intervals=intervals, contacts=contacts, markers=markers,
                        geometry_names={}, robot=robot, human=human, transcript=transcript, visual=visual,
                        actor_events=actor_events, accounts=accounts)
    return evidence


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "record"), required=True)
    parser.add_argument("--robot-tier", choices=tuple(model_config()[0]), default="gpt-6.1-terra")
    parser.add_argument("--confirm-usd", help="Exact or higher authorized ceiling for this one live episode")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--backend", choices=("ci_mock", "c2c_gpu"), default="ci_mock")
    parser.add_argument("--vision-url")
    parser.add_argument("--vision-inventory-digest")
    args, unknown = parser.parse_known_args(argv)
    if unknown:
        parser.error("Unsupported argument")
    remote = None
    if args.backend == "c2c_gpu":
        if not re.fullmatch("[a-f0-9]{64}", args.vision_inventory_digest or ""):
            parser.error("A pinned SHA-256 vision inventory digest is required")
        try:
            remote = _remote_vision(_vision_parameters(args))
        except ValueError:
            parser.error("Invalid loopback vision URL, inventory digest or C3_VISION_TOKEN")
    mock = args.mode == "dry-run"
    robot, human, prices, budget, robot_limit, quote = budget_plan(args.robot_tier)
    ceiling = quote["combined_episode_ceiling_micro"]
    if not mock and (args.confirm_usd is None or usd_to_micro(args.confirm_usd) < ceiling):
        parser.error(f"record requires --confirm-usd >= {ceiling / 1_000_000:.6f}")
    root = args.output or OUTPUT_ROOT / ("mode_b_dry_run" if mock else "mode_b_recording")
    root = root.absolute()
    if root != root.resolve() or not root.is_relative_to(OUTPUT_ROOT) or root == OUTPUT_ROOT:
        parser.error("Use a fresh physical directory under D:/Logs/HRI-Eval/c3_v2")
    if root.relative_to(OUTPUT_ROOT).parts[0] in ("demo", "demo_v2", "assets"):
        parser.error("Use a separate output directory for Mode B")
    if root.exists() and any(root.iterdir()):
        parser.error("Mode B recording output already contains files")
    profile = replace(Profile.load(), width=1920, height=1080, spectator_width=640, spectator_height=360,
                      output=str(root), package_bytes=3 * GIB // 2)
    storage = Storage(root, profile, enforce_output=False)
    human_snapshot = human.mock_snapshot if mock else human.tier
    human_limit = replace(human.role, ceiling=quote["human_episode_ceiling_micro"])
    ledger = _new_ledger(root, f"mode_b_{args.mode}", prices, ceiling, budget,
                         roles=dict(robot=robot_limit, human=human_limit),
                         bindings={ROBOT: (robot.name, robot.name), HUMAN: (human.tier, human_snapshot)})
    print(json_bytes(quote).decode().strip(), flush=True)
    if mock:
        robot_transport, human_transport, turns = mock_transports(robot.name)
    else:
        robot_transport, human_provider, turns = _live_transport(), _live_transport(), 32

        def human_transport(payload):
            return human_provider("responses", payload)

    try:
        if remote is not None:
            remote.reset()
        evidence = record_episode(storage, robot, ledger, robot_transport, human_transport,
                                  mock=mock, turns=turns, remote=remote)
    finally:
        if remote is not None:
            remote.close()
    storage.write("episode_evidence.json", json_bytes(evidence))
    archive_stereo(storage, SCENE_NAME)
    model = mj.MjModel.from_binary_path(str(storage.path("compiled_model.mjb")))
    video, _, _ = scene_render(storage, SCENE_NAME, evidence, model, reference=True)
    video_name = SCENE_NAME + ".mp4"
    artifacts = {path.name: dict(bytes=path.stat().st_size, sha256=file_sha256(path),
                                 provenance=RECORDED if path.name == video_name else ORIGINAL)
                 for path in storage.files()}
    artifacts[video_name].update(video)
    manifest = dict(schema="hri.c3.demo.v2", complete=True, anti_leak_verified=False,
                    official_ranking_eligible=False, mode=args.mode, decision_mode=evidence["decision_mode"],
                    perception_backend=evidence["perception_backend"],
                    paid_api_calls=0 if mock else len(ledger.requests()), quote=quote,
                    accounts=evidence["accounts"], profile=asdict(profile), artifacts=artifacts,
                    scene_xml_sha256=file_sha256(SCENE), calibration_sha256=file_sha256(CALIBRATION),
                    mujoco=mj.__version__, sources={name: file_sha256(ROOT / name) for name in (
                        "ops/c3/render_dual_llm_demo.py", "ops/c3/render_demo.py", "c3_demo_render.py",
                        "c3_agents.py", "c3_human_llm.py", "c3_biomech.py", "c3_safety_physics.py", "c3_audit.py")})
    verify_manifest(root, manifest)
    storage.write("recording_manifest.json", json_bytes(manifest))
    print(json_bytes(dict(video=video, decision_mode=evidence["decision_mode"], accounts=evidence["accounts"],
                          paid_api_calls=manifest["paid_api_calls"])).decode().strip(), flush=True)


if __name__ == "__main__":
    main()
