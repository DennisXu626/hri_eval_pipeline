"""Drive the agent/environment loop and record each episode."""

import argparse
import inspect
import json
import os
import tomllib
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from PIL import Image

from agents import (
    MAX_RAW_CHARS, AgentProviderError, OpenAICompatibleVLMAgent, _AdapterProviderError,
    _redact_credential, load_class,
)
from contracts import Action, ActionFormatError, Observation

ROOT = Path(__file__).resolve().parent


def save_observation(episode_dir: Path, index: int, observation: Observation) -> dict:
    frame = f"frames/{index:03d}_robot_head.png"
    (episode_dir / frame).write_bytes(observation.rgb["robot_head"])
    return {"frames": {"robot_head": frame}, "public_state": observation.public_state_dict()}


def save_replay_gif(episode_dir: Path) -> str | None:
    frame_paths = sorted((episode_dir / "frames").glob("*_robot_head.png"))
    if not frame_paths:
        return None
    images = []
    try:
        for path in frame_paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB"))
        gif_name = "episode.gif"
        images[0].save(
            episode_dir / gif_name,
            save_all=True,
            append_images=images[1:],
            duration=750,
            loop=0,
        )
        return gif_name
    finally:
        for img in images:
            img.close()


def _redact_env_info(value, api_key: str | None):
    if not api_key:
        return value
    if isinstance(value, str):
        return _redact_credential(value, api_key)
    if isinstance(value, dict):
        return {
            _redact_env_info(name, api_key): _redact_env_info(item, api_key)
            for name, item in value.items()
        }
    if isinstance(value, list):
        return [_redact_env_info(item, api_key) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_env_info(item, api_key) for item in value)
    return value


def run_episode(
    episode_dir: Path, seed: int, agent_class, agent_options: dict,
    env_class, env_options: dict, max_decisions: int, evaluator,
) -> dict:
    (episode_dir / "frames").mkdir(parents=True)
    trajectory = []
    env = agent = observation = current = decision = None
    env_info = {}
    steps = 0
    status, error = "decision_limit", None
    operation = "Environment reset"
    failure_status = "env_error"

    with (episode_dir / "trajectory.jsonl").open("w", encoding="utf-8") as log:
        def record(row: dict) -> None:
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            trajectory.append(row)

        try:
            try:
                parameter = inspect.signature(env_class.__init__).parameters.get("episode_dir")
            except (TypeError, ValueError):
                parameter = None  # Some extension constructors expose no signature.
            if parameter and parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY):
                env_options = {**env_options, "episode_dir": episode_dir}
            env = env_class(**env_options)
            observation = env.reset(seed=seed)
            current = save_observation(episode_dir, 0, observation)
            record({"type": "reset", "observation": current})
            operation, failure_status = "Agent initialization", "agent_error"
            api_key_env = agent_options.get("api_key_env")
            api_key = os.environ.get(api_key_env, "").strip() if isinstance(api_key_env, str) else ""
            agent = agent_class(**agent_options)
            if type(agent) is OpenAICompatibleVLMAgent:
                # Use the credential the adapter resolved, including the local auth fallback.
                api_key = agent._api_key

            for index in range(max_decisions):
                operation, failure_status = "Agent decision", "agent_error"
                decision = {
                    "type": "decision",
                    "index": index,
                    "observation": current,
                    "action": None,
                    "sim_time_before_s": observation.sim_time_s,
                    "sim_time_after_s": observation.sim_time_s,
                }
                action = agent.act(observation)
                if not isinstance(action, Action):
                    raise ActionFormatError("Agent must return an Action.")
                logged_action = asdict(action)
                # Redact model text in the recorded copy while preserving the action sent to the environment.
                for field in ("say", "cue"):
                    logged_action[field] = _redact_credential(logged_action[field], api_key)
                decision["action"] = logged_action
                operation, failure_status = "Environment step", "env_error"
                result = env.step(action)
                steps += 1
                # Sanitize the logged copies before they reach the trajectory or summary.
                reason = _redact_credential(result.reason, api_key)
                env_info = _redact_env_info(result.info, api_key)
                observation = result.observation
                current = save_observation(episode_dir, steps, observation)
                decision.update(
                    status=result.status,
                    reason=reason,
                    done=result.done,
                    info=env_info,
                    sim_time_after_s=observation.sim_time_s,
                    next_observation=current,
                )
                record_decision(record, decision, agent)
                decision = None
                if result.status == "failed":
                    status, error = "env_error", reason or "Environment step failed."
                    break
                if result.done:
                    status = "completed"
                    break
        except AgentProviderError as exc:
            status, error = "provider_error", "Agent provider request failed."
            if type(exc) is _AdapterProviderError:
                error = str(exc)
        except ActionFormatError:
            status, error = "format_error", "Agent returned an invalid action."
        except Exception as exc:
            status, error = failure_status, f"{operation} failed ({type(exc).__name__})."
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:
                    if error is None:
                        status, error = "env_error", "Environment close failed."
        if decision is not None:
            decision.update(status=status, reason=error, done=False, info={}, next_observation=None)
            # A failed agent decision may leave unvalidated diagnostics in the plugin.
            record_decision(record, decision, agent if decision["action"] is not None else None)
        record({
            "type": "terminal",
            "status": status,
            "error": error,
            "steps": steps,
            "observation": current,
            "env_result": env_info,
        })

    replay_gif = save_replay_gif(episode_dir)
    episode = {
        "seed": seed,
        "directory": episode_dir.name,
        "status": status,
        "steps": steps,
        "env_success": env_info.get("success"),
        "env_info": env_info,
        "replay_gif": replay_gif,
        "error": error,
    }
    if evaluator is not None:
        try:
            evaluate = evaluator().evaluate if inspect.isclass(evaluator) else evaluator
            evaluation = evaluate(trajectory)
            if not isinstance(evaluation, dict):
                raise TypeError("Evaluator must return a dict.")
            json.dumps(evaluation, allow_nan=False)
            episode["evaluation"] = evaluation
        except Exception:
            episode["evaluation_error"] = "Evaluator failed."
            if error is None:
                episode.update(status="evaluator_error", error=episode["evaluation_error"])
    return episode


def record_decision(record, decision: dict, agent) -> None:
    # Plugins, including subclasses, can supply arbitrary diagnostic values.
    raw = usage = None
    if type(agent) is OpenAICompatibleVLMAgent:
        raw, usage = agent.last_raw_response, agent.last_usage
    record({
        **decision,
        "raw_model_reply": raw[:MAX_RAW_CHARS] if isinstance(raw, str) else None,
        "usage": usage,
    })


def print_summary(summary: dict, run_dir: Path) -> None:
    rows = [("Seed", "Agent", "Model", "Steps", "Status", "Env success", "Error")]
    for episode in summary["episodes"]:
        success = episode["env_success"]
        rows.append((
            str(episode["seed"]), summary["agent"], summary["model"] or "-",
            str(episode["steps"]), episode["status"],
            str(success).lower() if success is not None else "-", episode["error"] or "-",
        ))
    widths = [max(map(len, column)) for column in zip(*rows)]
    for index, row in enumerate(rows):
        print(" | ".join(value.ljust(width) for value, width in zip(row, widths)).rstrip())
        if index == 0:
            print("-+-".join("-" * width for width in widths))
    print(f"Run directory: {run_dir}")


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "profiles.toml")
    parser.add_argument("--agent", help="Agent profile (C1 accepts only sensor_probe).")
    parser.add_argument("--env", default="mock", help="Environment profile or module:ClassName.")
    parser.add_argument("--episodes", type=positive_int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-decisions", type=positive_int, default=10)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--model", help="Override the model in the selected agent profile.")
    args = parser.parse_args(argv)

    try:
        with args.config.open("rb") as stream:
            config = tomllib.load(stream)
        env_options = dict(config.get("envs", {}).get(args.env, {}))
        env_default = "mock_env:MockForkHandoverEnv" if args.env == "mock" else args.env
        env_spec = env_options.pop("class", env_default)
        if (args.env == "mujoco_fork_strict" or env_spec == "mujoco_env:StrictStereoProbe"
                or env_options.get("observation_regime") == "hardware_stereo_only"):
            if (env_spec != "mujoco_env:StrictStereoProbe" or
                    env_options.get("observation_regime") != "hardware_stereo_only" or
                    args.agent not in (None, "sensor_probe") or args.episodes not in (None, 1)
                    or args.model or args.seed or config.get("evaluator")):
                parser.error("C1 requires a single seed-0 sensor_probe without agents or evaluators.")
            from c1_probe import Output, playback
            probe = load_class(env_spec)(**env_options)
            output = Output(args.output_dir / f"probe-{uuid4().hex[:12]}")
            result = playback(probe, output)
            print(f"hardware_stereo_only sensor probe: {output.root}")
            return int(result["max_error"] >= 1e-8)
        args.agent = args.agent or "dummy"
        args.episodes = args.episodes or 2
        agent_options = dict(config.get("agents", {})[args.agent])
        agent_spec = agent_options.pop("class")
        agent_class = load_class(agent_spec)
        env_class = load_class(env_spec)
        evaluator_spec = config.get("evaluator")
        evaluator = load_class(evaluator_spec) if evaluator_spec else None
    except (OSError, ValueError, KeyError, TypeError, ImportError, AttributeError):
        parser.error("Could not load the configuration, profile, or plugin class.")
    if args.model is not None:
        agent_options["model"] = args.model
    model = agent_options.get("model")
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid4().hex[:8]}"
    run_dir = args.output_dir / run_id
    # Save only named run metadata, not the profile or its constructor options.
    summary = {
        "run_id": run_id,
        "agent": args.agent,
        "agent_class": agent_spec,
        "env": args.env,
        "env_class": env_spec,
        "model": model,
        "evaluator": evaluator_spec,
        "observation_regime": "rgb_plus_current_state",
        "seed": args.seed,
        "max_decisions": args.max_decisions,
        "episodes": [],
    }
    try:
        run_dir.mkdir(parents=True)
        for index in range(args.episodes):
            seed = args.seed + index
            episode = run_episode(
                run_dir / f"episode_{index}_seed_{seed}", seed, agent_class, agent_options,
                env_class, env_options, args.max_decisions, evaluator,
            )
            summary["episodes"].append(episode)
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    except OSError:
        parser.exit(2, "Could not write run artifacts. Check the output directory.\n")
    print_summary(summary, run_dir)
    return int(any(episode["status"] != "completed" for episode in summary["episodes"]))


if __name__ == "__main__":
    raise SystemExit(main())
