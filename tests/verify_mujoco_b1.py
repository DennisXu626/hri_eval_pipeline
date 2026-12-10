"""Native-host B1 acceptance check. Runs two physical episodes and decodes the Dummy movie."""

import argparse
import json
import sys
import traceback
from contextlib import closing
from dataclasses import asdict
from pathlib import Path

import h5py
import imageio_ffmpeg
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import runner
from contracts import Action
from mujoco_env import MuJoCoForkHandoverEnv, NATIVE_CHECKS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def native_evidence(directory):
    native = directory / "native"
    evidence = {
        "episode_dir": str(directory),
        "video": str(directory / "handover.mp4"),
        "files": {p.name: str(p) for p in sorted(native.glob("*")) if p.is_file()},
    }
    for key, filename in (("audit", "handover_checks.json"), ("replay", "replay.json"), ("events", "events.json")):
        if filename in evidence["files"]:
            evidence[key] = read_json(native / filename)
    return evidence


def authorization(output, metrics):
    directory = output / "auth_check"
    metrics.update(episode_dir=str(directory), decisions=[])
    env = MuJoCoForkHandoverEnv(episode_dir=directory)
    try:
        obs = env.reset(seed=0)

        def act(skill, expected="executed"):
            nonlocal obs
            before = obs.sim_time_s
            result = env.step(Action(skill))
            obs = result.observation
            elapsed = obs.sim_time_s - before
            metrics["decisions"].append(dict(
                skill=skill, status=result.status, reason=result.reason, done=result.done,
                time_s=obs.sim_time_s, advanced_ticks=round(elapsed * 50),
                transfer=asdict(obs.transfer), info=result.info,
                release_events=sum(e["after"] == "robot_release" for e in env.policy.events),
                retreat_events=sum(e["after"] == "retreat" for e in env.policy.events),
            ))
            assert result.status == expected, f"{skill}: {result.status}: {result.reason}"
            if skill == "wait":
                assert abs(elapsed - .50) < 1e-8 and not result.done, metrics["decisions"][-1]
            return result

        act("pickup")
        assert obs.transfer.robot_holds and env.policy.phase == "pickup" and not env.policy.events
        # Native pickup requires 0.12 s of continuous readiness. Hand the next
        # command on that very tick to the caller, before advancing the plant.
        pickup_time = obs.sim_time_s
        assert abs(pickup_time - env.policy.since - .12) < 1e-8
        act("present_handle")
        assert env.policy.events[0]["time"] == pickup_time
        presented = obs.sim_time_s
        act("robot_release", "rejected")
        assert obs.sim_time_s == presented and obs.transfer.robot_holds
        while obs.transfer.shared_support_s < .30:
            act("wait")
        shared_before = obs.transfer.shared_support_s
        act("wait")
        assert obs.transfer.robot_holds and not obs.transfer.human_retains
        assert obs.transfer.shared_support_s >= shared_before + .5 - 1e-8
        assert metrics["decisions"][-1]["release_events"] == 0 and not hasattr(env.policy, "release_goal")

        act("robot_release")
        assert obs.transfer.human_retains and metrics["decisions"][-1]["release_events"] == 1
        hold_start = round(obs.sim_time_s * 50)
        release_pose = env.policy.release_p.copy()
        act("wait")
        assert env.policy.phase == "human_retention" and obs.transfer.human_retains
        assert metrics["decisions"][-1]["retreat_events"] == 0 and not hasattr(env.policy, "retreat_fit")
        terminal = act("retreat")
        assert terminal.done and terminal.info.get("success") is True, terminal.info
        # Check every commanded palm target in the deliberate post-release wait.
        commands = read_json(directory / "native" / "actions.json")[hold_start:hold_start + 25]
        targets = np.asarray([cmd["right"]["position"] for cmd in commands])
        assert targets.shape == (25, 3)
        drift = float(np.linalg.norm(targets - release_pose, axis=1).max())
        metrics["post_release_wait_max_command_displacement_m"] = drift
        assert drift == 0, f"Palm moved {drift} m during post-release wait"
        assert metrics["decisions"][-1]["release_events"] == metrics["decisions"][-1]["retreat_events"] == 1
    finally:
        env.close()
        metrics.update(native_evidence(directory))


def decode_video(video, output, terminal_time, events, metrics):
    event_time = {e["after"]: e["time"] for e in events}
    targets = {
        round((event_time["present_handle"] - .12) * 25): "pickup",
        round(event_time["robot_release"] * 25): "handover",
        round((event_time["complete"] - .12) * 25): "retreat",
    }
    previews = {}
    count = 0
    with closing(imageio_ffmpeg.read_frames(str(video), pix_fmt="rgb24")) as frames:
        meta = next(frames)
        metrics.update(codec=meta["codec"], fps=meta["fps"], size=meta["size"], terminal_sim_time_s=terminal_time)
        assert meta["size"] == (960, 480) and meta["fps"] == 25 and meta["codec"] == "h264", meta
        for index, raw in enumerate(frames):
            frame = np.frombuffer(raw, dtype=np.uint8).reshape(480, 960, 3)
            # Exclude the overlay and test each camera independently.
            for panel in (frame[26:, :480], frame[26:, 480:]):
                assert np.ptp(panel) > 0, f"Blank camera panel at frame {index}"
            if index in targets:
                name = targets[index]
                path = output / f"preview_{name}.png"
                Image.fromarray(frame).save(path)
                with Image.open(path) as png:
                    png.load()
                    assert png.size == (960, 480)
                previews[name] = dict(path=str(path), frame_index=index, time_s=index / 25)
            count += 1
    metrics.update(decoded_frames=count, expected_frames=1 + round(terminal_time * 50) // 2,
                   decoded_duration_s=count / 25, previews=previews)
    assert abs(count - terminal_time * 25) <= 3, metrics
    assert count == metrics["expected_frames"] and len(previews) == 3, metrics


def dummy(output, metrics):
    existing = set(output.glob("*/summary.json"))
    code = runner.main(["--env", "mujoco_fork", "--agent", "dummy", "--episodes", "1", "--seed", "0",
                        "--max-decisions", "25", "--output-dir", str(output)])
    summary_path, = set(output.glob("*/summary.json")) - existing
    episode, = read_json(summary_path)["episodes"]
    directory = summary_path.parent / episode["directory"]
    metrics.update(exit_code=code, summary=str(summary_path), episode=episode,
                   episode_dir=str(directory), trajectory=str(directory / "trajectory.jsonl"))
    metrics.update(native_evidence(directory))
    assert code == 0 and episode["status"] == "completed" and episode["env_success"] is True, episode
    info = episode["env_info"]
    assert info["evidence_source"] == "mujoco" and info["fresh_replay"] is True
    assert all(info[key] is True for key in NATIVE_CHECKS), info
    assert metrics["audit"]["passed"] is True and metrics["replay"]["passed"] is True
    assert (directory / info["native_report"]).resolve() == directory / "native" / "handover_checks.json"
    with h5py.File(directory / "native" / "trajectory.h5") as trajectory:
        terminal_time = float(trajectory["terminal_time"][()])
        metrics["control_ticks"] = len(trajectory["time"])
    records = [json.loads(line) for line in Path(metrics["trajectory"]).read_text(encoding="utf-8").splitlines()]
    assert records[-1]["env_result"] == info
    assert abs(records[-1]["observation"]["public_state"]["sim_time_s"] - terminal_time) < 1e-8
    head_frames = sorted((directory / "frames").glob("*_robot_head.png"))
    assert len(head_frames) == episode["steps"] + 1
    for path in head_frames:
        with Image.open(path) as frame:
            assert (frame.format, frame.mode, frame.size) == ("PNG", "RGB", (320, 240))
            assert np.ptp(np.asarray(frame)) > 0, path
    metrics["head_frames"] = [str(p) for p in head_frames]
    metrics["decisions"] = [
        dict(skill=row["action"]["skill"], status=row["status"], time_s=row["sim_time_after_s"])
        for row in records if row["type"] == "decision"
    ]
    metrics["movie"] = {}
    decode_video(directory / info["video"], output, terminal_time, metrics["events"], metrics["movie"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    report_path = args.report.resolve()
    output.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report = dict(passed=False, output_dir=str(output), report=str(report_path))
    for name, check in (("authorization", authorization), ("dummy", dummy)):
        metrics = report[name] = {"passed": False}
        try:
            check(output, metrics)
            metrics["passed"] = True
        except Exception as exc:
            metrics["error"] = f"{type(exc).__name__}: {exc}"
            traceback.print_exc()
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    report["passed"] = all(report[k]["passed"] for k in ("authorization", "dummy"))
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"B1 host verification passed={report['passed']}. Report: {report_path}", flush=True)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
