"""Bounded C1 playback and evidence storage. No agent receives replay context."""

import json
import os
from pathlib import Path
import shutil
import time

from agents import hardware_png
from hardware_contracts import HardwareObservation

B2 = Path(r"D:\HRI benchmark\runtime_b\runs_b2\20261210T144626Z-65c8a0f3\episode_0_seed_0\native")
TICKS = (0, 342, 656, 880)  # selected 25 Hz exposures on the 50 Hz command clock
CAP = 512 * 2**20
RESERVE = 10 * 2**30


class Output:
    """Fresh episode only. Check physical destinations and exact byte budgets before writing."""

    def __init__(self, root):
        self.root = Path(root).resolve()
        if os.name != "nt" or self.root.drive.upper() != "D:":
            raise ValueError("Physical D: output required")
        parent = self.root
        while not parent.exists():
            parent = parent.parent
        if shutil.disk_usage(parent).free < RESERVE + 2**20:
            raise OSError("D: reserve")
        self.root.mkdir(parents=True, exist_ok=True)
        if self.root.resolve(strict=True) != self.root or any(self.root.iterdir()):
            raise ValueError("Use a new empty physical episode directory")
        self.check()

    def check(self, extra=0):
        used = 0
        for path in self.root.rglob("*"):
            if path.resolve(strict=True) != path:
                raise ValueError("Redirected C1 output")
            if path.is_file():
                used += path.stat().st_size
        free = shutil.disk_usage(self.root).free
        if used + extra > CAP or free < RESERVE + extra + 65536:
            raise OSError("C1 output budget exceeded")
        return used, free

    def write(self, relative, content):
        path = self.root / relative
        resolved = path.resolve()
        if resolved != path or not resolved.is_relative_to(self.root):
            raise ValueError("Invalid artifact path")
        self.check(len(content))
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.parent.resolve(strict=True) != path.parent:
            raise ValueError("Invalid output parent")
        with path.open("xb") as stream:
            stream.write(content)
        self.check()
        return path

    def json(self, relative, data):
        return self.write(relative, json.dumps(data, indent=2, allow_nan=False).encode())


def save_public(output, tick, obs):
    if type(obs) is not HardwareObservation or tick not in TICKS:
        raise ValueError("Unexpected evidence")
    packet = obs.to_public_dict()
    for camera, rgb in zip(packet["cameras"], obs.rgb):
        frame = f"frames/{tick:04d}_{camera['name'].removeprefix('robot_')}.png"
        output.write("public/" + frame, hardware_png(rgb))
        camera["frame"] = frame
    output.json(f"public/{tick:04d}.json", packet)


def playback(probe, output, native=B2, inspect_sample=None):
    """Privately replay every saved B2 action. Compare pre-command and terminal states."""
    import h5py
    import numpy as np
    from mujoco_sensors import overlay_xml

    start = time.monotonic()
    scene = (probe.prepared / "scene.xml").read_bytes()
    config = (probe.prepared / "execution.json").read_bytes()
    if scene != (native / "scene.xml").read_bytes() or config != (native / "execution.json").read_bytes():
        raise ValueError("Expected nominal B2 inputs")
    xml = output.write("private/scene.xml", overlay_xml(scene))
    output.write("private/execution.json", config)
    actions = json.loads((native / "actions.json").read_bytes())
    inputs = json.loads((native / "human_inputs.json").read_bytes())
    if len(actions) != len(inputs) or not max(TICKS) < len(actions) <= 2200:
        raise ValueError("Unexpected playback length")
    errors = dict.fromkeys(("qpos", "qvel", "ctrl", "mocap_pos", "mocap_quat", "time"), 0.)
    with h5py.File(native / "trajectory.h5", "r") as saved, probe.open(xml, json.loads(config)):
        if len(saved["time"]) != len(actions):
            raise ValueError("Incomplete trajectory")
        traces = {k: saved["ctrl_before_command" if k == "ctrl" else k][:] for k in errors}
        for tick in range(len(actions) + 1):
            if time.monotonic() - start > 900:
                raise TimeoutError("C1 command playback exceeded 15 minutes")
            data = probe.env.data
            for key in errors:
                expected = saved["terminal_" + key][()] if tick == len(actions) else traces[key][tick]
                delta = float(np.max(np.abs(expected - getattr(data, key))))
                if not np.isfinite(delta):
                    raise FloatingPointError("Nonfinite playback")
                errors[key] = max(errors[key], delta)
            if tick in TICKS:
                obs = probe.capture()
                save_public(output, tick, obs)
                output.json(f"private/{tick:04d}.json", {k: np.asarray(getattr(data, k)).tolist() for k in errors})
                if inspect_sample is not None:
                    inspect_sample(probe, tick, obs)
            if tick == len(actions):
                break
            if tick % 200 == 0:
                used, free = output.check()
                print(f"Replay {tick}/{len(actions)}, {used} bytes, {free} free", flush=True)
            probe.advance(actions[tick], inputs[tick])
    result = dict(native_source=str(native), steps=len(actions), maximum_errors=errors,
                  max_error=max(errors.values()), tactile_samples=probe.pads.count)
    output.json("private/replay.json", result)
    return result
