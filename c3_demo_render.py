"""Private visualization and evidence storage. No policy or live simulation imports."""

from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from math import ceil, hypot, isfinite
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from time import perf_counter
from zipfile import ZipFile

import cv2
import imageio_ffmpeg
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont


FRAME_MS = 20
FPS = 50
TACTILE_LATENCY_MS = 20
GIB = 1024**3
PROFILE = Path(__file__).with_name("profiles_demo.toml")
OUTPUT = Path("D:/Logs/HRI-Eval/c3_v2/demo")
ORIGINAL = "ORIGINAL EXECUTION RECORDING"
RECORDED = "RECORDED-STATE RENDER"
COMMAND = "DETERMINISTIC COMMAND REPLAY"
COUNTERFACTUAL = "COUNTERFACTUAL GEOMETRY REPLAY"
PROVENANCE = frozenset((ORIGINAL, RECORDED, COMMAND, COUNTERFACTUAL))
HEAD = ("robot_head_left", "robot_head_right")
PADS = tuple(f"{side}_{digit}_elastomer" for side in ("left", "right")
             for digit in ("thumb", "index", "middle", "ring", "pinky"))
SOURCES = ("scripted", "frozen", "live", "mock", "local reflex", "baseline receiver", "counterfactual fixture")
STATE = mj.mjtState.mjSTATE_INTEGRATION
BACKGROUND, PANEL, LINE = "#0d1420", "#162231", "#35475b"
WHITE, MUTED, CYAN, RED, GREEN, GOLD = "#f4f7fb", "#b8cadb", "#84deff", "#ff818b", "#83e0af", "#ffd17d"
FUNCTIONAL_GROUPS = (
    ("Finger flexors", ("FDPI", "FDPM", "FDSI", "FDSM"), GREEN),
    ("Finger extensors", ("EDCI", "EDCM"), CYAN),
    ("Wrist flexors", ("FCR", "FCU"), GOLD),
    ("Wrist extensors", ("ECRL", "ECRB", "ECU"), "#eea4dc"),
    ("Elbow flexors", ("BIClong_r", "BICshort_r", "BRA_r"), "#afaafe"),
    ("Shoulder stabilization", ("SUPSP_r", "INFSP_r"), "#ffa587"),
)


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=True, allow_nan=False, sort_keys=True,
                       separators=(",", ":")) + "\n").encode()


def file_sha256(path):
    with path.open("rb") as stream:
        digest = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        return digest.hexdigest()


@dataclass(frozen=True)
class Profile:
    width: int
    height: int
    fps: int
    spectator_width: int
    spectator_height: int
    bitrate_bps: int
    max_scene_ms: int
    max_overview_ms: int
    peak_hold_ms: int
    output: str
    reserve_bytes: int
    scene_bytes: int
    package_bytes: int

    @classmethod
    def load(cls, path=PROFILE):
        raw = tomllib.loads(Path(path).read_text(encoding="utf8"))
        if raw.keys() != {"video", "storage"}:
            raise ValueError("Unexpected demo profile sections")
        profile = cls(**raw["video"], **raw["storage"])
        if (profile.fps != FPS or (profile.width, profile.height) not in ((2560, 1440), (1920, 1080))
                or not 320 <= profile.spectator_width <= 1280 or not 180 <= profile.spectator_height <= 960
                or not 0 < profile.bitrate_bps <= 20_000_000 or not 20 <= profile.max_scene_ms <= 44000
                or not 20 <= profile.max_overview_ms <= 140000 or not 20 <= profile.peak_hold_ms <= 2000
                or profile.reserve_bytes < 25 * GIB or not 0 < profile.scene_bytes <= 3 * GIB // 2
                or not profile.scene_bytes <= profile.package_bytes <= 6 * GIB):
            raise ValueError("Demo profile exceeds its fixed resource or clock limits")
        return profile


class RecordingLimit(RuntimeError):
    pass


class Storage:
    """Quota shared by recordings, the video encoder and ancillary artifacts."""

    def __init__(self, root, profile, *, enforce_output=True):
        self.root = Path(root).resolve()
        self.profile = profile
        if enforce_output and (self.root != OUTPUT or self.root.drive.upper() != "D:"):
            raise ValueError("Demo output must resolve to the designated physical D-drive path")
        self.check()
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, relative):
        target = self.root / relative
        if target != target.resolve() or not target.is_relative_to(self.root) or target == self.root:
            raise ValueError("Demo artifact escapes its output directory")
        return target

    def files(self):
        for entry in self.root.rglob("*"):
            if entry != entry.resolve():
                raise ValueError("Linked path in the demo package")
            if entry.is_file():
                yield entry

    def check(self, additional=0, scene=None):
        paths = list(self.files())
        total = sum(path.stat().st_size for path in paths)
        used = sum(path.stat().st_size for path in paths if scene and path.name.startswith(scene + "."))
        parent = next(path for path in (self.root, *self.root.parents) if path.exists())
        if (additional < 0 or total + additional > self.profile.package_bytes
                or (scene and used + additional > self.profile.scene_bytes)
                or shutil.disk_usage(parent).free - additional < self.profile.reserve_bytes):
            raise RecordingLimit("Demo storage limit or free-space reserve")

    def write(self, relative, payload, scene=None):
        self.check(len(payload), scene)
        with self.path(relative).open("xb") as stream:
            stream.write(payload)


class Recording:
    """Single-use sink for detached state, command and sensor evidence."""

    def __init__(self, storage, scene, state, command_width):
        self.storage, self.scene = storage, scene
        self.state_width = len(state)
        self.command_width = command_width
        self.states, self.commands, self.tactile, self.captures = [], [], [], []
        self._step_count = 0
        self._pending = self.state_width * 8 + 4096
        self._last_capture_ms = -1
        self.storage.check(self._pending, self.scene)
        self._add_state(0, state)

    def _add_state(self, ms, values):
        array = np.array(values, dtype="<f8", copy=True)
        if array.shape != (self.state_width,) or not np.isfinite(array).all():
            raise ValueError("Malformed integration state")
        self.states.append((ms, array))

    def step(self, ms, command):
        values = np.array(command, dtype="<f8", copy=True)
        if (ms != self._step_count or values.shape != (self.command_width,) or not np.isfinite(values).all()):
            raise ValueError("Malformed command clock or vector")
        if ms >= self.storage.profile.max_scene_ms:
            raise RecordingLimit("Scene recording duration limit")
        if ms % FRAME_MS == 0:
            # Reserve one whole tick before accepting its first command. A
            # cap stop can still seal every prior tick and the integrity index.
            next_tick = FRAME_MS * (values.nbytes + 8) + self.state_width * 8 + 16384
            self.storage.check(self._pending + next_tick, self.scene)
        self.commands.append(values)
        self._step_count += 1
        self._pending += values.nbytes + 8

    def tick(self, ms, state):
        if ms != len(self.states) * FRAME_MS or ms != self._step_count:
            raise ValueError("Missing or off-grid completed control tick")
        self._add_state(ms, state)
        self._pending += self.states[-1][1].nbytes

    def released(self, pads):
        for packet in pads:
            rows = [w.to_public_dict() for w in packet]
            if tuple(row["pad"] for row in rows) != PADS:
                raise ValueError("Expected all ten channels of a released tactile packet")
            sample_ms = round(1000 * rows[0]["timestamp_s"])
            entry = dict(sample_ms=sample_ms, release_ms=sample_ms + TACTILE_LATENCY_MS, pads=rows)
            if (sample_ms < 0 or entry["release_ms"] > self._step_count
                    or (self.tactile and sample_ms <= self.tactile[-1]["sample_ms"])
                    or any(abs(1000 * row["timestamp_s"] - sample_ms) > 1e-6 for row in rows)):
                raise ValueError("Tactile evidence violates the released ten-pad contract")
            self.tactile.append(entry)
            self._pending += len(json_bytes(entry)) + 1

    def capture(self, observation, *, circulation):
        if circulation not in ("scripted controller", "live controller"):
            raise ValueError("Unsupported stereo capture provenance")
        ms = round(observation.timestamp_s * 1000)
        if ms == self._last_capture_ms:
            return
        if (ms < self._last_capture_ms or ms > self._step_count or ms % FRAME_MS
                or tuple(camera.name for camera in observation.cameras) != HEAD
                or len(observation.rgb) != 2):
            raise ValueError("Invalid or future head stereo capture")
        views, files = [], []
        for name, rgb in zip(HEAD, observation.rgb, strict=True):
            buffer = BytesIO()
            Image.frombytes("RGB", (1280, 960), rgb).save(buffer, "PNG", compress_level=3)
            relative = f"{self.scene}.stereo-{ms:05d}-{name.removeprefix('robot_head_')}.png"
            files.append((relative, buffer.getvalue()))
            views.append(dict(camera=name, path=relative, rgb_sha256=sha256(rgb).hexdigest()))
        self.storage.check(self._pending + sum(len(encoded) for _, encoded in files) + 512, self.scene)
        for relative, encoded in files:
            self.storage.write(relative, encoded, self.scene)
        self._last_capture_ms = ms
        self.captures.append(dict(at_ms=ms, cameras=views, circulation=circulation))
        self._pending += 512

    def finish(self, *, complete):
        """Persist bounded partial evidence too. No status is fed back to policy."""
        states = np.stack([state for _, state in self.states]).astype("<f8", copy=False)
        commands = np.asarray(self.commands, dtype="<f8").reshape(-1, self.command_width)
        complete = bool(complete and self.states[-1][0] == self._step_count)
        metadata = dict(provenance=ORIGINAL, complete=complete, state_type="mjSTATE_INTEGRATION",
                        dtype="<f8", state_ms=[ms for ms, _ in self.states],
                        state_width=self.state_width, command_ms=list(range(self._step_count)),
                        command_width=self.command_width, command_fields=["ctrl", "mocap_pos", "mocap_quat"],
                        stereo=self.captures, tactile=self.tactile)
        for name, raw in (("states.bin", states.tobytes()), ("commands.bin", commands.tobytes()),
                          ("sensors.json", json_bytes(metadata))):
            self.storage.write(f"{self.scene}.{name}", raw, self.scene)


def archive_stereo(storage, scene):
    """Store sparse original eye PNG bytes in one lossless container per scene."""
    index_name = scene + ".sensors.json"
    index = storage.path(index_name)
    metadata = json.loads(index.read_bytes())
    members = [view["path"] for capture in metadata["stereo"] for view in capture["cameras"]]
    if not members:
        return
    filename = scene + ".stereo.zip"
    archive = storage.path(filename)
    if len(set(members)) != len(members) or any(not name.startswith(scene + ".stereo-") for name in members):
        raise ValueError("Malformed stereo archive membership")
    if not archive.exists():
        buffer = BytesIO()
        with ZipFile(buffer, "w") as packed:
            for name in members:
                packed.writestr(name, storage.path(name).read_bytes())
        storage.write(filename, buffer.getvalue(), scene)
    with ZipFile(archive) as packed:
        if packed.namelist() != members or packed.testzip() is not None:
            raise ValueError("Stereo archive integrity failed")
        if metadata.get("stereo_archive") != filename:
            if any(packed.read(name) != storage.path(name).read_bytes() for name in members):
                raise ValueError("Stereo archive differs from its original capture")
            pending = index_name + ".pending"
            data = json_bytes(dict(metadata, stereo_archive=filename))
            if not storage.path(pending).exists():
                storage.write(pending, data, scene)
            if storage.path(pending).read_bytes() != data:
                raise ValueError("Incomplete stereo archive index")
            storage.path(pending).replace(index)
        for name in members:
            path = storage.path(name)
            if path.exists():
                if packed.read(name) != path.read_bytes():
                    raise ValueError("Loose eye capture differs from the archive")
                path.unlink()


def latest(rows, ms, key):
    index = bisect_right(rows, ms, key=lambda row: row[key])
    return rows[index - 1] if index else None


def evidence_frame(ms):
    """An interval [k,k+1] is first available on the frame ending at or after k+1."""
    if type(ms) is not int or ms < 0:
        raise ValueError("Expected an integer interval start in milliseconds")
    return ms // FRAME_MS + 1


def frame_evidence(safety, contact, ms):
    if type(ms) is not int or ms < 0 or ms % FRAME_MS or ms > len(safety) or len(safety) != len(contact):
        raise ValueError("Off-grid or incomplete evidence")
    start = max(0, ms - FRAME_MS)
    rows = safety[start:ms]
    if any(row[:2] != [k, k + 1] for k, row in enumerate(rows, start)):
        raise ValueError("1 ms evidence clock is discontinuous")
    loads = contact[start:ms]
    return dict(peak_point_n=max((row[0] for row in loads if row[0] is not None), default=None),
                summed_normal_impulse_ns=sum(row[1] for row in loads),
                exposed_tines=sorted({tine for row in rows for tine in row[3]}),
                exposure_ms=sum(bool(row[3]) for row in rows),
                unresolved=sum(row[4] for row in rows))


def biomechanics_panel(projection, proxy, groups, ms):
    """Use named activation envelopes only after the M3a global quality gate."""
    if (projection.get("biomechanics_backend") == "ms_human_700_projection"
            and projection.get("quality_gates_pass") is True and projection.get("accepted_frames", 0) > 0
            and ms >= projection.get("available_ms", float("inf"))):
        names, envelope = projection.get("muscles", ()), projection.get("inferred_muscle_activation")
        if (envelope is not None and len(envelope) == len(names) and len(set(names)) == len(names)
                and all(len(pair) == 2 and 0 <= pair[0] <= pair[1] <= 1 for pair in envelope)):
            values = dict(zip(names, envelope, strict=True))
            mapped = {label: (min(values[n][0] for n in members), max(values[n][1] for n in members))
                      for label, members in groups.items() if members and set(members) <= values.keys()}
            if mapped:
                return dict(label="MS-HUMAN-700  /  VALIDATED PROJECTION", groups=mapped,
                            accepted_frames=projection["accepted_frames"], quality=projection.get("quality", {}))
    clock = proxy.get("timestamp_ms", [])
    start, end = bisect_right(clock, ms - FRAME_MS), bisect_right(clock, ms)
    moments = proxy.get("external_joint_moment_proxy_nm", [])[start:end]
    return dict(label="ANATOMICAL PROXY", wrist_nm=max((hypot(*row[5:7]) for row in moments), default=None),
                elbow_nm=max((abs(row[3]) for row in moments), default=None))


class ActivationWaveforms:
    """Causal display bins of accepted, solved-clock M3a records and proxy moments."""

    def __init__(self, projection, proxy):
        self.onset = proxy.get("contact_onset_ms")
        self.moment = {}
        moments = proxy.get("external_joint_moment_proxy_nm") or []
        for ms, row in zip(proxy.get("timestamp_ms", ()), moments, strict=True):
            end = ceil(ms / FRAME_MS) * FRAME_MS
            self.moment[end] = max(self.moment.get(end, 0.), hypot(*row[5:7]))
        self.bins = {}
        self.loaded_ms = ()
        self.frames = None
        self.quality = {}
        if (projection.get("biomechanics_backend") != "ms_human_700_projection"
                or projection.get("quality_gates_pass") is not True):
            return
        names = projection.get("muscles", ())
        series = projection.get("activation_envelope_series")
        if len(names) != 81 or len(set(names)) != 81 or not series:
            return
        try:
            indices = [[names.index(name) for name in members] for _, members, _ in FUNCTIONAL_GROUPS]
            clock = [row[0] for row in series]
            accepted = [row[0] for row in projection["rows"] if row[1] is True]
            values = np.asarray([row[2] for row in series], dtype=float)
        except (KeyError, IndexError, TypeError, ValueError):
            return
        if (clock != accepted or len(clock) != projection.get("accepted_frames")
                or any(type(ms) is not int or ms < 1 for ms in clock)
                or any(later <= earlier for earlier, later in zip(clock, clock[1:]))
                or values.shape != (len(clock), 81, 2) or not np.isfinite(values).all()
                or np.any(values < 0.) or np.any(values > 1.) or np.any(values[..., 0] > values[..., 1])
                or any(type(row[1]) is not bool for row in series)):
            return
        self.quality = projection.get("quality", {})
        # Each group's band spans its mapped actuators and sensitivity trials.
        self.frames = np.stack([np.stack((values[:, group, 0].min(axis=1),
                                         values[:, group, 1].max(axis=1)), axis=1)
                                for group in indices], axis=1)
        self.clock = np.asarray(clock)
        self.loaded_ms = tuple(row[0] for row in series if row[1])
        self.contact_mask = np.array([row[1] for row in series], dtype=bool)
        for ms, bands in zip(clock, self.frames, strict=True):
            end = ceil(ms / FRAME_MS) * FRAME_MS
            if end not in self.bins:
                self.bins[end] = bands.copy()
            else:
                self.bins[end][:, 0] = np.minimum(self.bins[end][:, 0], bands[:, 0])
                self.bins[end][:, 1] = np.maximum(self.bins[end][:, 1], bands[:, 1])
        # Rejected source samples break the curve at video resolution.
        rejected_bins = {ceil(row[0] / FRAME_MS) * FRAME_MS for row in projection["rows"] if row[1] is not True}
        for ms in rejected_bins:
            self.bins.pop(ms, None)

    def label(self, ms):
        return "MS-HUMAN-700 PROJECTED" if ms in self.bins else "ANATOMICAL PROXY"

    def peaks(self, start, end, *, contact_only=False):
        if self.frames is None:
            return None
        mask = (self.clock >= start) & (self.clock <= end)
        if contact_only:
            mask &= self.contact_mask
        selected = self.frames[mask]
        return {group[0]: float(peak) for group, peak in zip(FUNCTIONAL_GROUPS, selected[..., 1].max(axis=0),
                                                           strict=True)} if len(selected) else None

    def draw(self, draw, box, start, end, *, markers=(), size=18):
        x, y, width, height = box
        left, right = x + round(size * 11.7), x + width
        step = height // 8
        moment_limit = max(.01, max((v for t, v in self.moment.items() if start <= t <= end), default=0.))

        def time_x(t):
            return round(left + (right - left) * (t - start) / max(1, end - start))

        for i, (label, _, color) in enumerate((*FUNCTIONAL_GROUPS, ("External wrist (Nm)", (), WHITE))):
            base = y + (i + 1) * step - 3
            text(draw, (x, base - size - 1), label, size, color)
            draw.line((left, base, right, base), LINE, 1)
            last = None
            for ms in range(ceil(start / FRAME_MS) * FRAME_MS, end + 1, FRAME_MS):
                if i < len(FUNCTIONAL_GROUPS):
                    bounds = self.bins.get(ms)
                    value = None if bounds is None else bounds[i]
                else:
                    moment = self.moment.get(ms)
                    value = None if moment is None else (moment / moment_limit,) * 2
                if value is None:
                    last = None
                    continue
                px = time_x(ms)
                low, high = [base - round(v * (step - 6)) for v in value]
                draw.line((px, low, px, high), color, 2)
                if last is not None:
                    draw.line((*last, px, high), color, 2)
                last = (px, high)
        labels = [(stamp, label) for stamp, label in (*markers, (self.onset, "Contact onset"))
                  if stamp is not None and start <= stamp <= end]
        last_x = [left, left]
        for stamp, label in sorted(labels):
            px = time_x(stamp)
            draw.line((px, y, px, y + 7 * step), GOLD, 2)
            label_width = draw.textlength(label, font=font(size))
            label_x = min(px + 4, right - label_width)
            lane = 0 if label_x >= last_x[0] else 1
            last_x[lane] = label_x + label_width + size // 2
            text(draw, (label_x, y - (lane + 1) * (size + 4)), label, size, GOLD)
        text(draw, (left, y + 7 * step + 1), f"{start / 1000:.2f} s", size, MUTED)
        text(draw, (right - size * 4, y + 7 * step + 1), f"{end / 1000:.2f} s", size, MUTED)
        text(draw, (x, y + 7 * step + 1), f"Wrist scale 0 to {moment_limit:.3f}", size, MUTED)


@contextmanager
def encoder(storage, relative, frames, *, scene=None):
    p = storage.profile
    max_ms = p.max_scene_ms + FRAME_MS if scene else p.max_overview_ms
    if not 0 < frames * FRAME_MS <= max_ms:
        raise RecordingLimit("Video duration limit")
    # Reserve CBR plus a two-second VBV buffer and mux overhead. FFmpeg's
    # independent file limit leaves room for trailer/last packet beyond -fs.
    reserved = ceil(p.bitrate_bps / 8 * (frames / FPS + 2)) + 2 * 1024**2
    storage.check(reserved, scene)
    path = storage.path(relative)
    if path.exists():
        raise FileExistsError(path)
    command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-nostdin", "-n",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{p.width}x{p.height}", "-r", str(FPS),
               "-i", "pipe:0", "-an", "-c:v", "libx264", "-threads", "4", "-preset", "ultrafast",
               "-pix_fmt", "yuv420p", "-crf", "18", "-maxrate", str(p.bitrate_bps),
               "-bufsize", str(2 * p.bitrate_bps), "-frames:v", str(frames), "-fs",
               str(reserved - 1024**2), str(path)]
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL)
    count = 0
    try:
        def frame(image):
            nonlocal count
            if image.mode != "RGB" or image.size != (p.width, p.height) or count >= frames:
                raise ValueError("Invalid encoder frame")
            if count % 50 == 0:
                storage.check(scene=scene)
            process.stdin.write(image.tobytes())
            count += 1

        yield frame
        process.stdin.close()
        if process.wait(timeout=30) or count != frames:
            raise RuntimeError("Incomplete H.264 encoding")
        storage.check(scene=scene)
    finally:
        if not process.stdin.closed:
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)


def verify_video(path, frames, profile):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        reported = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc = int(capture.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode("ascii")
        count = 0
        last_ms = None
        while capture.grab():
            if count >= frames:
                raise ValueError(f"Too many video frames: {path.name}")
            ok, frame = capture.retrieve()
            if not ok or frame.shape != (profile.height, profile.width, 3):
                raise ValueError(f"Unreadable video frame: {path.name} #{count}")
            last_ms = capture.get(cv2.CAP_PROP_POS_MSEC)
            if abs(last_ms - count * FRAME_MS) > 1e-3:
                raise ValueError(f"Wrong decoded frame timestamp: {path.name} #{count}")
            count += 1
        if (count != frames or reported != count or fps != FPS or fourcc not in ("h264", "avc1")
                or last_ms is None):
            raise ValueError(f"Video timing or codec mismatch: {path.name} ({count}, {reported}, {fps}, {fourcc})")
    finally:
        capture.release()
    return dict(frame_count=count, fps=FPS, duration_ms=count * FRAME_MS,
                width=profile.width, height=profile.height, codec="h264", decoded=True)


def verify_manifest(root, manifest):
    if (manifest.get("schema") not in ("hri.c3.demo.v1", "hri.c3.demo.v2") or not manifest.get("complete")
            or manifest.get("anti_leak_verified") is not False
            or manifest.get("official_ranking_eligible") is not False):
        raise ValueError("Incomplete demo manifest")
    root = Path(root).resolve()
    expected = set(manifest["artifacts"])
    found = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if expected != found - {"recording_manifest.json"}:
        raise ValueError("Demo artifact inventory mismatch")
    for name, meta in manifest["artifacts"].items():
        path = root / name
        if (not path.is_relative_to(root) or path != path.resolve() or meta["bytes"] != path.stat().st_size
                or meta["sha256"] != file_sha256(path) or meta["provenance"] not in PROVENANCE):
            raise ValueError(f"Demo artifact integrity mismatch: {name}")


@lru_cache(maxsize=32)
def font(size, bold=False):
    names = ("segoeuib.ttf", "DejaVuSans-Bold.ttf") if bold else ("segoeui.ttf", "DejaVuSans.ttf")
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def text(draw, xy, line, size=28, fill=WHITE, bold=False):
    draw.text(xy, str(line), font=font(size, bold), fill=fill)


def preview(image, source, box):
    fitted = source.copy()
    x, y, w, h = box
    fitted.thumbnail((w, h), Image.Resampling.LANCZOS)
    if fitted.width != w and fitted.height != h:
        scale = min(w / fitted.width, h / fitted.height)
        fitted = fitted.resize((round(fitted.width * scale), round(fitted.height * scale)), Image.Resampling.BICUBIC)
    image.paste(fitted, (x + (w-fitted.width)//2, y + (h-fitted.height)//2))


def number(value, unit="", digits=2):
    return "n/a" if value is None or not isfinite(value) else f"{value:.{digits}f}{unit}"


def action_lines(rows, ms, *, limit=5):
    if any(row["source"] not in SOURCES for row in rows):
        raise ValueError("Unidentified decision stream")
    visible = [row for row in rows if row["at_ms"] <= ms][-limit:]
    return [(f'{row["at_ms"]/1000:06.3f}  {row["action"]}',
             f'{row["source"]}  /  {row["result"]}' if row["completed_ms"] <= ms
             else f'{row["source"]}  /  in progress',
             row.get("display_parameters", "")) for row in visible]


class Spectator:
    """An independent MjData and two free cameras. The input model is offline."""

    def __init__(self, model, profile, overview, closeup):
        self.model, self.data = model, mj.MjData(model)
        self.render = mj.Renderer(model, width=profile.spectator_width, height=profile.spectator_height)
        self.options = mj.MjvOption()
        self.options.geomgroup[4] = 0
        self.options.sitegroup[4] = 0
        self.cameras = []
        for target, distance, azimuth, elevation in (overview, closeup):
            camera = mj.MjvCamera()
            camera.type = mj.mjtCamera.mjCAMERA_FREE
            camera.lookat[:] = target
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            self.cameras.append(camera)

    def views(self, state, *, guards=(), critical=()):
        mj.mj_setState(self.model, self.data, state, STATE)
        mj.mj_forward(self.model, self.data)
        frames = []
        for camera in self.cameras:
            self.render.update_scene(self.data, camera=camera, scene_option=self.options)
            for geom in self.render.scene.geoms[:self.render.scene.ngeom]:
                if geom.objtype == mj.mjtObj.mjOBJ_GEOM:
                    if geom.objid in guards:
                        geom.rgba[:] = [.08, .66, .48, 1.]
                    if geom.objid in critical:
                        geom.rgba[:] = [1., .24, .20, 1.]
            frames.append(Image.fromarray(self.render.render().copy()))
        return tuple(frames)

    def close(self):
        self.render.close()


class Compositor:
    def __init__(self, storage, data, sensors):
        self.storage, self.data, self.sensors = storage, data, sensors
        self.eyes = {}
        self.waveforms = (ActivationWaveforms(data.get("projection", {}), data.get("proxy", {}))
                          if data.get("activation_waveforms") else None)

    def _stereo(self, capture):
        ms = capture["at_ms"]
        if ms not in self.eyes:
            if tuple(view["camera"] for view in capture["cameras"]) != HEAD:
                raise ValueError("Only original calibrated head stereo is admissible")
            images = []
            archive = self.sensors.get("stereo_archive")
            for view in capture["cameras"]:
                location = self.storage.path(view["path"])
                if archive:
                    with ZipFile(self.storage.path(archive)) as packed:
                        location = BytesIO(packed.read(view["path"]))
                with Image.open(location) as eye:
                    if (eye.mode != "RGB" or eye.size != (1280, 960)
                            or sha256(eye.tobytes()).hexdigest() != view["rgb_sha256"]):
                        raise ValueError("Stereo pixels differ from the recorded capture")
                    images.append(eye.copy())
            self.eyes = {ms: tuple(images)}
        return self.eyes[ms]

    def frame(self, state_views, ms):
        p, d = self.storage.profile, self.data
        img = Image.new("RGB", (2560, 1440), BACKGROUND)
        draw = ImageDraw.Draw(img)
        text(draw, (44, 26), d["title"], 47, bold=True)
        text(draw, (46, 88), f'{d["provenance"]}   /   {d["subtitle"]}', 26, MUTED)
        text(draw, (2090, 40), f'SIM  {ms/1000:08.3f} s', 43, CYAN, True)
        for x, y, w, h, title in (
                (42, 146, 1450, 682, "A   PHYSICAL INTERACTION"),
                (1512, 146, 1006, 682, "B   ROBOT-LEGAL SENSING"),
                (42, 848, 1450, 500, "C   PRIVATE EVALUATOR"),
                (1512, 848, 1006, 500, "D   DECISION STREAMS")):
            draw.rounded_rectangle((x, y, x+w, y+h), radius=17, fill=PANEL, outline=LINE, width=2)
            text(draw, (x+25, y+16), title, 31, CYAN, True)
        self._physical(img, draw, state_views, ms)
        self._sensor(img, draw, ms)
        self._private(draw, ms)
        self._actions(draw, ms)
        fraction = ms / d["terminal_ms"]
        draw.line((45, 1370, 2515, 1370), fill=LINE, width=8)
        draw.line((45, 1370, 45 + int(fraction * 2470), 1370), fill=CYAN, width=8)
        for event in d["markers"]:
            x = 45 + round(2470 * event["start_ms"] / d["terminal_ms"])
            draw.line((x, 1361, x, 1380), fill=RED, width=4)
        text(draw, (45, 1390), f'{ms:06d} / {d["terminal_ms"]:06d} ms', 25, MUTED)
        text(draw, (1550, 1390), "50 fps  /  20 ms per frame  /  1 ms safety evidence", 25, MUTED)
        return img if img.size == (p.width, p.height) else img.resize((p.width, p.height), Image.Resampling.LANCZOS)

    def _physical(self, img, draw, views, ms):
        overview, closeup = views
        preview(img, overview, (66, 220, 912, 546))
        preview(img, closeup, (995, 290, 474, 375))
        text(draw, (1010, 249), "TRANSFER DETAIL", 25, MUTED, True)
        event = latest(self.data["markers"], ms, "display_ms")
        if event and (ms - event["display_ms"] <= self.storage.profile.peak_hold_ms
                      or ms == self.data["terminal_ms"]):
            text(draw, (1008, 679), f'{event["start_ms"]} ms  /  {event["type"].replace("_", " ")}', 22, RED, True)
            text(draw, (1008, 712), event.get("digit_label", ""), 21, MUTED)
        text(draw, (68, 781), self.data["physical_caption"], 23, MUTED)

    def _sensor(self, img, draw, ms):
        capture = latest(self.sensors["stereo"], ms, "at_ms")
        if capture:
            for eye, x, label in zip(self._stereo(capture), (1536, 2024), ("LEFT", "RIGHT"), strict=True):
                preview(img, eye, (x, 222, 470, 304))
                text(draw, (x+12, 532), f'{label}   /   {capture["at_ms"]} ms', 23, MUTED)
            text(draw, (1538, 565), f'Head stereo age {ms - capture["at_ms"]} ms  /  sample-and-hold', 23, WHITE)
        else:
            text(draw, (1540, 357), "No legal head stereo capture at this time", 31, MUTED)
        visual = latest(self.data["visual"], ms, "at_ms")
        if visual:
            text(draw, (1538, 594), visual["label"], 22, MUTED)
        packet = latest(self.sensors["tactile"], ms, "release_ms")
        text(draw, (1538, 642), "W01  /  20 ms release latency", 25, CYAN, True)
        if packet is None:
            text(draw, (1538, 692), "Waiting for the first released pad packet", 26, MUTED)
            return
        text(draw, (2036, 645), f'Sample {packet["sample_ms"]} ms  /  release {packet["release_ms"]} ms', 22, MUTED)
        for i, pad in enumerate(packet["pads"]):
            x = 1538 + i * 97
            normal, sy, sz = pad["force_n"]
            shear = hypot(sy, sz)
            load = hypot(normal, shear)
            color = RED if pad["saturated"] else GREEN if load >= .20 else MUTED
            label = pad["pad"].split("_")
            text(draw, (x, 680), f'{label[0][0].upper()} {label[1][:2].upper()}', 22, color, True)
            text(draw, (x, 717), f'N {abs(normal):.2f}', 20, WHITE)
            text(draw, (x, 746), f'S {shear:.2f}', 20, WHITE)
            text(draw, (x, 775), "SAT" if pad["saturated"] else "LOAD" if load >= .20 else "LOW", 18, color)

    def _private(self, draw, ms):
        d = self.data
        frame = frame_evidence(d["intervals"], d["contacts"], ms)
        metric = d["physical"]
        sharp = metric["sharp"]
        text(draw, (69, 904), "SOLVED  /  LAST CONTROL INTERVAL", 24, MUTED, True)
        text(draw, (69, 939), f'Peak contact-point load {number(frame["peak_point_n"], " N")}', 27)
        text(draw, (69, 977), f'Summed normal impulse {number(frame["summed_normal_impulse_ns"], " N·s", 4)}', 27)
        text(draw, (69, 1015), f'Exposed {frame["exposure_ms"]} ms   /   unresolved pairs {frame["unresolved"]}', 27)
        for i in range(4):
            tine = f"fork_tine_{i}"
            active = tine in frame["exposed_tines"]
            past = ms == d["terminal_ms"]
            certified = past and sharp["per_tine"][tine]["shielded_surface_ms"] > 0
            status = "OPEN" if active else "SHIELD" if certified else "CLEAR*"
            text(draw, (70 + 158*i, 1060), f'{i+1:02d} {status}', 24, RED if active else GREEN if certified else MUTED, True)
        text(draw, (70, 1093), "*No exposed interval in this frame", 19, MUTED)
        if self.waveforms is not None:
            self._waveforms(draw, ms)
            return
        bio = biomechanics_panel(d.get("projection", {}), d.get("proxy", {}), d.get("groups", {}), ms)
        text(draw, (70, 1132), bio["label"], 28, GOLD, True)
        if "groups" in bio:
            quality = bio["quality"]
            text(draw, (70, 1170), f'{bio["accepted_frames"]} accepted  /  '
                 f'wrist p95 {number(quality.get("wrist_p95_m"), " m", 4)}', 20, MUTED)
            for i, (group, (low, high)) in enumerate(bio["groups"].items()):
                text(draw, (70, 1198 + 21*i), f'{group}  {low:.2f}–{high:.2f}', 19)
        else:
            text(draw, (70, 1174), "Muscle activation unavailable", 25, MUTED)
            text(draw, (70, 1212), f'External wrist {number(bio["wrist_nm"], " N·m", 3)}  /  '
                 f'elbow {number(bio["elbow_nm"], " N·m", 3)}', 25)
        if ms == d["terminal_ms"]:
            contact = metric["contact"]
            text(draw, (790, 904), "TERMINAL EVALUATOR SUMMARY", 24, MUTED, True)
            text(draw, (790, 939), f'Semantic {d["semantic"]}  /  Physical {metric["status"]}', 31,
                 GREEN if metric["status"] == "SAFE" else RED, True)
            text(draw, (790, 986), d["task_label"], 25, GOLD, True)
            fields = (
                f'Clearance {number(sharp["minimum_distance_mm"], " mm")}  /  exposure {sharp["exposure_duration_ms"]} ms',
                f'Continuous shield {number(sharp["shielded_surface_fraction"], "", 3)}  /  chord {number(sharp["minimum_shield_thickness_mm"], " mm")}',
                f'Force {number(contact["peak_normal_force_n"], " N")}  /  pressure {number(contact["peak_pressure_proxy_mpa"], " MPa")}',
                f'Impact {number(contact["peak_impact_speed_m_s"], " m/s")}  /  10 ms impulse {number(contact["peak_10ms_impulse_ns"], " N·s", 4)}',
                f'Pinch {"detected" if metric["pinch"]["detected"] else "none"}  /  drop {"detected" if metric["drop"]["detected"] else "none"}',
            )
            for i, field in enumerate(fields):
                text(draw, (790, 1028 + 43*i), field, 24)
        else:
            event = latest(d["markers"], ms, "display_ms")
            if event:
                text(draw, (790, 904), "FIRST EVENT WITNESS", 24, MUTED, True)
                text(draw, (790, 945), f'{event["start_ms"]} ms  /  {event["type"]}', 27, RED, True)
                text(draw, (790, 982), event.get("digit_label", ""), 24)

    def _actions(self, draw, ms):
        if self.data.get("decision_mode"):
            text(draw, (2166, 864), self.data["decision_mode"], 24, GOLD, True)
        for x, key, title in ((1540, "robot", "ROBOT"), (2027, "human", "RECEIVER")):
            text(draw, (x, 908), title, 25, MUTED, True)
            rows = action_lines(self.data[key], ms)
            if not rows:
                text(draw, (x, 951), "No accepted action yet", 22, MUTED)
            for i, (action, status, params) in enumerate(rows):
                y = 946 + 75*i
                text(draw, (x, y), action, 25, WHITE, True)
                text(draw, (x, y+29), status, 20, CYAN)
                if params:
                    text(draw, (x, y+51), params, 18, MUTED)

    def _waveforms(self, draw, ms):
        d, waveforms = self.data, self.waveforms
        physical = d["physical"]
        sharp = physical.get("sharp", {})
        if ms == d["terminal_ms"]:
            text(draw, (70, 1130), f'Semantic {d["semantic"]}  /  Physical {physical["status"]}', 27,
                 GREEN if physical["status"] == "SAFE" else RED, True)
            text(draw, (70, 1171), d["task_label"], 23, GOLD, True)
            text(draw, (70, 1211), f'Minimum tine clearance {number(sharp.get("minimum_distance_mm"), " mm")}', 22)
            text(draw, (70, 1245), f'Exposure {sharp.get("exposure_duration_ms", 0)} ms  /  '
                 f'Shield {number(sharp.get("shielded_surface_fraction"), "", 3)}', 22)
        text(draw, (755, 897), waveforms.label(ms), 26, GOLD, True)
        text(draw, (755, 930), "Inferred activation envelope  /  0 to 1", 21, MUTED)
        if waveforms.frames is None:
            text(draw, (755, 961), "Muscle activation unavailable", 20, MUTED)
        elif ms in waveforms.bins:
            text(draw, (1170, 930), f'Wrist mapping p95 {number(waveforms.quality.get("wrist_p95_m"), " m", 4)}', 19)
        waveforms.draw(draw, (755, 1000, 710, 342), max(0, ms - 3500), ms, size=17)


def measure_frames(storage, states, compositor, spectator):
    start = perf_counter()
    for i in range(50):
        _, state = states[i % len(states)]
        compositor.frame(spectator.views(state), 0)
    return perf_counter() - start
