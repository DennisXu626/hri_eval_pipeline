"""One serialized GPU engine. A retry queued behind inference can only read its cached reply."""
import argparse
from collections import OrderedDict
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import secrets
from threading import BoundedSemaphore, Lock
import time

import numpy as np

from c3_vision_client import (BACKEND, BINARY, LIMIT, SCHEMA, WEBP, capture_id, decode_result,
                              engine_digest, frame, pixels, strict_json, unframe)
from perception import VisionPacket, encode, png, require, verify_public
from perception_assets import build, sha256

BASE = {"schema", "session_id"}
REFERENCE = BASE | {"request_id", "timestamp_s", "asset_id", "capture_id", "include_depth", "codec"}
FIELDS = REFERENCE | {"object_prompt", "K", "baseline_m", "T_base_from_left", "robot_state", "left", "right"}


def packet(body, previous=None):
    codec = body["codec"]
    fields = FIELDS | {"base_id"} if codec == "delta_png" else FIELDS
    require(set(body) == fields and type(body["robot_state"]) is list
            and type(body["include_depth"]) is bool, "Closed packet")
    eyes = [pixels(body[k], codec=codec) for k in ("left", "right")]
    if codec == "delta_png":
        require(previous is not None and body["base_id"] == previous[0], "Wrong delta base")
        eyes = [x + b for x, b in zip(eyes, previous[1])]
    require(capture_id(body, eyes) == body["capture_id"], "Capture fingerprint mismatch")
    return VisionPacket(*eyes, body["K"], body["baseline_m"], body["T_base_from_left"], body["object_prompt"],
                        body["asset_id"], body["timestamp_s"], "0"*16, 0, body["robot_state"])


def pose_values(pose, timestamp):
    if pose is not None:
        require(pose.valid and pose.timestamp_s == timestamp, "Stale estimate")
        return [*pose.position_m, *pose.quaternion_wxyz]


def prediction(engine, p):
    from c2_worker import Engine

    state = engine.update(p)
    q = state.quality
    require(state.asset_id == p.asset_id and q.timestamp_s == p.timestamp_s, "Worker output mismatch")
    hand = state.estimated_receiver_hand
    depth = engine.depth
    require(np.isfinite(depth).all() and (depth >= 0).all(), "Invalid depth")
    mm = np.where(depth < 65.535, np.rint(depth*1000), 0).astype(np.uint16)
    return dict(timestamp_s=p.timestamp_s, asset_id=p.asset_id,
                object=dict(status=q.status, confidence=q.confidence,
                            pose=pose_values(state.estimated_object, p.timestamp_s)),
                hand=dict(palm=pose_values(hand, p.timestamp_s), confidence=hand.confidence if hand else 0.,
                          landmarks={k: v["position_m"] for k, v in engine.hand.items() if v["valid"]}),
                depth_mm=mm, timings_ms=dict(engine.timings),
                rejections=engine.rejections if isinstance(engine, Engine) and q.status != "VALID" else [])


class Service:
    def __init__(self, engine_factory, digest, telemetry=dict):
        self.engine = engine_factory()
        self.identity = dict(schema=SCHEMA, backend=BACKEND, stereo_scale=.5, engine_digest=digest)
        self.telemetry = telemetry
        self.fixtures = {}
        self.failed = False
        self.clear(None)

    def clear(self, session):
        self.session = session
        self.requests = OrderedDict()
        self.frames = {}
        self.last = self.target = self.previous = None
        self.index = 0

    def handle(self, path, body, lookup=False):
        require(body.get("schema") == SCHEMA and re.fullmatch("[a-f0-9]{32}", body["session_id"]),
                "Invalid session")
        session = body["session_id"]
        if path in ("/v1/session/reset", "/v1/session/close"):
            require(set(body) == BASE and not lookup, "Session schema")
            if path.endswith("close"):
                require(session == self.session, "Wrong session")
                self.clear(None)
            else:
                require(session != self.session, "Duplicate reset")
                self.clear(session)
            return dict(self.identity, session_id=session, webp=WEBP)
        require(path == "/v1/infer" and session == self.session and
                re.fullmatch("[a-f0-9]{32}", body["request_id"]), "Invalid request")
        rid = body["request_id"]
        fingerprint = sha256(frame(body))
        if rid in self.requests:
            old, result = self.requests[rid]
            require(old == fingerprint, "Conflicting request")
            return result
        require(not lookup, "No cached response")
        asset, digest = body["asset_id"], body["capture_id"]
        if body["codec"] == "cache":
            require(set(body) == REFERENCE and body["include_depth"] is True
                    and type(body["timestamp_s"]) in (float, int) and body["timestamp_s"] == self.last
                    and self.previous is not None and digest == self.previous[0]
                    and asset in self.frames and digest == self.frames[asset][0],
                    "Unknown cached capture")
        else:
            p = packet(body, self.previous)
            t = p.timestamp_s
            if self.last is not None and t < self.last:
                self.target = None
                raise ValueError("Out of order")
            if t != self.last:
                self.frames.clear()
            if asset not in self.frames:
                try:
                    if (self.last is None or self.target != asset or t-self.last > .120
                            or t == self.last or self.index >= 8):
                        self.sequence, self.index = secrets.token_hex(8), 0
                        self.engine.reset(json.loads(build(asset)["asset.json"]))
                    current = replace(p, sequence_id=self.sequence, frame_index=self.index)
                    value = prediction(self.engine, current)
                    self.telemetry()
                except Exception as exc:
                    self.clear(None)
                    self.failed = True
                    raise RuntimeError("Engine stopped") from exc
                self.index += 1
                self.last, self.target = t, asset
                self.frames[asset] = digest, value
            else:
                require(digest == self.frames[asset][0], "Capture conflict")
                if self.target != asset:
                    self.target = None  # A cached target switch still breaks temporal tracking.
            self.previous = digest, (p.robot_head_left, p.robot_head_right)

        value = self.frames[asset][1]
        result = dict(self.identity, session_id=session, request_id=rid, capture_id=digest, **value)
        mm = result.pop("depth_mm")
        if body["include_depth"]:
            result["depth"] = png(mm)
        if body["codec"] == "cache":
            result.update(timings_ms={}, rejections=[])
        try:
            require(len(frame(result)) <= LIMIT, "Response too large")
            decode_result(result, body)
        except Exception as exc:
            self.clear(None)
            self.failed = True
            raise RuntimeError("Invalid engine output") from exc
        self.requests[rid] = fingerprint, result
        if len(self.requests) > 16:
            self.requests.popitem(last=False)
        return result


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *_):
        pass  # Never record headers or request content.

    def respond(self, status, value, started=None):
        data = frame(value) if started is not None else encode(value)
        self.send_response(status)
        self.send_header("Content-Type", BINARY if started is not None else "application/json")
        if started is not None:
            self.send_header("X-Server-Ms", str((time.perf_counter()-started)*1000))
        self.send_header("Content-Length", str(len(data)))
        if status != 200:
            # An invalid frame may leave unread bytes in the input stream.
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if not secrets.compare_digest(self.headers.get("Authorization", "").encode(), self.server.auth):
            return self.respond(403, {})
        started = None
        service = self.server.service
        try:
            if self.command == "GET":
                require(self.path == "/v1/health" and "Transfer-Encoding" not in self.headers
                        and "Content-Length" not in self.headers, "Endpoint")
                with self.server.engine_lock:
                    result = dict(service.identity, fixtures=service.fixtures, **service.telemetry())
            else:
                binary = self.path == "/v1/infer"
                require(self.headers.get("Content-Type") == (BINARY if binary else "application/json") and
                        "Transfer-Encoding" not in self.headers and
                        len(self.headers.get_all("Content-Length", [])) == 1, "Framing")
                size = int(self.headers["Content-Length"])
                require(0 < size <= LIMIT, "Request limit")
                raw = self.rfile.read(size)
                require(len(raw) == size, "Truncated")
                if binary:
                    started = time.perf_counter()  # Exclude request upload and response download.
                body = unframe(raw) if binary else strict_json(raw)
                with self.server.engine_lock:
                    if service.failed:
                        raise RuntimeError("Service stopped")
                    result = service.handle(self.path, body, self.headers.get("X-Cache-Only") == "1")
                    self.server.active = time.monotonic()
        except (KeyError, TypeError, ValueError, OverflowError, OSError, RecursionError, SyntaxError):
            return self.respond(400, {})
        except RuntimeError:
            service.failed = True
            return self.respond(503, {})
        self.respond(200, result, started)

    do_POST = do_GET


class VisionServer(ThreadingHTTPServer):
    def __init__(self, port, token, service, idle=300):
        require(re.fullmatch("[a-f0-9]{64}", token) and 0 < idle <= 300, "Service configuration")
        self.auth = ("Bearer " + token).encode()
        self.engine_lock = Lock()
        self.slots = BoundedSemaphore(8)
        self.service, self.idle = service, idle
        self.active = time.monotonic()
        self.timeout = min(idle, 1)
        super().__init__(("127.0.0.1", port), Handler)

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except Exception:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()

    def get_request(self):
        conn, addr = super().get_request()
        conn.settimeout(20)
        return conn, addr

    def run(self):
        while not self.service.failed and time.monotonic()-self.active < self.idle:
            with self.engine_lock:
                self.service.telemetry()
            self.handle_request()
        if self.service.failed:
            raise RuntimeError("Perception infrastructure failure")

    def handle_error(self, request, client_address):
        # Lost clients may close before the first reply. Do not log headers or payloads.
        import sys
        if not isinstance(sys.exc_info()[1], (BrokenPipeError, ConnectionResetError, TimeoutError)):
            self.service.failed = True


def memory():
    import resource
    import torch
    reserved = torch.cuda.max_memory_reserved()
    free = torch.cuda.mem_get_info()[0]
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    if max(reserved, rss) > 24*2**30 or free < 4*2**30:
        raise RuntimeError("Memory guard")
    return dict(peak_reserved_bytes=reserved, peak_rss_bytes=rss, gpu_free_bytes=free)


def main():
    import torch
    from c2_worker import FoundationStereo, legacy_numpy, load_engine, read_packet
    from ops.c2.verify_remote_env import CONFIG, require_slurm, validate_config

    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--stereo-scale", type=float, choices=[.5], default=.5)
    args = parser.parse_args()
    start = time.monotonic()
    require_slurm()
    require(torch.cuda.device_count() == 1 and "A100" in torch.cuda.get_device_name(0), "One A100 required")
    memory()
    raw = CONFIG.read_bytes()
    config = json.loads(raw)
    validate_config(config)
    root = Path("public").absolute()
    tasks = verify_public(root)
    require(sha256((root / "transfer_manifest.json").read_bytes()) ==
            "1ab88370d0bde3b783327abae9cf5b0c54232cadc3d410d0e0a87da286387466", "Fixture version")
    with legacy_numpy():
        service = Service(lambda: load_engine(root, config, BACKEND, args.stereo_scale),
                          engine_digest(sha256(raw)), memory)
        require(type(service.engine.stereo) is FoundationStereo and service.engine.stereo.scale == .5,
                "Wrong stereo")
        initialized = time.monotonic()
        with torch.inference_mode():
            # Original RGB-D worker inputs only during bounded startup. RPC always requires FK.
            for i in (0, 45):
                p = read_packet(root, tasks[i])
                require(p.frame_index == 0 and p.robot_state is None, "Warm-up fixture")
                service.engine.reset(json.loads(build(p.asset_id)["asset.json"]))
                value = prediction(service.engine, p)
                service.fixtures[sha256((root / tasks[i]).read_bytes())] = value["object"]
                memory()
            token = secrets.token_hex(32)
            # Inference mode is thread-local. Keep the same guard in every HTTP worker.
            service.handle = torch.inference_mode()(service.handle)
            with VisionServer(args.port, token, service) as server:
                with Path("token").open("x", encoding="ascii") as output:
                    output.write(token)
                ready = dict(service.identity, port=server.server_port, inventory_digest=sha256(raw),
                             initialization_s=initialized-start, warmup_s=time.monotonic()-initialized, **memory())
                Path("ready.partial").write_bytes(encode(ready))
                Path("ready.partial").rename("ready.json")
                server.run()


if __name__ == "__main__":
    main()
