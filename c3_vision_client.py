"""Closed, authenticated loopback transport. No proxy or redirect handling."""
from collections import deque
import http.client
from io import BytesIO
import json
import math
from pathlib import Path
import re
import secrets
from select import select
import time

import numpy as np
from PIL import Image, features

from c3_contracts import HumanHandResult, Pose, VisualEstimate
from hardware_contracts import DIGITS, HEIGHT, WIDTH
from perception import VisionPacket, encode, png, require
from perception_assets import PROMPTS, sha256

SCHEMA = "hri.vision.rpc.v2"
BINARY = "application/octet-stream"
WEBP = features.check("webp")
LOSSLESS_WEBP = "webp_lossless_bottom_up"
LIMIT = 12 * 2**20
BACKEND = "foundation_stereo"
LANDMARKS = {"palm", "wrist"} | {d + suffix for d in DIGITS for suffix in ("_tip", "_base")}


class PerceptionInfraFailure(RuntimeError):
    def __init__(self):
        super().__init__("PERCEPTION_INFRA_FAILURE")


def engine_digest(inventory_digest):
    require(re.fullmatch("[a-f0-9]{64}", inventory_digest), "Missing inventory pin")
    root = Path(__file__).resolve().parent
    files = ("c2_worker.py", "perception.py", "perception_assets.py", "hardware_contracts.py",
             "c3_contracts.py", "c3_vision_client.py", "c3_vision_server.py", "ops/c2/verify_remote_env.py")
    code = {f: sha256((root / f).read_bytes().replace(b"\r\n", b"\n")) for f in files}
    return sha256(encode([SCHEMA, BACKEND, .5, inventory_digest, code]))


def strict_json(data):
    def unique(items):
        result = dict(items)
        require(len(items) == len(result), "Duplicate field")
        return result
    obj = json.loads(data, object_pairs_hook=unique)
    require(type(obj) is dict, "Expected object")
    encode(obj)  # Reject NaN and overflow even in nested fields.
    return obj


def frame(body):
    """Network-order JSON length, closed metadata, then native binary attachments."""
    meta = body.copy()
    parts = {k: meta.pop(k) for k in ("left", "right", "depth") if k in meta}
    require("lengths" not in meta and all(type(b) is bytes and b for b in parts.values()), "Attachments")
    header = encode(dict(meta, lengths={k: len(b) for k, b in parts.items()}))
    require(len(header) <= 65536, "Metadata limit")
    return len(header).to_bytes(4, "big") + header + b"".join(parts.values())


def unframe(data):
    size = int.from_bytes(data[:4], "big")
    require(0 < size <= 65536 and size+4 <= len(data) <= LIMIT, "Header size")
    meta = strict_json(data[4:4+size].decode("utf8"))
    lengths = meta.pop("lengths", None)
    require(type(lengths) is dict and set(lengths) in (set(), {"left", "right"}, {"depth"})
            and not {"left", "right", "depth"}.intersection(meta), "Attachment schema")
    pos = size+4
    for k in ("left", "right", "depth"):
        if k in lengths:
            n = lengths[k]
            require(type(n) is int and 0 < n <= len(data)-pos, "Attachment size")
            meta[k] = data[pos:pos+n]
            pos += n
    require(pos == len(data), "Trailing bytes")
    return meta


def attachment(array, codec):
    buffer = BytesIO()
    if codec == LOSSLESS_WEBP:
        # Bottom-up scanlines compress better on the native stereo fixtures.
        # Only the wire order changes. The capture hash covers top-down RGB.
        Image.fromarray(array[::-1]).save(buffer, format="WEBP", lossless=True, method=1, quality=100)
    else:
        Image.fromarray(array).save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def pixels(data, depth=False, codec="png"):
    if codec == LOSSLESS_WEBP:
        # Exactly one VP8L chunk. No lossy bitstream, alpha, metadata or animation.
        n = int.from_bytes(data[16:20], "little")
        bits = int.from_bytes(data[21:25], "little")
        require(WEBP and not depth and data[:4] == b"RIFF" and data[8:16] == b"WEBPVP8L"
                and int.from_bytes(data[4:8], "little") == len(data)-8
                and n >= 5 and len(data) == 20+n+n%2 and data[20] == 47
                and bits == ((WIDTH-1) | ((HEIGHT-1) << 14)), "Lossless RGB required")
        with Image.open(BytesIO(data), formats=["WEBP"]) as im:
            require(im.size == (WIDTH, HEIGHT) and im.mode == "RGB", "Native size required")
            return np.asarray(im)[::-1]
    require(codec in ("png", "delta_png") and data[:8] == b"\x89PNG\r\n\x1a\n"
            and data[24:26] == (b"\x10\0" if depth else b"\x08\x02"), "PNG encoding")
    offset = 8
    while offset < len(data):
        kind = data[offset+4:offset+8]
        require(kind in (b"IHDR", b"IDAT", b"IEND"), "PNG metadata")
        offset += int.from_bytes(data[offset:offset+4], "big") + 12
        if kind == b"IEND":
            break
    require(offset == len(data) and data.endswith(bytes.fromhex("0000000049454e44ae426082")), "PNG end")
    with Image.open(BytesIO(data)) as im:
        require(im.size == (WIDTH, HEIGHT) and im.format == "PNG", "Native size required")
        im.verify()
    with Image.open(BytesIO(data)) as im:
        return np.asarray(im, dtype="<u2" if depth else np.uint8)


def capture_id(body, eyes):
    # Bind the reconstructed bytes to the complete hardware observation, independent of codec.
    fields = ("session_id", "timestamp_s", "asset_id", "object_prompt", "K", "baseline_m",
              "T_base_from_left", "robot_state")
    return sha256(encode([body[k] for k in fields]) + b"".join(x.tobytes() for x in eyes))


def public_packet(observation, asset, session, request, *, include_depth=False, webp=WEBP, previous=None):
    p = VisionPacket.from_observation(observation, asset, "0"*16, 0)
    observation.joints.to_public_dict()
    body = dict(schema=SCHEMA, session_id=session, request_id=request, timestamp_s=p.timestamp_s,
                asset_id=asset, object_prompt=p.object_prompt, K=p.K, baseline_m=p.baseline_m,
                T_base_from_left=p.T_base_from_left, robot_state=observation.joints.position_rad,
                include_depth=include_depth)
    eyes = p.robot_head_left, p.robot_head_right
    body["capture_id"] = capture_id(body, eyes)
    if previous is not None:
        base_id, base_rgb = previous
        # Modular uint8 differences are reversible even across 0/255. Never
        # depend on a prior frame when the residual exceeds the keyframe budget.
        delta = [png(x - np.frombuffer(b, np.uint8).reshape(x.shape)) for x, b in zip(eyes, base_rgb)]
        if sum(map(len, delta)) <= 890000:
            return dict(body, codec="delta_png", base_id=base_id, left=delta[0], right=delta[1])
    codec = LOSSLESS_WEBP if webp else "png"
    return dict(body, codec=codec, left=attachment(eyes[0], codec), right=attachment(eyes[1], codec))


def vector(values, n):
    require(type(values) in (tuple, list) and len(values) == n and
            all(type(v) in (int, float) and math.isfinite(v) for v in values), "Invalid vector")
    return tuple(values)


def decode_pose(values):
    v = vector(values, 7)
    require(abs(math.hypot(*v[3:])-1) < 1e-4, "Invalid rotation")
    return Pose(v[:3], v[3:])


def decode_object(obj):
    require(type(obj) is dict and set(obj) == {"pose", "confidence", "status"}
            and type(obj["confidence"]) in (int, float) and 0 <= obj["confidence"] <= 1,
            "Object schema")
    status = obj["status"]
    require(status in ("VALID", "NO_DETECTION", "AMBIGUOUS_IDENTITY", "INSUFFICIENT_DEPTH",
                       "POSE_INCONSISTENT", "TRACK_LOST", "OCCLUDED")
            and (status == "VALID") == (obj["pose"] is not None), "Visual status")
    return decode_pose(obj["pose"]) if status == "VALID" else None


def validate_diagnostics(rows, valid):
    require(type(rows) is list and len(rows) <= (0 if valid else 2), "Attempt count")
    for row in rows:
        require(type(row) is dict and set(row) == {
            "mask_px", "association_support", "detection_score", "confidence", "iou", "depth_px",
            "depth_fit", "hidden_ratio", "reversal_margin", "reason"}, "Diagnostic schema")
        require(row["reason"] in {"ASSOCIATION", "AMBIGUOUS_IDENTITY", "NO_DETECTION",
                "INSUFFICIENT_DEPTH", "INVALID_CANDIDATE", "OCCLUDED", "IOU", "DEPTH_SUPPORT",
                "DEPTH_FIT", "REVERSAL_MARGIN", "CONFIDENCE", "TRACK_LOST"}, "Reason")
        require(all(type(v) is int and 0 <= v <= WIDTH*HEIGHT for v in vector(row["mask_px"], 2)),
                "Mask size")
        n = row["depth_px"]
        require(n is None or type(n) is int and 0 <= n <= WIDTH*HEIGHT, "Depth support")
        if row["iou"] is not None:
            require(all(0 <= v <= 1 for v in vector(row["iou"], 2)), "IoU")
        for key in ("association_support", "detection_score", "confidence", "depth_fit",
                    "hidden_ratio", "reversal_margin"):
            v = row[key]
            require(v is None or type(v) in (int, float) and
                    (-1 if key == "reversal_margin" else 0) <= v <= 1, "Diagnostic range")


def decode_result(reply, body):
    fields = {"schema", "backend", "stereo_scale", "engine_digest", "session_id", "request_id",
              "timestamp_s", "asset_id", "capture_id", "object", "hand", "timings_ms", "rejections"}
    if body["include_depth"]:
        fields.add("depth")
    require(set(reply) == fields and all(reply[k] == body[k] for k in
            ("session_id", "request_id", "timestamp_s", "asset_id", "capture_id")), "Unmatched response")
    require(type(reply["timestamp_s"]) in (float, int), "Clock")
    timings = reply["timings_ms"]
    require(type(timings) is dict and set(timings) <= {"stereo", "dino", "sam2", "foundationpose", "hand"}
            and all(type(x) in (float, int) and math.isfinite(x) and x >= 0 for x in timings.values()), "Timing")
    obj, hand = reply["object"], reply["hand"]
    require(set(hand) == {"palm", "confidence", "landmarks"} and
            type(hand["confidence"]) in (int, float) and 0 <= hand["confidence"] <= 1, "Hand schema")
    visual = VisualEstimate(decode_object(obj), obj["confidence"], body["timestamp_s"], obj["status"])
    validate_diagnostics(reply["rejections"], visual.quality == "VALID")
    points = hand["landmarks"]
    require(set(points) <= LANDMARKS, "Landmarks")
    palm = None if hand["palm"] is None else decode_pose(hand["palm"])
    landmarks = tuple((k, vector(v, 3)) for k, v in points.items())
    wrist = Pose(tuple(points["wrist"]), (1., 0., 0., 0.)) if "wrist" in points else None
    human = HumanHandResult(palm, wrist, landmarks, hand["confidence"], 0., "unavailable")
    depth = None
    if body["include_depth"]:
        mm = pixels(reply["depth"], True)
        depth = mm.tobytes(), (mm > 0).tobytes()
    return depth, visual, human


class VisionClient:
    name = BACKEND
    evaluation_allowed = True

    def __init__(self, port, token, expected_digest, asset=next(iter(PROMPTS))):
        require(type(port) is int and 0 < port < 65536 and asset in PROMPTS and
                all(re.fullmatch("[a-f0-9]{64}", s) for s in (token, expected_digest)), "Vision configuration")
        self.port, self._token, self.digest = port, token, expected_digest
        self.session = None
        self.initial_asset = self.asset = asset
        self.failures = 0
        self._last = None
        self._connection = None
        self._metrics = None
        self._telemetry = deque(maxlen=64)

    def drain_telemetry(self):
        """Evaluator hook. The shared depth/object/hand cache contains no telemetry."""
        rows = list(self._telemetry)
        self._telemetry.clear()
        return rows

    def _disconnect(self):
        if self._connection is not None:
            self._connection.close()
            self._connection = None

    def _send(self, path, body, lookup=False):
        start = time.perf_counter()
        binary = path == "infer"
        mime = BINARY if binary else "application/json"
        raw = frame(body) if binary else encode(body) if body else None
        require(raw is None or len(raw) <= LIMIT, "RPC too large")
        transport = time.perf_counter()
        metrics = self._metrics
        if metrics is not None:
            metrics["encode_ms"] += (transport-start)*1000
            metrics["attempts"] += 1
            metrics["request_bytes"] += len(raw or b"")
            metrics["cache_only"] = lookup
        headers = {"Authorization": "Bearer " + self._token, "Content-Type": mime}
        if lookup:
            headers["X-Cache-Only"] = "1"
        try:
            conn = self._connection
            # An idle HTTP/1.1 socket must have no unread bytes. Retire an EOF
            # before writing anything, including for non-idempotent control calls.
            if conn and (conn.sock is None or select([conn.sock], [], [], 0)[0]):
                self._disconnect()
                conn = None
            if conn is None:
                self._connection = conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=20)
                try:
                    conn.connect()
                except OSError as exc:
                    raise ConnectionRefusedError() from exc
            elif metrics is not None:
                metrics["reused_connection"] = True
            conn.request("POST" if body else "GET", "/v1/" + path, raw, headers)
            response = conn.getresponse()
            with response:
                require(response.status == 200 and response.getheader("Content-Type") == mime
                        and not response.getheader("Transfer-Encoding")
                        and 0 < int(response.getheader("Content-Length")) <= LIMIT, "RPC failed")
                data = response.read(LIMIT+1)
                require(len(data) == int(response.getheader("Content-Length")), "Truncated response")
            if metrics is not None:
                metrics["response_bytes"] += len(data)
                if binary:
                    elapsed = float(response.getheader("X-Server-Ms"))
                    require(math.isfinite(elapsed) and elapsed >= 0, "Server timing")
                    metrics["server_total_ms"] += elapsed
        except Exception:
            self._disconnect()
            raise
        finally:
            if metrics is not None:
                metrics["http_roundtrip_ms"] += (time.perf_counter()-transport)*1000
        return unframe(data) if binary else strict_json(data)

    def _exchange(self, path, body):
        try:
            return self._send(path, body)
        except ConnectionRefusedError:
            return self._send(path, body)
        except (http.client.RemoteDisconnected, BrokenPipeError, ConnectionResetError):
            # Race with idle close after select. The exact same session, ID and
            # fingerprint deduplicate an already completed inference under the server lock.
            if self._metrics["reused_connection"] and path in ("infer", "health"):
                return self._send(path, body)
            if path != "infer":
                raise
            return self._send(path, body, lookup=True)
        except (OSError, http.client.HTTPException):
            if path != "infer":
                raise
            return self._send(path, body, lookup=True)

    def _rpc(self, path, body=None, packet_ms=0.):
        if self.failures >= 3:
            raise PerceptionInfraFailure()
        start = time.perf_counter()
        self._metrics = row = dict(path=path, encode_ms=packet_ms, http_roundtrip_ms=0.,
                                   request_bytes=0, response_bytes=0, reused_connection=False,
                                   attempts=0, cache_only=False, timings_ms={}, rejections=[], server_total_ms=0.)
        try:
            reply = self._exchange(path, body)
            require(reply["schema"] == SCHEMA and reply["engine_digest"] == self.digest
                    and reply["backend"] == BACKEND and reply["stereo_scale"] == .5, "Backend mismatch")
            identity = {"schema", "engine_digest", "backend", "stereo_scale"}
            if path == "infer":
                result = decode_result(reply, body)
                row.update(timestamp_s=body["timestamp_s"], timings_ms=reply["timings_ms"],
                           rejections=reply["rejections"], quality=result[1].quality,
                           depth_bytes=len(reply.get("depth", b"")), codec=body["codec"],
                           include_depth=body["include_depth"], server_timings_ms=reply["timings_ms"],
                           estimated_transfer_ms=row["http_roundtrip_ms"]-row["server_total_ms"])
                reply = result
            elif path == "health":
                counters = {"peak_reserved_bytes", "peak_rss_bytes", "gpu_free_bytes"}
                require(set(reply) == identity | counters | {"fixtures"} and
                        all(type(reply[k]) is int and reply[k] >= 0 for k in counters), "Health schema")
                fixtures = reply["fixtures"]
                require(type(fixtures) is dict and len(fixtures) == 2, "Warm-up fixtures")
                for digest, obj in fixtures.items():
                    require(re.fullmatch("[0-9a-f]{64}", digest), "Fixture digest")
                    decode_object(obj)
            else:
                require(path in ("session/reset", "session/close") and
                        set(reply) == identity | {"session_id", "webp"} and type(reply["webp"]) is bool
                        and reply["session_id"] == body["session_id"], "Session schema")
                self._webp = WEBP and reply["webp"]
        except Exception:
            self._disconnect()
            row["failed"] = True
            self.failures += 1
            self._last = None
            raise PerceptionInfraFailure() from None
        finally:
            row["decode_ms"] = max(0., (time.perf_counter()-start)*1000 + packet_ms
                                   - row["encode_ms"] - row["http_roundtrip_ms"])
            row.update(wire_request_bytes=row["request_bytes"], wire_response_bytes=row["response_bytes"])
            self._telemetry.append(row)
            self._metrics = None
        self.failures = 0
        return reply

    def health(self):
        return self._rpc("health")

    def reset(self):
        self._last = self.session = None
        self.asset = self.initial_asset
        session = secrets.token_hex(16)
        self._rpc("session/reset", dict(schema=SCHEMA, session_id=session))
        self.session = session

    def close(self):
        try:
            if self.session:
                self._rpc("session/close", dict(schema=SCHEMA, session_id=self.session))
        finally:
            self._disconnect()
            self._last = self.session = None

    def infer(self, observation, asset=None, *, include_depth=False):
        if not self.session or self.failures >= 3:
            raise PerceptionInfraFailure()
        asset = asset or self.asset
        start = time.perf_counter()
        previous = None
        if self._last:
            prior, result, digest = self._last
            if observation is prior and asset == self.asset:
                if not include_depth or result[0] is not None:
                    return result
                # A reference-only request must never fall through to inference.
                body = dict(schema=SCHEMA, session_id=self.session, request_id=secrets.token_hex(16),
                            timestamp_s=observation.timestamp_s, asset_id=asset, capture_id=digest,
                            include_depth=True, codec="cache")
                result = self._rpc("infer", body, (time.perf_counter()-start)*1000)
                self._last = observation, result, digest
                return result
            previous = digest, prior.rgb[:2]
        body = public_packet(observation, asset, self.session, secrets.token_hex(16),
                             include_depth=include_depth, webp=self._webp, previous=previous)
        result = self._rpc("infer", body, (time.perf_counter()-start)*1000)
        self.asset, self._last = asset, (observation, result, body["capture_id"])
        return result

    def depth(self, observation):
        return self.infer(observation, include_depth=True)[0]

    def object(self, observation, asset):
        return self.infer(observation, asset)[1]

    def hand(self, observation):
        return self.infer(observation)[2]
