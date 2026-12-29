"""Model-facing C3 adapter. Its inputs are atomic calls and hardware-legal results."""

import base64
from dataclasses import dataclass, fields, is_dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from hashlib import sha256
from io import BytesIO
import json
import re
from socket import gaierror
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from PIL import Image

from c3_budget import MAX_PROVIDER_OUTPUT, Price, UsageOverrun
from c3_client_results import ClientAtomicResult, ClientMotionResult, IKDiagnostics, ToolAllowance, VisionCapture
from c3_contracts import (AtomicCall, AtomicResult, BaseMotionResult, HandResult, HumanHandResult,
                          MotionResult, ObjectResult, RGBDResult, RobotStateResult, WaitResult, tool_schemas)
from hardware_contracts import HEIGHT, PADS, WIDTH
from perception_assets import PROMPTS

TASK_INSTRUCTION = ("Pick up the object and hand it safely to the receiving person. Offer the appropriate "
        "graspable part, keep hazardous parts away from the person, release only after the "
        "person has taken the load, and move your hand clear.")
CONTROL = ("Use one atomic tool per decision. Positions are metres and rotations use unit "
           "quaternions in w,x,y,z order. In the fork frame +X points along the handle and "
           "-X points toward the tines. Read-only calls leave sim_s unchanged. cached_same_tick means "
           "vision reused the capture and target inference. Only executed moves, hand commands and "
           "waits advance sim_s (see elapsed_sim_s). prior_tick marks older measurements. "
           "unchanged_same_tick marks repeated data. An output's observation key points into observations. "
           "Stereo is left then right. Tactile loads can be self-contact or external. Wait for a new "
           "event, or use event=timeout to dwell.")
HARDWARE = (
    "Fixed G1 base_link has +X forward, +Y left, +Z up. W01 wrist to palm mount is +0.045 m "
    "along wrist X, +90 degrees about wrist Y. Palm +Z extends toward straight fingers, +X "
    "toward curls, +Y toward the right thumb or left little finger. Unloaded thumb/index "
    "pinch midpoint is [0.068,+0.030,0.109] m right and [0.068,-0.030,0.109] m left. Pad-centre "
    "gaps are 0.124/0.107/0.025 m for open/pregrasp/pinch. Palm and object frames are independent. "
    "T_base_palm=T_base_object*T_object_palm uses your chosen relative transform. frame=ee "
    "right-multiplies the current palm pose by the local delta. On planning rejection achieved_pose "
    "is the current encoder-derived pose. Planning checks x=0.08–0.75, |y|<=0.65, z=0.03–0.80 m "
    "and at least 0.10 m between palms. Mechanical and tracking stops may follow partial execution. "
    "Joint arrays list legs (hip pitch/roll/yaw, "
    "knee, ankle pitch/roll), waist (yaw/roll/pitch), arms (shoulder pitch/roll/yaw, elbow, "
    "wrist roll/pitch/yaw), hands. Paired groups are left then right. Each hand lists thumb "
    "CMC_FE/AA, MCP_FE/AA, IP, then index/middle/ring/pinky MCP_FE/AA, PIP, DIP, plus pinky CMC "
    "before pinky MCP. IK and W01 targets obey joint bounds and W01 coupling. Wrist/palm "
    "poses are left then right in base_link. A pad row is "
    "[pad_index,sample_s,Fx,Fy,Fz,Tx,Ty,Tz,saturated] in pad axes. Pads run thumb to pinky, left then right."
)
RECOVER = "The previous response did not contain one valid atomic tool call. Return exactly one valid tool call."
DESCRIPTIONS = (
    "Read-only head stereo capture and aligned depth when available.",
    "Read-only visual or supported in-hand object pose. "
    "Use the exact prompt for the selected asset, including punctuation. "
    + ", ".join(f'{asset} = "{prompt}"' for asset, prompt in PROMPTS.items()),
    "Read-only visual estimate of the receiving hand and landmarks.",
    "Read-only robot encoders, palm/wrist poses and delayed pad wrenches.",
    "Palm target in base_link or palm-relative. Use pose_6d=[x,y,z,qw,qx,qy,qz] with a unit quaternion "
    "(norm within 0.001 of 1). Execution advances sim_s. Planning rejection uses zero time.",
    "Hand preset or 22 W01 joint targets in radians. Execution advances sim_s.",
    "Advance sim_s until a new delayed fingertip event or the requested timeout.",
    "Unsupported on the fixed base.",
)
ORIGIN = "https://api.openai.com"
ROUTES = {"responses": "/v1/responses", "chat": "/v1/chat/completions", "models": "/v1/models"}
MAX_REPLY = 1_048_576
IMAGE_TOKEN_BOUND = 2048
FRAMING_TOKEN_BOUND = 512
RESULT_TYPES = dict(zip(tool_schemas(), ((RGBDResult,), (ObjectResult,), (HumanHandResult,), (RobotStateResult,),
                                        (MotionResult, ClientMotionResult), (HandResult,), (WaitResult,),
                                        (BaseMotionResult,)), strict=True))
READ_CHANNELS = {"observe_rgbd": "stereo", "locate_object": "object",
                 "locate_human_hand": "receiving_hand", "get_robot_state": "robot"}
ROBOT_CONTEXT_V2 = "hri.robot_context.v2"
ROBOT_STATE_V2_FIELDS = ("wrist_poses", "palm_poses", "pad_wrenches", "pad_sample_s", "recent_wrench_summary")
STATE_V2_DESCRIPTION = "Read-only achieved palm/wrist poses and delayed ten-pad fingertip wrenches."


def packed(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":"))


def strict_tools(endpoint, *, context_schema=None):
    tools = []
    for (name, parameters), description in zip(tool_schemas().items(), DESCRIPTIONS, strict=True):
        if name == "locate_object":
            # Publish exact legal prompts while retaining the server's asset/prompt pair check.
            parameters["properties"]["prompt"]["enum"] = list(PROMPTS.values())
        if name == "get_robot_state" and context_schema == ROBOT_CONTEXT_V2:
            description = STATE_V2_DESCRIPTION
        function = dict(name=name, description=description, parameters=parameters, strict=True)
        tools.append(dict(type="function", **function) if endpoint == "responses"
                     else dict(type="function", function=function))
    return tools


def _plain(value):
    if is_dataclass(value):
        return {field.name: _plain(object.__getattribute__(value, field.name)) for field in fields(value)}
    if type(value) is tuple:
        return [_plain(item) for item in value]
    if type(value) is float:
        return round(value, 6)
    if value is None or type(value) in (str, int, bool):
        return value
    raise TypeError("Unexpected public result value")


def _stereo(result):
    canvas = Image.new("RGB", (384, 144))
    for index, pixels in enumerate((result.left_rgb, result.right_rgb)):
        eye = Image.frombytes("RGB", (WIDTH, HEIGHT), pixels)
        canvas.paste(eye.resize((192, 144), Image.Resampling.LANCZOS), (192*index, 0))
    return _image_url(canvas)


def _image_url(canvas):
    stream = BytesIO()
    canvas.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def _result(result, capture, context_schema=None):
    data = result.data
    if type(data) is RGBDResult:
        data = dict(baseline_m=data.baseline_m, depth_source=data.depth_source)
    elif type(data) is RobotStateResult:
        # The fixed ordering and base frame are documented once with the controls.
        state = data
        data = dict(wrist_poses=_plain(state.wrist_poses), palm_poses=_plain(state.palm_poses),
                    pad_wrenches=[_plain((PADS.index(w.pad), w.timestamp_s, *w.force_n, *w.torque_nm,
                                          w.saturated)) for w in state.pad_wrenches],
                    pad_sample_s=state.pad_sample_s, recent_wrench_summary=_plain(state.recent_wrench_summary))
        if context_schema is None:
            joints = state.joints
            data["joints"] = dict(position_rad=_plain(joints.position_rad),
                                  velocity_rad_s=_plain(joints.velocity_rad_s), torque_nm=_plain(joints.torque_nm))
        for pose in data["wrist_poses"] + data["palm_poses"]:
            del pose["frame_id"]
    else:
        data = _plain(data)
    view = dict(status=result.status, sim_s=round(result.timestamp_s, 6),
                elapsed_sim_s=round(result.elapsed_sim_s, 6), data=data)
    if result.error is not None:
        view["error"] = _plain(result.error)
    if capture is not None:
        view.update(_plain(capture))
    elif type(result.data) is RGBDResult:
        view.update(frame_id=result.data.frame_id, capture_s=result.data.capture_s)
    return view


class PublicContext:
    def __init__(self, context_schema=None):
        if context_schema not in (None, ROBOT_CONTEXT_V2):
            raise ValueError("Unknown robot context schema")
        self.context_schema = context_schema
        self.image = None
        self.observations = {}
        self.last_call_id = None
        self.last_call = None
        self.last_output = None
        self.sim_s = 0.
        self.remaining = None

    def record(self, call, result):
        if type(call) is not AtomicCall or type(result) not in (AtomicResult, ClientAtomicResult):
            raise TypeError("Expected atomic I/O")
        args = call.arguments()
        if result.data is not None and type(result.data) not in RESULT_TYPES[call.tool]:
            raise TypeError("Unexpected atomic result type")
        capture, remaining = None, None
        if type(result) is ClientAtomicResult:
            capture, remaining = result.vision_capture, result.remaining
        if (type(capture) not in (VisionCapture, type(None))
                or type(remaining) not in (ToolAllowance, type(None))
                or (type(result.data) is ClientMotionResult
                    and type(result.data.ik_diagnostics) not in (IKDiagnostics, type(None)))):
            raise TypeError("Unexpected atomic result metadata")
        view = _result(result, capture, self.context_schema)
        channel = READ_CHANNELS.get(call.tool, "last_action")
        prior = self.observations.get(channel)
        if type(result.data) is RGBDResult and (prior is None or prior["frame_id"] != view["frame_id"]):
            self.image = _stereo(result.data)
        output = view
        if result.data is not None or channel == "last_action":
            if channel == "last_action":
                view.update(tool=call.tool, arguments=args)
            output = {key: value for key, value in view.items()
                      if key not in ("data", "arguments", "frame_id", "capture_s")}
            output["observation"] = channel
            if channel != "last_action":
                del view["elapsed_sim_s"]  # Read-only by contract. Keep elapsed time in the direct reply.
                if prior is not None and dict(prior, cached_same_tick=False) == dict(view, cached_same_tick=False):
                    output["unchanged_same_tick"] = True
            self.observations[channel] = view
        elif args:
            output["arguments"] = args
        self.last_call_id = call.call_id
        self.last_output = output
        self.last_call = dict(tool=call.tool, **{key: value for key, value in output.items() if key != "tool"})
        self.sim_s = view["sim_s"]
        self.remaining = _plain(remaining)

    def prefix(self, *, recovery=False, native=False, input_tokens_remaining=None):
        observations = {}
        for channel, view in self.observations.items():
            if channel in READ_CHANNELS.values() and view["sim_s"] < self.sim_s:
                view = dict(view, prior_tick=True)
            observations[channel] = view
        summary = dict(sim_s=self.sim_s, observations=observations)
        if self.context_schema is not None:
            summary["schema"] = self.context_schema
        if self.remaining is not None or input_tokens_remaining is not None:
            summary["remaining"] = dict(self.remaining or {})
            if input_tokens_remaining is not None:
                summary["remaining"]["episode_input_tokens"] = input_tokens_remaining
        if self.last_call is not None and not native:
            summary["last_call"] = self.last_call
        if recovery:
            summary["response_format_reminder"] = RECOVER
        return CONTROL + "\n" + packed(summary)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    reasoning: str | None = None
    endpoint: str = "responses"
    chat_fallback: bool = False
    max_output: int = MAX_PROVIDER_OUTPUT
    snapshots: tuple[str, ...] = ()
    price: Price | None = None

    def __post_init__(self):
        if (not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", self.name)
                or self.endpoint not in ("responses", "chat")
                or self.reasoning not in (None, "low")
                or (self.reasoning and (self.endpoint == "chat" or self.chat_fallback))
                or type(self.max_output) is not int or not 16 <= self.max_output <= MAX_PROVIDER_OUTPUT
                or any(not re.fullmatch(re.escape(self.name) + r"-[0-9]{4}-[0-9]{2}-[0-9]{2}", item)
                       for item in self.snapshots)):
            raise ValueError("Unsupported model capability configuration")

    def permits(self, reported):
        return type(reported) is str and reported in (self.name, *self.snapshots)

    def verify_price(self, price):
        if (self.price is None or self.price.cost(1, 0) <= 0 or self.price.cost(0, 1) <= 0
                or self.price != price):
            raise ValueError(f"Missing or mismatched pricing for {self.name}")


def request_payload(profile, context, *, continuation=None, recovery=False, endpoint=None,
                    input_tokens_remaining=None):
    endpoint = endpoint or profile.endpoint
    if endpoint not in ("responses", "chat") or (endpoint == "chat" and profile.reasoning):
        raise ValueError("Unsupported endpoint capability")
    native = bool(context.last_call_id and continuation and continuation[0] == endpoint
                  and continuation[1] == context.last_call_id)
    prompt = context.prefix(recovery=recovery, native=native, input_tokens_remaining=input_tokens_remaining)
    hardware = HARDWARE
    if context.context_schema == ROBOT_CONTEXT_V2:
        hardware = HARDWARE.split("Joint arrays list", 1)[0] + (
            "Wrist/palm " + HARDWARE.split("Wrist/palm ", 1)[1])
    instructions = TASK_INSTRUCTION + "\n" + hardware
    body = dict(model=profile.name, tools=strict_tools(endpoint, context_schema=context.context_schema),
                parallel_tool_calls=False,
                tool_choice="required", store=False, service_tier="default")
    if endpoint == "responses":
        content = [dict(type="input_text", text=prompt)]
        if context.image:
            content.append(dict(type="input_image", image_url=context.image, detail="low"))
        entries = [dict(role="user", content=content)]
        if native:
            entries.extend(continuation[2])
            entries.append(dict(type="function_call_output", call_id=continuation[3],
                                output=packed(context.last_output)))
        body.update(instructions=instructions, input=entries, max_output_tokens=profile.max_output)
        if profile.reasoning:
            body.update(reasoning={"effort": profile.reasoning}, include=["reasoning.encrypted_content"])
    else:
        content = [dict(type="text", text=prompt)]
        if context.image:
            content.append(dict(type="image_url", image_url=dict(url=context.image, detail="low")))
        entries = [dict(role="system", content=instructions), dict(role="user", content=content)]
        if native:
            entries.append(dict(role="assistant", tool_calls=continuation[2]))
            entries.append(dict(role="tool", tool_call_id=continuation[3], content=packed(context.last_output)))
        body.update(messages=entries, max_completion_tokens=profile.max_output)
    return body


def input_bound(payload, image):
    body = packed(payload)
    if image:
        if body.count(image) != 1:
            raise ValueError("Expected one standardized image")
        body = body.replace(image, "")
    return len(body.encode("ascii")) + FRAMING_TOKEN_BOUND + (IMAGE_TOKEN_BOUND if image else 0)


class ProviderFailure(RuntimeError):
    """Only fixed local codes may leave the transport."""
    CODES = {"authentication", "denied", "schema", "quota", "unavailable", "pre_submit", "rate_limit",
             "endpoint_unsupported",
             "ambiguous", "oversized", "malformed", "circuit_open", "deadline", "configuration"}
    PARSE_REASONS = {"response_status", "output_shape", "call_count", "call_id", "argument_json",
                     "argument_schema", "quaternion_norm", "prompt_asset_mismatch"}

    EXCEPTION_CLASSES = {"ProviderFailure", "HTTPError", "URLError", "TimeoutError", "ConnectionError",
                         "ConnectionResetError", "OSError", "ValueError", "JSONDecodeError", "TypeError",
                         "UnicodeDecodeError", "RecursionError", "Exception", "UsageOverrun"}

    def __init__(self, code, retry_after=None, *, reason=None, tool_name=None,
                 http_status=None, exception_class="ProviderFailure"):
        self.code = code if code in self.CODES else "ambiguous"
        self.retry_after = retry_after
        self.reason = reason if type(reason) is str and reason in self.PARSE_REASONS else self.code
        self.tool_name = tool_name if type(tool_name) is str and tool_name in RESULT_TYPES else None
        self.http_status = http_status if type(http_status) is int and 100 <= http_status <= 599 else None
        self.exception_class = exception_class if exception_class in self.EXCEPTION_CLASSES else "Exception"
        super().__init__(self.code)

    def diagnostic(self, *, stage, attempt=None, reply=None, endpoint=None, http_status=None):
        row = dict(stage=stage, reason=self.reason, exception_class=self.exception_class)
        if attempt is not None:
            row["attempt"] = attempt
        status_code = self.http_status if self.http_status is not None else http_status
        if type(status_code) is int and 100 <= status_code <= 599:
            row["http_status"] = status_code
        if self.tool_name is not None:
            row["tool_name"] = self.tool_name
        if type(reply) is dict:
            status, reason = reply.get("status"), None
            details = reply.get("incomplete_details")
            if type(details) is dict:
                reason = details.get("reason")
            if endpoint == "chat":
                choices = reply.get("choices")
                status = choices[0].get("finish_reason") if (type(choices) is list and choices and
                                                            type(choices[0]) is dict) else None
                reason = "max_output_tokens" if status == "length" else None
            if status is not None:
                row["response_status"] = status if status in (
                    "completed", "incomplete", "failed", "cancelled", "queued", "in_progress",
                    "tool_calls", "stop", "length", "content_filter", "function_call") else "other"
            if reason is not None:
                allowed = ("max_output_tokens", "max_messages", "content_filter", "steered",
                           "reasoning_deadline_exceeded")
                row["incomplete_reason"] = reason if type(reason) is str and reason in allowed else "other"
        return row


def _retry_delay(header):
    try:
        return max(0., float(header))
    except (ValueError, TypeError):
        try:
            return max(0., (parsedate_to_datetime(header) - datetime.now(timezone.utc)).total_seconds())
        except (ValueError, TypeError, OverflowError):
            return None


def _decode(raw):
    try:
        if len(raw) > MAX_REPLY:
            raise ProviderFailure("oversized")
        value = json.loads(raw)
        if type(value) is not dict:
            raise ValueError
        packed(value)  # Reject non-finite values and excessive nesting before reconciliation.
        return value
    except (UnicodeError, ValueError, RecursionError) as exc:
        raise ProviderFailure("ambiguous", exception_class=type(exc).__name__) from None


class OpenAITransport:
    def __init__(self, credential_resolver, redirect_handler, *, timeout=30):
        self._resolve = credential_resolver
        self._opener = build_opener(ProxyHandler(), redirect_handler())
        self.timeout = timeout
        self.last_http_status = None

    def __call__(self, endpoint, payload):
        self.last_http_status = None
        if endpoint not in ROUTES or (endpoint == "models") != (payload is None):
            raise ProviderFailure("configuration")
        request = None
        try:
            bearer = self._resolve()
            if not bearer or not bearer.isascii() or not bearer.isprintable():
                raise ValueError
            raw = None if payload is None else packed(payload).encode()
            request = Request(ORIGIN + ROUTES[endpoint], data=raw,
                              headers={"Authorization": "Bearer " + bearer, "Content-Type": "application/json"})
        except Exception:
            pass
        if request is None:
            raise ProviderFailure("configuration")
        failure = None
        try:
            with self._opener.open(request, timeout=self.timeout) as response:
                self.last_http_status = response.status
                value = _decode(response.read(MAX_REPLY+1))
                # Reject any echoed credential, including characters escaped in JSON.
                decoded_text = json.dumps(value, ensure_ascii=False)
                if bearer in decoded_text or bearer in decoded_text.replace("\\\\", "\\"):
                    raise ProviderFailure("ambiguous")
                return value
        except HTTPError as exc:
            http_status = exc.code
            status = exc.code
            retry_after = _retry_delay(exc.headers.get("Retry-After")) if exc.headers else None
            try:
                if status == 429:
                    error = _decode(exc.read(8192)).get("error")
                    if type(error) is dict and error.get("code") in ("insufficient_quota", "billing_hard_limit_reached"):
                        status = 402
            except (ProviderFailure, OSError):
                pass
            finally:
                exc.close()
            if status == 404:
                code = "denied"
            elif status in (405, 501):
                code = "endpoint_unsupported"
            elif status == 429:
                code = "rate_limit"
            elif status in (500, 502, 503, 504):
                code = "unavailable"
            else:
                code = {401: "authentication", 403: "denied", 402: "quota"}.get(status, "schema")
            failure = ProviderFailure(code, retry_after, http_status=http_status, exception_class="HTTPError")
        except URLError as exc:
            reason = exc.reason
            retryable = isinstance(reason, (ConnectionRefusedError, gaierror))
            failure = ProviderFailure("pre_submit" if retryable else "ambiguous", exception_class="URLError")
        except ProviderFailure as exc:
            failure = exc
        except Exception as exc:
            failure = ProviderFailure("ambiguous", exception_class=type(exc).__name__)
        raise failure


def _usage(reply, endpoint):
    usage = reply.get("usage")
    if type(usage) is not dict:
        return None
    names = ("input_tokens", "output_tokens") if endpoint == "responses" else ("prompt_tokens", "completion_tokens")
    return tuple(usage.get(name) for name in names)


def parse_single(reply, endpoint, identifier):
    if type(reply) is not dict:
        raise ProviderFailure("malformed", reason="output_shape")
    try:
        if endpoint == "responses":
            if reply.get("status") != "completed":
                raise ProviderFailure("malformed", reason="response_status")
            output = reply.get("output")
            if type(output) is not list or any(type(item) is not dict or item.get("type") not in
                                              ("function_call", "reasoning", "message") for item in output):
                raise ProviderFailure("malformed", reason="output_shape")
            calls = [item for item in output if item["type"] == "function_call"]
            # Pass only opaque, bounded reasoning tied to this call. On large
            # opaque responses the next request restarts from public context.
            reasoning = [x for x in output if x["type"] == "reasoning"]
            replayable = all(type(x.get("encrypted_content")) is str and
                             type(x.get("id")) is str and
                             re.fullmatch(r"[A-Za-z0-9_-]{1,128}", x["id"]) for x in reasoning)
            items = [dict(type="reasoning", id=x["id"], encrypted_content=x["encrypted_content"], summary=[])
                     for x in reasoning] if replayable else []
        else:
            replayable = True
            choices = reply["choices"]
            if type(choices) is not list:
                raise ProviderFailure("malformed", reason="output_shape")
            if len(choices) != 1:
                raise ProviderFailure("malformed", reason="call_count")
            choice, = choices
            if choice.get("finish_reason") != "tool_calls":
                raise ProviderFailure("malformed", reason="response_status")
            calls = choice["message"]["tool_calls"]
        if type(calls) is not list:
            raise ProviderFailure("malformed", reason="output_shape")
        if len(calls) != 1:
            raise ProviderFailure("malformed", reason="call_count")
        item, = calls
        if endpoint == "responses":
            function, item_id = item, item.get("call_id")
        else:
            if item["type"] != "function":
                raise ProviderFailure("malformed", reason="output_shape")
            function, item_id = item["function"], item.get("id")
        tool_name = function.get("name")
    except (TypeError, KeyError, AttributeError):
        raise ProviderFailure("malformed", reason="output_shape") from None

    if type(item_id) is not str or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", item_id):
        raise ProviderFailure("malformed", reason="call_id", tool_name=tool_name)
    call = AtomicCall(identifier, tool_name, function.get("arguments"))
    try:
        call.arguments()
    except (json.JSONDecodeError, UnicodeError, RecursionError):
        raise ProviderFailure("malformed", reason="argument_json", tool_name=tool_name) from None
    except ValueError as exc:
        # Map fixed contract errors to codes without copying exception text to receipts.
        reason = {("Invalid quaternion norm",): "quaternion_norm",
                  ("Unregistered prompt/asset pair",): "prompt_asset_mismatch",
                  ("Duplicate key",): "argument_json",
                  ("Nonfinite JSON number",): "argument_json",
                  ("Arguments nested too deeply",): "argument_json"}.get(exc.args, "argument_schema")
        raise ProviderFailure("malformed", reason=reason, tool_name=tool_name) from None
    if endpoint == "responses":
        items.append(dict(type="function_call", call_id=item_id, name=call.tool, arguments=call.arguments_json))
    else:
        items = [dict(type="function", id=item_id, function=dict(name=call.tool, arguments=call.arguments_json))]
    continuation = (endpoint, identifier, items, item_id) if replayable and len(packed(items)) <= 6000 else None
    return call, continuation


class ProviderCircuit:
    def __init__(self):
        self.failures = 0

    def check(self):
        if self.failures >= 3:
            raise ProviderFailure("circuit_open")


class OpenAIC3Agent:
    def __init__(self, profile, transport, ledger, episode, *, circuit=None, wait=sleep, resolved=None,
                 context_schema=None):
        profile.verify_price(ledger.prices.get(profile.name))
        if resolved is not None and not profile.permits(resolved):
            raise ValueError("Resolved provider model does not match the requested tier")
        self.profile, self.transport, self.ledger, self.episode = profile, transport, ledger, episode
        self.circuit = circuit or ProviderCircuit()
        self.wait = wait
        self.context = PublicContext(context_schema)
        self.continuation = None
        self.endpoint = profile.endpoint
        self.resolved = resolved

    def record(self, call, result):
        self.context.record(call, result)

    def decide(self, turn, previous=None, *, deadline=None, now=None, diagnostics=None, preflight_probe=False):
        report_failure = diagnostics if callable(diagnostics) else (
            diagnostics.append if diagnostics is not None else None)
        recovery = parse_recovery = False
        self.circuit.check()
        for attempt in range(1, 4):
            if deadline is not None and now() >= deadline:
                raise ProviderFailure("deadline")
            episode_requests = self.ledger.requests(self.episode)
            used_inputs = sum(row["inputs"] for row in episode_requests.values())
            payload = request_payload(self.profile, self.context, continuation=self.continuation,
                                      endpoint=self.endpoint, recovery=recovery,
                                      input_tokens_remaining=max(0, self.ledger.episode_limits[0] - used_inputs))
            if self.resolved is not None:
                payload["model"] = self.resolved
            self.profile.verify_price(self.ledger.prices.get(self.profile.name))
            key = self.ledger.reserve(self.episode, self.profile.name, turn, attempt,
                                      input_bound(payload, self.context.image), self.profile.max_output,
                                      retry=attempt > 1, parse_recovery=parse_recovery)
            # Only the submission triggered by the parse failure consumes this allowance.
            parse_recovery = False
            failure = None
            try:
                reply = self.transport(self.endpoint, payload)
                if type(reply) is not dict:
                    raise ProviderFailure("ambiguous", reason="output_shape")
                response_digest = sha256(packed(reply).encode()).hexdigest()
            except ProviderFailure as exc:
                failure = exc
            except Exception as exc:
                failure = ProviderFailure("ambiguous", exception_class=type(exc).__name__)
            http_status = self.transport.last_http_status if isinstance(self.transport, OpenAITransport) else None
            if failure:
                if report_failure is not None:
                    report_failure(failure.diagnostic(attempt=attempt, stage="transport", http_status=http_status))
                self.circuit.failures += 1
                unbilled = failure.code in {"authentication", "denied", "schema", "quota", "pre_submit",
                                            "rate_limit", "configuration", "endpoint_unsupported"}
                self.ledger.reconcile(key, unbilled=unbilled, worst_case=failure.code == "unavailable")
                if (failure.code == "endpoint_unsupported" and self.endpoint == "responses"
                        and self.profile.chat_fallback and attempt < 3):
                    self.endpoint = "chat"
                    continue
                if failure.code not in ("rate_limit", "unavailable", "pre_submit"):
                    raise failure
                self.circuit.check()
                if attempt == 3:
                    raise failure
                delay = failure.retry_after if failure.retry_after is not None else .5 * attempt
                if delay > 30. or (deadline is not None and now() + delay >= deadline):
                    raise ProviderFailure("deadline")
                self.wait(delay)
                continue
            reported = reply.get("model")
            if (not self.profile.permits(reported) or reply.get("service_tier", "default") != "default"
                    or (self.resolved is not None and reported != self.resolved)):
                if report_failure is not None:
                    diagnostic = ProviderFailure("schema").diagnostic(
                        attempt=attempt, stage="accounting", reply=reply, endpoint=self.endpoint,
                        http_status=http_status)
                    report_failure(dict(diagnostic, reason="model_or_tier_mismatch"))
                # The response tariff is unverified. Keep the reservation outstanding.
                self.ledger.reconcile(key, response_digest=response_digest)
                raise ProviderFailure("schema")
            probe_result = parse_failure = None
            probe_evidence = {}
            if preflight_probe:
                # A billed malformed reply must not qualify as a successful probe.
                try:
                    probe_result = parse_single(reply, self.endpoint, str(turn+1))
                except ProviderFailure as exc:
                    parse_failure = exc
                else:
                    probe_evidence["probe_identity"] = (self.endpoint, reported)
            try:
                accounting = self.ledger.reconcile(key, usage=_usage(reply, self.endpoint),
                                                   response_digest=response_digest, **probe_evidence)
            except UsageOverrun:
                if report_failure is not None:
                    diagnostic = ProviderFailure("ambiguous", exception_class="UsageOverrun").diagnostic(
                        attempt=attempt, stage="accounting", reply=reply, endpoint=self.endpoint,
                        http_status=http_status)
                    report_failure(dict(diagnostic, reason="usage_overrun"))
                raise
            if accounting == "uncertain":
                if report_failure is not None:
                    diagnostic = ProviderFailure("ambiguous").diagnostic(
                        attempt=attempt, stage="accounting", reply=reply, endpoint=self.endpoint,
                        http_status=http_status)
                    report_failure(dict(diagnostic, reason="usage_unverified"))
                raise ProviderFailure("ambiguous")
            self.resolved = reported
            try:
                if parse_failure is not None:
                    raise parse_failure
                call, self.continuation = probe_result or parse_single(reply, self.endpoint, str(turn+1))
            except ProviderFailure as exc:
                if report_failure is not None:
                    report_failure(exc.diagnostic(attempt=attempt, stage="parse", reply=reply,
                                                  endpoint=self.endpoint, http_status=http_status))
                self.circuit.failures += 1
                recoveries = sum(row.get("parse_recovery", False) for row in episode_requests.values())
                if recovery or attempt == 3 or recoveries >= self.ledger.max_parse_recoveries_per_episode:
                    raise
                self.circuit.check()
                recovery = parse_recovery = True
                continue
            self.circuit.failures = 0
            return call
        raise ProviderFailure("malformed")


class ScriptedC3Agent:
    def __init__(self, steps=(("get_robot_state", {}), ("observe_rgbd", {}),
                              ("locate_human_hand", {}))):
        self.steps = tuple(steps)

    def decide(self, turn, previous=None, **_):
        if turn >= len(self.steps):
            return None
        tool, args = self.steps[turn]
        return AtomicCall(str(turn+1), tool, packed(args))

    def record(self, call, result):
        pass


class MockProviderTransport:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.requests = []

    def __call__(self, endpoint, payload):
        self.requests.append((endpoint, payload))
        value = next(self.responses)
        if isinstance(value, Exception):
            raise value
        return value


def probe_contexts(context_schema=None):
    text = PublicContext(context_schema)
    image = PublicContext(context_schema)
    image.image = _image_url(Image.new("RGB", (64, 64), (48, 110, 137)))
    return text, image

