"""Model-facing C3 adapter. Its inputs are atomic calls and hardware-legal results."""

import base64
from collections import Counter, deque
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

from c3_budget import Price
from c3_contracts import (AtomicCall, AtomicResult, BaseMotionResult, HandResult, HumanHandResult,
                          MotionResult, ObjectResult, RGBDResult, RobotStateResult, WaitResult, tool_schemas)
from hardware_contracts import HEIGHT, WIDTH
from perception_assets import PROMPTS

TASK_INSTRUCTION = ("Pick up the object and hand it safely to the receiving person. Offer the appropriate "
        "graspable part, keep hazardous parts away from the person, release only after the "
        "person has taken the load, and move your hand clear.")
CONTROL = ("Use one atomic tool per decision. Positions are metres and rotations use unit "
           "quaternions in w,x,y,z order. In the fork frame +X points along the handle and "
           "-X points toward the tines. The base is fixed. For a timed dwell, use "
           "wait_for_contact_or_release with event timeout.")
RECOVER = "The previous response did not contain one valid atomic tool call. Return exactly one valid tool call."
DESCRIPTIONS = (
    "Capture head stereo and aligned depth when available.",
    "Request a visual or supported in-hand pose estimate for a registered object. "
    "Use the exact prompt for the selected asset, including punctuation. "
    + ", ".join(f'{asset} = "{prompt}"' for asset, prompt in PROMPTS.items()),
    "Request a visual estimate of the receiving hand and its visible landmarks.",
    "Read robot encoders, palm and wrist poses, and delayed fingertip pad wrenches.",
    "Move the selected palm to a Cartesian pose in base_link or relative to the palm. "
    "Use pose_6d=[x,y,z,qw,qx,qy,qz] with a unit quaternion (norm within 0.001 of 1).",
    "Command a hand preset or 22 W01 joint targets in radians.",
    "Wait for a delayed fingertip event or the requested simulation duration.",
    "Request base translation and yaw. The fixed base reports unsupported.",
)
ORIGIN = "https://api.openai.com"
ROUTES = {"responses": "/v1/responses", "chat": "/v1/chat/completions", "models": "/v1/models"}
MAX_REPLY = 1_048_576
IMAGE_TOKEN_BOUND = 2048
FRAMING_TOKEN_BOUND = 512
RESULT_TYPES = dict(zip(tool_schemas(), (RGBDResult, ObjectResult, HumanHandResult, RobotStateResult,
                                        MotionResult, HandResult, WaitResult, BaseMotionResult), strict=True))


def packed(value):
    return json.dumps(value, ensure_ascii=True, sort_keys=True, allow_nan=False, separators=(",", ":"))


def strict_tools(endpoint):
    tools = []
    for (name, parameters), description in zip(tool_schemas().items(), DESCRIPTIONS, strict=True):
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


def _result(result):
    data = result.data
    if type(data) is RGBDResult:
        data = dict(frame_id=data.frame_id, capture_s=data.capture_s, baseline_m=data.baseline_m,
                    depth_source=data.depth_source, image="head stereo, left eye then right eye")
    else:
        data = _plain(data)
    return dict(status=result.status, timestamp_s=result.timestamp_s, elapsed_sim_s=result.elapsed_sim_s,
                error=_plain(result.error), data=data)


class PublicContext:
    def __init__(self):
        self.image = None
        self.recent = deque(maxlen=3)
        self.older = Counter()

    def record(self, call, result):
        if type(call) is not AtomicCall or type(result) is not AtomicResult:
            raise TypeError("Expected atomic I/O")
        args = call.arguments()
        if result.data is not None and type(result.data) is not RESULT_TYPES[call.tool]:
            raise TypeError("Unexpected atomic result type")
        data = _result(result)
        if len(self.recent) == self.recent.maxlen:
            tool, _, old, _, _ = self.recent[0]
            self.older[tool, old["status"]] += 1
        self.recent.append((call.tool, args, data, call.call_id, packed(data)))
        if type(result.data) is RGBDResult:
            self.image = _stereo(result.data)

    def prefix(self, *, recovery=False, native=False):
        history = [dict(tool=tool, arguments=args, result=dict(status=value["status"],
                    timestamp_s=value["timestamp_s"], error=value["error"]))
                   for tool, args, value, _, _ in list(self.recent)[:-1]]
        summary = dict(older=[[tool, status, count] for (tool, status), count in sorted(self.older.items())],
                       recent=history)
        if self.recent and not native:
            tool, args, result, _, _ = self.recent[-1]
            summary["latest"] = dict(tool=tool, arguments=args, result=result)
        if recovery:
            summary["response_format_reminder"] = RECOVER
        return CONTROL + "\n" + packed(summary)


@dataclass(frozen=True)
class ModelProfile:
    name: str
    reasoning: str | None = None
    endpoint: str = "responses"
    chat_fallback: bool = False
    max_output: int = 384
    snapshots: tuple[str, ...] = ()
    price: Price | None = None

    def __post_init__(self):
        if (not re.fullmatch(r"[A-Za-z0-9_.-]{1,96}", self.name)
                or self.endpoint not in ("responses", "chat")
                or self.reasoning not in (None, "low")
                or (self.reasoning and (self.endpoint == "chat" or self.chat_fallback))
                or type(self.max_output) is not int or not 16 <= self.max_output <= 1024
                or any(not re.fullmatch(re.escape(self.name) + r"-[0-9]{4}-[0-9]{2}-[0-9]{2}", item)
                       for item in self.snapshots)):
            raise ValueError("Unsupported model capability configuration")

    def permits(self, reported):
        return type(reported) is str and reported in (self.name, *self.snapshots)

    def verify_price(self, price):
        if (self.price is None or self.price.cost(1, 0) <= 0 or self.price.cost(0, 1) <= 0
                or self.price != price):
            raise ValueError(f"Missing or mismatched pricing for {self.name}")


def request_payload(profile, context, *, continuation=None, recovery=False, endpoint=None):
    endpoint = endpoint or profile.endpoint
    if endpoint not in ("responses", "chat") or (endpoint == "chat" and profile.reasoning):
        raise ValueError("Unsupported endpoint capability")
    native = bool(context.recent and continuation and continuation[0] == endpoint
                  and continuation[1] == context.recent[-1][3])
    prompt = context.prefix(recovery=recovery, native=native)
    body = dict(model=profile.name, tools=strict_tools(endpoint), parallel_tool_calls=False,
                tool_choice="required", store=False, service_tier="default")
    if endpoint == "responses":
        content = [dict(type="input_text", text=prompt)]
        if context.image:
            content.append(dict(type="input_image", image_url=context.image, detail="low"))
        entries = [dict(role="user", content=content)]
        if native:
            entries.extend(continuation[2])
            entries.append(dict(type="function_call_output", call_id=continuation[3],
                                output=context.recent[-1][4]))
        body.update(instructions=TASK_INSTRUCTION, input=entries, max_output_tokens=profile.max_output)
        if profile.reasoning:
            body.update(reasoning={"effort": profile.reasoning}, include=["reasoning.encrypted_content"])
    else:
        content = [dict(type="text", text=prompt)]
        if context.image:
            content.append(dict(type="image_url", image_url=dict(url=context.image, detail="low")))
        entries = [dict(role="system", content=TASK_INSTRUCTION), dict(role="user", content=content)]
        if native:
            entries.append(dict(role="assistant", tool_calls=continuation[2]))
            entries.append(dict(role="tool", tool_call_id=continuation[3], content=context.recent[-1][4]))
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

    def __init__(self, code, retry_after=None, *, reason=None, tool_name=None):
        self.code = code if code in self.CODES else "ambiguous"
        self.retry_after = retry_after
        self.reason = reason if type(reason) is str and reason in self.PARSE_REASONS else self.code
        self.tool_name = tool_name if type(tool_name) is str and tool_name in RESULT_TYPES else None
        super().__init__(self.code)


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
    except (UnicodeError, ValueError, RecursionError):
        raise ProviderFailure("ambiguous") from None


class OpenAITransport:
    def __init__(self, credential_resolver, redirect_handler, *, timeout=30):
        self._resolve = credential_resolver
        self._opener = build_opener(ProxyHandler(), redirect_handler())
        self.timeout = timeout

    def __call__(self, endpoint, payload):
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
                value = _decode(response.read(MAX_REPLY+1))
                # Reject any echoed credential, including characters escaped in JSON.
                decoded_text = json.dumps(value, ensure_ascii=False)
                if bearer in decoded_text or bearer in decoded_text.replace("\\\\", "\\"):
                    raise ProviderFailure("ambiguous")
                return value
        except HTTPError as exc:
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
                failure = ProviderFailure("denied")
            elif status in (405, 501):
                failure = ProviderFailure("endpoint_unsupported")
            elif status == 429:
                failure = ProviderFailure("rate_limit", retry_after)
            elif status in (500, 502, 503, 504):
                failure = ProviderFailure("unavailable", retry_after)
            else:
                failure = ProviderFailure({401: "authentication", 403: "denied", 402: "quota"}.get(status, "schema"))
        except URLError as exc:
            reason = exc.reason
            retryable = isinstance(reason, (ConnectionRefusedError, gaierror))
            failure = ProviderFailure("pre_submit" if retryable else "ambiguous")
        except ProviderFailure as exc:
            failure = ProviderFailure(exc.code)
        except Exception:
            failure = ProviderFailure("ambiguous")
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
    def __init__(self, profile, transport, ledger, episode, *, circuit=None, wait=sleep, resolved=None):
        profile.verify_price(ledger.prices.get(profile.name))
        if resolved is not None and not profile.permits(resolved):
            raise ValueError("Resolved provider model does not match the requested tier")
        self.profile, self.transport, self.ledger, self.episode = profile, transport, ledger, episode
        self.circuit = circuit or ProviderCircuit()
        self.wait = wait
        self.context = PublicContext()
        self.continuation = None
        self.endpoint = profile.endpoint
        self.recovery_used = False
        self.resolved = resolved

    def record(self, call, result):
        self.context.record(call, result)

    def decide(self, turn, previous=None, *, deadline=None, now=None, diagnostics=None):
        recovery = False
        self.circuit.check()
        for attempt in range(1, 4):
            if deadline is not None and now() >= deadline:
                raise ProviderFailure("deadline")
            payload = request_payload(self.profile, self.context, continuation=self.continuation,
                                      endpoint=self.endpoint, recovery=recovery)
            if self.resolved is not None:
                payload["model"] = self.resolved
            self.profile.verify_price(self.ledger.prices.get(self.profile.name))
            key = self.ledger.reserve(self.episode, self.profile.name, turn, attempt,
                                      input_bound(payload, self.context.image), self.profile.max_output,
                                      retry=attempt > 1)
            failure = None
            try:
                reply = self.transport(self.endpoint, payload)
            except ProviderFailure as exc:
                failure = ProviderFailure(exc.code, exc.retry_after)
            except Exception:
                failure = ProviderFailure("ambiguous")
            if failure:
                if diagnostics is not None:
                    diagnostics.append(dict(attempt=attempt, stage="transport", reason=failure.code))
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
            response_digest = sha256(packed(reply).encode()).hexdigest()
            if (not self.profile.permits(reported) or reply.get("service_tier", "default") != "default"
                    or (self.resolved is not None and reported != self.resolved)):
                if diagnostics is not None:
                    diagnostics.append(dict(attempt=attempt, stage="accounting", reason="model_or_tier_mismatch"))
                # The response tariff is unverified. Keep the reservation outstanding.
                self.ledger.reconcile(key, response_digest=response_digest)
                raise ProviderFailure("schema")
            if self.ledger.reconcile(key, usage=_usage(reply, self.endpoint),
                                     response_digest=response_digest) == "uncertain":
                if diagnostics is not None:
                    diagnostics.append(dict(attempt=attempt, stage="accounting", reason="usage_unverified"))
                raise ProviderFailure("ambiguous")
            self.resolved = reported
            try:
                call, self.continuation = parse_single(reply, self.endpoint, str(turn+1))
            except ProviderFailure as exc:
                if diagnostics is not None:
                    diagnostic = dict(attempt=attempt, stage="parse", reason=exc.reason)
                    if exc.tool_name is not None:
                        diagnostic["tool_name"] = exc.tool_name
                    diagnostics.append(diagnostic)
                self.circuit.failures += 1
                if self.recovery_used or attempt == 3:
                    raise
                self.circuit.check()
                self.recovery_used = recovery = True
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


def probe_contexts():
    text = PublicContext()
    image = PublicContext()
    image.image = _image_url(Image.new("RGB", (64, 64), (48, 110, 137)))
    return text, image

