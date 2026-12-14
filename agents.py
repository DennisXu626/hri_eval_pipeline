"""Offline policy, OpenAI-compatible vision adapter and plugin loading."""

import base64
import importlib
import json
import math
import os
import time
from io import BytesIO
from collections.abc import Callable
from dataclasses import replace
from http.client import HTTPException
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from contracts import Action, Observation
from hardware_contracts import HEAD, HEIGHT, WIDTH, HardwareObservation, PerceptionState
from PIL import Image


def hardware_png(pixels: bytes) -> bytes:
    buffer = BytesIO()
    Image.frombytes("RGB", (WIDTH, HEIGHT), pixels).save(buffer, format="PNG")
    return buffer.getvalue()


def strict_vlm_payload(obs: HardwareObservation, state: PerceptionState | None = None) -> dict:
    """Offline chat request body. No legacy skill menu, free-form feedback or provider."""
    if type(obs) is not HardwareObservation or tuple(c.name for c in obs.cameras) != HEAD:
        raise ValueError("Expected calibrated head stereo")
    public = obs.to_public_dict()
    if state is not None:
        if type(state) is not PerceptionState:
            raise TypeError("Expected perception estimates")
        public["estimates"] = state.to_public_dict()
    content = [{"type": "text", "text": json.dumps(public, allow_nan=False, sort_keys=True)}]
    for pixels in obs.rgb:
        encoded = base64.b64encode(hardware_png(pixels)).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}})
    return {"messages": [{"role": "user", "content": content}]}

CODEX_AUTH_PATH = Path.home() / "AppData" / "Local" / "Codex-API" / "auth.json"
MAX_RAW_CHARS = 4_096
MAX_RESPONSE_BYTES = 1_048_576

SKILL_MENU = """Choose one robot skill:
- pickup: Lift the fork by its neck.
- present_handle: Move the held fork handle into the receiver's reach.
- wait: Keep the current pose for 0.50 simulated seconds.
- robot_release: Open the grip only while holding the fork with shared_support_s >= 0.30.
- retreat: Move the robot hand away after human_retains is true.
Return one JSON object, for example {"skill":"wait"}. You may include string fields
"say" and "cue". Use the current image and public state. Touch alone is insufficient for release."""


class AgentProviderError(RuntimeError):
    """A request could not produce a usable provider response."""


class _AdapterProviderError(AgentProviderError):
    """A built-in provider diagnostic constructed without request or response text."""


class DummyAgent:
    def act(self, observation: Observation) -> Action:
        transfer = observation.transfer
        if transfer.human_retains:
            return Action("retreat")
        if not transfer.robot_holds:
            return Action("pickup")
        last = observation.last_result
        if last and last.skill == "pickup" and last.status == "executed" and not transfer.human_handle_contacts_only:
            return Action("present_handle")
        # The wrist can leave the pointing cone while aligning to a presented fork.
        receiving = last and last.status == "executed" and last.skill in ("present_handle", "wait")
        if not transfer.handle_points_to_receiver and not receiving:
            return Action("present_handle")
        if transfer.shared_support_s >= 0.30:
            return Action("robot_release")
        return Action("wait")


def _resolve_api_key(api_key_env: str) -> str | None:
    if not api_key_env:
        return None
    key = os.environ.get(api_key_env)
    if key is None and api_key_env == "OPENAI_API_KEY":
        try:
            data = json.loads(CODEX_AUTH_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            data = {}
        except (OSError, ValueError, RecursionError):
            raise _AdapterProviderError("Could not read the local Codex API credentials.") from None
        if isinstance(data, dict):
            key = data.get("OPENAI_API_KEY") or data.get("api_key")
    if not isinstance(key, str) or not key.strip():
        raise _AdapterProviderError("The configured API credential is missing.")
    return key.strip()


def _redact_credential(text: str | None, key: str | None) -> str | None:
    if key and text is not None and key in text:
        return "[REDACTED]"
    return text


class _NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _http_transport(request: Request, timeout_s: float) -> bytes:
    # Redirects could resend credentials or change a POST into a GET.
    with build_opener(ProxyHandler(), _NoRedirects()).open(request, timeout=timeout_s) as response:
        return response.read(MAX_RESPONSE_BYTES + 1)


class OpenAICompatibleVLMAgent:
    """One Chat Completions POST per act. A custom transport returns response bytes."""

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        timeout_s: float = 60,
        max_tokens: int = 300,
        max_retries: int = 2,
        retry_backoff_s: float = 1.0,
        transport: Callable[[Request, float], bytes] | None = None,
    ):
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise _AdapterProviderError("Provider timeout must be positive and finite.")
        if type(max_tokens) is not int or max_tokens <= 0:
            raise _AdapterProviderError("Provider max_tokens must be a positive integer.")
        if type(max_retries) is not int or max_retries < 0:
            raise _AdapterProviderError("Provider max_retries must be a non-negative integer.")
        if not math.isfinite(retry_backoff_s) or retry_backoff_s < 0:
            raise _AdapterProviderError("Provider retry_backoff_s must be non-negative and finite.")
        self.model = model
        self._url = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = _resolve_api_key(api_key_env)
        self._timeout_s = timeout_s
        self._max_tokens = max_tokens
        self._max_retries = max_retries
        self._retry_backoff_s = retry_backoff_s
        self._transport = transport if transport is not None else _http_transport
        self.last_raw_response: str | None = None
        self.last_usage: dict[str, int] | None = None

    def act(self, observation: Observation) -> Action:
        self.last_raw_response = None
        self.last_usage = None
        frame = observation.rgb.get("robot_head")
        if not frame or not frame.startswith(b"\x89PNG\r\n\x1a\n"):
            raise _AdapterProviderError("A robot_head PNG is required for a multimodal request.")
        image = base64.b64encode(frame).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": f"{SKILL_MENU}\n\nPublic state:\n{observation.public_text()}"},
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
            ]}],
            "max_tokens": self._max_tokens,
        }
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "hri-eval-pipeline/0.1",
            "Connection": "close",
        }
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        body = None
        for attempt in range(self._max_retries + 1):
            try:
                request = Request(
                    self._url, json.dumps(payload).encode("utf-8"), headers, method="POST",
                )
                body = self._transport(request, self._timeout_s)
                break
            except HTTPError as exc:
                code = exc.code
                if type(code) is int and 100 <= code <= 599:
                    raise _AdapterProviderError(f"Provider returned HTTP {code}.") from None
                raise _AdapterProviderError("Provider returned an HTTP error.") from None
            except (OSError, HTTPException) as exc:
                if attempt < self._max_retries:
                    if self._retry_backoff_s > 0:
                        time.sleep(self._retry_backoff_s * (attempt + 1))
                    continue
                raise _AdapterProviderError(
                    f"Provider connection failed or timed out ({type(exc).__name__})."
                ) from None
            except Exception as exc:
                raise _AdapterProviderError(f"Provider request failed ({type(exc).__name__}).") from None

        if not isinstance(body, bytes) or len(body) > MAX_RESPONSE_BYTES:
            raise _AdapterProviderError("Invalid or oversized provider response body.")
        try:
            response = json.loads(body)
            raw = response["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, RecursionError):
            raise _AdapterProviderError("Invalid Chat Completions response.") from None
        usage = response.get("usage")
        if isinstance(usage, dict):
            self.last_usage = {
                name: usage[name]
                for name in ("prompt_tokens", "completion_tokens", "total_tokens")
                if type(usage.get(name)) is int and usage[name] >= 0
            } or None
        # Invalid replies may contain credentials that parsing could not safely decode.
        action = Action.from_json(raw)
        # JSON escapes can hide an echoed key until after parsing.
        say, cue = self._redact(action.say), self._redact(action.cue)
        if (say, cue) != (action.say, action.cue):
            self.last_raw_response = "[REDACTED]"
            return replace(action, say=say, cue=cue)
        self.last_raw_response = self._redact(raw)[:MAX_RAW_CHARS]
        return action

    def _redact(self, text: str | None) -> str | None:
        return _redact_credential(text, self._api_key)


def load_class(spec: str):
    """Load a top-level class or function from module:name."""
    module, separator, name = spec.partition(":")
    if not separator or not module or not name or ":" in name:
        raise ValueError("Plugin must use module:name syntax.")
    return getattr(importlib.import_module(module), name)
