"""Translate the official Anthropic Messages API into the existing answer protocol.

This adapter owns only the wire shape. The answer client retains credential
admission, dispatch, timeouts, usage accounting, and transport cleanup.
"""

from __future__ import annotations

from .service_presets import ANSWER_SERVICE_PRESETS, ANTHROPIC_BASE_URL, ANTHROPIC_EFFORTS

ANTHROPIC_FAST_MODELS = frozenset(
    item.model for item in ANSWER_SERVICE_PRESETS
    if item.endpoint == ANTHROPIC_BASE_URL and item.speed_field == "speed"
    and any(tier == "fast" for _, tier in item.service_tiers)
)
# Retain legacy manual profiles independently of the selectable premium presets.
ANTHROPIC_MODELS = ANTHROPIC_FAST_MODELS | {"claude-haiku-5-5", "claude-sonnet-5-5"}
_IMAGE_TYPES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})
_STOP_REASONS = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}
_ERROR_STATUS = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "api_error": 500,
    "overloaded_error": 529,
}


def native_chat_route(
    base_url: str, path: str, payload: dict[str, object],
) -> AnthropicMessagesRoute | None:
    """Select the native route only for a supported model and official endpoint."""
    model = payload.get("model")
    if (base_url.rstrip("/") == ANTHROPIC_BASE_URL and path == "/chat/completions"
            and isinstance(model, str) and model in ANTHROPIC_MODELS):
        return AnthropicMessagesRoute()
    return None


def _content_blocks(content: str | list[dict]) -> list[dict]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}] if content else []
    blocks = []
    for part in content:
        kind = part["type"]
        if kind == "text":
            if part["text"]:
                blocks.append({"type": "text", "text": part["text"]})
        elif kind == "image_url":
            image = part["image_url"]["url"]
            info, separator, data = image.partition(",")
            media_type = info.removeprefix("data:").removesuffix(";base64")
            if not separator or not data or media_type not in _IMAGE_TYPES or info != "data:" + media_type + ";base64":
                raise ValueError("ANSWER-ANTHROPIC-IMAGE")
            blocks.append({"type": "image", "source": {
                "type": "base64", "media_type": media_type, "data": data,
            }})
        else:
            raise ValueError("ANSWER-ANTHROPIC-CONTENT")
    return blocks


def _finish_reason(reason: object) -> str | None:
    if not isinstance(reason, str) or not reason:
        return None
    # A continuation or unknown stop must not certify the answer as complete.
    return _STOP_REASONS.get(reason, "incomplete")


def _usage(raw: dict) -> dict[str, int] | None:
    prompt = raw.get("input_tokens")
    output = raw.get("output_tokens")
    cached = raw.get("cache_read_input_tokens", 0)
    written = raw.get("cache_creation_input_tokens", 0)
    if any(type(value) is not int or value < 0 for value in (prompt, output, cached, written)):
        return None
    prompt += cached + written
    return {"prompt_tokens": prompt, "completion_tokens": output, "total_tokens": prompt + output}


def _append_usage(result: dict, raw: dict) -> None:
    usage = _usage(raw)
    if usage is not None:
        result["usage"] = usage
    speed = raw.get("speed")
    if speed in ("standard", "fast"):
        result["speed"] = speed


class AnthropicMessagesRoute:
    """Prepare official Messages requests and normalize bounded API results."""

    @staticmethod
    def wire_request(payload: dict, key: str) -> tuple[str, dict, dict[str, str]]:
        model = payload["model"]
        request = {
            "model": model,
            "max_tokens": payload["max_tokens"],
            "stream": payload["stream"],
            "messages": [],
        }
        system = []
        for message in payload["messages"]:
            role = message["role"]
            blocks = _content_blocks(message["content"])
            if role == "system":
                if any(block["type"] != "text" for block in blocks):
                    raise ValueError("ANSWER-ANTHROPIC-SYSTEM")
                system.extend(blocks)
            elif role in ("user", "assistant"):
                if blocks:
                    request["messages"].append({"role": role, "content": blocks})
            else:
                raise ValueError("ANSWER-ANTHROPIC-ROLE")
        if system:
            request["system"] = system
        effort = payload.get("reasoning_effort")
        if effort:
            if effort not in ANTHROPIC_EFFORTS:
                raise ValueError("ANSWER-ANTHROPIC-EFFORT")
            request["thinking"] = {"type": "adaptive", "display": "omitted"}
            request["output_config"] = {"effort": effort}
        headers = {
            "Accept": "text/event-stream" if payload["stream"] else "application/json",
            "Accept-Encoding": "identity",
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": key,
        }
        speed = payload.get("speed")
        if speed == "fast":
            if model not in ANTHROPIC_FAST_MODELS:
                raise ValueError("ANSWER-ANTHROPIC-SPEED")
            request["speed"] = "fast"
            headers["anthropic-beta"] = "fast-mode-2026-02-01"
        elif speed not in (None, "", "standard"):
            raise ValueError("ANSWER-ANTHROPIC-SPEED")
        return ANTHROPIC_BASE_URL + "/messages", request, headers

    @staticmethod
    def response(event: dict) -> dict:
        content = event.get("content")
        # A text fragment cannot override a conflicting native envelope or
        # a tool request. Never forward the server's diagnostic text.
        valid = (
            event.get("type", "message") == "message"
            and event.get("role", "assistant") == "assistant"
            and event.get("error") is None
            and isinstance(content, list)
            and all(isinstance(block, dict) and (
                block.get("type") in ("thinking", "redacted_thinking")
                or block.get("type") == "text" and isinstance(block.get("text"), str)
            ) for block in content)
        )
        text = "".join(block["text"] for block in content if block["type"] == "text") if valid else ""
        reason = _finish_reason(event.get("stop_reason"))
        result = {"choices": [{
            "index": 0,
            "message": {"role": event.get("role", "assistant"), "content": text},
            "finish_reason": "incomplete" if not valid and reason == "stop" else reason,
        }]}
        model = event.get("model")
        if isinstance(model, str):
            result["model"] = model
        if isinstance(raw := event.get("usage"), dict):
            _append_usage(result, raw)
        return result

    @staticmethod
    def stream() -> AnthropicMessagesStream:
        return AnthropicMessagesStream()


class AnthropicMessagesStream:
    """Retain the last authoritative counters and stop reason until message_stop."""

    def __init__(self):
        self._usage: dict = {}
        self._finish_reason: str | None = None
        self._model: str | None = None
        self._started = False

    def receive(self, event: dict) -> tuple[dict | None, bool]:
        kind = event.get("type")
        # Return only a fixed error category. The provider rejects it before
        # either the standby race or the first-visible-text callback.
        if kind != "error" and event.get("error") is not None:
            return {"error": {"type": "invalid_message"}}, False
        if kind in ("content_block_start", "content_block_delta", "message_delta", "message_stop") and not self._started:
            return {"error": {"type": "invalid_message"}}, False
        if self._finish_reason is not None and kind in ("content_block_start", "content_block_delta"):
            return {"error": {"type": "invalid_message"}}, False
        if kind == "message_start":
            if self._started:
                return {"error": {"type": "invalid_message"}}, False
            self._started = True
            message = event.get("message")
            if (not isinstance(message, dict) or message.get("type", "message") != "message"
                    or message.get("role", "assistant") != "assistant"
                    or message.get("error") is not None or message.get("content", []) != []):
                return {"error": {"type": "invalid_message"}}, False
            if isinstance(usage := message.get("usage"), dict):
                self._usage.update(usage)
            if isinstance(model := message.get("model"), str):
                self._model = model
        elif kind == "message_delta":
            delta = event.get("delta")
            if (not isinstance(delta, dict) or delta.get("error") is not None
                    or delta.get("role", "assistant") != "assistant"):
                return {"error": {"type": "invalid_message"}}, False
            if (reason := _finish_reason(delta.get("stop_reason"))) is not None:
                if self._finish_reason is not None:
                    return {"error": {"type": "invalid_message"}}, False
                self._finish_reason = reason
            if isinstance(usage := event.get("usage"), dict):
                self._usage.update(usage)
        elif kind == "message_stop":
            terminal = {"choices": [{"index": 0, "delta": {}, "finish_reason": self._finish_reason}]}
            if self._model:
                terminal["model"] = self._model
            _append_usage(terminal, self._usage)
            return terminal, True
        elif kind == "error":
            error = event.get("error")
            code = error.get("type") if isinstance(error, dict) else None
            status = _ERROR_STATUS.get(code) if isinstance(code, str) else None
            # Server error prose can echo input or provider diagnostics.
            return {"error": {"status": status, "type": "api_error"}}, False
        elif kind in ("content_block_start", "content_block_delta"):
            start = kind == "content_block_start"
            block = event.get("content_block" if start else "delta")
            if not isinstance(block, dict) or block.get("error") is not None:
                return {"error": {"type": "invalid_message"}}, False
            hidden = (("thinking", "redacted_thinking") if start else
                      ("thinking_delta", "signature_delta", "citations_delta"))
            if block.get("type") in hidden:
                return None, False
            text = block.get("text")
            if block.get("type") != ("text" if start else "text_delta") or not isinstance(text, str):
                return {"error": {"type": "invalid_message"}}, False
            if text:
                return {"choices": [{"index": 0, "delta": {"content": text}}]}, False
        return None, False
