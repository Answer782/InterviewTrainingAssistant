"""Native OpenAI Responses translation for the explicitly selected Ultrafast tier."""

from hashlib import sha256

from .service_presets import ANSWER_SERVICE_PRESETS, OPENAI_ENDPOINT

_ULTRAFAST_MODELS = frozenset(
    item.model for item in ANSWER_SERVICE_PRESETS
    if item.endpoint == OPENAI_ENDPOINT and any(tier == "ultrafast" for _, tier in item.service_tiers)
)


def openai_ultrafast_route(base_url, path, payload):
    """Admit only the official, access-controlled GPT-5.6 Sol Responses route."""
    if (base_url == OPENAI_ENDPOINT and path == "/chat/completions"
            and isinstance(payload.get("model"), str) and payload["model"] in _ULTRAFAST_MODELS
            and payload.get("service_tier") == "ultrafast"):
        return _OpenAIUltrafastRoute()
    return None


class _OpenAIUltrafastRoute:
    def wire_request(self, payload, key):
        body = {
            "model": payload["model"],
            "input": [_input_message(message) for message in payload["messages"]],
            "stream": payload["stream"],
            "service_tier": "ultrafast",
            # Responses stores outputs by default. Keep the application's
            # existing no-provider-history request behavior.
            "store": False,
        }
        max_tokens = payload.get("max_completion_tokens", payload.get("max_tokens"))
        if max_tokens is not None:
            body["max_output_tokens"] = max_tokens
        if effort := payload.get("reasoning_effort"):
            body["reasoning"] = {"effort": effort}
        headers = {
            "Accept": "text/event-stream" if body["stream"] else "application/json",
            "Accept-Encoding": "identity",
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        }
        return f"{OPENAI_ENDPOINT}/responses", body, headers

    def response(self, native_json):
        """Adapt a completed text response to the existing one-answer shape."""
        text, reason, error = _read_response(native_json)
        if error:
            return error
        result = _metadata(native_json)
        result["choices"] = [{
            "index": 0,
            "message": {"role": "assistant", "content": text if reason == "stop" else ""},
            "finish_reason": reason,
        }]
        return result

    def stream(self):
        return _OpenAIUltrafastStream()


class _OpenAIUltrafastStream:
    def __init__(self):
        self._received_text = sha256()
        self._response_id = None

    def receive(self, native_event):
        """Translate visible deltas and bind successful completion to the final response."""
        kind = native_event.get("type")
        if kind != "error" and native_event.get("error") is not None:
            return _error(native_event["error"]), True
        response = native_event.get("response")
        # An omitted ID is compatible. Two explicit response IDs must agree.
        for identity in (native_event.get("response_id"),
                         response.get("id") if isinstance(response, dict) else None):
            if identity is not None:
                if not isinstance(identity, str) or not identity or self._response_id not in (None, identity):
                    return _error(), True
                self._response_id = identity
        if kind == "response.output_text.delta":
            delta = native_event.get("delta")
            if not isinstance(delta, str):
                return _error(), True
            self._received_text.update(delta.encode("utf-8"))
            return _chunk(delta), False
        if kind in ("response.refusal.delta", "response.refusal.done"):
            return _chunk(reason="content_filter"), True
        if kind == "error":
            return _error(native_event), True
        if kind not in ("response.completed", "response.incomplete", "response.failed"):
            return None, False

        if not isinstance(response, dict) or kind != f"response.{response.get('status')}":
            return _error(), True
        text, reason, error = _read_response(response)
        if error:
            return error, True
        # Only the complete, unchanged stream may enter conversation history.
        if reason == "stop" and sha256(text.encode("utf-8")).digest() != self._received_text.digest():
            return _error(), True
        return {**_metadata(response), **_chunk(reason=reason)}, True


def _input_message(message):
    content = message["content"]
    if isinstance(content, str):
        return {"role": message["role"], "content": content}
    parts = []
    for part in content:
        if part["type"] == "text":
            parts.append({"type": "input_text", "text": part["text"]})
        elif part["type"] == "image_url":
            image = part["image_url"]
            parts.append({"type": "input_image", "image_url": image["url"],
                          "detail": image.get("detail", "auto")})
        else:
            raise ValueError("OPENAI-RESPONSES-INPUT-TYPE")
    return {"role": message["role"], "content": parts}


def _read_response(response):
    status = response.get("status")
    if status == "failed" or response.get("error") is not None:
        return "", None, _error(response.get("error"))
    if status == "incomplete":
        details = response.get("incomplete_details")
        cause = details.get("reason") if isinstance(details, dict) else None
        finish = {"max_output_tokens": "length", "content_filter": "content_filter"}.get(cause)
        return "", finish, None if finish else _error()
    output = response.get("output")
    if status != "completed" or not isinstance(output, list):
        return "", None, _error()
    text = []
    for item in output:
        if not isinstance(item, dict):
            return "", None, _error()
        if item.get("type") == "reasoning":
            continue
        if item.get("type") == "function_call":
            return "", "tool_calls", None
        if item.get("type") != "message" or item.get("role") != "assistant" or item.get("status") != "completed":
            return "", None, _error()
        content = item.get("content")
        if not isinstance(content, list):
            return "", None, _error()
        for part in content:
            if not isinstance(part, dict):
                return "", None, _error()
            if part.get("type") == "refusal":
                return "", "content_filter", None
            value = part.get("text")
            if part.get("type") != "output_text" or not isinstance(value, str):
                return "", None, _error()
            text.append(value)
    answer = "".join(text)
    return (answer, "stop", None) if answer.strip() else ("", None, _error())


def _metadata(response):
    result = {name: response[name] for name in ("id", "model", "service_tier")
              if isinstance(response.get(name), str)}
    reasoning = response.get("reasoning")
    if isinstance(reasoning, dict) and isinstance(reasoning.get("effort"), str):
        result["reasoning_effort"] = reasoning["effort"]
    usage = response.get("usage")
    if isinstance(usage, dict):
        fields = {
            "input_tokens": "prompt_tokens",
            "output_tokens": "completion_tokens",
            "total_tokens": "total_tokens",
            "input_tokens_details": "prompt_tokens_details",
            "output_tokens_details": "completion_tokens_details",
        }
        result["usage"] = {target: usage[source] for source, target in fields.items() if source in usage}
    return result


def _chunk(content="", *, reason=None):
    return {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": reason}]}


def _error(error=None):
    code = error.get("code") if isinstance(error, dict) else None
    # Keep only the bounded category. Upstream messages can contain request
    # details and belong to neither user diagnostics nor the answer.
    return {"error": {"code": code if isinstance(code, str) and len(code) <= 64 else "invalid_responses_event"}}
