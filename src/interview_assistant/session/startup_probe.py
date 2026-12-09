"""Transport-only launcher probe and shared startup diagnostic vocabulary.

The launcher probe is intentionally a transport-only path.  It must not
import :mod:`interview_assistant.answer.deepseek_provider`: that provider
constructs the full interview answer graph, whose context-pack modules read
the GUI/runtime project registry at import time. A frozen Launcher does not
own that registry and, more importantly, a startup connectivity check should
not load project material at all. Direct GUI startup imports only the safe
phase and public-code definitions from this module; it still owns its provider.
"""
import asyncio
import re
from contextlib import aclosing
from uuid import uuid4

from ..answer.deepseek_api import (
    DEEPSEEK_API_BASE_URL,
    DeepSeekApiClient,
    DeepSeekApiUnavailable,
    build_transport_owner_id,
    classify_sse_error,
)

# Retained for compatibility with old summary sentinels, never a success gate.
PROBE_READY = "OK"
PROBE_FIRST_CONTENT_TIMEOUT_SECONDS = 20.0


def startup_probe_payload(model: str) -> dict[str, object]:
    """Use one short public question with no interview or personal material."""

    return {
        "model": model,
        "messages": [
            {"role": "system", "content": "请用一句简短、完整的中文句子回答常识问题。"},
            {"role": "user", "content": "为什么白天通常能看见太阳？"},
        ],
        "stream": True,
        "temperature": 0.0,
        "max_tokens": 96,
        "thinking": {"type": "disabled"},
    }


async def validate_startup_probe_stream(events) -> None:
    """Consume the original stream through cleanup, then validate useful body.

    Native transport owns SSE DONE, deadlines and release receipts. This small
    consumer adds completion/content checks without a second request or storing
    the response in startup diagnostics. It never stops at the first token.
    """

    count = 0
    body_chars = 0
    meaningful = False
    stopped = False
    invalid = False
    async with aclosing(events):
        async for event in events:
            count += 1
            if count > 2048:
                raise DeepSeekApiUnavailable("健康检查事件超限。", code="probe_bad_ack")
            if "error" in event:
                code, retryable = classify_sse_error(event)
                raise DeepSeekApiUnavailable("健康检查流返回错误。", code=code, retryable=retryable)
            choices = event.get("choices")
            if not isinstance(choices, list) or not choices:
                continue  # Usage-only frames can follow the stop event.
            choice = choices[0]
            if not isinstance(choice, dict):
                invalid = True
                continue
            delta = choice.get("delta")
            content = delta.get("content", "") if isinstance(delta, dict) else ""
            if content is not None and not isinstance(content, str):
                invalid = True
                content = ""
            if content:
                if stopped:
                    invalid = True
                body_chars += len(content)
                meaningful = meaningful or any(char.isalnum() for char in content)
                if body_chars > 4096:
                    raise DeepSeekApiUnavailable("健康检查正文超限。", code="probe_bad_ack")
            reason = choice.get("finish_reason")
            if reason:
                invalid = invalid or stopped or reason != "stop"
                stopped = True
    if invalid or not meaningful or not stopped:
        raise DeepSeekApiUnavailable("健康检查没有完整有效正文。", code="probe_bad_ack")


def startup_probe_release_confirmed(receipt: object) -> bool:
    """Require the original response, generator and lease release evidence."""

    return bool(
        receipt is not None
        and getattr(receipt, "lease_released", False) is True
        and getattr(receipt, "response_closed", False) is True
        and getattr(receipt, "generator_closed", False) is True
        and not getattr(receipt, "close_error", "")
    )
DIRECT_PROBE_PHASES = (
    "owner_admission", "health_check", "http_dispatch", "await_response",
    "response_parse", "resource_release",
)
_SAFE_REASON_CODE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_SAFE_PHASE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")


def classify_startup_probe_error(cause: object, phase: object) -> str:
    """Map only bounded machine causes and phases to public startup codes.

    Exception messages, response bodies and credentials are deliberately not
    inputs. Unknown text cannot be echoed into a diagnostic receipt.
    """

    raw = str(cause or "").strip().lower()
    stage = str(phase or "").strip().lower()
    if not _SAFE_REASON_CODE.fullmatch(raw):
        raw = ""
    if not _SAFE_PHASE.fullmatch(stage):
        stage = ""
    if raw in {
        "resource_close_timeout", "resource_close_unconfirmed", "provider_cleanup_failed",
        "lease_release_unconfirmed", "pool_timeout", "owner_limit", "duplicate_request",
        "provider_closing", "request_cancelled", "request_timeout",
    }:
        return "DS-START-OWNER-001" if raw != "request_timeout" else "DS-START-TIMEOUT-001"
    if raw in {"connect_timeout", "network_error", "dns_error", "tls_error"}:
        return "DS-START-CONNECT-001"
    if raw in {"read_timeout", "first_content_timeout"}:
        return "DS-START-TIMEOUT-001"
    if re.fullmatch(r"http_[1-5][0-9]{2}", raw):
        return "DS-START-HTTP-001"
    if raw in {
        "probe_bad_ack", "probe_unconfirmed", "invalid_response", "empty_response",
        "response_parse", "stream_eof", "invalid_sse_json", "stream_invalid_json", "stream_error",
    }:
        return "DS-START-RESPONSE-001"
    if stage == "health_check" and raw in {
        "", "deepseek_unavailable", "key_missing", "key_read_failed",
    }:
        return "DS-START-KEY-001"
    return "DS-START-UNKNOWN-001"


class StartupProbeFailure(RuntimeError):
    """Public, nonsecret failure for one specific startup probe attempt."""

    def __init__(
        self, error_code: str, *, phase: str, attempt: int,
        http_status: int | None = None,
    ) -> None:
        allowed = {
            "DS-START-KEY-001", "DS-START-OWNER-001", "DS-START-CONNECT-001",
            "DS-START-HTTP-001", "DS-START-RESPONSE-001", "DS-START-TIMEOUT-001",
            "DS-START-UNKNOWN-001", "DS-START-DISABLED-001",
        }
        self.error_code = error_code if error_code in allowed else "DS-START-UNKNOWN-001"
        self.phase = phase if _SAFE_PHASE.fullmatch(phase) else "unknown"
        self.attempt = max(0, min(100, int(attempt)))
        self.http_status = (
            http_status if type(http_status) is int and 100 <= http_status <= 599
            else None
        )
        super().__init__(self.error_code)


def _response_text(response: dict[str, object]) -> str:
    """Read only the bounded assistant content needed by the probe."""

    choices = response.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first = choices[0]
    if not isinstance(first, dict):
        return ""
    message = first.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(item.get("text", ""))
            for item in content
            if isinstance(item, dict)
        )
    return ""


class _StartupDeepSeekProbe:
    """Minimal DeepSeek probe that has no project-pack import dependency.

    This object deliberately implements only the small protocol consumed by
    ``StartupProbeOwner``.  The full ``DeepSeekAnswerProvider`` remains the
    GUI answer provider; keeping the two paths separate prevents a missing
    frozen catalog from turning a harmless key/API probe into a pack failure.
    """

    def __init__(self, model: str, *, timeout_seconds: float, key_getter) -> None:
        self.model = str(model or "").strip()
        self.client = DeepSeekApiClient(
            base_url=DEEPSEEK_API_BASE_URL,
            timeout_seconds=timeout_seconds,
            key_getter=key_getter,
        )
        self._probe_generation = 0
        self._probe_performed = False
        self._probe_succeeded = False
        self._last_probe_error_code = ""
        self._probe_phase = "probe_dispatch"
        self._probe_transport_owner_id = ""

    @property
    def probe_performed(self) -> bool:
        return self._probe_performed

    @property
    def probe_succeeded(self) -> bool:
        return self._probe_succeeded

    @property
    def probe_phase(self) -> str:
        return self._probe_phase

    @property
    def probe_cleanup_receipt(self):
        return self.client.release_receipt_for_owner(self._probe_transport_owner_id)

    @property
    def last_probe_error_code(self) -> str:
        return self._last_probe_error_code

    async def probe(self) -> bool:
        self._probe_generation += 1
        generation = self._probe_generation
        self._probe_performed = False
        self._probe_succeeded = False
        self._last_probe_error_code = ""
        self._probe_transport_owner_id = ""

        def set_phase(phase: str) -> None:
            # Phase callbacks can arrive after a newer probe took ownership.
            if generation == self._probe_generation:
                self._probe_phase = phase

        set_phase("health_check")
        if not self.client.has_configured_key():
            raise DeepSeekApiUnavailable("未配置 DeepSeek API Key。")

        payload = startup_probe_payload(self.model)

        def dispatched() -> None:
            # The transport calls this only for this probe's native request.
            if self._probe_generation == generation:
                self._probe_performed = True

        set_phase("http_dispatch")
        owner_id = build_transport_owner_id(purpose="probe", request_id=f"launcher-probe-{generation}")
        self._probe_transport_owner_id = owner_id
        try:
            events = self.client.stream_events(
                "/chat/completions", payload, owner_id=owner_id, purpose="probe",
                first_content_timeout_seconds=PROBE_FIRST_CONTENT_TIMEOUT_SECONDS,
                on_native_request_dispatch=dispatched,
                on_response_headers=lambda: set_phase("response_parse"),
            )
            await validate_startup_probe_stream(events)
        except DeepSeekApiUnavailable as exc:
            if generation == self._probe_generation:
                self._last_probe_error_code = str(getattr(exc, "code", "") or "")[:64]
            raise
        set_phase("resource_release")
        if not startup_probe_release_confirmed(self.client.release_receipt_for_owner(owner_id)):
            raise DeepSeekApiUnavailable(
                "DeepSeek 健康检查资源释放未确认。", code="lease_release_unconfirmed",
            )
        if self._probe_generation != generation or not self._probe_performed:
            raise DeepSeekApiUnavailable("DeepSeek 健康检查未确认真实请求。")
        self._probe_succeeded = True
        set_phase("complete")
        return True

    async def aclose(self) -> None:
        await self.client.aclose()


class StartupProbeOwner:
    def __init__(self, factory):
        self.factory = factory
        self.run_id = str(uuid4())
        self._task = None
        self._closed = False

    async def result(self):
        if self._closed:
            raise RuntimeError('startup_probe_owner_closed')
        if self._task is None:
            self._task = asyncio.create_task(self._perform(), name='launcher-startup-probe')
            self._task.add_done_callback(self._observe)
        return dict(await asyncio.shield(self._task))

    @staticmethod
    def _observe(task):
        if not task.cancelled():
            task.exception()

    async def _perform(self):
        provider = None
        phase = 'provider_construct'
        result = {'probe_run_id': self.run_id, 'ok': False,
                  'deepseek_probe_performed': False, 'deepseek_probe_succeeded': False,
                  'error_code': ''}
        try:
            provider = self.factory()
            phase = 'probe'
            async with asyncio.timeout(30):
                ok = await provider.probe()
            result['ok'] = bool(ok is True and provider.probe_performed is True
                                and provider.probe_succeeded is True)
            if not result['ok']:
                result['error_code'] = 'probe_unconfirmed'
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # Never serialize provider exception text (could contain a URL/key).
            provider_phase = str(getattr(provider, 'probe_phase', '') or '').strip()
            if provider_phase and all(character.isalnum() or character == '_'
                                      for character in provider_phase[:48]):
                phase = provider_phase[:48]
            result['error_code'] = f'{phase}_{type(exc).__name__}'
        finally:
            if provider is not None:
                result['deepseek_probe_performed'] = getattr(provider, 'probe_performed', False) is True
                result['deepseek_probe_succeeded'] = getattr(provider, 'probe_succeeded', False) is True
                try:
                    async with asyncio.timeout(5):
                        await provider.aclose()
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # A probe whose owned transport cannot close is not a
                    # valid readiness proof.  Keep the diagnostic nonsecret.
                    result['ok'] = False
                    result['error_code'] = f'probe_close_{type(exc).__name__}'
        return result

    async def close(self):
        self._closed = True
        if self._task is not None:
            if not self._task.done() and not self._task.cancelling():
                self._task.cancel()
            await asyncio.shield(asyncio.gather(self._task, return_exceptions=True))

    def accepts(self, receipt):
        task = self._task
        if (self._closed or task is None or not task.done() or task.cancelled()
                or task.exception() is not None):
            return False
        result = task.result()
        return (result.get('ok') is True and receipt.get('probe_run_id') == self.run_id
                and result.get('probe_run_id') == self.run_id
                and result.get('deepseek_probe_performed') is True
                and result.get('deepseek_probe_succeeded') is True)


def native_probe_factory(paths):
    # Lazy imports keep the Launcher cheap; no project material or answer
    # history is loaded, and no secret crosses the IPC channel.  Do not import
    # DeepSeekAnswerProvider here: its full answer graph imports the runtime
    # project registry and is not part of a Launcher-only probe.
    from ..answer.service_profile import official_deepseek_model
    from ..config import SettingsStore
    from ..security import DeepSeekKeyStore
    settings = SettingsStore(paths).load()
    if not settings.deepseek_external_enabled:
        raise RuntimeError('external_answer_disabled')
    return _StartupDeepSeekProbe(
        official_deepseek_model(settings.deepseek_model),
        timeout_seconds=20,
        key_getter=DeepSeekKeyStore(paths).read,
    )
