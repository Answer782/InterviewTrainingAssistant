"""Account balance for an explicit settings action, independent of inference."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import AsyncExitStack
from dataclasses import dataclass, replace
from enum import StrEnum

import httpx

from ..answer.compatible_service import probe_answer_stream, synthetic_image_check
from ..answer.deepseek_api import (
    DEEPSEEK_API_BASE_URL,
    DeepSeekApiClient,
    DeepSeekApiUnavailable,
    DeepSeekCleanupTimeoutError,
    DeepSeekTransportCleanupError,
    deepseek_failure_message,
)
from ..answer.service_profile import DEEPSEEK_REASONING_EFFORTS, official_deepseek_model

DEEPSEEK_BALANCE_URL = f"{DEEPSEEK_API_BASE_URL}/user/balance"
ALIYUN_ACCOUNT_CONSOLE_URL = "https://billing-cost.console.aliyun.com/fortune/billing-account"
_BALANCE_TIMEOUT_SECONDS = 5.0
_MAX_BALANCE_BYTES = 16 * 1024
_MONEY = re.compile(r"-?[0-9]+(?:\.[0-9]+)?")


class BalanceState(StrEnum):
    SUCCESS = "success"
    NOT_CONFIGURED = "not_configured"
    CREDENTIAL_REJECTED = "credential_rejected"
    TIMEOUT = "timeout"
    NETWORK_ERROR = "network_error"
    HTTP_ERROR = "http_error"
    INVALID_RESPONSE = "invalid_response"
    MANUAL_CONSOLE = "manual_console"


@dataclass(frozen=True, slots=True)
class CurrencyBalance:
    """Money strings retain the precision and currency returned by DeepSeek."""

    currency: str
    total_balance: str
    granted_balance: str
    topped_up_balance: str


@dataclass(frozen=True, slots=True)
class BalanceResult:
    """Bounded result for display, with no credential or provider error text."""

    state: BalanceState
    balances: tuple[CurrencyBalance, ...] = ()
    is_available: bool | None = None
    http_status: int | None = None
    console_url: str = ""
    console_hint: str = ""
    cleanup_confirmed: bool = True


def cloud_asr_balance() -> BalanceResult:
    """The current Model Studio inference credential cannot access BSS billing."""
    return BalanceResult(
        BalanceState.MANUAL_CONSOLE,
        console_url=ALIYUN_ACCOUNT_CONSOLE_URL,
        console_hint="百炼语音密钥仅用于模型服务。请在阿里云费用与成本 → 账户 → 资金账户查看余额。",
    )


def _require_active_check(stop_requested) -> None:
    if stop_requested is not None and stop_requested():
        raise asyncio.CancelledError("settings_preflight_stopped")


async def _close_owned_check(close, on_cleanup_failure) -> bool:
    """Settle the original close even if Full Exit cancels during cleanup."""
    owner = asyncio.create_task(close())
    cancelled = None
    while not owner.done():
        try:
            await asyncio.shield(owner)
        except asyncio.CancelledError as error:
            cancelled = error
        except Exception:
            break
    closed = not owner.cancelled() and owner.exception() is None
    if not closed and on_cleanup_failure is not None:
        on_cleanup_failure()
    if cancelled is not None:
        raise cancelled
    return closed


DEEPSEEK_MODEL_PROBE_READY = "当前模型可用"


async def probe_deepseek_model(key: str, model: str, *, client_factory=DeepSeekApiClient,
                               stop_requested=None, on_cleanup_failure=None, image=False,
                               reasoning_effort="none") -> str:
    """Explicit smoke test; no interview input or project materials are sent."""
    _require_active_check(stop_requested)
    if not key:
        return "请先保存 DeepSeek 密钥"
    expected, content = synthetic_image_check() if image else ("ok", "Reply with OK.")
    thinking = reasoning_effort in DEEPSEEK_REASONING_EFFORTS
    payload = {
        "model": official_deepseek_model(model), "messages": [{"role": "user", "content": content}],
        "stream": True, "max_tokens": 1024 if thinking else 12,
        "thinking": {"type": "enabled" if thinking else "disabled"},
    }
    if thinking:
        payload["reasoning_effort"] = reasoning_effort
    client = client_factory(key_getter=lambda: key, timeout_seconds=12)
    failure = ""
    cleanup_unconfirmed = False
    try:
        async with asyncio.timeout(12):
            valid, metadata, *_ = await probe_answer_stream(
                client, payload, expected, timeout=12, check_active=lambda: _require_active_check(stop_requested),
            )
            if model_echo := metadata.get("model"):
                if official_deepseek_model(model_echo) != payload["model"]:
                    failure = "probe_model_mismatch"
    except asyncio.CancelledError as error:
        if getattr(error, "cleanup_errors", ()) and on_cleanup_failure is not None:
            on_cleanup_failure()
        raise
    except (DeepSeekCleanupTimeoutError, DeepSeekTransportCleanupError) as error:
        if isinstance(error, DeepSeekTransportCleanupError) and error.primary_error is not None:
            failure = error.code
        cleanup_unconfirmed = True
        if on_cleanup_failure is not None:
            on_cleanup_failure()
    except DeepSeekApiUnavailable as error:
        failure = error.code
    except (TimeoutError, httpx.TimeoutException):
        failure = "request_timeout"
    except (httpx.HTTPError, OSError):
        failure = "network_error"
    except ValueError:
        failure = "provider_failed"
    finally:
        if not await _close_owned_check(client.aclose, on_cleanup_failure):
            cleanup_unconfirmed = True
    if failure or cleanup_unconfirmed:
        message = "DeepSeek 自测失败。"
        if failure == "probe_model_mismatch":
            message += "服务返回了不同的模型，请检查配置。"
        elif failure:
            message += deepseek_failure_message(failure)
        if cleanup_unconfirmed:
            message += deepseek_failure_message("resource_close_unconfirmed")
        return message
    if valid:
        return DEEPSEEK_MODEL_PROBE_READY
    return "DeepSeek 自测未收到完整的预期答案。"


async def query_deepseek_balance(
    key: str, *, transport: httpx.AsyncBaseTransport | None = None,
    stop_requested=None, on_cleanup_failure=None,
) -> BalanceResult:
    """Fetch the official account balance once using the current saved key."""
    _require_active_check(stop_requested)
    key = key.strip()
    if not key:
        return BalanceResult(BalanceState.NOT_CONFIGURED)
    if not re.fullmatch(r"[!-~]+", key):
        return BalanceResult(BalanceState.CREDENTIAL_REJECTED)
    headers = {
        "Accept": "application/json",
        "Accept-Encoding": "identity",
        "Authorization": f"Bearer {key}",
    }

    async def guard_dispatch(_request):
        _require_active_check(stop_requested)

    resources = AsyncExitStack()
    try:
        # The request deadline bounds slow fragments. The original cleanup
        # continues through cancellation under the desktop's exit deadline.
        async with asyncio.timeout(_BALANCE_TIMEOUT_SECONDS):
            client = await resources.enter_async_context(httpx.AsyncClient(
                timeout=_BALANCE_TIMEOUT_SECONDS, follow_redirects=False, transport=transport,
                event_hooks={"request": [guard_dispatch]},
            ))
            response = await resources.enter_async_context(client.stream("GET", DEEPSEEK_BALANCE_URL, headers=headers))
            result = await _read_balance_response(response)
    except (TimeoutError, httpx.TimeoutException):
        result = BalanceResult(BalanceState.TIMEOUT)
    except httpx.RequestError:
        result = BalanceResult(BalanceState.NETWORK_ERROR)
    except (ImportError, ValueError):
        # Invalid proxy environment configuration can prevent client creation.
        result = BalanceResult(BalanceState.NETWORK_ERROR)
    finally:
        closed = await _close_owned_check(resources.aclose, on_cleanup_failure)
    return result if closed else replace(result, cleanup_confirmed=False)


async def _read_balance_response(response) -> BalanceResult:
    status = response.status_code
    if status in (401, 403):
        return BalanceResult(BalanceState.CREDENTIAL_REJECTED, http_status=status)
    if status != 200:
        return BalanceResult(BalanceState.HTTP_ERROR, http_status=status)
    invalid = BalanceResult(BalanceState.INVALID_RESPONSE)
    if response.headers.get("content-encoding", "identity").lower() != "identity":
        return invalid
    body = bytearray()
    if response.is_stream_consumed:
        if len(response.content) > _MAX_BALANCE_BYTES:
            return invalid
        body.extend(response.content)
    else:
        # The exit stack owns the close. HTTPX's convenience iterator closes
        # at EOF and can otherwise lose its close receipt to a concurrent cancel.
        async for chunk in response.stream:
            if len(body) + len(chunk) > _MAX_BALANCE_BYTES:
                return invalid
            body.extend(chunk)
    return _parse_balance(body)


def _parse_balance(body: bytearray) -> BalanceResult:
    invalid = BalanceResult(BalanceState.INVALID_RESPONSE)
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError):
        return invalid
    if not isinstance(payload, dict):
        return invalid
    available = payload.get("is_available")
    rows = payload.get("balance_infos")
    if not isinstance(available, bool) or not isinstance(rows, list):
        return invalid

    balances: list[CurrencyBalance] = []
    currencies: set[str] = set()
    for row in rows:
        if not isinstance(row, dict):
            return invalid
        currency = row.get("currency")
        if currency not in ("CNY", "USD") or currency in currencies:
            return invalid
        amounts = tuple(
            row.get(field) for field in ("total_balance", "granted_balance", "topped_up_balance")
        )
        if not all(isinstance(amount, str) and len(amount) <= 64 and _MONEY.fullmatch(amount)
                   for amount in amounts):
            return invalid
        balances.append(CurrencyBalance(currency, *amounts))
        currencies.add(currency)
    return BalanceResult(BalanceState.SUCCESS, tuple(balances), available)
