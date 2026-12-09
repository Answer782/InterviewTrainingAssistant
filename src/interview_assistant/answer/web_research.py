"""Project-scoped public-web research through the supported DeepSeek route.

The production application deliberately has one online research adapter. It
receives only the current question; local resume, project and session content
is assembled by the controller and is never sent through this interface.
Public facts are accepted only when the response contains a visible summary
and auditable HTTP(S) source URLs.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from itertools import chain, islice
from typing import Callable
from urllib.parse import urlsplit
from uuid import uuid4

from ..domain import WebResearchResult, WebSource
from .deepseek_api import (
    DEEPSEEK_API_BASE_URL,
    DeepSeekApiClient,
    DeepSeekApiUnavailable,
    DeepSeekCleanupTimeoutError,
    DeepSeekTransportCleanupError,
    build_transport_owner_id,
)
from .service_profile import DEFAULT_DEEPSEEK_MODEL, official_deepseek_model


class WebResearchUnavailable(RuntimeError):
    """The supported public-web route is not configured or failed closed."""


MAX_WEB_SOURCES = 16
MAX_WEB_SOURCE_URL_CHARS = 2_048


class DeepSeekWebResearchProvider:
    """DeepSeek server-side ``deepseek_web_search`` adapter."""

    provider_name = "deepseek_web_search"

    def __init__(
        self,
        model: str = DEFAULT_DEEPSEEK_MODEL,
        *,
        timeout_seconds: float = 30.0,
        client: DeepSeekApiClient | None = None,
        key_getter: Callable[[], str] | None = None,
        post_json: Callable[[str, dict[str, object], str, float], object] | None = None,
    ) -> None:
        self.model = official_deepseek_model(model)
        self.client = client or DeepSeekApiClient(
            base_url=DEEPSEEK_API_BASE_URL,
            timeout_seconds=timeout_seconds,
            key_getter=key_getter,
            post_json=post_json,
        )

    async def health(self) -> str:
        return "ready" if self.client.has_configured_key() else "not_configured"

    async def search(self, query: str, project_id: str) -> WebResearchResult:
        del project_id
        question = query.strip()
        if not question:
            raise WebResearchUnavailable("联网检索问题不能为空。")
        if await self.health() != "ready":
            raise WebResearchUnavailable("未配置 DEEPSEEK_API_KEY；本次没有联网。")
        payload: dict[str, object] = {
            "model": self.model,
            "instructions": (
                "你是公开资料检索器。请先联网查询公开网页，再简短回答并附上来源。"
                "只总结可由返回来源核对的通用技术资料，不要猜测候选人的个人经历，"
                "不要要求或复述简历、项目资料或其他私人信息。使用简洁中文，并明确区分公开事实和个人经历。"
            ),
            "input": question,
            "tools": [{"type": "deepseek_web_search"}],
            "reasoning": {"effort": "none"},
            "max_output_tokens": 1600,
        }
        # This owner is deliberately correlation-only: it identifies the
        # shared transport purpose and a fresh local request UUID, never the
        # question, project, resume, source URL, or credential.  Without an
        # explicit identity this path would be reported as an anonymous
        # generic request, making global lease/release receipts ambiguous.
        owner_id = build_transport_owner_id(
            session_id="web-research",
            answer_id="",
            revision=0,
            attempt=1,
            purpose="web_research",
            request_id=new_research_id(),
        )
        try:
            response = await self.client.post_json(
                "/responses", payload, owner_id=owner_id, purpose="web_research",
            )
        except (DeepSeekCleanupTimeoutError, DeepSeekTransportCleanupError):
            raise
        except asyncio.CancelledError as exc:
            cleanup_failure = DeepSeekTransportCleanupError.from_cancellation(exc)
            if cleanup_failure is not None:
                raise cleanup_failure from exc
            raise
        except DeepSeekApiUnavailable as exc:
            raise WebResearchUnavailable(str(exc)) from exc
        if _field(response, "status", "completed") != "completed":
            raise WebResearchUnavailable("DeepSeek 联网查询未完整返回；本次没有采用联网结果。")
        summary = _deepseek_output_text(response)
        sources = _sources_from_deepseek_response(response)
        if not summary:
            raise WebResearchUnavailable("DeepSeek 未返回公开资料摘要；本次没有采用联网结果。")
        if not sources:
            raise WebResearchUnavailable(
                "DeepSeek 未返回可审计的公开来源 URL；本次没有采用联网结果。"
            )
        return WebResearchResult(
            query=question,
            provider=self.provider_name,
            summary=summary,
            sources=sources,
        )


def _deepseek_output_text(response: object) -> str:
    """Extract visible answer text without retaining reasoning content."""

    direct = _field(response, "output_text", "")
    if isinstance(direct, str) and direct.strip():
        return direct.strip()
    fragments: list[str] = []
    for item in _records(response, "output"):
        if _field(item, "type", "") != "message":
            continue
        for content in _records(item, "content"):
            if _field(content, "type", "") != "output_text":
                continue
            text = _field(content, "text", "")
            if isinstance(text, str):
                fragments.append(text)
    return "".join(fragments).strip()


def _sources_from_deepseek_response(response: object) -> tuple[WebSource, ...]:
    """Extract only URLs attached to DeepSeek web-search output items."""

    found: dict[str, WebSource] = {}
    for item in _records(response, "output"):
        item_type = _field(item, "type", "")
        if item_type == "web_search_call":
            if _field(item, "status", "completed") != "completed":
                continue
            for record in _walk_records(_field(item, "action")):
                _append_deepseek_source(found, record)
            for record in _walk_records(item):
                _append_deepseek_source(found, record)
        elif item_type == "message":
            for content in _records(item, "content"):
                for annotation in _records(content, "annotations"):
                    _append_deepseek_source(found, annotation)
    # The JSON transport bounds the input. Select the output cap only after
    # merging duplicates, so a late excerpt can enrich any earlier URL.
    excerpts = (source.url for source in found.values() if source.snippet)
    links = (source.url for source in found.values() if not source.snippet)
    selected = set(islice(chain(excerpts, links), MAX_WEB_SOURCES))
    return tuple(source for url, source in found.items() if url in selected)


def _append_deepseek_source(found: dict[str, WebSource], record: object) -> None:
    url = _first_text(record, "url", "link")
    if (
        len(url) > MAX_WEB_SOURCE_URL_CHARS
        or not url.startswith(("https://", "http://"))
        or any(character.isspace() or ord(character) < 32 for character in url)
    ):
        return
    try:
        parsed = urlsplit(url)
        # urlsplit leaves malformed and out-of-range ports to the accessor.
        port = parsed.port
        if not parsed.hostname or port == 0:
            return
    except ValueError:
        return
    snippet = _first_text(record, "snippet", "summary", "text").strip()[:500]
    previous = found.get(url)
    if previous is not None:
        # An earlier search result can carry the URL alone. Keep its position
        # and title while accepting the first actual excerpt for this same URL.
        if snippet.strip() and not previous.snippet.strip():
            found[url] = replace(previous, snippet=snippet)
        return
    title = _first_text(record, "title", "name") or url
    found[url] = WebSource(url, title[:500], snippet, datetime.now(UTC))


def _walk_records(value: object, depth: int = 0) -> Iterator[object]:
    """Find dictionary/object records without executing untrusted content."""

    if depth > 5 or value is None:
        return
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk_records(child, depth + 1)
    elif isinstance(value, (list, tuple)):
        for child in value:
            yield from _walk_records(child, depth + 1)
    elif hasattr(value, "url") or hasattr(value, "link"):
        yield value


def new_research_id() -> str:
    """Return a local audit correlation ID without exposing provider state."""

    return str(uuid4())


def _field(value: object, name: str, default: object = None) -> object:
    """Read both SDK model objects and dictionary-shaped test doubles."""

    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _records(value: object, name: str) -> list | tuple:
    records = _field(value, name)
    return records if isinstance(records, (list, tuple)) else ()


def _first_text(value: object, *names: str) -> str:
    for name in names:
        field = _field(value, name)
        if isinstance(field, str) and field.strip():
            return field
    return ""
