"""Provider-output normalization with a safe text fallback."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class ParsedAnswer:
    rapid: str
    detail: str
    follow_up: tuple[str, ...]
    uncertainty: str
    structured: bool


def parse_structured_answer(value: str) -> ParsedAnswer:
    """Parse the final provider envelope without turning malformed data into facts.

    Providers are instructed to return a small JSON envelope, but a streaming
    model can still stop halfway through a JSON object or return fields of the
    wrong type.  Readable unstructured prose remains available as a rapid
    answer, while a broken JSON envelope is rejected so it cannot masquerade
    as a complete answer.  Returning an empty ``COMPLETE`` answer would
    otherwise suppress the configured fallback provider and leave the user
    with no visible response.
    """

    text = value.strip()
    try:
        raw = json.loads(text)
    except (ValueError, RecursionError):
        if text.startswith(("{", "[")):
            return ParsedAnswer("", "", (), "提供商返回的结构化内容不完整或无效", False)
        return ParsedAnswer(text, "", (), "提供商未返回结构化内容", False)
    if not isinstance(raw, dict):
        return ParsedAnswer("", "", (), "提供商返回的 JSON 不是对象", False)

    rapid_raw = raw.get("rapid", "")
    detail_raw = raw.get("detail", "")
    follow_up_raw = raw.get("follow_up", [])
    invalid_fields = (
        not isinstance(rapid_raw, str)
        or not isinstance(detail_raw, str)
        or not isinstance(follow_up_raw, list)
        or any(not isinstance(item, str) for item in follow_up_raw)
    )
    if invalid_fields:
        return ParsedAnswer(
            "",
            "",
            (),
            "提供商返回的结构化字段类型无效",
            False,
        )

    grounding = raw.get("grounding", {})
    uncertainty = grounding.get("uncertainty", "") if isinstance(grounding, dict) else ""
    parsed = ParsedAnswer(
        rapid=rapid_raw.strip(),
        detail=detail_raw.strip(),
        follow_up=tuple(item.strip() for item in follow_up_raw if item.strip()),
        uncertainty=str(uncertainty),
        structured=True,
    )
    if has_answer_content(parsed):
        return parsed
    return ParsedAnswer(
        "",
        "",
        (),
        "提供商返回的结构化内容为空",
        False,
    )


def has_answer_content(value: ParsedAnswer) -> bool:
    """Only RAPID or DETAIL text counts as a usable interview answer."""

    return bool(value.rapid.strip() or value.detail.strip())


def strip_section_markers(value: str) -> str:
    """Make an interrupted XML-style response readable without inventing data."""

    return re.sub(r"</?(?:RAPID|DETAIL|FOLLOW_UP)\b[^>]*>", "", value, flags=re.IGNORECASE).strip()
