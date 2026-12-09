"""Provider-independent response parsing and async resource cleanup."""

from __future__ import annotations

import inspect
import re
from contextlib import suppress

from .output_parser import ParsedAnswer, parse_structured_answer, strip_section_markers


def parse_tagged_or_json(value: str) -> ParsedAnswer:
    """Parse the bounded tagged response accepted by answer adapters.

    Provider output is untrusted text. Missing tags therefore fall through to
    the existing conservative structured parser instead of being guessed.
    """

    raw = str(value or "")

    def section(name: str) -> str:
        match = re.search(rf"<{name}>(.*?)</{name}>", raw, flags=re.IGNORECASE | re.DOTALL)
        return match.group(1).strip() if match else ""

    rapid = section("RAPID")
    detail = section("DETAIL")
    follow_up = section("FOLLOW_UP")
    if rapid or detail or follow_up:
        return ParsedAnswer(
            rapid,
            detail,
            tuple(item.strip() for item in re.split(r"[｜|,，]", follow_up) if item.strip()),
            "",
            True,
        )
    return parse_structured_answer(strip_section_markers(raw))


async def close_async_resource(resource: object | None) -> None:
    """Close an SDK stream/client without masking the provider error."""

    if resource is None:
        return
    close = getattr(resource, "aclose", None) or getattr(resource, "close", None)
    if close is None:
        return
    with suppress(Exception):
        result = close()
        if inspect.isawaitable(result):
            await result


__all__ = ["close_async_resource", "parse_tagged_or_json"]
