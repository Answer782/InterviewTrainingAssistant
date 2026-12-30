"""Provider-independent response parsing and async resource cleanup."""

from __future__ import annotations

import inspect
from contextlib import suppress

from .output_parser import ParsedAnswer, has_answer_content, parse_structured_answer
from .tagged_stream import TaggedAnswerStreamParser, strip_protocol


def strip_leading_internal_protocol(value: str) -> str:
    """Remove only leading control fields, retaining ordinary answer text."""
    return strip_protocol(str(value or ""), leading_only=True)


def strip_internal_protocol_anywhere(value: str) -> str:
    """Use the streaming grammar without routing section tags or touching code."""
    return strip_protocol(str(value or ""))


def _parse_envelope(value: str) -> ParsedAnswer:
    parsed = parse_structured_answer(value)
    if not parsed.structured:
        return parsed

    def readable(field: str) -> str:
        # JSON escapes can introduce protocol delimiters only after decoding.
        # Each field has its own code spans and private markup boundaries.
        parser = TaggedAnswerStreamParser(literal_body=True)
        parser.feed(field)
        parser.finish()
        return parser.result()[1].strip()

    result = ParsedAnswer(
        readable(parsed.rapid), readable(parsed.detail),
        tuple(text for item in parsed.follow_up if (text := readable(item))),
        readable(parsed.uncertainty), True,
    )
    if has_answer_content(result):
        return result
    return ParsedAnswer("", "", (), "提供商返回的结构化内容为空", False)


def parse_tagged_or_json(value: str) -> ParsedAnswer:
    """Parse the bounded tagged response accepted by answer adapters.

    Provider output is untrusted text. Missing tags therefore fall through to
    the existing conservative structured parser instead of being guessed.
    """

    raw = str(value or "")
    if raw.lstrip().startswith("{"):
        return _parse_envelope(raw)
    parser = TaggedAnswerStreamParser()
    parser.feed(raw)
    parser.finish()
    rapid, detail, follow_up = parser.result()
    if parser.saw_section:
        return ParsedAnswer(rapid, detail, follow_up, "", True)
    return _parse_envelope(rapid)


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


__all__ = [
    "close_async_resource",
    "parse_tagged_or_json",
    "strip_internal_protocol_anywhere",
    "strip_leading_internal_protocol",
]
