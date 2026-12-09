"""Section-aware, bounded text chunking."""

from __future__ import annotations

import re
from dataclasses import dataclass


_CARD_HEADING_TOKEN = re.compile(r"[A-Za-z0-9_-]+")


def card_heading_tokens(location: str) -> frozenset[str]:
    """Read explicit identifiers in the section's own heading."""
    leaf = location.rsplit(" > ", 1)[-1]
    return frozenset(_CARD_HEADING_TOKEN.findall(leaf))


@dataclass(frozen=True, slots=True)
class TextChunk:
    ordinal: int
    location: str
    content: str
    source_id: str | None = None
    section_index: int = 0
    section_start: int = 0


def chunk_sections(
    sections: tuple[tuple[str, str], ...], maximum_characters: int = 700, overlap: int = 80,
    *, source_ids: tuple[str | None, ...] | None = None,
) -> tuple[TextChunk, ...]:
    chunks: list[TextChunk] = []
    ordinal = 0
    for section_index, (heading, text) in enumerate(sections):
        source_id = source_ids[section_index] if source_ids is not None else None
        value = text.lstrip()
        section_start = len(text) - len(value)
        value = value.rstrip()
        if not value:
            continue
        start = 0
        while start < len(value):
            end = min(len(value), start + maximum_characters)
            if end < len(value):
                sentence_break = max(
                    value.rfind(symbol, start + maximum_characters // 2, end)
                    for symbol in "。！？；\n"
                )
                if sentence_break >= start + maximum_characters // 2:
                    end = sentence_break + 1
            leading_trimmed = value[start:end].lstrip()
            content = leading_trimmed.rstrip()
            if content:
                chunks.append(TextChunk(
                    ordinal=ordinal, location=heading, content=content,
                    source_id=source_id, section_index=section_index,
                    section_start=section_start + end - len(leading_trimmed),
                ))
                ordinal += 1
            if end >= len(value):
                break
            start = max(end - overlap, start + 1)
    return tuple(chunks)

