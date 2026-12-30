"""Conservative, dependency-free context budgeting for Chat Completions.

DeepSeek does not expose a portable "context remaining" value for every
model.  The desktop client therefore uses a deliberately conservative local
estimate and leaves headroom for the requested answer.  This module is kept
independent from the HTTP client so the estimate can be tested without a
network request or an API key.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass

# The provider never treats a vendor-advertised maximum as an automatically
# safe local budget.  Keep the shipped direct-call default aligned with the
# validated application setting; a model-specific, explicitly validated
# configuration may choose a different bound later.
DEFAULT_CONTEXT_WINDOW_TOKENS = 196_608
DEFAULT_MAX_OUTPUT_TOKENS = 16_384
DEFAULT_SAFETY_TOKENS = 2_048
DEFAULT_TRIGGER_RATIO = 0.72
DEFAULT_MATERIAL_CHARACTERS = 24_000
DEEPSEEK_FLASH_CONTEXT_TOKENS = 1_048_576
SCREENSHOT_INPUT_TOKENS_PER_IMAGE = 2_048

_NON_CJK_RUN = re.compile(r"[^\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]+")


def estimate_text_tokens(text: str) -> int:
    """Estimate tokens without importing a model-specific tokenizer.

    CJK characters are intentionally counted slightly above one token.  Latin
    runs, whitespace and punctuation are cheaper in normal tokenizers, but
    the estimate remains conservative enough to trigger compaction early.
    It is a planning value, never a claim about the server's exact tokenizer.
    """

    value = str(text or "")
    if not value:
        return 0
    length = len(value)
    # Count the runs between CJK characters without allocating one string per CJK character.
    non_cjk = length if value.isascii() else sum(map(len, _NON_CJK_RUN.findall(value)))
    cjk = length - non_cjk
    return max(1, math.ceil(cjk * 1.15 + non_cjk / 3.6))


def estimate_message_tokens(messages: Sequence[dict[str, str]]) -> int:
    """Estimate a Chat Completions prompt including per-message overhead."""

    total = 2
    for message in messages:
        total += 4
        total += estimate_text_tokens(str(message.get("role", "")))
        total += estimate_text_tokens(str(message.get("content", "")))
    return total


def deepseek_flash_input_bound(messages: Sequence[dict[str, object]]) -> int:
    """Budget text at one token per UTF-8 byte and images above the documented cap."""
    total = 2
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("DEEPSEEK-MESSAGE-SHAPE")
        total += 16
        content = message.get("content")
        if content is None:
            raise ValueError("DEEPSEEK-MESSAGE-CONTENT")
        if isinstance(content, str):
            total += len(content.encode("utf-8"))
            continue
        if not isinstance(content, Sequence):
            raise ValueError("DEEPSEEK-MESSAGE-CONTENT")
        for item in content:
            if not isinstance(item, dict):
                raise ValueError("DEEPSEEK-CONTENT-ITEM")
            total += 16
            item_type = item.get("type")
            if item_type == "image_url":
                total += SCREENSHOT_INPUT_TOKENS_PER_IMAGE
            elif item_type == "text":
                text = item.get("text")
                if not isinstance(text, str):
                    raise ValueError("DEEPSEEK-CONTENT-TEXT")
                total += len(text.encode("utf-8"))
            else:
                raise ValueError("DEEPSEEK-CONTENT-ITEM-TYPE")
    return total


@dataclass(frozen=True, slots=True)
class ContextBudget:
    """Input budget with output and safety space reserved."""

    context_window_tokens: int = DEFAULT_CONTEXT_WINDOW_TOKENS
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    safety_tokens: int = DEFAULT_SAFETY_TOKENS
    trigger_ratio: float = DEFAULT_TRIGGER_RATIO

    def __post_init__(self) -> None:
        object.__setattr__(self, "context_window_tokens", max(4_096, int(self.context_window_tokens)))
        object.__setattr__(self, "safety_tokens", min(self.context_window_tokens - 1_152,
                                                     max(256, int(self.safety_tokens))))
        object.__setattr__(self, "max_output_tokens", min(
            self.context_window_tokens - self.safety_tokens - 1_024,
            max(128, int(self.max_output_tokens))))
        object.__setattr__(self, "trigger_ratio", min(0.90, max(0.50, float(self.trigger_ratio))))

    @property
    def hard_prompt_tokens(self) -> int:
        return max(
            1_024,
            self.context_window_tokens - self.max_output_tokens - self.safety_tokens,
        )

    @property
    def trigger_tokens(self) -> int:
        return min(self.hard_prompt_tokens, max(1_024, int(self.context_window_tokens * self.trigger_ratio)))

    def ratio(self, prompt_tokens: int) -> float:
        return float(max(0, int(prompt_tokens))) / float(self.context_window_tokens)
