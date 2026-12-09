"""Authored answer bodies shared by the runtime loader and pack audits."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class AuthoredAnswerDurations:
    rapid: str
    medium: str
    detail: str
    medium_zh: str
    medium_en: str


def authored_answer_durations(
    item: Mapping[str, object], *, strict: bool = False,
) -> AuthoredAnswerDurations:
    """Resolve nested and historical duration fields in runtime order."""
    answers = item.get("answers", {})
    if strict and (
        not isinstance(answers, dict)
        or any(key in answers and not isinstance(answers[key], str)
               for key in ("30s", "60s", "90s", "60s_zh", "60s_en"))
        or any(key in item and not isinstance(item[key], str)
               for key in ("answer_15s", "answer_30s", "answer_45s", "answer_60s",
                           "answer_90s", "answer_60s_zh", "answer_60s_en"))
    ):
        # An explicitly wrong type must never become approved canonical text.
        # Missing fields and empty authored strings keep their usual fallbacks.
        raise ValueError("answer_library_body_type_invalid")
    answers = answers if isinstance(answers, dict) else {}
    rapid = str(answers.get(
        "30s", item.get("answer_30s", item.get("answer_15s", item.get("answer_60s_zh", answers.get("60s", "")))),
    )).strip()
    medium = str(answers.get("60s", item.get("answer_60s", item.get("answer_45s", rapid)))).strip()
    detail = str(answers.get("90s", item.get("answer_90s", item.get("answer_45s", medium)))).strip()
    medium_zh = str(item.get("answer_60s_zh", answers.get("60s_zh", medium))).strip()
    medium_en = str(item.get("answer_60s_en", answers.get("60s_en", ""))).strip()
    if str(item.get("response_policy", "")).strip().upper() == "LOCAL_FINAL":
        # A fixed card with only an authored medium body still has an exact
        # original. Use it whole when the short variant is missing or blank.
        rapid = rapid or medium_zh or medium
    return AuthoredAnswerDurations(rapid, medium or rapid, detail or medium or rapid, medium_zh or medium, medium_en)
