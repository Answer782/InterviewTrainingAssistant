"""Common provider failure types used by the answer orchestration boundary."""

from __future__ import annotations


class AnswerProviderUnavailable(RuntimeError):
    """A provider cannot complete the current request and may be bypassed."""


__all__ = ["AnswerProviderUnavailable"]
