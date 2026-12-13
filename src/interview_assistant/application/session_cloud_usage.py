"""The disposable worker's local request and vendor-observed audio subtotals."""

from __future__ import annotations

from ..answer.request_usage import UsageTotals
from ..asr.cloud_protocol import TaskUsage, valid_usage_duration
from ..config import AppSettings

_MAX_COUNT = 2**53 - 1  # Exact integer range across IPC consumers.


class SessionCloudUsage:
    """One worker loop owns counters and the optional research confirmation."""

    def __init__(self, settings: AppSettings):
        self.totals = UsageTotals()
        self._requests_limit = settings.cloud_usage_deepseek_request_limit
        self._asr_seconds_limit = settings.cloud_usage_asr_seconds_limit
        self._confirm_research = (settings.cloud_usage_confirm_research
                                  and settings.deepseek_external_enabled and settings.web_research_enabled)
        self._research_gate = "ready" if self._confirm_research else "disabled"
        self._deepseek_requests = 0
        self._asr_started_tasks = 0
        self._asr_tasks_with_duration = 0
        self._asr_milliseconds = 0

    def deepseek_dispatched(self) -> None:
        """Count one attempt entering the HTTP transport, even if it fails."""
        self._deepseek_requests = min(_MAX_COUNT, self._deepseek_requests + 1)

    def bind_asr_task(self, task) -> None:
        """Bind cumulative usage to this exact task, with no session task registry."""
        measure = _AsrTaskUsage(self, task.task_id)
        task.on_usage = measure.observe
        task.on_observation = measure.phase

    def _requests_limit_reached(self) -> bool:
        return 0 < self._requests_limit <= self._deepseek_requests

    def _asr_limit_reached(self) -> bool:
        return 0 < self._asr_seconds_limit * 1000 <= self._asr_milliseconds

    def permit_optional_research(self) -> bool:
        """Skip an eligible search after the limit until the user permits one."""
        if not self._confirm_research or not (
                self._requests_limit_reached() or self._asr_limit_reached()):
            return True
        if self._research_gate == "allowed_once":
            self._research_gate = "ready"
            return True
        self._research_gate = "required"
        return False

    def allow_next_research(self) -> bool:
        """Approve the next eligible research request in this same session."""
        if self._research_gate != "required":
            return False
        self._research_gate = "allowed_once"
        return True

    def snapshot(self) -> dict[str, object]:
        rows = self.totals.snapshot()
        return {
            **({"token_usage": rows} if rows else {}),
            "deepseek_requests": self._deepseek_requests,
            "asr_reported_seconds": (
                self._asr_milliseconds / 1000 if self._asr_tasks_with_duration else None),
            "asr_started_tasks": self._asr_started_tasks,
            "asr_tasks_with_duration": self._asr_tasks_with_duration,
            "requests_limit": self._requests_limit,
            "asr_seconds_limit": self._asr_seconds_limit,
            "requests_limit_reached": self._requests_limit_reached(),
            "asr_limit_reached": self._asr_limit_reached(),
            "research_confirmation": self._research_gate,
        }


class _AsrTaskUsage:
    """Keep a maximum on the transport task that owns its cumulative receipts."""

    def __init__(self, session: SessionCloudUsage, task_id: str):
        self._session = session
        self._task_id = task_id
        self._started = self._closed = False
        self._duration_ms: int | None = None

    def phase(self, phase: str) -> None:
        if phase == "started" and not self._closed and not self._started:
            self._started = True
            session = self._session
            session._asr_started_tasks = min(_MAX_COUNT, session._asr_started_tasks + 1)
        elif phase in ("close_confirmed", "close_unconfirmed"):
            self._closed = True

    def observe(self, task_id: str, usage: TaskUsage) -> None:
        if self._closed or task_id != self._task_id or "duration" not in usage.observed_fields:
            return
        duration = usage.duration_seconds
        if not valid_usage_duration(duration):
            return
        duration_ms = int(duration * 1000)
        previous = self._duration_ms
        if previous is not None and duration_ms <= previous:
            return
        session = self._session
        if previous is None:
            session._asr_tasks_with_duration = min(_MAX_COUNT, session._asr_tasks_with_duration + 1)
        self._duration_ms = duration_ms
        session._asr_milliseconds = min(_MAX_COUNT, session._asr_milliseconds + duration_ms - (previous or 0))
