"""Bounded course turn classification. Raw ASR remains owned by SessionWorker."""

from __future__ import annotations

import asyncio
from collections.abc import Callable

from ..answer.deepseek_api import cancel_open_request_task
from ..answer.deepseek_provider import REQUEST_CLEANUP_ERRORS
from ..pipeline.turns import SupplementPolicy


class VoiceBoundary:
    """At most one valid decision, with detached cleanup for a late response."""

    timeout_seconds = 2.5

    def __init__(self, on_cleanup_failure: Callable[[BaseException], None],
                 *, supplement_policy: SupplementPolicy | None = None,
                 policy: SupplementPolicy | None = None) -> None:
        self._on_cleanup_failure = on_cleanup_failure
        if supplement_policy is not None and policy is not None and supplement_policy != policy:
            raise ValueError("conflicting supplement policies")
        self.supplement_policy = supplement_policy or policy or SupplementPolicy()
        # Keep model classification bounded while honoring a shorter project
        # supplement ceiling. The 2.5 s cap is the existing cleanup safety
        # bound, not a second submission timer.
        self.timeout_seconds = min(type(self).timeout_seconds,
                                   self.supplement_policy.max_wait_ms / 1000)
        self._tasks: set[asyncio.Task] = set()
        self.current: asyncio.Task | None = None
        self._model: asyncio.Task | None = None

    def _track(self, task: asyncio.Task) -> asyncio.Task:
        self._tasks.add(task)
        task.add_done_callback(self._done)
        return task

    def _done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if self.current is task:
            self.current = None
        if not task.cancelled() and isinstance(error := task.exception(), REQUEST_CLEANUP_ERRORS):
            self._on_cleanup_failure(error)

    def cancel(self) -> None:
        previous, self.current = self.current, None
        model, self._model = self._model, None
        cancel_open_request_task(model)
        if previous is not None and previous is not asyncio.current_task():
            previous.cancel()

    def replace(self, coroutine) -> None:
        self.cancel()
        self.current = self._track(asyncio.create_task(coroutine, name="course-turn-wait"))

    async def new_question(self, provider, *, session_id: str, previous_question: str,
                           incoming_question: str, candidate_text: str,
                           current: Callable[[], bool]) -> bool:
        classify = getattr(provider, "classify_voice_boundary", None)
        if not candidate_text or not callable(classify) or not current():
            return False
        # Timed-out providers must lose permission immediately, even when
        # native cleanup suppresses cancellation and completes much later.
        admitted = True

        def is_current() -> bool:
            return admitted and current()

        task = self._model = self._track(asyncio.create_task(classify(
            session_id=session_id, previous_question=previous_question, candidate_text=candidate_text,
            incoming_question=incoming_question, is_current=is_current,
        ), name="course-turn-classify"))
        try:
            finished, _ = await asyncio.wait((task,), timeout=self.timeout_seconds)
            if not finished or task.cancelled() or not is_current():
                return False
            return task.result() == "NEW_QUESTION"
        finally:
            admitted = False
            if self._model is task:
                self._model = None
                cancel_open_request_task(task)

    async def close(self) -> None:
        self.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
