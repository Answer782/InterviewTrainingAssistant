"""One disposable answer task, using the provider's normal-completion gate.

The worker owns the outer two-second shutdown deadline. This owner revokes
identities synchronously, closes the actual provider iterator, and never starts
a successor while that iterator is still closing. It writes no SQL or ACKs.
"""

from __future__ import annotations

import asyncio
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import replace
from uuid import uuid4

from ..answer.deepseek_api import (
    DeepSeekApiUnavailable,
    DeepSeekDispatchSuperseded,
    safe_deepseek_failure_code,
)
from ..answer.deepseek_provider import (
    REQUEST_CLEANUP_ERRORS,
    DeepSeekAnswerProvider,
    DeepSeekFullPackPreparationRejected,
    DeepSeekProviderUnavailable,
)
from ..answer.standby import StandbyDispatchSuperseded, StandbyResume
from ..domain import (
    AnswerDelta,
    AnswerRequest,
    AnswerResult,
    AnswerStatus,
    CancellationToken,
    CompletedConversationTurn,
    ResponseByteLimit,
)
from ..session.conversation import ConversationCoordinator
from ..session.speaker_transcripts import TranscriptScope
from ..storage.session_memory import InMemorySessionStore


class SessionAnswers:
    """Execute frozen requests under one externally activated session.

    ``submit`` keeps only the latest waiting request. ``on_delta`` and
    ``on_result`` are synchronous presentation callbacks; ``on_retry`` clears
    the displayed partial answer before the one optional fault retry. The
    scene can revoke optional context before each physical attempt.
    Ordinary completion, including a short answer, never triggers a retry.
    """

    def __init__(self, provider: DeepSeekAnswerProvider, memory: InMemorySessionStore,
                 conversation: ConversationCoordinator, scope: TranscriptScope, *,
                 on_delta: Callable[[AnswerDelta], None] | None = None,
                 on_result: Callable[[AnswerResult], None] | None = None,
                 on_retry: Callable[[AnswerRequest], None] | None = None,
                 on_dispatch: Callable[[AnswerRequest], None] | None = None,
                 on_standby: Callable[[AnswerRequest, bool], None] | None = None,
                 prepare_attempt: Callable[[AnswerRequest], AnswerRequest] | None = None,
                  dispatch_blocked: Callable[[AnswerRequest], bool] | None = None,
                  wait_dispatch: Callable[[AnswerRequest], Awaitable[None]] | None = None,
                 broaden_full_pack: Callable[[AnswerRequest], Awaitable[AnswerRequest]] | None = None,
                 retry_failed: bool = True,
                 stop_requested: Callable[[], bool] | None = None) -> None:
        self.provider = provider
        self.memory = memory
        self.conversation = conversation
        self.scope = scope
        self.on_delta = on_delta
        self.on_result = on_result
        self.on_retry = on_retry
        self._on_dispatch = on_dispatch
        self._on_standby = on_standby
        self._prepare_attempt = prepare_attempt
        self._dispatch_blocked = dispatch_blocked
        self._wait_dispatch = wait_dispatch
        self._broaden_full_pack = broaden_full_pack
        self.retry_failed = retry_failed
        self._stop_requested = stop_requested
        self._request: AnswerRequest | None = None
        self._cancel: CancellationToken | None = None
        self._task: asyncio.Task[None] | None = None
        self._running: AnswerRequest | None = None
        self._closing_stream = False
        self._ended = False

    @property
    def failure_error(self) -> BaseException | None:
        """Read the original pump failure; ordinary cancellation is not a fault."""
        task = self._task
        return task.exception() if task is not None and task.done() and not task.cancelled() else None

    def _scope_current(self) -> bool:
        return (not self._ended and (self._stop_requested is None or not self._stop_requested())
                and self.memory.owns_scope(self.scope)
                and self.conversation.scope == (self.scope.project_id, self.scope.pack_epoch,
                                                self.scope.session_id))

    def _current(self, request: AnswerRequest, cancel: CancellationToken) -> bool:
        if (self._request is not request or self._cancel is not cancel
                or cancel.cancelled or not self._scope_current()):
            return False
        question = self.memory.question(self.scope, request.question_id)
        return (question is not None and question.revision == request.question_revision
                and question.answer_id == str(request.answer_id)
                and question.status in (AnswerStatus.STREAMING, AnswerStatus.COMPLETE))

    def submit(self, request: AnswerRequest) -> bool:
        """Synchronously admit a new revision and revoke the old task's writes."""
        if (not self._scope_current() or not request.question.strip()
                or (request.project_id, request.pack_epoch, str(request.session_id))
                != (self.scope.project_id, self.scope.pack_epoch, self.scope.session_id)):
            return False
        existing = self.memory.question(self.scope, request.question_id)
        if existing is not None and request.question_revision <= existing.revision:
            if (request.question_revision != existing.revision or request.question != existing.raw_text
                    or existing.status is not AnswerStatus.QUEUED):
                return False
        else:
            if not self.memory.put_question(self.scope, request.question_id,
                                            request.question_revision, request.question):
                return False
        if self.memory.begin_answer(self.scope, request.question_id, request.question_revision,
                                    str(request.answer_id)) is None:
            return False
        self.cancel()
        self._request = request
        self._cancel = CancellationToken()
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._drive(), name="session-answer")
        return True

    def cancel(self) -> None:
        """Revoke first; cancellation cannot authorize a late terminal/delta."""
        request, cancel = self._request, self._cancel
        self._request = self._cancel = None
        if cancel is not None:
            cancel.cancel()
        if request is not None:
            question = self.memory.question(self.scope, request.question_id)
            if (question is not None and question.revision == request.question_revision
                    and question.status in (AnswerStatus.QUEUED, AnswerStatus.STREAMING)):
                self.memory.cancel_question(self.scope, request.question_id, request.question_revision)
        task = self._task
        # A task not yet entered must see the latest request rather than being
        # cancelled before its pump can run. Never interrupt iterator cleanup.
        if (task is not None and self._running is not None and not self._closing_stream
                and task is not asyncio.current_task() and not task.cancelling()):
            task.cancel()

    def end(self) -> None:
        """Synchronously discard this session; the outer worker joins/forces it."""
        self._ended = True
        self.cancel()
        self.memory.clear(self.scope)
        if self.conversation.scope == (self.scope.project_id, self.scope.pack_epoch,
                                       self.scope.session_id):
            self.conversation.clear()

    async def wait(self) -> None:
        """Observe the original task without cancelling it when a waiter leaves."""
        if self._task is not None:
            await asyncio.shield(self._task)

    @staticmethod
    def _failure(request: AnswerRequest, code: str, *, retryable: bool = False,
                 response_byte_limit: ResponseByteLimit | None = None) -> AnswerResult:
        status = AnswerStatus.TRUNCATED if code == "answer_truncated" else AnswerStatus.FAILED
        return AnswerResult(request.answer_id, status, "", "",
                            provider="deepseek_api", question_revision=request.question_revision,
                            failure_code=safe_deepseek_failure_code(code),
                            retryable=retryable and status is AnswerStatus.FAILED,
                            response_byte_limit=response_byte_limit)

    @staticmethod
    def _notify(callback, value) -> None:
        if callback is not None:
            try:
                callback(value)
            except Exception as error:
                asyncio.get_running_loop().call_exception_handler({
                    "message": "session answer presentation callback failed", "exception": error})

    async def _drive(self) -> None:
        while self._request is not None and self._scope_current():
            request, cancel = self._request, self._cancel
            self._running = request
            prepared = request
            try:
                for attempt in range(2 if self.retry_failed else 1):
                    physical = prepared if attempt == 0 else replace(
                        prepared, attempt_number=request.attempt_number + 1,
                        attempt_id=str(uuid4()), request_id=str(uuid4()))
                    # A history version may be rebuilt once. The optional
                    # topic and spoken projections can each also be withdrawn.
                    # None of these unsent replacements spends a paid retry.
                    history_rebuilt = False
                    standby_resume = None
                    preparations = 5 if request.full_pack_material and self._broaden_full_pack is not None else 4
                    while preparations:
                        if self._wait_dispatch is not None:
                            await self._wait_dispatch(request)
                        if not self._current(request, cancel):
                            raise asyncio.CancelledError("session_answer_retired")
                        preparations -= 1
                        if self._prepare_attempt is not None:
                            physical = self._prepare_attempt(physical)
                            if attempt == 0:
                                # Preserve the actual first-send speech projection
                                # on retry, including any retired microphone preview.
                                prepared = physical
                        try:
                            result = await self._consume(request, physical, cancel, standby_resume=standby_resume)
                        except DeepSeekFullPackPreparationRejected:
                            if not self._current(request, cancel):
                                raise asyncio.CancelledError("session_answer_retired") from None
                            # The prior iterator has closed and no HTTP dispatch
                            # occurred. Reuse the same answer and paid-attempt identity.
                            physical = await self._broaden_full_pack(physical)
                            prepared = physical
                            if not self._current(request, cancel):
                                raise asyncio.CancelledError("session_answer_retired") from None
                        except DeepSeekDispatchSuperseded as error:
                            if not self._current(request, cancel):
                                raise asyncio.CancelledError("session_answer_retired") from error
                            if isinstance(error, StandbyDispatchSuperseded):
                                # Keep this decision local to this exact answer attempt.
                                standby_resume = error.resume
                            if (self._dispatch_blocked is not None and self._wait_dispatch is not None
                                    and self._dispatch_blocked(request)):
                                # Waiting for a lane to recover never spends
                                # the history/topic rebuild or paid retry budget.
                                preparations += 1
                                continue
                            if error.history_changed:
                                if history_rebuilt:
                                    result = self._failure(request, "dispatch_superseded")
                                    break
                                history_rebuilt = True
                        else:
                            break
                    else:
                        result = self._failure(request, "dispatch_superseded")
                    if not self._current(request, cancel):
                        break
                    if (attempt == 0 and standby_resume is None and self.retry_failed
                            and result.status is AnswerStatus.FAILED
                            and result.retryable and self.memory.answer_retry_available(
                                self.scope, request.question_id, request.question_revision, str(request.answer_id))):
                        self._notify(self.on_retry, request)
                        if not self._current(request, cancel):
                            break
                        # The presentation callback can admit waiting speech or
                        # cancel. Claim only once the same answer will retry.
                        if self.memory.claim_answer_retry(self.scope, request.question_id,
                                                          request.question_revision, str(request.answer_id)):
                            continue
                    if result.status is not AnswerStatus.COMPLETE:
                        self.memory.complete_answer(self.scope, request.question_id,
                                                    request.question_revision, str(request.answer_id),
                                                    status=result.status)
                    self._notify(self.on_result, result)
                    break
            except asyncio.CancelledError:
                # Replacement/STOP revokes the owner first. A provider can also
                # cancel its own child; in that case there is no successor to
                # clear the streaming state for us.
                if self._current(request, cancel):
                    if self.memory.complete_answer(
                            self.scope, request.question_id, request.question_revision, str(request.answer_id),
                            status=AnswerStatus.CANCELLED):
                        self._notify(self.on_result, AnswerResult(
                            request.answer_id, AnswerStatus.CANCELLED, "", "",
                            question_revision=request.question_revision))
            finally:
                self._running = None
                # Each replacement can interrupt its own provider await once;
                # repeated submissions while closing merely replace the slot.
                task = asyncio.current_task()
                while task.cancelling():
                    task.uncancel()
            if self._request is request:
                # A result callback can already have submitted the next batch.
                if request.image_attachments:
                    self._request = self._cancel = None
                break

    async def _consume(self, request: AnswerRequest, physical: AnswerRequest,
                       cancel: CancellationToken, *, standby_resume: StandbyResume | None = None) -> AnswerResult:
        committed: tuple[CompletedConversationTurn, AnswerResult] | None = None

        async def before_commit(turn: CompletedConversationTurn, result: AnswerResult) -> None:
            nonlocal committed
            # No await belongs between checking the original scope and the
            # memory/conversation mutations: END cannot interleave this gate.
            if not self._current(request, cancel):
                raise asyncio.CancelledError("session_answer_retired")
            if ((turn.project_id, turn.pack_epoch, turn.session_id, turn.question_id,
                 turn.revision, turn.answer_id)
                    != (request.project_id, request.pack_epoch, str(request.session_id),
                        request.question_id, request.question_revision, str(request.answer_id))
                    or result.answer_id != request.answer_id
                    or result.question_revision != request.question_revision
                    or turn.raw_asr != request.question):
                raise ValueError("session_answer_terminal_identity")
            if committed is not None:
                if committed != (turn, result):
                    raise ValueError("session_answer_terminal_conflict")
                return
            self.conversation.validate_completed_turn(
                turn, status=result.status, finish_reason="stop", final_complete=True)
            if not self.memory.append_answer(self.scope, request.question_id,
                                             request.question_revision, str(request.answer_id),
                                             turn.final_answer):
                raise asyncio.CancelledError("session_answer_memory_retired")
            if not self.memory.complete_answer(self.scope, request.question_id,
                                               request.question_revision, str(request.answer_id),
                                               fixed_card_status=result.fixed_card_status,
                                               fixed_card_id=result.fixed_card_id if result.fixed_card_status == "verified" else "",
                                               local_references=result.local_references,
                                               answer_basis=result.answer_basis, completed_at=turn.committed_at):
                raise asyncio.CancelledError("session_answer_memory_retired")
            self.conversation.commit_completed_turn(
                turn, status=result.status, finish_reason="stop", final_complete=True)
            committed = (turn, result)

        observing_dispatch = True
        dispatched = standby_resume is not None  # Keep the first physical dispatch clock.

        def native_dispatch() -> None:
            nonlocal dispatched
            if observing_dispatch and not dispatched and self._current(request, cancel):
                dispatched = True
                self._notify(self._on_dispatch, request)

        def check_dispatch(_wire_request: AnswerRequest) -> None:
            if not self._current(request, cancel):
                raise asyncio.CancelledError("session_answer_retired")
            if self._dispatch_blocked is not None and self._dispatch_blocked(request):
                raise DeepSeekDispatchSuperseded()
            # The scene can revoke spoken context or an automatic topic
            # while the provider waits to send this prepared payload.
            if self._prepare_attempt is not None and self._prepare_attempt(physical) is not physical:
                raise DeepSeekDispatchSuperseded()
            # A projection callback can retire this owner while returning the same request.
            if not self._current(request, cancel):
                raise asyncio.CancelledError("session_answer_retired")

        def observe_route(mark: str) -> None:
            if (mark in ("answer_standby_timeout_at", "answer_standby_unavailable_at", "answer_standby_locked_at")
                    and observing_dispatch and self._current(request, cancel)):
                self._on_standby(request, mark == "answer_standby_timeout_at")

        dispatch_hooks = {}
        if isinstance(self.provider, DeepSeekAnswerProvider):
            if standby_resume is not None:
                dispatch_hooks["standby_resume"] = standby_resume
            if (self._on_standby is not None and getattr(self.provider, "standby_enabled", False)
                    and not physical.image_attachments):
                dispatch_hooks["timeline_callback"] = observe_route
            if self._on_dispatch is not None or self._broaden_full_pack is not None:
                dispatch_hooks["on_native_request_dispatch"] = native_dispatch
            if self._prepare_attempt is not None or self._stop_requested is not None:
                dispatch_hooks["before_http_dispatch"] = check_dispatch
        stream = self.provider.start_answer(physical, cancel, before_commit=before_commit, **dispatch_hooks)
        terminal = self._failure(request, "normal_completion_missing")
        try:
            async for item in stream:
                if not self._current(request, cancel):
                    break
                if item.answer_id != request.answer_id:
                    raise ValueError("session_answer_event_identity")
                if isinstance(item, AnswerDelta):
                    self._notify(self.on_delta, item)
                    # Publishing a delta can synchronously admit a supplement.
                    # This pump cannot cancel itself while notifying, so enter
                    # the close path before awaiting another remote fragment.
                    if cancel.cancelled:
                        break
                else:
                    if item.question_revision != request.question_revision:
                        raise ValueError("session_answer_event_revision")
                    terminal = item
                    if item.status in (AnswerStatus.FAILED, AnswerStatus.TRUNCATED):
                        truncated = item.status is AnswerStatus.TRUNCATED
                        terminal = replace(
                            item, retryable=item.retryable and not truncated,
                            failure_code=safe_deepseek_failure_code(
                                "answer_truncated" if truncated else item.failure_code),
                        )
                    if item.status is AnswerStatus.COMPLETE and committed is None:
                        terminal = self._failure(request, "normal_completion_missing")
                    break
        except asyncio.CancelledError:
            if committed is None or not self._current(request, cancel):
                raise
            # A completed turn already passed the atomic commit gate. If a
            # provider child is cancelled before yielding its terminal event,
            # use the exact stored result instead of leaving the UI streaming.
        except DeepSeekDispatchSuperseded:
            raise
        except DeepSeekFullPackPreparationRejected as error:
            if self._broaden_full_pack is not None and physical.full_pack_material and not dispatched:
                raise
            terminal = self._failure(request, error.code)
        except Exception as error:
            if isinstance(error, REQUEST_CLEANUP_ERRORS):
                # The worker will release the original pool before any successor.
                self._ended = True
                raise
            if isinstance(error, (DeepSeekApiUnavailable, DeepSeekProviderUnavailable)):
                terminal = self._failure(request, error.code, retryable=error.retryable,
                                         response_byte_limit=error.response_byte_limit)
                if physical.image_attachments or isinstance(error.__cause__, DeepSeekApiUnavailable):
                    # Finished frames can retain the entire text pack or PNG
                    # after the provider error has been converted to a result.
                    traceback.clear_frames(error.__traceback__)
                    if error.__cause__ is not None and error.__cause__.__traceback__ is not None:
                        traceback.clear_frames(error.__cause__.__traceback__)
            else:
                terminal = self._failure(request, "provider_failed",
                                         retryable=isinstance(error, (ConnectionError, TimeoutError)))
        finally:
            observing_dispatch = False
            self._closing_stream = True
            try:
                await stream.aclose()
            except BaseException as error:
                # Unknown physical release is an outer-worker failure, not
                # permission to start another provider request in this worker.
                self._ended = True
                if isinstance(error, asyncio.CancelledError):
                    raise RuntimeError("answer_iterator_close_cancelled") from None
                raise
            finally:
                self._closing_stream = False
        return committed[1] if committed is not None else terminal
