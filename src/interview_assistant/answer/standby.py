"""One primary read task, one logical answer, no speculative backup dispatch."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import aclosing
from enum import Enum, auto
from typing import NamedTuple

from .deepseek_api import (
    DeepSeekApiUnavailable,
    DeepSeekCleanupTimeoutError,
    DeepSeekDispatchSuperseded,
    DeepSeekTransportCleanupError,
    cancel_open_request_task,
    wire_choices,
)
from .tagged_stream import TaggedAnswerStreamParser, has_readable_text


class StandbyPolicy(Enum):
    PRIMARY = auto()
    RETRY_PRIMARY = auto()
    LOCKED = auto()


class StandbyResume(NamedTuple):
    """Only the routing flags survive an unsent backup's privacy rebuild."""

    timed_out: bool
    late_body: bool


class StandbyDispatchSuperseded(DeepSeekDispatchSuperseded):
    def __init__(self, stream: StandbyStream, *, history_changed: bool) -> None:
        super().__init__(history_changed=history_changed)
        self.resume = StandbyResume(stream.timed_out, stream._late_body)


class StandbyStream:
    """Choose a route once, at the first readable body or the primary deadline.

    The primary reads and closes on one task (required by native HTTP scopes).
    A deadline revokes its publication rights immediately. The first timeout
    always grants the next question one primary retry, whether or not the
    displaced lane later yields a body. Both physical streams must finish
    cleanup before terminal commit.
    """

    def __init__(self, seconds: float, policy: StandbyPolicy = StandbyPolicy.PRIMARY, *,
                 resume: StandbyResume | None = None,
                 is_current: Callable[[], bool] | None = None,
                 timeout_count: int | None = None) -> None:
        self.seconds = seconds
        self.policy = policy
        self.switched = policy is StandbyPolicy.LOCKED or resume is not None
        self.timed_out = resume.timed_out if resume is not None else False
        # A policy is the durable projection of this counter.  Keep the
        # counter explicit so a first timeout always buys exactly one retry,
        # even when the primary produces no late body at all.
        policy_count = self._policy_timeout_count(policy)
        persisted_count = 0 if timeout_count is None else max(0, min(2, int(timeout_count)))
        # The resume receipt intentionally remains a two-field compatibility
        # tuple.  Its policy is frozen by the owning conversation, so a timed
        # out PRIMARY receipt is count 1 and a timed out RETRY_PRIMARY receipt
        # is count 2.
        resumed_count = (max(1, policy_count + 1)
                         if resume is not None and resume.timed_out else 0)
        self.timeout_count = min(2, max(policy_count, persisted_count, resumed_count))
        self.accepted = False
        self.observing = False
        self._late_body = resume.late_body if resume is not None else False
        self._stopping = False
        # The owner supplies a generation fence for live provider streams.
        # Standby callbacks can arrive after STOP or scene replacement, so a
        # stale callback must be ignored before it mutates timeout/late state.
        self._is_current = is_current
        self._ready = asyncio.Event()
        self._demand = asyncio.Event()
        self._batch: list[dict] = []
        self._deadline: float | None = None
        self._timer: asyncio.TimerHandle | None = None
        self._task: asyncio.Task | None = None
        # Late primary chunks are classified with the same bounded protocol
        # scanner used by the answer provider.  Raw non-empty content is not
        # enough here because hidden tags and zero-width placeholders must not
        # earn a retry opportunity.
        self._late_probe = TaggedAnswerStreamParser()

    def _current(self) -> bool:
        if self._is_current is None:
            return True
        try:
            return bool(self._is_current())
        except Exception:
            return False

    @staticmethod
    def _policy_timeout_count(policy: StandbyPolicy) -> int:
        if policy is StandbyPolicy.RETRY_PRIMARY:
            return 1
        if policy is StandbyPolicy.LOCKED:
            return 2
        return 0

    def read_cancelled(self) -> bool:
        # First-timeout observation still needs the primary's late body.
        return self._stopping or (self.switched and not self.observing)

    def next_policy(self) -> StandbyPolicy:
        """Apply only on a successfully committed, current ordinary answer."""
        if self.accepted:
            return StandbyPolicy.PRIMARY
        if not self.timed_out:
            return self.policy
        # Timeout count, rather than a late-body race, is the state-machine
        # input.  The first timeout always gives the next question one primary
        # retry.  Only the second consecutive timeout locks this session.
        return StandbyPolicy.LOCKED if self.timeout_count >= 2 else StandbyPolicy.RETRY_PRIMARY

    def next_timeout_count(self) -> int:
        """Return the durable timeout count for a committed answer."""
        if self.accepted:
            return 0
        return min(2, max(self.timeout_count, self._policy_timeout_count(self.next_policy())))

    def dispatch(self) -> None:
        # Called after lease admission and the final scope/privacy check.
        if self._stopping or self.switched or self.accepted or not self._current():
            return
        loop = asyncio.get_running_loop()
        if self._timer is not None:
            self._timer.cancel()
        self._deadline = loop.time() + self.seconds
        self._timer = loop.call_at(self._deadline, self._expire)

    def _expire(self) -> None:
        if (self._stopping or self.accepted or self.switched or self._deadline is None
                or not self._current()):
            return
        loop = asyncio.get_running_loop()
        # asyncio may promote a timer by up to one clock resolution. Keep
        # the original dispatch deadline, just as first_body does.
        if loop.time() < self._deadline:
            self._timer = loop.call_at(self._deadline, self._expire)
            return
        self._switch(timed_out=True)

    def _switch(self, timed_out: bool = False) -> None:
        if self.accepted or self.switched or not self._current():
            return
        self.switched = True
        self.timed_out = timed_out
        if timed_out:
            self.timeout_count = min(
                2, max(self.timeout_count, self._policy_timeout_count(self.policy)) + 1,
            )
        # Keep observing the displaced primary for every timed-out lane.  The
        # second timeout still locks the next question, but its late body is a
        # useful route outcome and must remain private.
        self.observing = timed_out and self.policy is not StandbyPolicy.LOCKED
        if not self.observing and self._task is not asyncio.current_task():
            cancel_open_request_task(self._task)
        self._ready.set()

    def primary_failed(self) -> None:
        # A known service failure must not turn into a first-body timeout
        # just because the original response takes time to close.
        if self._deadline is not None and self._current():
            self._switch(timed_out=asyncio.get_running_loop().time() >= self._deadline)

    def first_body(self) -> None:
        if self.accepted or not self._current():
            return
        # A delayed timer callback cannot let a late frame win.
        if self._deadline is not None and asyncio.get_running_loop().time() >= self._deadline:
            self._switch(timed_out=True)
        if self.switched:
            if self.observing:
                self._late_body = True
                self.observing = False
            return
        self.accepted = True
        if self._timer is not None:
            self._timer.cancel()

    async def _read(self, stream) -> None:
        # Keep control markers private until a body wins. Transport already
        # limits SSE bytes; also bound event object count. Discard reasoning
        # chunks here, as usage and traffic have been counted by the transport.
        pending = []
        try:
            async with aclosing(stream):
                async for event in stream:
                    # A completed HTTP read can win a cancellation race. Its
                    # consumer may already be joining us and cannot ack a frame.
                    if self._stopping or not self._current():
                        return
                    if self.switched:
                        # Transport runs the private body probe before yielding.
                        # Ignore markers and reasoning, stop at first late body.
                        if self.observing and event.get("error") is None:
                            choices = wire_choices(event)
                            visible = any(
                                has_readable_text(part.text)
                                for _, text in choices
                                for part in self._late_probe.feed(text)
                            )
                            if visible:
                                # A body without finish_reason is still a late
                                # primary observation.  Keep the next-question
                                # retry opportunity instead of leaving the
                                # observer armed until cleanup.
                                self._late_body = True
                                self.observing = False
                            else:
                                continue
                        return
                    if not self.accepted:
                        if event.get("error") is not None:
                            self._switch()
                            return
                        choices = wire_choices(event)
                        if any(reason for reason, _ in choices):
                            self._switch()
                            return
                        if not any(text for _, text in choices) and not event.get("usage"):
                            continue
                        if len(pending) >= 1024:
                            self._switch()
                            return
                        pending.append(event)
                        continue
                    # Acknowledge consumption before advancing the original
                    # iterator, even if the UI pauses in the middle of a frame.
                    pending.append(event)
                    self._batch, pending = pending, []
                    self._ready.set()
                    await self._demand.wait()
                    if self._stopping:
                        return
                    self._demand.clear()
            if self.observing:
                if any(has_readable_text(part.text) for part in self._late_probe.finish()):
                    self._late_body = True
                    self.observing = False
            if not self.accepted:
                self._switch()
        except (DeepSeekDispatchSuperseded, DeepSeekTransportCleanupError, DeepSeekCleanupTimeoutError):
            raise
        except DeepSeekApiUnavailable:
            if self.accepted or self._deadline is None:
                raise
            self.primary_failed()
        except asyncio.CancelledError as error:
            failure = DeepSeekTransportCleanupError.from_cancellation(error)
            if failure is not None:
                raise failure from error
            if not self.switched:
                raise

    async def events(self, primary, open_backup: Callable[[], AsyncIterator[dict]]) -> AsyncIterator[dict]:
        task = self._task = asyncio.create_task(self._read(primary), name="answer-primary-stream")
        task.add_done_callback(lambda _: self._ready.set())
        try:
            while True:
                await self._ready.wait()
                self._ready.clear()
                if not self._current():
                    return
                if self.switched:
                    async with aclosing(open_backup()) as backup:
                        async for event in backup:
                            # The final visible chunk is the end of observation,
                            # even if usage, DONE or transport cleanup are slow.
                            if self.observing and any(reason for reason, _ in wire_choices(event)):
                                self.observing = False
                                cancel_open_request_task(task)
                            yield event
                    return
                if task.done():
                    task.result()
                    return
                for event in self._batch:
                    yield event
                self._batch.clear()
                self._demand.set()
        finally:
            self._stopping = True
            self._demand.set()
            self.observing = False
            if self._timer is not None:
                self._timer.cancel()
            cancel_open_request_task(task)
            # Do not swallow failed or unconfirmed cleanup of a displaced lane.
            settled = asyncio.gather(task, return_exceptions=True)
            interrupted = None
            while not settled.done():
                try:
                    await asyncio.shield(settled)
                except asyncio.CancelledError as error:
                    # A replacement may interrupt the join itself. Observe the
                    # displaced lane's real cleanup before forwarding STOP.
                    interrupted = interrupted or error
            if not task.cancelled():
                task.result()
            if interrupted is not None:
                raise interrupted
