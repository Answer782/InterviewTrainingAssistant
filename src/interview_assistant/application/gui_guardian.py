"""Lightweight process guardian, with no interview state or recovery copy."""
from __future__ import annotations

import json
import logging
import sys
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from math import isfinite
from pathlib import Path

from ..session.process_owner import ProcessSpawnRollbackPending
from .process_lifecycle import (
    PROCESS_RELEASE_CHECK_SECONDS,
    PROCESS_STOP_GRACE_SECONDS,
    WORKER_CLEANUP_UNCONFIRMED_EXIT_CODE,
    ProcessState,
    SessionProcessLifecycle,
    StopReceipt,
    answer_failure_at,
    desktop_audio_start_cleanup_status,
    desktop_probe_cleanup_status,
    desktop_startup_cleanup_status,
    worker_audio_probe_failure,
    worker_audio_start_failure,
    worker_cleanup_failures,
    worker_startup_failure,
)
from .session_diagnostics import (
    AutomaticDiagnosticWriter,
    automatic_diagnostic_path,
    running_build_identity,
    safe_label,
)

# The outer Job also owns the desktop that observes the worker's stop result.
# Allow the desktop to spend its worker budget and return that result first.
_DESKTOP_EXIT_GRACE_SECONDS = PROCESS_STOP_GRACE_SECONDS + PROCESS_RELEASE_CHECK_SECONDS + 0.25
# This wait starts after the guard retires its process tree. Finish pending
# reports before the guardian's daemon exits.
_DIAGNOSTIC_DRAIN_SECONDS = 2.5
# Two normal desktop beats fit here. The same window bounds the evidence
# of a healthy desktop before the observer lost its own sampling cadence.
_DESKTOP_OBSERVER_RECHECK_SECONDS = 1.0
GUI_STEADY_PROGRESS_SECONDS = 5.0
GUI_FIRST_PROGRESS_SECONDS = 30.0
DESKTOP_LOCAL_DATA_CLEANUP_EXIT_FLAG = 128
# This bit is separate from worker startup stages and probe errors.
DESKTOP_PHONE_PREFLIGHT_CLEANUP_EXIT_FLAG = 2048
# The existing audio and startup encoding occupies the low 21 bits.
DESKTOP_ANSWER_FAILURE_SHIFT = 21
_DESKTOP_ANSWER_FAILURE_MASK = 7 << DESKTOP_ANSWER_FAILURE_SHIFT
DESKTOP_PREFLIGHT_CLEANUP_EXIT_FLAG = 1 << 24
_DESKTOP_CLEANUP_FLAGS = (DESKTOP_LOCAL_DATA_CLEANUP_EXIT_FLAG | DESKTOP_PHONE_PREFLIGHT_CLEANUP_EXIT_FLAG
                          | DESKTOP_PREFLIGHT_CLEANUP_EXIT_FLAG)


def desktop_exit_can_carry_cleanup(code: int) -> bool:
    return (0 <= code < DESKTOP_LOCAL_DATA_CLEANUP_EXIT_FLAG
            or worker_startup_failure(code) is not None or worker_audio_probe_failure(code) is not None)


def _desktop_exit_parts(stop: StopReceipt | None) -> tuple[int | None, int, str | None]:
    code = stop.worker_exit_code if stop is not None else None
    if type(code) is int and code >= 0:
        original = code & ~(_DESKTOP_CLEANUP_FLAGS | _DESKTOP_ANSWER_FAILURE_MASK)
        index = (code & _DESKTOP_ANSWER_FAILURE_MASK) >> DESKTOP_ANSWER_FAILURE_SHIFT
        answer_request_code = answer_failure_at(index)
        if (index == 0 or answer_request_code is not None) and desktop_exit_can_carry_cleanup(original):
            return original, code & _DESKTOP_CLEANUP_FLAGS, answer_request_code
    return code, 0, None


def write_user_exit_report(logs: Path, result: int, stop: StopReceipt | None) -> None:
    """Keep the last intentional Full Exit result readable after the UI closes."""
    released = (stop is not None and stop.handles == "closed" and stop.process_tree == "released"
                and stop.listening_ports in {"released", "not_tracked"})
    if not released:
        summary = "完全退出的资源释放未确认。"
    elif stop.force != "not_needed" or stop.stop_signal == "failed":
        summary = "完全退出已核验。桌面进程树经过强制处置或停止信号失败。"
    else:
        summary = "完全退出已核验。桌面进程树和相关进程句柄已关闭。"
    original_code, cleanup_flags, answer_request_code = _desktop_exit_parts(stop)
    local_failed = bool(cleanup_flags & DESKTOP_LOCAL_DATA_CLEANUP_EXIT_FLAG)
    phone_preflight_failed = bool(cleanup_flags & DESKTOP_PHONE_PREFLIGHT_CLEANUP_EXIT_FLAG)
    preflight_failed = bool(cleanup_flags & DESKTOP_PREFLIGHT_CLEANUP_EXIT_FLAG)
    if result != 0 and not cleanup_flags:
        summary += " 守护过程报告异常。"
    if phone_preflight_failed:
        summary += " 会前临时手机服务的关闭结果未确认。"
    preflight_unknown = preflight_failed or not released or stop.force != "not_needed"
    if preflight_unknown:
        summary += " 会前检查的原任务清理结果未确认。"
    session_cleanup = {"status": "not_reported", "failures": []}
    startup_failure = stop.startup_failure if stop is not None else None
    startup_failure_code = stop.startup_failure_code if stop is not None else None
    probe_failure = stop.probe_failure if stop is not None else None
    encoded_startup_status = desktop_startup_cleanup_status(original_code)
    if cleanup_flags or answer_request_code is not None or encoded_startup_status is not None:
        if local_failed:
            summary += " 后台任务未确认全部结束，可能涉及备份、恢复、检测或索引准备。"
        original_failures = worker_cleanup_failures(original_code)
        startup_failure = worker_startup_failure(original_code)
        startup_failure_code = worker_audio_start_failure(original_code)
        probe_failure = worker_audio_probe_failure(original_code)
        if original_failures:
            session_cleanup = {"status": "failed", "failures": list(original_failures)}
            summary += " 最近一次会话有未确认的服务清理阶段。"
        elif (status := (encoded_startup_status or desktop_audio_start_cleanup_status(original_code)
                         or desktop_probe_cleanup_status(original_code))) is not None:
            session_cleanup["status"] = "unconfirmed" if startup_failure_code and status == "forced" else status
            if status != "confirmed":
                summary += " 会话服务清理结果未确认。"
        elif original_code == WORKER_CLEANUP_UNCONFIRMED_EXIT_CODE or (
            original_code != 0 and startup_failure is None and probe_failure is None
        ):
            session_cleanup["status"] = "unconfirmed"
            summary += " 会话服务清理结果未确认。"
        elif startup_failure is not None or (answer_request_code is not None and original_code == 0):
            session_cleanup["status"] = "confirmed"
    elif stop is not None:
        if stop.cleanup_failures:
            session_cleanup = {"status": "failed", "failures": list(stop.cleanup_failures)}
            summary += " 最近一次会话有未确认的服务清理阶段。"
        elif probe_failure is not None and desktop_probe_cleanup_status(original_code) is not None:
            session_cleanup["status"] = stop.service_cleanup
            if stop.service_cleanup != "confirmed":
                summary += " 会话服务清理结果未确认。"
        elif startup_failure is not None and stop.service_cleanup == "confirmed":
            session_cleanup["status"] = "confirmed"
        elif stop.service_cleanup in {"forced", "unconfirmed"} or stop.force == "sent":
            session_cleanup["status"] = "unconfirmed"
            summary += " 会话服务清理结果未确认。"
    local_cleanup_unknown = local_failed or not released or stop.force != "not_needed"
    if local_cleanup_unknown and not local_failed:
        summary += " 退出前的本地文件操作清理结果未确认。"
    target = logs / "last-full-exit.json"
    pending = target.with_suffix(".tmp")
    desktop_stop = asdict(stop) if stop is not None else None
    if answer_request_code is not None and desktop_stop is not None:
        desktop_stop["answer_request_code"] = answer_request_code
    value = {"recorded_at": datetime.now().astimezone().isoformat(timespec="seconds"),
             "summary": summary, "guardian_exit_code": result,
              "desktop_stop": desktop_stop,
              "last_session_cleanup": session_cleanup,
              "last_session_answer_request_code": answer_request_code,
              "last_session_startup_failure": startup_failure,
              "last_session_startup_failure_code": startup_failure_code,
              "last_audio_probe_failure": asdict(probe_failure) if probe_failure is not None else None,
              "local_data_cleanup": "unconfirmed" if local_cleanup_unknown else "not_reported",
              "preflight_cleanup": "unconfirmed" if preflight_unknown else "not_reported",
              "phone_preflight_cleanup": "unconfirmed" if phone_preflight_failed else "not_reported"}
    try:
        logs.mkdir(parents=True, exist_ok=True)
        pending.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        pending.replace(target)
    except OSError:
        logging.getLogger(__name__).warning("FULL-EXIT-REPORT-WRITE")


def valid_progress_time(value) -> bool:
    return type(value) is float and isfinite(value) and value >= 0.0


class GuiProgressWatchdog:
    """Only advancing Qt event-loop beats count; model/audio silence does not.

    ``attach`` changes the observed process and preserves the launch's reopen budget.
    Initial imports get a separate startup allowance until the first Qt beat.
    """

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, max_reopens: int = 1) -> None:
        self._clock = clock
        self._max_reopens = max_reopens
        self._reopens = 0
        self.attach()

    @property
    def reopened(self) -> bool:
        return self._reopens > 0

    def attach(self) -> None:
        self._sequence = -1
        self._last_progress = self._clock()
        self._last_guardian_check = self._last_progress
        self._guardian_recheck_until: float | None = None

    def progress(self, sequence: int, produced_at: float | None = None) -> bool:
        if type(sequence) is not int or sequence <= self._sequence:
            return False
        now = self._clock()
        if produced_at is not None and (
            not valid_progress_time(produced_at) or produced_at > now
            or (self._sequence >= 0 and produced_at <= self._last_progress)
        ):
            return False
        self._sequence = sequence
        self._last_progress = now if produced_at is None else produced_at
        return True

    @property
    def seconds_without_progress(self) -> float:
        return self._clock() - self._last_progress

    @property
    def last_sequence(self) -> int | None:
        return self._sequence if self._sequence >= 0 else None

    @property
    def stall_stage(self) -> str | None:
        return self._stall_at(self._clock())

    def _stall_at(self, now: float) -> str | None:
        started = self._sequence >= 0
        allowance = GUI_STEADY_PROGRESS_SECONDS if started else GUI_FIRST_PROGRESS_SECONDS
        if now - self._last_progress < allowance:
            return None
        return "heartbeat_timeout" if started else "startup_no_progress"

    def observe_guardian_stall(self) -> str | None:
        """Allow one extra real beat if the observer also missed the deadline."""
        now = self._clock()
        previous, self._last_guardian_check = self._last_guardian_check, now
        stall = self._stall_at(now)
        if stall != "heartbeat_timeout":
            self._guardian_recheck_until = None
            return stall
        observed_age = previous - self._last_progress
        if (self._guardian_recheck_until is None
                and 0 <= observed_age <= _DESKTOP_OBSERVER_RECHECK_SECONDS):
            # The previous check was still near a real beat, and this one is
            # already beyond that beat's five-second deadline. A beat produced
            # after that check could only have been buffered during the gap.
            self._guardian_recheck_until = now + _DESKTOP_OBSERVER_RECHECK_SECONDS
        if self._guardian_recheck_until is not None and now < self._guardian_recheck_until:
            return None
        return stall

    @property
    def stale(self) -> bool:
        return self.stall_stage is not None

    def claim_reopen(self) -> bool:
        if self._reopens >= self._max_reopens:
            return False
        self._reopens += 1
        return True


class _DesktopFaultRecorder:
    """Keep the guardian's report with the original desktop across a reopen."""

    def __init__(self, logs: Path) -> None:
        self._logs = logs
        self._build = running_build_identity(frozen=bool(getattr(sys, "frozen", False)),
                                             executable=Path(sys.executable))
        self._writer = AutomaticDiagnosticWriter()
        self._pending = None
        self._reopen_report = None

    def record(self, lifecycle, watchdog: GuiProgressWatchdog, cause: str, reopen: bool) -> None:
        desktop = lifecycle.worker
        exit_code = None
        if cause == "process_exited":
            try:
                observed = desktop.exit_code
            except (OSError, ValueError, AttributeError):
                observed = None
            if type(observed) is int:
                exit_code = observed
        code = "GUI-WATCHDOG"
        target = automatic_diagnostic_path(self._logs, guardian=True)
        report = {
            "schema_version": 2,
            "build": self._build,
            "state": lifecycle.state.value,
            "error_code": code,
            "exported_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "incident": {
                "code": code,
                "kind": "desktop_fault",
                "detection": cause,
                "desktop_pid": desktop.pid,
                "desktop_exit_code": exit_code,
                "reopen_scheduled": reopen,
                "progress_deadline_seconds": (GUI_STEADY_PROGRESS_SECONDS if watchdog.last_sequence is not None
                                              else GUI_FIRST_PROGRESS_SECONDS),
                "last_progress_sequence": watchdog.last_sequence,
                "milliseconds_since_progress": round(watchdog.seconds_without_progress * 1000),
                "cleanup_pending": True,
            },
        }
        self._pending = target, report, lifecycle.last_stop
        self._writer.submit(target, report)

    def record_spawn_failure(self, lifecycle, error: Exception, *, reopen: bool) -> None:
        # Reopen follows confirmed retirement of the old desktop. Settle its
        # watchdog report before binding a separate report to the new attempt.
        self.settle(lifecycle.last_stop)
        partial = error.owner if isinstance(error, ProcessSpawnRollbackPending) else None
        code = "PROCESS-START-CLEANUP" if partial is not None else "PROCESS-START"
        cause = error.__cause__ or error
        target = automatic_diagnostic_path(self._logs, guardian=True)
        report = {
            "schema_version": 2,
            "build": self._build,
            "state": lifecycle.state.value,
            "error_code": code,
            "exported_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
            "incident": {
                "code": code,
                "kind": "desktop_spawn",
                "attempt": "reopen" if reopen else "initial",
                "error_type": safe_label(type(cause).__name__),
                "desktop_pid": partial.pid if partial is not None else None,
                "cleanup_pending": partial is not None,
            },
        }
        if partial is not None:
            self._pending = target, report, lifecycle.last_stop
        self._writer.submit(target, report)

    def settle(self, stop: StopReceipt | None, *, final: bool = False) -> None:
        if self._pending is None or stop is None:
            return
        target, report, previous_stop = self._pending
        incident = report["incident"]
        if (stop is previous_stop or stop.worker_pid != incident["desktop_pid"]
                or not (final or stop.handles == "closed")):
            return  # The guard can still retry cleanup on the retained owner.
        self._pending = None
        updated = {
            **report,
            "incident": {**incident, "cleanup_pending": False, "cleanup_result": asdict(stop)},
        }
        if incident.get("reopen_scheduled"):
            self._reopen_report = target, updated
        self._writer.submit(target, updated)

    def reopen_ready(self, pid: int) -> None:
        if self._reopen_report is None:
            return
        target, report = self._reopen_report
        self._reopen_report = None
        self._writer.submit(target, {
            **report,
            "incident": {**report["incident"], "reopen_ready_pid": pid,
                         "reopen_ready_at": datetime.now().astimezone().isoformat(timespec="milliseconds")},
        })

    def finish(self, stop: StopReceipt | None) -> None:
        self.settle(stop, final=True)
        if not self._writer.wait(_DIAGNOSTIC_DRAIN_SECONDS):
            logging.getLogger(__name__).warning("GUI-WATCHDOG-REPORT-WRITE")


def _desktop_main(stop_event, connection, exit_event, desktop_target, args):
    # A user EXIT arriving during process creation still prevents Qt/business
    # startup; no signed handoff or acknowledgement is needed for this latch.
    if not exit_event.is_set():
        desktop_target(stop_event, connection, exit_event, *args)


def run_gui_guardian(desktop_target: Callable, *args,
                     on_user_exit: Callable[[int, StopReceipt | None], None] | None = None,
                     reports_service_cleanup: bool = False,
                     diagnostic_logs: Path | None = None, max_reopens: int = 1) -> int:
    """Run one desktop tree with the configured limit on automatic restarts.

    The child must set the separate exit event *before* starting FULL_EXIT,
    and send ``('progress', increasing_integer)`` from the Qt event loop.
    Its session worker is a descendant in the same outer Job, so a dead Qt
    process cannot leave its microphone/phone service behind.
    """
    from ..session.process_owner import NativeEvent, spawn_process

    exit_event = NativeEvent()

    def spawn():
        if exit_event.is_set():
            raise InterruptedError("exit_requested")
        return spawn_process(_desktop_main, exit_event, desktop_target, args)

    try:
        result = _guard(spawn, exit_event, on_user_exit=on_user_exit,
                        reports_service_cleanup=reports_service_cleanup, diagnostic_logs=diagnostic_logs,
                        max_reopens=max_reopens)
    except BaseException as failure:
        try:
            exit_event.close()
        except BaseException as error:
            failure.add_note(f"GUI-EXIT-EVENT-CLOSE: {type(error).__name__}")
        raise
    exit_event.close()
    return result


def _guard(spawn: Callable, exit_event, *, on_user_exit=None, reports_service_cleanup=False,
           diagnostic_logs: Path | None = None, max_reopens: int = 1) -> int:
    watchdog = GuiProgressWatchdog(max_reopens=max_reopens)
    diagnostics = _DesktopFaultRecorder(diagnostic_logs) if diagnostic_logs is not None else None

    def start_desktop():
        try:
            return spawn()
        except Exception as error:
            cancelled = isinstance(error, InterruptedError) and exit_event.is_set()
            if diagnostics is not None and not cancelled:
                diagnostics.record_spawn_failure(lifecycle, error, reopen=watchdog.reopened)
            raise

    lifecycle = SessionProcessLifecycle(start_desktop, clock=time.monotonic,
                                        can_reopen=lambda: not exit_event.is_set(),
                                        reports_service_cleanup=reports_service_cleanup)
    result = 1
    failure = None
    try:
        result = _observe(lifecycle, watchdog, exit_event, diagnostics)
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            lifecycle.retire_after_observation(time.sleep)
            if lifecycle.worker is not None:
                result = 1
        except BaseException as error:
            result = 1
            if failure is None:
                failure = error
                raise
            failure.add_note(f"GUI-EXIT-RETIRE: {type(error).__name__}")
        finally:
            try:
                if diagnostics is not None:
                    diagnostics.finish(lifecycle.last_stop)
                if exit_event.is_set():
                    if _desktop_exit_parts(lifecycle.last_stop)[1]:
                        result = 1
                    if on_user_exit is not None:
                        on_user_exit(result, lifecycle.last_stop)
            except BaseException as error:
                if failure is None:
                    raise
                failure.add_note(f"GUI-EXIT-REPORT: {type(error).__name__}")
    return result


def _observe(lifecycle, watchdog, exit_event, diagnostics: _DesktopFaultRecorder | None = None) -> int:
    result = 0
    if not lifecycle.start():
        return 1
    observed = lifecycle.worker
    while lifecycle.state is not ProcessState.EXITED:
        worker = lifecycle.worker
        if worker is not observed:
            observed = worker
            watchdog.attach()
        if worker is not None:
            # This independent kernel event survives a broken/full data pipe.
            if exit_event.is_set():
                lifecycle.full_exit(stop_grace_seconds=_DESKTOP_EXIT_GRACE_SECONDS)
            else:
                try:
                    for _ in range(32):
                        if not worker.connection.poll():
                            break
                        message = worker.connection.recv()
                        if not isinstance(message, tuple) or not message or message[0] != "progress":
                            continue
                        if len(message) == 2:
                            advanced = watchdog.progress(message[1])
                        elif len(message) == 3 and valid_progress_time(message[2]):
                            advanced = watchdog.progress(message[1], message[2])
                        else:
                            continue
                        if advanced:
                            opening = lifecycle.state is ProcessState.STARTING
                            if lifecycle.ready(worker) and opening and diagnostics is not None:
                                diagnostics.reopen_ready(worker.pid)
                except (EOFError, OSError):
                    pass  # Root process liveness below decides whether to reopen.
                if exit_event.is_set():
                    lifecycle.full_exit(stop_grace_seconds=_DESKTOP_EXIT_GRACE_SECONDS)
                elif lifecycle.accepts(worker):
                    cause = watchdog.observe_guardian_stall() if worker.process.is_alive() else "process_exited"
                    if cause is not None and not exit_event.is_set():
                        reopen = watchdog.claim_reopen()
                        logging.getLogger(__name__).warning("GUI-WATCHDOG %s reopen=%s", cause, reopen)
                        if diagnostics is not None:
                            diagnostics.record(lifecycle, watchdog, cause, reopen)
                        if reopen:
                            lifecycle.recover(worker)
                        else:
                            result = 1
                            lifecycle.full_exit()
        lifecycle.tick()
        if diagnostics is not None:
            diagnostics.settle(lifecycle.last_stop)
        if exit_event.is_set():
            lifecycle.full_exit(stop_grace_seconds=_DESKTOP_EXIT_GRACE_SECONDS)
        if lifecycle.state is ProcessState.FAILED:
            # Do not spin forever or start a new tree beside unreleased owners.
            return 1
        time.sleep(0.05)
    return result
