"""Isolated simplified candidate entry; it never changes the formal pointer."""
from __future__ import annotations

import logging
import multiprocessing
import os
import sys
from contextlib import nullcontext
from pathlib import Path


def _desktop_exit_code(qt_result, intentional_exit, lifecycle, *, local_data_cleanup="not_requested",
                       phone_preflight_cleanup="not_requested", preflight_cleanup="not_requested"):
    if not intentional_exit:
        return qt_result
    from .application.gui_guardian import (
        DESKTOP_ANSWER_FAILURE_SHIFT,
        DESKTOP_LOCAL_DATA_CLEANUP_EXIT_FLAG,
        DESKTOP_PHONE_PREFLIGHT_CLEANUP_EXIT_FLAG,
        DESKTOP_PREFLIGHT_CLEANUP_EXIT_FLAG,
        desktop_exit_can_carry_cleanup,
    )
    from .application.process_lifecycle import (
        WORKER_CLEANUP_UNCONFIRMED_EXIT_CODE,
        ProcessState,
        WorkerCleanupError,
        WorkerCleanupFailure,
        answer_failure_index,
        desktop_audio_start_exit_code,
        desktop_probe_exit_code,
        desktop_startup_exit_code,
        worker_audio_probe_failure,
        worker_startup_failure,
    )

    code = qt_result
    answer_request_code = None
    stop = lifecycle.last_stop
    if not qt_result and lifecycle.state is ProcessState.EXITED and stop is not None:
        answer_request_code = stop.answer_request_code
        if stop.probe_failure is not None and worker_audio_probe_failure(stop.worker_exit_code) is None:
            code = desktop_probe_exit_code(stop)
        elif stop.startup_failure_code is not None:
            code = desktop_audio_start_exit_code(stop)
        elif stop.startup_failure is not None and stop.worker_exit_code == 0:
            code = WorkerCleanupError(WorkerCleanupFailure(0), startup_failure=stop.startup_failure).exit_code
        elif stop.startup_failure is not None and (
            stop.service_cleanup in {"forced", "unconfirmed"}
            or worker_startup_failure(stop.worker_exit_code) != stop.startup_failure
        ):
            code = desktop_startup_exit_code(stop)
        elif stop.worker_exit_code is not None and (stop.cleanup_failures or stop.startup_failure is not None):
            code = stop.worker_exit_code
        elif stop.service_cleanup in {"forced", "unconfirmed"}:
            code = WORKER_CLEANUP_UNCONFIRMED_EXIT_CODE
    if desktop_exit_can_carry_cleanup(code):
        if local_data_cleanup == "unconfirmed":
            code |= DESKTOP_LOCAL_DATA_CLEANUP_EXIT_FLAG
        if phone_preflight_cleanup == "unconfirmed":
            code |= DESKTOP_PHONE_PREFLIGHT_CLEANUP_EXIT_FLAG
        if preflight_cleanup == "unconfirmed":
            code |= DESKTOP_PREFLIGHT_CLEANUP_EXIT_FLAG
        if answer_request_code is not None:
            code |= answer_failure_index(answer_request_code) << DESKTOP_ANSWER_FAILURE_SHIFT
    return code


def _desktop_tick(runtime, window, stop_event, exit_event, *, auto_start, session_ended=None):
    if stop_event.is_set():
        runtime.guardian_stop()
    with getattr(window, "batch_answer_display", nullcontext)():
        runtime.tick()
    # The real event-loop handler reports progress before an automatic start
    # can block on local startup work.
    if (auto_start and not (stop_event.is_set() or exit_event.is_set())
            and (session_ended is None or not session_ended.value)):
        window.request_automatic_start()


def _project_pointer_diagnostic(stop_event, connection, exit_event, pointer):
    from datetime import datetime
    from time import monotonic

    from PySide6.QtCore import Qt, QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .application.session_diagnostics import (
        AutomaticDiagnosticWriter,
        automatic_diagnostic_path,
        running_build_identity,
    )
    from .ui.qt_language import install_chinese_qt

    code = "START-PORTABLE-PROJECT-POINTER"
    writer = AutomaticDiagnosticWriter()
    writer.submit(automatic_diagnostic_path(Path(pointer).parent.parent / "logs"), {
        "schema_version": 2,
        "build": running_build_identity(frozen=bool(getattr(sys, "frozen", False)), executable=Path(sys.executable)),
        "state": "starting",
        "error_code": code,
        "incident": {"code": code, "kind": "error", "cleanup_pending": False},
        "exported_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
    })
    app = QApplication([])
    install_chinese_qt(app)
    dialog = QMessageBox()
    dialog.setIcon(QMessageBox.Icon.Critical)
    dialog.setWindowTitle("项目资料包无法打开")
    dialog.setTextFormat(Qt.TextFormat.PlainText)
    dialog.setText(f"[{code}] 项目资料包指针无效或无法读取。")
    dialog.setInformativeText(f"请检查以下文件及其指向的项目目录，修复后重新打开应用。\n\n{pointer}")
    dialog.setStandardButtons(QMessageBox.StandardButton.Close)

    def close(_result):
        exit_event.set()
        app.quit()

    sequence = 0

    def tick():
        nonlocal sequence
        if stop_event.is_set() or exit_event.is_set():
            app.quit()
            return
        sequence += 1
        try:
            connection.send(("progress", sequence, monotonic()))
        except (EOFError, OSError):
            app.quit()

    dialog.finished.connect(close)
    timer = QTimer()
    timer.setInterval(100)
    timer.timeout.connect(tick)
    timer.start()
    if _admit_startup_notice(app, dialog):
        dialog.show()
        app.exec()
    else:
        # The guardian must not relaunch an invisible error dialog in a loop.
        exit_event.set()
    if not writer.wait(0.1):
        logging.getLogger(__name__).warning("PROJECT-POINTER-REPORT-WRITE")


def _enter_guarded_desktop(desktop_seen, candidate_mute_intent):
    # The guardian has already retired the entire predecessor Job. The old
    # desktop alone knew the microphone it admitted. A replacement cannot
    # transfer cloud recognition to whichever input is now the default.
    if desktop_seen is not None:
        if desktop_seen.value and candidate_mute_intent is not None:
            candidate_mute_intent.value = True
        desktop_seen.value = True


def _desktop(stop_event, connection, exit_event, runtime_paths, session_ended=None,
             candidate_mute_intent=None, desktop_seen=None):
    _enter_guarded_desktop(desktop_seen, candidate_mute_intent)
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication

    from .application.session_desktop_runtime import SessionDesktopRuntime
    from .application.session_diagnostics import running_build_identity
    from .config import SettingsLoadState, SettingsStore
    from .knowledge.project_registry import ProjectPackRegistry
    from .ui.qt_language import install_chinese_qt
    from .ui.session_desktop import SessionDesktop

    diagnostic_build = running_build_identity(frozen=bool(getattr(sys, "frozen", False)),
                                               executable=Path(sys.executable))
    app = QApplication([])
    install_chinese_qt(app)
    store = SettingsStore(runtime_paths)
    startup_error = ""
    if runtime_paths.portable:
        try:
            runtime_paths.config.mkdir(parents=True, exist_ok=True)
            runtime_paths.projects.mkdir(parents=True, exist_ok=True)
        except OSError:
            startup_error = "START-PORTABLE-DATA-WRITE"
    loaded = store.load_result()
    settings = loaded.settings
    repair_hash = ""
    first_run = runtime_paths.portable and loaded.state is SettingsLoadState.MISSING
    if settings is None or not (loaded.state is SettingsLoadState.VALID or first_run):
        # An untrusted configuration gets a visible shell, never permission
        # to start providers or overwrite the original file with defaults.
        settings = store.repair_settings_defaults()
        if loaded.state in {SettingsLoadState.INVALID, SettingsLoadState.UNSUPPORTED_SCHEMA}:
            repair_hash = getattr(loaded, "source_hash", "")
        startup_error = startup_error or "START-CONFIG-INVALID"
    elif first_run:
        # Defaults for the editable first-install draft. START still needs
        # saved project, and cloud calls still need local keys.
        settings.deepseek_external_enabled = True
        settings.web_research_enabled = True
        settings.mobile_web_enabled = True
        settings.phone_start_mode = "auto"
    if loaded.repair_error_code:
        repair_hash = loaded.source_hash if loaded.repair_error_code == "APP-CONFIG-OVERSIZED" else ""
        startup_error = loaded.repair_error_code
    options, unavailable = (), ()
    try:
        registry = ProjectPackRegistry(runtime_paths)
        options, unavailable = registry.selection_options()
        selected = settings.active_project_id
        if selected and selected not in dict(options):
            startup_error = startup_error or "START-PROJECT-UNAVAILABLE"
            if selected not in unavailable:
                unavailable = (*unavailable, selected)
    except (ValueError, OSError):
        startup_error = startup_error or "START-PACK-CATALOG"
    if runtime_paths.portable:
        if not options:
            startup_error = startup_error or "START-PORTABLE-PROJECT-REQUIRED"
        elif first_run:
            startup_error = startup_error or "START-PORTABLE-SETUP"
    window = SessionDesktop(settings, project_options=options)
    if options:
        window.read_course_projects(registry)
    window.build_identity = diagnostic_build
    window.unavailable_projects = unavailable
    window.settings_repair_hash = repair_hash

    runtime = SessionDesktopRuntime(window, runtime_paths, store, connection, exit_event,
                                    guardian_stop_event=stop_event, on_closed=app.quit,
                                    diagnostic_build=diagnostic_build, session_ended=session_ended,
                                    candidate_mute_intent=candidate_mute_intent, background_transcripts=True)
    timer = QTimer()
    timer.setInterval(20)
    auto_start = not startup_error and settings.auto_start_training
    watch = None
    if hasattr(app, "focusWindowChanged") and hasattr(runtime, "_automatic_diagnostics"):
        from .ui.window_watch import WindowWatch

        try:
            watch = WindowWatch(app, runtime_paths.logs, diagnostic_build, runtime._automatic_diagnostics)
        except RuntimeError:
            logging.getLogger(__name__).warning("GUI-DELAY-OBSERVER-UNAVAILABLE")

    def tick():
        nonlocal auto_start
        if watch is not None:
            watch.pulse(runtime, window)
        start_now, auto_start = auto_start, False
        _desktop_tick(runtime, window, stop_event, exit_event,
                      auto_start=start_now, session_ended=session_ended)

    timer.timeout.connect(tick)
    timer.start()
    window.show()

    def start_background_services() -> None:
        if stop_event.is_set() or exit_event.is_set():
            return
        try:
            runtime.start_qwen_warmup()
        except Exception:
            logging.getLogger(__name__).exception("START-QWEN-WARMUP-FAILED")
            runtime._error("START-QWEN-WARMUP")
        try:
            runtime.start_application_phone()
        except Exception:
            logging.getLogger(__name__).exception("START-APPLICATION-PHONE-FAILED")
            runtime._error("START-APPLICATION-PHONE")

    # Let Qt paint the completed main shell before local preparation starts.
    # This prevents an initialization exception or a long synchronous warmup
    # from leaving a small blank surface before the event loop is running.
    QTimer.singleShot(0, window, start_background_services)
    if startup_error == "START-PORTABLE-PROJECT-REQUIRED":
        window.apply_event({"kind": "error", "code": startup_error})
    elif startup_error:
        runtime._error(startup_error)
    if first_run and startup_error in {"START-PORTABLE-PROJECT-REQUIRED", "START-PORTABLE-SETUP"}:
        QTimer.singleShot(0, window, window.show_first_use_guide)
    # The original process handle delivers the finite service result even
    # when Full Exit already revoked the guardian's progress channel.
    try:
        qt_result = app.exec()
    finally:
        if watch is not None:
            watch.stop()
        runtime.stop_qwen_warmup()
        runtime.stop_application_phone()
    result = _desktop_exit_code(qt_result, exit_event.is_set(), runtime.lifecycle,
                                local_data_cleanup=runtime.local_data_cleanup,
                                phone_preflight_cleanup=runtime.phone_preflight_cleanup,
                                preflight_cleanup=runtime.preflight_cleanup)
    if result:
        raise SystemExit(result)


def _default_blas_threads() -> str:
    from .cpu_availability import available_logical_cpus

    return "1" if available_logical_cpus() <= 2 else "2"


def _admit_startup_notice(app, dialog) -> bool:
    # These two entry points run without the desktop's QApplication and do
    # not have a trusted current preference. Protect their own native window.
    from PySide6.QtCore import Qt
    from .ui.capture_protection import install_capture_protection

    manager = install_capture_protection(app, enabled=True)
    was_dont_show = dialog.testAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, True)
    try:
        admitted = manager.prepare_sensitive_window(dialog)
    finally:
        dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen, was_dont_show)
    if admitted:
        return True
    logging.getLogger(__name__).warning("CAPTURE-PROTECTION-STARTUP-UNCONFIRMED")
    return False


def _show_already_running() -> None:
    from PySide6.QtWidgets import QApplication, QMessageBox

    from . import APP_DISPLAY_NAME
    from .ui.qt_language import install_chinese_qt

    app = QApplication([])
    install_chinese_qt(app)
    dialog = QMessageBox()
    dialog.setWindowTitle(APP_DISPLAY_NAME)
    dialog.setText("面试助手已在运行。请切回已打开的窗口，或从系统托盘打开它。")
    dialog.setStandardButtons(QMessageBox.StandardButton.Ok)
    if _admit_startup_notice(app, dialog):
        dialog.exec()


def _run_desktop_launch() -> int:
    from .application.gui_guardian import run_gui_guardian, write_user_exit_report
    from .config import SettingsStore
    from .paths import PORTABLE_MARKER_NAME, ProjectPackPointerError, RuntimePaths

    portable_root = None
    if getattr(sys, "frozen", False):
        bundle_root = Path(sys.executable).resolve().parent
        bundled_assets = Path(getattr(sys, "_MEIPASS", bundle_root))
        if any((root / PORTABLE_MARKER_NAME).is_file() for root in (bundle_root, bundled_assets)):
            portable_root = bundle_root
    try:
        paths = RuntimePaths.default(portable_root=portable_root) if portable_root is not None else RuntimePaths.default()
    except ProjectPackPointerError as exc:
        if portable_root is None:
            raise
        return run_gui_guardian(_project_pointer_diagnostic, exc.path)
    guardian_settings = SettingsStore(paths).load()
    # This intent belongs to one app launch, including desktop replacements.
    # A forced child cannot leave a lock held across its successor's first tick.
    context = multiprocessing.get_context("spawn")
    session_ended = context.RawValue("b", False)
    candidate_mute_intent = context.RawValue("b", False)
    desktop_seen = context.RawValue("b", False)
    return run_gui_guardian(_desktop, paths, session_ended, candidate_mute_intent, desktop_seen,
                            on_user_exit=lambda result, stop: write_user_exit_report(paths.logs, result, stop),
                            reports_service_cleanup=True, diagnostic_logs=paths.logs,
                            max_reopens=guardian_settings.guardian_max_reopens)


def main() -> int:
    # A short local query does not need one BLAS worker per available CPU.
    if "OPENBLAS_NUM_THREADS" not in os.environ:
        os.environ["OPENBLAS_NUM_THREADS"] = _default_blas_threads()
    multiprocessing.freeze_support()
    from .session.windows_mutex import hold_desktop_launch

    with hold_desktop_launch() as admitted:
        if admitted:
            return _run_desktop_launch()
    _show_already_running()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
