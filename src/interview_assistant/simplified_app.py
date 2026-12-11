"""Isolated simplified candidate entry; it never changes the formal pointer."""
from __future__ import annotations

import multiprocessing
import os
import sys
from hashlib import sha256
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
    runtime.tick()
    # The real event-loop handler reports progress before an automatic start
    # can block on local startup work.
    if (auto_start and not (stop_event.is_set() or exit_event.is_set())
            and (session_ended is None or not session_ended.value)):
        window.request_automatic_start()


def _project_pointer_diagnostic(stop_event, connection, exit_event, pointer):
    import logging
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
    dialog.show()
    app.exec()
    if not writer.wait(0.1):
        logging.getLogger(__name__).warning("PROJECT-POINTER-REPORT-WRITE")


def _desktop(stop_event, connection, exit_event, runtime_paths, session_ended=None,
             candidate_mute_intent=None):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QMessageBox

    from .application.session_desktop_runtime import SessionDesktopRuntime
    from .application.session_diagnostics import running_build_identity
    from .config import CONSENT_STATEMENT, SettingsLoadState, SettingsStore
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
        # saved project and consent, and cloud calls still need local keys.
        settings.deepseek_external_enabled = True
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
    window.build_identity = diagnostic_build
    window.unavailable_projects = unavailable
    window.settings_repair_hash = repair_hash

    def confirm_consent() -> bool:
        buttons = QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        response = QMessageBox.question(window, "确认使用场景", CONSENT_STATEMENT, buttons,
                                        QMessageBox.StandardButton.No)
        return response == QMessageBox.StandardButton.Yes

    runtime = SessionDesktopRuntime(window, runtime_paths, store, connection, exit_event,
                                    guardian_stop_event=stop_event, on_closed=app.quit,
                                    confirm_consent=confirm_consent if runtime_paths.portable else None,
                                    diagnostic_build=diagnostic_build, session_ended=session_ended,
                                    candidate_mute_intent=candidate_mute_intent)
    timer = QTimer()
    timer.setInterval(20)
    auto_start = not startup_error and settings.auto_start_training

    def tick():
        nonlocal auto_start
        start_now, auto_start = auto_start, False
        _desktop_tick(runtime, window, stop_event, exit_event,
                      auto_start=start_now, session_ended=session_ended)

    timer.timeout.connect(tick)
    timer.start()
    window.show()
    runtime.start_qwen_warmup()
    runtime.start_application_phone()
    if startup_error == "START-PORTABLE-PROJECT-REQUIRED":
        window.apply_event({"kind": "error", "code": startup_error})
    elif startup_error:
        runtime._error(startup_error)
    # The original process handle delivers the finite service result even
    # when Full Exit already revoked the guardian's progress channel.
    try:
        qt_result = app.exec()
    finally:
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


def main() -> int:
    # A short local query does not need one BLAS worker per available CPU.
    if "OPENBLAS_NUM_THREADS" not in os.environ:
        os.environ["OPENBLAS_NUM_THREADS"] = _default_blas_threads()
    multiprocessing.freeze_support()
    from .application.gui_guardian import run_gui_guardian, write_user_exit_report
    from .config import SettingsStore
    from .paths import PORTABLE_MARKER_NAME, ProjectPackPointerError, RuntimePaths
    from .session.windows_mutex import DIRECT_V200_MUTEX_NAME, WindowsSingleInstance

    portable_root = None
    if getattr(sys, "frozen", False):
        bundle_root = Path(sys.executable).resolve().parent
        bundled_assets = Path(getattr(sys, "_MEIPASS", bundle_root))
        if any((root / PORTABLE_MARKER_NAME).is_file() for root in (bundle_root, bundled_assets)):
            portable_root = bundle_root
    mutex_name = DIRECT_V200_MUTEX_NAME
    invalid_pointer = None
    if portable_root is not None:
        try:
            paths = RuntimePaths.default(portable_root=portable_root)
            runtime_root = paths.root
        except ProjectPackPointerError as exc:
            invalid_pointer = exc.path
            runtime_root = invalid_pointer.parent.parent
        identity = os.path.normcase(str(runtime_root.resolve())).encode("utf-8")
        mutex_name += ".Portable." + sha256(identity).hexdigest()

    instance = WindowsSingleInstance(mutex_name)
    if not instance.acquire():
        return 0
    try:
        if invalid_pointer is not None:
            result = run_gui_guardian(_project_pointer_diagnostic, invalid_pointer)
        else:
            paths = paths if portable_root is not None else RuntimePaths.default()
            guardian_settings = SettingsStore(paths).load()
            # This intent belongs to one app launch, including desktop replacements.
            # A forced child cannot leave a lock held across its successor's first tick.
            context = multiprocessing.get_context("spawn")
            session_ended = context.RawValue("b", False)
            candidate_mute_intent = context.RawValue("b", False)
            result = run_gui_guardian(_desktop, paths, session_ended, candidate_mute_intent,
                                      on_user_exit=lambda result, stop: write_user_exit_report(paths.logs, result, stop),
                                      reports_service_cleanup=True, diagnostic_logs=paths.logs,
                                      max_reopens=guardian_settings.guardian_max_reopens)
    except BaseException as failure:
        try:
            instance.release()
        except BaseException as cleanup:
            failure.add_note(f"MUTEX-CLEANUP: {type(cleanup).__name__}")
            for note in getattr(cleanup, "__notes__", ()):
                failure.add_note(note)
        raise
    instance.release()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
