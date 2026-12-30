"""Sample slow desktop turns without calling Qt or copying frame locals from the sampler."""

from __future__ import annotations

import logging
import sys
from datetime import datetime
from threading import Event, Thread, get_ident
from time import monotonic

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import QWidget
from shiboken6 import isValid

from ..application.session_diagnostics import automatic_diagnostic_path, safe_application_frames

# Titles, paths, arbitrary object names and keystrokes can contain private data.
_WINDOWS = frozenset({
    "SessionDesktop", "_SettingsDialog", "ProjectPackGuide", "_ConfirmPromptExport",
    "PersonalMaterialsDialog", "ProjectSelectionPreview", "CapacityDialog", "DataManagementDialog",
    "WorkAreaDialog", "WorkAreaFileDialog", "WorkAreaInputDialog", "AnswerSourcesDialog",
    "QDialog", "QMessageBox", "QMenu", "DiagnosticReportDialog", "_RecoveryDialog",
})
_CONTROLS = frozenset({
    "answerServicePreset", "answerServiceModel", "answerServiceTestImage", "answerServiceTestText",
    "probeDeepSeekModel", "probeDeepSeekImage", "queryDeepSeekBalance", "saveAnswerServiceProfiles",
    "settingsNavigation", "settingsCompactCategory", "settingsDiscardDrafts", "settingsChangePreview",
    "desktop_color_scheme", "projectPackGuideTabs", "captureImagePreview", "confirmFullExit",
    "transcriptExitRecovery", "diagnosticPreview", "answerTable", "endSession",
})
_EVENTS = {QEvent.Type.Close: "close", QEvent.Type.Hide: "hide", QEvent.Type.Show: "show",
           QEvent.Type.MouseButtonRelease: "click", QEvent.Type.WindowActivate: "activate"}


def _application_stack(thread_id):
    # Snapshot code locations only, never format a traceback or inspect locals.
    frames = []
    frame = sys._current_frames().get(thread_id)
    for _ in range(64):
        if frame is None:
            break
        module = frame.f_globals.get("__name__")
        if type(module) is str and module.startswith("interview_assistant."):
            frames.append({"module": module, "function": frame.f_code.co_name, "line": frame.f_lineno})
        frame = frame.f_back
    return safe_application_frames(frames[::-1])


class _Sampler:
    """Only the GUI thread publishes immutable snapshots. The reader never waits on it."""

    def __init__(self, logs, build, writer):
        self.logs, self.build, self.writer = logs, build, writer
        self.gui_thread = get_ident()
        self.beat = (monotonic(), (), "latest_10")
        self.actions = ()
        self.paint = None
        self.stop = Event()
        self.reported = None
        self.next_report = 0.0

    def observe(self, now):
        beat = self.beat
        last, tasks, retention = beat
        if now - last < 1.0 or now < self.next_report or self.reported is beat:
            return
        actions, paint = self.actions, self.paint
        frames = _application_stack(self.gui_thread)
        # Do not attribute a resumed event loop's current stack to an earlier delay.
        if self.stop.is_set() or self.beat is not beat:
            return
        self.reported, self.next_report = beat, now + 30
        code = "GUI-LOOP-DELAY"
        incident = {
            "kind": "desktop_delay", "code": code,
            "milliseconds_since_progress": round(1000 * (now - last)),
            "application_frames": frames, "tasks_at_last_progress": tasks,
            "recent_actions": [
                {"window": window, "action": action, "control": control, "age_ms": round(1000 * (now - stamp))}
                for stamp, window, action, control in actions if stamp <= now
            ],
        }
        if paint and paint[0] <= now:
            incident["last_paint"] = {"window": paint[1], "age_ms": round(1000 * (now - paint[0]))}
        self.writer.submit(automatic_diagnostic_path(self.logs), {
            "schema_version": 2, "build": self.build, "incident": incident, "error_code": code,
            "exported_at": datetime.now().astimezone().isoformat(timespec="milliseconds"),
        }, retention=retention)

    def run(self):
        while not self.stop.wait(0.4):
            try:
                self.observe(monotonic())
            except (RuntimeError, OSError, ValueError):
                # Diagnostics must not take down the event loop or flood a failing writer.
                self.next_report = monotonic() + 30
                logging.getLogger(__name__).warning("GUI-DELAY-REPORT-UNAVAILABLE")


class WindowWatch(QObject):
    """Observe only focused widgets and their windows, never a global per-event filter."""

    def __init__(self, app, logs, build, writer):
        super().__init__()
        self._app = app
        self._sample = _Sampler(logs, build, writer)
        self._thread = Thread(target=self._sample.run, name="desktop-delay", daemon=True)
        self._thread.start()
        app.focusChanged.connect(self._focus_changed)
        app.focusWindowChanged.connect(self._active_changed)

    def _focus_changed(self, _old, widget):
        if widget is not None and isValid(widget):
            widget.installEventFilter(self)
            self._track(widget.window(), "focus", widget)

    def _active_changed(self, _window):
        window = self._app.activeModalWidget() or self._app.activeWindow()
        if window is not None and isValid(window):
            self._track(window, "activate", window)

    def _track(self, window, action, widget):
        window.installEventFilter(self)
        self._record(window, action, widget)

    def _record(self, window, action, widget):
        name = type(window).__name__
        kind = name if name in _WINDOWS else "other"
        now = monotonic()
        if action == "paint":
            self._sample.paint = (now, kind)
        else:
            control = widget.objectName()
            item = (now, kind, action, control if control in _CONTROLS else None)
            self._sample.actions = (*self._sample.actions[-7:], item)

    def eventFilter(self, widget, event):  # noqa: N802 - Qt API
        kind = event.type()
        if kind == QEvent.Type.Paint:
            if isinstance(widget, QWidget) and isValid(widget) and widget.isWindow():
                self._record(widget, "paint", widget)
        else:
            action = _EVENTS.get(kind)
            if kind == QEvent.Type.KeyPress and event.key() == Qt.Key.Key_Escape:
                action = "escape"
            if action and isinstance(widget, QWidget) and isValid(widget):
                self._record(widget.window(), action, widget)
        return False

    def pulse(self, runtime, window):
        now = monotonic()
        if now - self._sample.beat[0] < 0.2:
            return
        tasks = tuple(name for name, owner, field in (
            ("settings", runtime, "_pending_settings_write"), ("cloud", runtime, "_balance_task"),
            ("preflight", runtime, "_preflight_request"), ("transcript_export", runtime, "_transcript_write"),
            ("materials", getattr(window, "_materials_dialog", None), "_pending"),
            ("files", getattr(window, "_data_dialog", None), "_operation"),
        ) if getattr(owner, field, None) is not None)
        self._sample.beat = (now, tasks, getattr(window.settings, "diagnostic_report_retention", "latest_10"))

    def stop(self):
        self._sample.stop.set()
        self._thread.join(timeout=0.05)
        self.deleteLater()
