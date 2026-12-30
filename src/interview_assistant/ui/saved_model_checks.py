"""Saved model checks. Only the explicit buttons fan out to other providers."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QGridLayout, QLabel, QSizePolicy, QWidget

from ..answer.compatible_service import CompatibleAnswerKeyStore, CompatibleAnswerProbe
from ..application.cloud_data_flow import probe_profiles
from ..security import DeepSeekKeyStoreError
from .answer_service_settings import _PROBE_ERRORS, _role_suffixes, probe_speed_status
from .theme import refresh_widget_property


@dataclass(frozen=True)
class ProbeTarget:
    role: str
    profile: dict[str, str]
    slot: str = "answer"

    def store(self, paths):
        return CompatibleAnswerKeyStore(
            paths, self.profile["endpoint"], slot=self.slot,
            credential_source=self.profile.get("credential_source", ""),
        )


def saved_targets(settings, image):
    """Use the actual screenshot key on the selected route, even if its model is also standby."""
    return [ProbeTarget(*entry) for entry in probe_profiles(settings, image)]


class CheckStatus(QLabel):
    """A successful batch has its own rows. Do not reserve a blank feedback line."""

    def __init__(self):
        super().__init__()
        self.setWordWrap(True)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.hide()

    def setText(self, message):
        super().setText(message)
        self.setVisible(bool(message))

    def clear(self):
        self.setText("")


def _wrappable(title):
    # Long custom IDs lack natural word boundaries. Keep the original for the tooltip.
    return " ".join("\u200b".join(word)
                    if len(word) > 18 else word for word in title.split(" "))


def overview_status(settings, paths, results):
    # This controls the overview's disclosure, not session admission.
    lines = []
    ready = True
    for image in (False, True):
        for target in saved_targets(settings, image):
            role = target.role
            if image and role != "截图":
                role += "看图"
            profile = target.profile
            version = target.store(paths).credential_version()
            check = results.lookup(profile, version, slot=target.slot, image=image)
            if check is None:
                cause = results.unchecked_reason(profile, version, slot=target.slot, image=image)
                state = "缺密钥" if version is None else "尚未自测" if cause == "未测" else cause
                # Optional vision checks need attention only after a failure or a change.
                ready &= image and target.role != "截图" and state == "尚未自测"
            else:
                checked, report = check
                passed = report.succeeded and not report.echo_differs
                state = "返回模型不同" if report.echo_differs else "自测通过" if passed else "自测未通过"
                state = f"{state} · {checked}"
                ready &= passed
            lines.append(f"{role} {_wrappable(profile['model'])} · {state}")
    return ready, "\n".join(lines)


async def check_saved_models(batch, probe, *, image, stop_requested, on_cleanup_failure):
    """Share identical wire probes within this click while preserving a result per role."""
    from dataclasses import replace
    from hashlib import sha256
    from json import dumps

    from ..answer.compatible_service import probe_payload
    from ..answer.service_profile import normalize_answer_profile, route_identity

    # Only this batch owns these tasks. Image options can map different Kimi entries
    # to the same wire model. Never join two independent credentials by model alone.
    in_flight = {}

    async def check(target, store, version):
        def failed(code):
            return CompatibleAnswerProbe(target.profile["model"], "image" if image else "text", error_code=code)

        if stop_requested():
            raise asyncio.CancelledError
        try:
            key = store.read()
            if not key or version is None:
                return failed("key_missing")
            if version != store.credential_version():
                return failed("key_changed")
            profile = normalize_answer_profile(target.profile)
            payload = probe_payload(profile, [])
            identity = route_identity(profile)[0], dumps(payload, sort_keys=True), sha256(key.encode()).digest()
            previous = in_flight.get(identity)
            if previous is not None:
                report = await asyncio.shield(previous)
                return replace(report, configured_model=profile["model"],
                               reasoning_effort=profile["reasoning_effort"])
            in_flight[identity] = asyncio.current_task()
            return await probe(target.profile, key, image=image, stop_requested=stop_requested,
                               on_cleanup_failure=on_cleanup_failure)
        except DeepSeekKeyStoreError:
            return failed("key_read_failed")
        except Exception:
            # Do not copy provider exceptions (which can contain credentials) into the UI.
            return failed("probe_unavailable")

    tasks = [asyncio.create_task(check(*entry)) for entry in batch]
    try:
        return await asyncio.gather(*tasks)
    finally:
        # A probe can itself observe revocation. Drain the other transports before
        # releasing the preflight owner, even when gather propagated cancellation.
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        in_flight.clear()


class SavedModelChecks(QWidget):
    """Show text and image outcomes side by side, tied to the current key revisions."""

    def __init__(self, paths, results):
        super().__init__()
        self.paths, self.results = paths, results
        grid = self._grid = QGridLayout(self)
        self._columns = 0
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)
        grid.setColumnStretch(0, 1)
        self.rows = {}
        self.notes = {}
        for role in ("首选", "待命", "截图"):
            name, text, image = self.rows[role] = QLabel(), QLabel(), QLabel()
            name.setWordWrap(True)
            name.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.notes[role] = note = QLabel(self)
            for label in (name, text, image, note):
                label.setTextFormat(Qt.TextFormat.PlainText)
                label.setWordWrap(True)
            note.setProperty("muted", True)
            note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            note.hide()
        self._fit(self.width())

    def _fit(self, width):
        grid = self._grid
        needed = sum(max(label.fontMetrics().horizontalAdvance(label.text()) + 6
                         for label in column) for column in list(zip(*self.rows.values(), strict=True))[1:])
        columns = (3 if width >= needed + self.fontMetrics().horizontalAdvance("首选 model-0123456789") + 16
                   else 2 if width >= needed + 8 else 1)
        if columns == self._columns:
            return
        self._columns = columns
        grid.setColumnStretch(1, int(columns == 2))
        row = 0
        for role, (name, text, image) in self.rows.items():
            for label in (name, text, image, self.notes[role]):
                grid.removeWidget(label)
            grid.addWidget(name, row, 0, 1, 1 if columns == 3 else columns)
            row += int(columns < 3)
            grid.addWidget(text, row, int(columns == 3))
            row += int(columns == 1)
            grid.addWidget(image, row, columns - 1)
            grid.addWidget(self.notes[role], row + 1, 0, 1, columns)
            row += 2

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt lifecycle hook
        self._fit(event.size().width())
        super().resizeEvent(event)
        self._sync_height()

    def _sync_height(self):
        required = self._grid.heightForWidth(self.width())
        if required >= 0 and self.minimumHeight() != required:
            self.setMinimumHeight(required)

    def refresh(self, settings):
        # The original single built-in route has its own native preflight receipt.
        multi = bool(settings.answer_provider_profile or settings.backup_answer_provider_profile
                     or settings.screenshot_answer_provider_profile)
        self.setVisible(multi)
        if not multi:
            return
        visible = set()
        problems = {role: [] for role in self.rows}
        for image in (False, True):
            targets = saved_targets(settings, image)
            for target, host in zip(targets, _role_suffixes([t.profile for t in targets]), strict=True):
                name = self.rows[target.role][0]
                title = f"{target.role}  {target.profile['model']}"
                if host:
                    title += f" · {host}"
                if name.toolTip() != title:
                    name.setText(_wrappable(title))
                    name.setAccessibleName(title)
                    name.setToolTip(title)
                visible.update((name, self.rows[target.role][2 if image else 1]))
                version = target.store(self.paths).credential_version()
                result = self.results.lookup(target.profile, version, slot=target.slot, image=image)
                if result:
                    report = result[1]
                    self.display(target.role, image, report, result[0])
                    if not report.succeeded or report.echo_differs:
                        mode = "看图" if image else "文字"
                        label = self.rows[target.role][2 if image else 1]
                        problems[target.role].append(f"{mode} · {label.toolTip()}")
                else:
                    reason = ("缺密钥" if version is None else self.results.unchecked_reason(
                        target.profile, version, slot=target.slot, image=image))
                    self.display(target.role, image, None, reason=reason)
        for role, notes in problems.items():
            note = self.notes[role]
            note.setText("\n".join(notes))
            note.setVisible(bool(notes))
        self._fit(self.width())
        for row in self.rows.values():
            for label in row:
                label.setVisible(label in visible)
        self._sync_height()

    def display(self, role, image, report, checked="", *, reason="未测"):
        label = self.rows[role][2 if image else 1]
        mode = "看图" if image else "文字"
        if report is None:
            text, state = reason, "" if reason == "未测" else "warning"
            tip = {"缺密钥": "请先保存密钥。", "未测": "尚未自测。"}.get(reason, f"{reason}，请重新自测。")
        elif report.echo_differs:
            text = "回显不同"
            state = "warning" if report.succeeded else "danger"
            tip = "接口通，返回模型不同。请核对服务商映射。"
        elif report.succeeded:
            text, state, tip = "可用", "success", "自测通过。"
        else:
            text, state = "未通过", "danger"
            tip = _PROBE_ERRORS.get(report.error_code, "请核对模型权限和网络后重试。")
        if report and (speed := probe_speed_status(report)):
            tip += f" {speed}"
        label.setText(f"{mode}{text}")
        label.setAccessibleName(f"{role}{mode}{text}，{tip}")
        label.setToolTip(f"{checked} {tip}".strip())
        refresh_widget_property(label, "state", state)

    def prepare(self, settings, image, automatic):
        targets = saved_targets(settings, image)
        batch = []
        for target in targets[:1] if automatic else targets:
            store = target.store(self.paths)
            batch.append((target, store, store.credential_version()))
        return batch

    def complete(self, settings, batch, reports, image):
        checked = datetime.now().strftime("%m-%d %H:%M:%S")
        for (target, store, version), result in zip(batch, reports, strict=True):
            if version is not None and version == store.credential_version():
                self.results.record(target.profile, version, checked, result, slot=target.slot, image=image)
        self.refresh(settings)
