"""Local two-route sound meter with an explicit optional cloud sample."""
from __future__ import annotations

from datetime import datetime

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QGridLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from ..application.audio_probe import SAMPLE_SECONDS
from ..session.speaker_transcripts import TranscriptSpeaker
from .settings_controls import settings_note
from .theme import refresh_widget_property


class AudioProbePanel(QWidget):
    cloud_requested = Signal(str)
    stop_requested = Signal()

    def __init__(self, parent, *, terms=(), initial_speaker=None):
        super().__init__(parent)
        self._rows = {}
        self._available = set()
        self._testing = False
        self._initial_speaker = initial_speaker
        body = QVBoxLayout(self)
        body.setContentsMargins(0, 0, 0, 0)
        body.addWidget(settings_note(
            "试音使用已保存的设备。查看本机电平不会上传音频。"
            f"选择云试音或从总览自测语音，仅将所选声道接下来的最多 {SAMPLE_SECONDS} 秒音频"
            "发给已配置的云语音服务，可能产生费用。请使用不含个人信息的短句。", self))
        if terms:
            body.addWidget(settings_note("试读参考 · " + "、".join(terms), self))
        grid = QGridLayout()
        grid.setColumnStretch(1, 2)
        for row, (speaker, title) in enumerate(((TranscriptSpeaker.CANDIDATE, "我"),
                                                 (TranscriptSpeaker.INTERVIEWER, "面试官"))):
            name, level, heard = QLabel("打开设备中"), QProgressBar(), QLabel("最近收到声音 —")
            name.setTextFormat(Qt.TextFormat.PlainText)
            name.setWordWrap(True)
            heard.setWordWrap(True)
            level.setRange(0, 100)
            level.setValue(0)
            level.setAccessibleName(title + "音量")
            button = QPushButton("云试音")
            button.setAccessibleName(title + "云试音")
            button.setEnabled(False)
            button.clicked.connect(lambda checked=False, role=speaker.value: self._request(role))
            self._rows[speaker.value] = name, level, heard, button
            grid.addWidget(QLabel(title), 2 * row, 0)
            grid.addWidget(name, 2 * row, 1)
            grid.addWidget(button, 2 * row, 2)
            grid.addWidget(level, 2 * row + 1, 0, 1, 2)
            grid.addWidget(heard, 2 * row + 1, 2)
        body.addLayout(grid)
        self.status = QLabel("正在打开音频设备")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        body.addWidget(self.status)
        close = QPushButton("停止试音")
        close.clicked.connect(self.stop_requested)
        body.addWidget(close, alignment=Qt.AlignmentFlag.AlignRight)

    def _request(self, speaker):
        self._testing = True
        self._update_buttons()
        refresh_widget_property(self.status, "state", "")
        self.status.setText("正在连接云语音服务")
        self.cloud_requested.emit(speaker)

    def _update_buttons(self):
        for speaker, row in self._rows.items():
            row[-1].setEnabled(speaker in self._available and not self._testing)

    def set_error(self, code, *, terminal=False, primary_code=None):
        self._testing = False
        if terminal:
            self._available.clear()
        self._update_buttons()
        if primary_code:
            self.status.setText(f"试音失败（{primary_code}）。清场未确认（{code}）。")
        elif code == "START-ASR-DISABLED":
            self.status.setText("云语音识别已关闭，本地试音仍可用。请在「云服务与模型」启用并保存。")
        elif code == "START-CONSENT-REQUIRED":
            self.status.setText("请关闭试音，在「设置 → 云服务与模型 → 使用授权」确认用途后再试。")
        elif code == "ASR-AUDIO-PROBE-EMPTY":
            self.status.setText("试音窗口内未收到可用音频。请在提示开始采集后再说话或播放语音。")
        else:
            self.status.setText(f"试音失败（{code}）")
        refresh_widget_property(self.status, "state", "danger")

    def apply_event(self, event):
        kind = event["kind"]
        if kind in {"audio_probe_ready", "audio_probe_levels"}:
            self._available = {lane["speaker"] for lane in event["lanes"] if not lane["error"]}
            for speaker, (name, level, heard, _button) in self._rows.items():
                lane = next((item for item in event["lanes"] if item["speaker"] == speaker), None)
                if lane is None:
                    name.setText("当前关闭本人收音")
                    level.setValue(0)
                    heard.setText("已关闭")
                    continue
                name.setText((f"设备不可用（{lane['error']}）" if not lane["name"] else
                              f"{lane['name']}（设备不可用）") if lane["error"] else lane["name"])
                level.setValue(0 if lane["error"] else lane["level"])
                timestamp = (datetime.fromisoformat(lane["last_signal"]).astimezone().strftime("%H:%M:%S")
                             if lane["last_signal"] else "—")
                if lane["error"]:
                    heard.setText("设备失联")
                elif timestamp == "—":
                    heard.setText("尚未检测到声音")
                else:
                    heard.setText("最近收到声音 " + timestamp)
            if kind == "audio_probe_ready":
                selected, self._initial_speaker = self._initial_speaker, None
                if selected in self._available:
                    self._request(selected)
                elif selected:
                    self.status.setText("所选设备无法采音，请核对音频设置后再试。")
                else:
                    self.status.setText("正在查看本机电平")
            self._update_buttons()
        elif kind == "audio_probe_cloud":
            status = event.get("status")
            role = "我" if event.get("speaker") == TranscriptSpeaker.CANDIDATE else "面试官"
            if status == "capturing":
                action = ("请现在对麦克风说一句话" if event.get("speaker") == TranscriptSpeaker.CANDIDATE
                          else "请现在用选定的电脑播放设备播放一段语音")
                self.status.setText(f"{role}正在采集云试音。{action}。")
            elif status == "recognizing":
                self.status.setText(f"{role}已发送试音片段，正在等待云转写")
            elif status == "complete":
                self._testing = False
                self._update_buttons()
                text = event.get("text")
                self.status.setText(f"{role}云转写 · {text}" if text else "云端未返回有文字的最终转写")
                refresh_widget_property(self.status, "state", "success" if text else "warning")
            elif status == "failed":
                self.set_error(event.get("code", "AUDIO-PROBE-CLOUD"))
                return
