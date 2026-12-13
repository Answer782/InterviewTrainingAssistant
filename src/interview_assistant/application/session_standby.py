"""Own one local-only worker until a fresh desktop admission takes it over."""

from copy import deepcopy
from dataclasses import fields
from multiprocessing import get_context
from time import sleep
from types import SimpleNamespace

from ..config import LIVE_DISPLAY_SETTINGS, PHONE_READER_FIELDS, AppSettings
from .process_lifecycle import ProcessState, SessionProcessLifecycle

# The desktop applies capture protection and rechecks it at admission. Phone
# reader preferences, unlike desktop presentation, are copied into the child.
_DESKTOP_ONLY = set(LIVE_DISPLAY_SETTINGS).difference(PHONE_READER_FIELDS)
_WORKER_FIELDS = tuple(field.name for field in fields(AppSettings) if field.name not in _DESKTOP_ONLY)

_STEPS = {
    0: "正在启动本地工作进程",
    1: "正在核对项目资料",
    2: "正在加载本地模型和索引",
    3: "正在读取音频设备列表",
}
_FAILURES = {
    -1: "项目资料未能载入，请检查当前项目。",
    -2: "本地模型未就绪，请检查模型和资料索引。",
    -3: "未能读取音频设备，请检查设备设置。",
    -5: "本地准备中断，请重试。",
}


def same_worker_settings(previous: AppSettings | None, current: AppSettings) -> bool:
    """Compare the child's inputs only. Admission still validates the complete saved settings."""
    return previous is not None and all(getattr(previous, key) == getattr(current, key) for key in _WORKER_FIELDS)


class SessionStandby:
    """Keep a waiting process out of the live scene and its watchdog."""

    def __init__(self, spawn, display):
        self._spawn = spawn
        self._display = display
        self._shown = None
        self._life = None
        self._signals = None
        self.settings = None
        self.endpoint = None
        self.failure = ""
        self.automatic = False
        self.refresh = False

    def show(self, state, detail=""):
        if (state, detail) != self._shown:
            self._shown = state, detail
            self._display(state, detail)

    def matches(self, settings, endpoint):
        return self.endpoint is endpoint and same_worker_settings(self.settings, settings)

    def ready(self, settings, endpoint):
        return (self.matches(settings, endpoint) and self._life is not None
                and self._life.state is ProcessState.STARTING and self._signals.stage.value == 4
                and self._life.worker.process.is_alive())

    def invalidate(self):
        """Cancel only an unclaimed child. A claimed child belongs to the live lifecycle."""
        self.settings = self.endpoint = None
        self.failure = ""
        if self._life is not None:
            self._life.end_session()

    def drain(self):
        """Retire the previous Job before admitting any replacement."""
        life = self._life
        if life is None or life.state is ProcessState.STARTING:
            return True
        life.tick()
        if life.worker is not None:
            if life.state is ProcessState.FAILED:
                self.show("failed", "上次本地准备尚未退出，请重试。")
            return False
        self._life = self._signals = None
        return True

    def close(self):
        if self._life is not None:
            self._life.retire_after_observation(sleep)
            return self._life.worker is None
        return True

    def begin(self, settings, endpoint):
        self.settings = deepcopy(settings)
        self.endpoint = endpoint
        self.show("loading", "正在核对当前项目索引")

    def fail(self, detail):
        self.automatic = False
        settings, endpoint = self.settings, self.endpoint
        self.invalidate()
        self.settings, self.endpoint = settings, endpoint
        self.failure = detail
        self.show("failed", detail)

    def advance(self):
        """Called after the app has published the selected project's index."""
        if self._life is None:
            context = get_context("spawn")
            signals = self._signals = SimpleNamespace(
                stage=context.RawValue("i", 0), start=context.RawValue("b", 0),
                clicked_at=context.RawValue("d", 0.0),
                muted=context.RawValue("b", 0), phone=context.RawValue("b", 0),
            )
            self._life = SessionProcessLifecycle(lambda: self._spawn(self.settings, signals))
            if not self._life.start():
                self.fail(_FAILURES[-5])
                return
        stage = self._signals.stage.value
        if stage == -4:
            self.refresh = True
            self.invalidate()
            self.show("loading", "项目资料已变更，正在重新准备")
        elif stage < 0 or not self._life.worker.process.is_alive():
            self.fail(_FAILURES.get(stage, _FAILURES[-5]))
        elif stage == 4:
            self.show("ready")
        else:
            self.show("loading", _STEPS.get(stage, _STEPS[0]))

    def take(self, settings, endpoint, *, muted, phone):
        if not self.ready(settings, endpoint):
            raise RuntimeError("local_preparation_changed")
        owner = self._life.worker
        signals = self._signals
        signals.muted.value = bool(muted)
        signals.phone.value = bool(phone)
        owner.standby = signals
        # Transfer the exact ProcessOwner including the Job and failure slots.
        # Only the live lifecycle may signal STOP from this point onward.
        self._life = self._signals = None
        self.settings = self.endpoint = None
        self.automatic = False
        return owner
