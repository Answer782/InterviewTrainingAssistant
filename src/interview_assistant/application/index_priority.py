"""Yield other projects' index batches to opening and foreground answers."""

from threading import Event
from time import monotonic, sleep

from ..cpu_availability import available_logical_cpus
from .local_capacity import MIB, windows_memory_sample


class IndexPriority:
    """The desktop publishes activity. Only background encoding threads wait."""

    def __init__(self):
        self._available = Event()
        self._available.set()
        self._pressure_check = 0.0
        self._cooldown = 0.0

    def observe(self, event):
        kind = event.get("kind")
        phase = event.get("phase") if kind == "phase" else None
        if kind == "question" or phase == "preparing":
            self._available.clear()
        elif (kind in ("ready", "answer_result", "fatal")
              or phase in ("stopping", "exiting", "failed", "stopped")
              or (kind == "error" and event.get("code") == "ANSWER-PREPARE")):
            self._available.set()

    def checkpoint(self, cancelled):
        """Called once per real background batch, never per vector or GUI tick."""
        now = monotonic()
        if now >= self._pressure_check:
            self._pressure_check = now + 2
            cores = available_logical_cpus()
            self._cooldown = 0.025 if cores <= 4 else 0.0
            try:
                if windows_memory_sample().available_bytes < 1024 * MIB:
                    self._cooldown = 0.1
            except (AttributeError, OSError):
                pass
        if self._cooldown:
            sleep(self._cooldown)
        while not self._available.wait(0.1):
            if cancelled():
                return False
        return not cancelled()
