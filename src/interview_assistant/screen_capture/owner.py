"""Capacity-one capture ownership; no task, queue, cloud call or file writer."""

from __future__ import annotations

import hashlib
import threading
import time
from collections.abc import Callable

from .contracts import (
    CapturedScreen,
    CaptureRequest,
    NativeFrame,
    ScreenCaptureBackend,
    ScreenCaptureError,
)


class ScreenCaptureOwner:
    """Borrow an authoritative scope/source predicate before and after capture.

    The caller dispatches this synchronous operation on the backend's required
    thread. A native call is not cancellable: its exact owner must finish before
    replacement. Stale completion drops bytes and never publishes a successor.
    """

    def __init__(self, is_current: Callable[[CaptureRequest], bool]) -> None:
        self._is_current = is_current
        self._capture_lock = threading.Lock()
        self._closed = threading.Event()

    def close(self) -> bool:
        """Stop admission; True only once the original native call has returned.

        False retains the original operation. The caller may observe again after
        it finishes; this method never creates a replacement or cancellation
        thread, and a timeout must not be interpreted as native completion.
        """
        self._closed.set()
        if not self._capture_lock.acquire(blocking=False):
            return False
        self._capture_lock.release()
        return True

    def capture(self, request: CaptureRequest, backend: ScreenCaptureBackend) -> CapturedScreen:
        if type(request) is not CaptureRequest:
            raise ScreenCaptureError("SCREEN-CAPTURE-REQUEST")
        if not self._capture_lock.acquire(blocking=False):
            raise ScreenCaptureError("SCREEN-CAPTURE-BUSY")
        try:
            if self._closed.is_set():
                raise ScreenCaptureError("SCREEN-CAPTURE-CLOSED")
            if self._is_current(request) is not True:
                raise ScreenCaptureError("SCREEN-CAPTURE-STALE")
            started = time.monotonic_ns()
            frame = backend.capture_primary()
            finished = time.monotonic_ns()
            if type(frame) is not NativeFrame:
                raise ScreenCaptureError("SCREEN-CAPTURE-FRAME")
            # Native capture can return after session/source replacement. The
            # original authority must reject it before pixels leave this owner.
            if self._closed.is_set():
                raise ScreenCaptureError("SCREEN-CAPTURE-CLOSED")
            if self._is_current(request) is not True:
                raise ScreenCaptureError("SCREEN-CAPTURE-STALE")
            return CapturedScreen(
                request, backend.backend_id, frame,
                hashlib.sha256(frame.png_bytes).hexdigest(), finished, finished - started,
            )
        except ScreenCaptureError:
            raise
        except Exception:
            raise ScreenCaptureError("SCREEN-CAPTURE-FAILED") from None
        finally:
            self._capture_lock.release()
