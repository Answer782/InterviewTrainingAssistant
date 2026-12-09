"""Bounded, immutable screen capture contracts; image bytes stay in memory."""

from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass, field
from typing import Protocol

MAX_PIXELS = 64_000_000
MAX_PNG_BYTES = 32 * 1024 * 1024
PREVIEW_WIDTH = 160
PREVIEW_HEIGHT = 100
MAX_PREVIEW_BYTES = 50 * 1024


class ScreenCaptureError(RuntimeError):
    """A fixed diagnostic code, never native exception text or pixel contents."""


def _identifier(value: str) -> None:
    if not isinstance(value, str) or not value or len(value.encode("utf-8")) > 256:
        raise ValueError("SCREEN-CAPTURE-IDENTITY")


@dataclass(frozen=True)
class CaptureScope:
    project_id: str
    pack_epoch: str
    session_id: str
    question_id: str
    revision: int

    def __post_init__(self) -> None:
        for value in (self.project_id, self.pack_epoch, self.session_id):
            _identifier(value)
        if self.question_id:
            _identifier(self.question_id)
        elif self.question_id != '' or self.revision != 0:
            raise ValueError('SCREEN-CAPTURE-QUESTION-IDENTITY')
        if type(self.revision) is not int or self.revision < 0:
            raise ValueError("SCREEN-CAPTURE-REVISION")


@dataclass(frozen=True)
class CaptureRequest:
    scope: CaptureScope
    request_id: str
    source_id: str
    source_generation: int

    def __post_init__(self) -> None:
        if type(self.scope) is not CaptureScope:
            raise ValueError("SCREEN-CAPTURE-SCOPE")
        _identifier(self.request_id)
        _identifier(self.source_id)
        if type(self.source_generation) is not int or self.source_generation < 1:
            raise ValueError("SCREEN-CAPTURE-GENERATION")


def validate_dimensions(width: int, height: int) -> None:
    if (type(width) is not int or type(height) is not int
            or width < 1 or height < 1 or width * height > MAX_PIXELS):
        raise ScreenCaptureError("SCREEN-CAPTURE-DIMENSIONS")


@dataclass(frozen=True)
class ScreenPreview:
    png_bytes: bytes = field(repr=False)
    uniform: bool

    def __post_init__(self) -> None:
        if type(self.png_bytes) is not bytes or len(self.png_bytes) > MAX_PREVIEW_BYTES:
            raise ScreenCaptureError("SCREEN-CAPTURE-PREVIEW-CAPACITY")


@dataclass(frozen=True)
class NativeFrame:
    display_id: str
    width: int
    height: int
    png_bytes: bytes = field(repr=False)
    preview: ScreenPreview | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _identifier(self.display_id)
        validate_dimensions(self.width, self.height)
        data = self.png_bytes
        if (type(data) is not bytes or not 33 <= len(data) <= MAX_PNG_BYTES
                or data[:8] != b"\x89PNG\r\n\x1a\n"
                or data[8:16] != b"\x00\x00\x00\rIHDR"
                or struct.unpack(">II", data[16:24]) != (self.width, self.height)):
            raise ScreenCaptureError("SCREEN-CAPTURE-PNG")


@dataclass(frozen=True)
class CapturedScreen:
    request: CaptureRequest
    backend_id: str
    frame: NativeFrame = field(repr=False)
    sha256: str
    captured_monotonic_ns: int
    latency_ns: int

    def matches_bytes(self) -> bool:
        return hashlib.sha256(self.frame.png_bytes).hexdigest() == self.sha256


class ScreenCaptureBackend(Protocol):
    backend_id: str

    def capture_primary(self) -> NativeFrame:
        """Capture the entire primary display without resizing or policy changes."""
