"""Offline equation layout. Only the checked-in program is evaluated as JavaScript."""
from __future__ import annotations

import re
from functools import lru_cache
from threading import Condition

from PySide6.QtCore import QByteArray, QEventLoop, QObject, QRunnable, QThreadPool, QTimer, Signal
from PySide6.QtQml import QJSEngine
from PySide6.QtSvg import QSvgRenderer

from ..answer.formulas import Formula
from ..answer.math_asset import renderer_bytes

_EXTENDER = re.compile(r'<svg (width="[^"]+" height="[^"]+" [^>]+)><path data-c="[0-9A-F]+" '
                       r'd="([^"]+)" transform="scale\(([^,]+),([^)]+)\)"></path></svg>')


@lru_cache(maxsize=64)
def _glyph_box(path: str):
    data = f'<svg><path id="glyph" d="{path}"/></svg>'
    return QSvgRenderer(QByteArray(data.encode("utf-8"))).boundsOnElement("glyph")


def _stretch(match: re.Match[str]) -> str:
    """Qt SVG skips nested viewports. Fit the repeated stroke to its exact reserved slot."""
    props, path, sx, sy = match.groups()
    attrs = dict(re.findall(r'(\w+)="([^"]+)"', props))
    box = _glyph_box(path)
    if box.isEmpty():
        return ""
    x, y = float(attrs["x"]), float(attrs["y"])
    if float(sx) == 1 and (float(sy) != 1 or attrs["viewBox"].startswith("0 ")):
        scale = (float(attrs["height"]) + 2) / box.height()
        transform = f"translate({x},{y - 1}) scale(1,{scale}) translate(0,{-box.y()})"
    else:
        scale = (float(attrs["width"]) + 2) / box.width()
        transform = f"translate({x - 1},0) scale({scale},1) translate({-box.x()},0)"
    return f'<path d="{path}" transform="{transform}"/>'


class Typesetter:
    """Run on the owning worker thread. Never interpolate an answer into source code."""

    def __init__(self) -> None:
        engine = self.engine = QJSEngine()
        self._timer = QTimer()
        self._timer.setSingleShot(True)
        self._loop = QEventLoop()
        root = engine.globalObject()
        root.setProperty("timer", engine.newQObject(self._timer))
        root.setProperty("loop", engine.newQObject(self._loop))
        root.setProperty("program", engine.toScriptValue(renderer_bytes().decode("utf-8")))
        # Direct QJSValue.call() holds the Python GIL even on a worker. Let Qt invoke
        # the JS slot while QEventLoop.exec() has released it, keeping streaming responsive.
        result = engine.evaluate("""
            var draw, tex, display, output;
            timer.timeout.connect(function() {
                try {
                    if (!draw) {
                        // Initialising in a dynamic function scope loses the first TeX stack
                        // assignment on Qt 6.8. Load only the verified bundle in global scope.
                        draw = (0, eval)(program + "\\n;LocalMath.draw;");
                        program = "";
                    }
                    output = draw(tex, display);
                } catch (error) { output = ""; }
                finally { loop.quit(); }
            });
        """)
        if result.isError():
            raise ValueError("无法加载本地公式排版资源")

    def svg(self, formula: Formula) -> str:
        root = self.engine.globalObject()
        root.setProperty("tex", self.engine.toScriptValue(formula.tex))
        root.setProperty("display", formula.display)
        self._timer.start(0)
        self._loop.exec()
        svg = root.property("output").toString()
        if not svg.startswith("<svg"):
            return ""
        # Only CJK annotations use system text. Digits, variables and operators are vector paths.
        return _EXTENDER.sub(_stretch, svg).replace('font-family="serif"', 'font-family="SimSun"')


class _Sink(QObject):
    ready = Signal(object, str)


class TypesettingQueue:
    """Each view has a single replaceable batch, containing only its currently visible formulas."""

    def __init__(self) -> None:
        self.sink = _Sink()
        self._lock = Condition()
        self._pending: dict[Formula, None] = {}
        self._current: Formula | None = None
        self._running = False
        # ``QThreadPool`` may finish a render after the owning QTextBrowser has
        # been destroyed.  A cleared queue is a closed delivery boundary until
        # the next replacement batch explicitly reopens it.
        self._closed = False
        self._generation = 0

    def replace(self, formulas: list[Formula]) -> None:
        refused = ()
        with self._lock:
            self._closed = False
            self._pending = dict.fromkeys(f for f in formulas if f != self._current)
            if self._pending and not self._running:
                self._running = True
                try:
                    QThreadPool.globalInstance().start(_Batch(self))
                except RuntimeError:
                    # No runnable owns this generation. Finish the pending glyphs
                    # with the same copyable fallback used for an unavailable SVG.
                    self._running = False
                    refused = tuple(self._pending)
                    self._pending.clear()
            self._lock.notify()
        for formula in refused:
            self.sink.ready.emit(formula, "")

    def stop(self) -> None:
        with self._lock:
            self._closed = True
            self._generation += 1
            self._pending.clear()
            self._current = None
            self._lock.notify_all()


class _Batch(QRunnable):
    def __init__(self, queue: TypesettingQueue) -> None:
        super().__init__()
        self.queue = queue

    def run(self) -> None:
        queue = self.queue
        engine = None
        try:
            engine = Typesetter()
        except (OSError, RuntimeError, ValueError):
            # A missing/corrupt resource must still leave an answer readable and copyable.
            pass
        while True:
            with queue._lock:
                queue._current = None
                # Reuse the engine across rapid deltas. Leave the pool free between answers.
                if queue._closed and not queue._pending:
                    queue._running = False
                    return
                if not queue._pending:
                    queue._lock.wait(0.65)
                if (queue._closed and not queue._pending) or not queue._pending:
                    queue._running = False
                    return
                formula = queue._current = next(iter(queue._pending))
                del queue._pending[formula]
                generation = queue._generation
            try:
                svg = engine.svg(formula) if engine else ""
            except (RuntimeError, ValueError, OverflowError, KeyError, ZeroDivisionError):
                # A malformed extender cannot retire the only renderer for this view.
                svg = ""
            with queue._lock:
                if queue._closed:
                    queue._current = None
                    queue._running = False
                    return
                if generation != queue._generation:
                    # stop() and a new request can both run during svg().
                    continue
            queue.sink.ready.emit(formula, svg)
