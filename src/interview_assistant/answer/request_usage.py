"""Bounded, content-free usage for one worker or the desktop's preflight checks."""

from __future__ import annotations

from contextvars import ContextVar
from threading import Lock

# Official peak CNY per million tokens, in hundredths of a yuan, verified
# 2026-12-12 at https://api-docs.deepseek.com/zh-cn/quick_start/pricing/
# No estimates for third-party gateways, tool fees, ASR or unrecognised models.
_FLASH = (4, 200, 800)
_PRO = (30, 900, 2700)
_PRICES = {"deepseek-flash": _FLASH, "deepseek-v4-flash": _FLASH,
           "deepseek-pro": _PRO, "deepseek-v4-pro": _PRO}
_FIELDS = ("prompt", "completion", "cached", "uncached")
_CATEGORIES = {
    "answer": "text", "image": "image", "redo": "redo", "image_redo": "image_redo",
    "summary": "summary", "spoken_summary": "summary", "web_research": "research",
    "settings_probe": "probe", "probe": "probe", "initialize": "initialize",
}
_MAX = 2**53 - 1
probe_totals: ContextVar[UsageTotals | None] = ContextVar("probe_totals", default=None)
_ROW_FIELDS = {*_FIELDS, "requests", "receipts", "cache_receipts", "price_units", "priced"}
_ROW_KINDS = {*_CATEGORIES.values(), "other"}


def valid_usage_rows(rows):
    return (isinstance(rows, dict) and rows.keys() <= _ROW_KINDS
            and all(isinstance(row, dict) and row.keys() <= _ROW_FIELDS
                    and all(type(value) is int and 0 <= value <= _MAX for value in row.values())
                    and row.get("requests", 0) > 0
                    and row.get("priced", 0) <= row.get("cache_receipts", 0)
                    <= row.get("receipts", 0) <= row["requests"]
                    and (not row.get("priced") or "price_units" in row)
                    for row in rows.values()))


class UsageTotals:
    """Never retain requests, events, identifiers, content, or individual receipts."""

    def __init__(self):
        self._rows = {}
        self._lock = Lock()
        self._estimated = 0

    def start(self, purpose, *, model, official):
        return _Attempt(self, _CATEGORIES.get(purpose, "other"),
                        _PRICES.get(model) if official and isinstance(model, str) else None)

    def _add(self, category, **changes):
        with self._lock:
            row = self._rows.setdefault(category, {})
            for key, delta in changes.items():
                row[key] = min(_MAX, row.get(key, 0) + delta)
            increment = changes.get("price_units", 0)
            if type(increment) is int and increment > 0:
                self._estimated = min(_MAX, self._estimated + increment)

    @property
    def estimated_units(self):
        # One unit = one millionth of a fen.
        with self._lock:
            return self._estimated

    def snapshot(self):
        with self._lock:
            return {key: dict(row) for key, row in self._rows.items()}


def _object(value):
    return value if isinstance(value, dict) else {}


def _first(data, *names):
    for name in names:
        value = data.get(name)
        if type(value) is int and 0 <= value <= 1_000_000_000:
            return value
    return None


class _Attempt:
    """One native attempt. Repeated cumulative SSE events are not billable deltas."""

    def __init__(self, totals, category, price):
        self.totals, self.category, self.price = totals, category, price
        self.sent = self.closed = False
        self.counts = {}

    def dispatch(self):
        if not self.sent and not self.closed:
            self.sent = True
            self.totals._add(self.category, requests=1)

    def observe(self, event):
        if not self.sent or self.closed:
            return
        data = _object(event)
        event = _object(data.get("response")) or _object(data.get("message")) or data
        model = event.get("model")
        if self.price and model is not None and (
                not isinstance(model, str) or _PRICES.get(model) != self.price):
            self.price = None
        usage = (_object(event.get("usage")) or _object(data.get("usage"))
                 or _object(data.get("usageMetadata")))
        if not usage:
            return
        details = _object(usage.get("prompt_tokens_details")) or _object(usage.get("input_tokens_details"))
        prompt = _first(usage, "prompt_tokens", "input_tokens", "promptTokenCount")
        output = _first(usage, "completion_tokens", "output_tokens", "candidatesTokenCount")
        hit = _first(usage, "prompt_cache_hit_tokens", "cachedContentTokenCount")
        if hit is None:
            hit = _first(details, "cached_tokens")
        miss = _first(usage, "prompt_cache_miss_tokens")
        if "cache_read_input_tokens" in usage or "cache_creation_input_tokens" in usage:
            # Anthropic reports cache reads and writes outside input_tokens.
            hit = _first(usage, "cache_read_input_tokens")
            created = _first(usage, "cache_creation_input_tokens")
            if prompt is not None:
                miss = prompt + (created or 0)
                prompt = miss + (hit or 0)
        if "candidatesTokenCount" in usage and output is not None:
            output += _first(usage, "thoughtsTokenCount") or 0
        for key, value in zip(_FIELDS, (prompt, output, hit, miss), strict=True):
            if value is not None:
                self.counts[key] = max(self.counts.get(key, 0), value)

    def finish(self):
        if self.closed or not self.sent:
            return
        self.closed = True
        values = self.counts
        prompt, output, hit, miss = (values.get(key) for key in _FIELDS)
        if prompt is not None:
            if hit is not None and miss is None:
                miss = prompt - hit
            elif hit is None and miss is not None:
                hit = prompt - miss
            if hit is not None and (min(hit, miss) < 0 or hit + miss != prompt):
                values.pop("cached", None)
                values.pop("uncached", None)
                hit = miss = None
                self.price = None
        if hit is not None and miss is not None:
            values.update(cached=hit, uncached=miss, prompt=hit + miss, cache_receipts=1)
        if values:
            values["receipts"] = 1
        if self.price and output is not None and hit is not None and miss is not None:
            values["price_units"] = hit * self.price[0] + miss * self.price[1] + output * self.price[2]
            values["priced"] = 1
        self.totals._add(self.category, **values)
