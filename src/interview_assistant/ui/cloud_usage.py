"""Short live usage feedback and an on-demand breakdown. No cloud calls."""
from __future__ import annotations

_LABELS = {"text": "文字题", "image": "截图题", "redo": "文字重答", "image_redo": "截图重答",
           "summary": "摘要", "research": "联网研究", "probe": "自测", "initialize": "初始化", "other": "其他"}


def _price(row):
    if not row.get("priced"):
        return "费用未知"
    units = row["price_units"]
    cost = "<0.0001" if 0 < units < 10_000 else f"{units / 100_000_000:.4f}"
    partial = "部分" if row["priced"] < row["requests"] else ""
    return f"{partial}估算 {cost} 元"


def _count(row, field):
    return f"{row[field]:,}" if field in row else "未知"


def _line(label, row):
    tokens = f"输入 {_count(row, 'prompt')} · 输出 {_count(row, 'completion')}"
    cache = f"缓存命中 {_count(row, 'cached')} · 未命中 {_count(row, 'uncached')}"
    return f"{label} {row['requests']} 次 · {tokens} · {cache} · {_price(row)}"


def probe_line(rows):
    return _line("本次打开软件以来的自测", rows["probe"]) if "probe" in rows else ""


def usage_text(event, *, detail=False):
    seconds = event["asr_reported_seconds"]
    asr = f"ASR {seconds:g} 秒（服务端已报告）" if seconds is not None else "ASR 时长待服务端报告"
    summary = f"本场模型请求 {event['deepseek_requests']} 次"
    rows = event.get("token_usage", {})
    if rows:
        combined = {key: sum(row.get(key, 0) for row in rows.values())
                    for key in ("requests", "price_units", "priced", "receipts", "cache_receipts")}
        summary += f" · {_price(combined)}（覆盖 {combined['priced']} 次）"
    summary += ("\n" if detail else " · ") + asr
    if event.get("requests_limit_reached") or event.get("asr_limit_reached"):
        summary += " · 已达用量提醒值"
    if event.get("research_confirmation") == "required":
        summary += " · 可选研究已暂停"
    if not detail:
        return summary
    lines = [summary]
    if rows:
        lines.extend(_line(label, rows[key]) for key, label in _LABELS.items() if key in rows)
        lines.append(f"有 Token 回执 {combined['receipts']} 次，缓存明细 {combined['cache_receipts']} 次，"
                     f"可估算 {combined['priced']} 次。无回执的请求仍可能计费。")
    if event.get("asr_started_tasks") and "asr_tasks_with_duration" in event:
        lines.append(f"语音任务已回报时长 {event['asr_tasks_with_duration']}/{event['asr_started_tasks']}，费用未知。")
    return "\n".join(lines)
