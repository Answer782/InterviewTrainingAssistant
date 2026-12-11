"""Synthetic local retrieval timing inputs shared by both semantic models."""

_TIMING_TEXTS = (
    "听清前提后，说明你遇到过什么问题，你如何判断根因，又用哪些办法验证修改有效。",
    "请结合 API、缓存、状态机与重试机制分析故障。区分 0x10、500ms 和接口返回 None。",
)


def timing_questions(size: int):
    for offset in (0, 11):
        for source in _TIMING_TEXTS:
            variant = source[offset:] + source[:offset]
            yield (variant * (size // len(variant) + 1))[:size]
