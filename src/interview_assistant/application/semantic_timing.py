"""Synthetic local retrieval timing inputs shared by both semantic models."""

_TIMING_TEXTS = (
    "听清前提后，说明你遇到过什么问题，你如何判断根因，又用哪些办法验证修改有效。",
    "请结合 API、缓存、状态机与重试机制分析故障。区分 0x10、500ms 和接口返回 None。",
)


def timing_questions(size: int, *, quick=False):
    for offset in ((0,) if quick else (0, 11)):
        for source in _TIMING_TEXTS:
            variant = source[offset:] + source[:offset]
            yield (variant * (size // len(variant) + 1))[:size]


async def recommend_timing(sizes, target, first_size, measure, *, wait=None):
    """Use measured nearby steps to approach the target on this backend."""
    low, high = 0, len(sizes) - 1
    ceiling = min(round(target * 1.1, 3), wait) if wait is not None else round(target * 1.1, 3)
    index = min(range(len(sizes)), key=lambda i: abs(sizes[i] - first_size))
    best_size, best_time = None, None
    floor_time = None
    while low <= high:
        size = sizes[index]
        elapsed = await measure(size)
        if elapsed is not None and elapsed <= ceiling:
            if best_time is None or (abs(elapsed - target), elapsed) < (abs(best_time - target), best_time):
                best_size, best_time = size, elapsed
        if best_time == target:
            break
        if elapsed is None or elapsed > min(target, ceiling):
            high = index - 1
            if index == 0:
                floor_time = elapsed
        else:
            low = index + 1
        index = (low + high) // 2
    return (best_size, best_time) if best_size is not None else (None, floor_time)
