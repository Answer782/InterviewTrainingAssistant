"""Local interview samples and calibration shared by both semantic models."""

_SCENARIOS = (
    ("你提过一个需要和几个人配合的项目。我想从交付过程谈起。", "你具体承担了哪些工作？后来怎么验证改动有效？"),
    ("A client called the same API twice. 第二次请求延迟明显。", "请比较 cache miss 和限流，并解释为什么 P95 会超过 500 ms？"),
    ("呃，刚才那个，语音一会儿断一会儿又好了，我说的是测试期间。", "你最后怎么定位的，换个设备怎么复现？"),
    ("我补充一点限制，两台设备分别运行 1.2 和 1.3 版本。", "只考虑第二个版本，成本增加多少，数据能支持你的结论吗？"),
)
_DETAILS = (
    "第{n}轮测试里，现场记录的结果和报告里的数据有出入，团队重新核实了采样时间。",
    "在样本 {n} 中，记录值从 {a} 增至 {b}，同时保留了原来的验收标准。",
    "第{n}次沟通时，负责交付的同事补充了一条要求，切换期间操作记录不能丢失。",
    "Case {n} returned HTTP 429 after {a} ms, but the retry succeeded at {b} ms.",
    "现场的说法，嗯，跟我们理解的还有点不同，第{n}组数据是下午重新整理出来的。",
    "第{n}批反馈涉及不同使用习惯，有人需要核对过程，有人只关注最后的结果。",
    "记录 {n} 里的参数是 {a} Hz，另一套环境使用 {b} Hz，两个版本的单位要保持一致。",
)


def timing_questions(size: int, *, quick=False):
    """Keep the question at the end and vary the context even at 6,000 characters."""
    for variant, (intro, question) in enumerate(_SCENARIOS[:1] if quick else _SCENARIOS):
        if size <= len(question):
            yield question[-size:] if size else ""
            continue
        prefix = intro
        n = 1
        while len(prefix) + len(question) < size:
            template = _DETAILS[(n * (variant + 1) + variant) % len(_DETAILS)]
            prefix += template.format(n=n, a=50 + 3 * n, b=110 + 7 * n)
            n += 1
        yield prefix[:size - len(question) - 1] + "。" + question


async def recommend_timing(sizes, target, first_size, measure, *, wait=None, verify=None):
    """Probe nearby sizes quickly, then verify the finalist on mixed questions."""
    if not sizes:
        return None, None
    low, high = 0, len(sizes) - 1
    ceiling = min(round(target * 1.1, 3), wait) if wait is not None else round(target * 1.1, 3)
    first = index = min(range(len(sizes)), key=lambda i: abs(sizes[i] - first_size))
    candidates = {}
    floor_time = None
    desired = min(target, ceiling)
    while low <= high:
        size = sizes[index]
        elapsed = await measure(size)
        if elapsed is not None and elapsed <= ceiling:
            candidates[size] = elapsed
        if elapsed == desired:
            break
        if elapsed is None or elapsed > desired:
            high = index - 1
            if index == 0:
                floor_time = elapsed
        else:
            low = index + 1
        if low <= high and elapsed and index == first:
            # One proportional jump exploits a warm backend's measured throughput.
            # Bisection after that keeps a noisy first measurement bounded.
            predicted = size * desired / elapsed
            index = min(range(low, high + 1), key=lambda i: abs(sizes[i] - predicted))
        else:
            index = (low + high) // 2
    if not candidates and verify is None:
        return None, floor_time
    # A single slow first query after idle must not rule out the smallest step.
    best_size = min(candidates, default=sizes[0], key=lambda size: (abs(candidates[size] - target), size))
    if verify is None:
        return best_size, candidates[best_size]

    best = None
    index = sizes.index(best_size)
    # A cold or cached first probe can point to the wrong step. Confirm only
    # that step and, when it misses the band, its nearest useful neighbour.
    for _ in range(2):
        size = sizes[index]
        elapsed = await verify(size)
        if not index:
            floor_time = elapsed
        if elapsed is not None and elapsed <= ceiling:
            if best is None or abs(elapsed - target) < abs(best[1] - target):
                best = size, elapsed
            if elapsed >= round(desired * 0.9, 3):
                break
            index += 1
        else:
            index -= 1
        if not 0 <= index < len(sizes):
            break
    if best is None and index >= 0:
        # Never declare the whole profile unusable based only on larger sizes.
        floor_time = await verify(sizes[0])
        if floor_time is not None and floor_time <= ceiling:
            return sizes[0], floor_time
    return best or (None, floor_time)
