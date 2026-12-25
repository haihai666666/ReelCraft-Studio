"""跨电影对白切片的时长限制和缓冲规则。"""

MIN_DIALOGUE_CLIP_SEC = 0.3
MAX_DIALOGUE_CLIP_SEC = 8.5
DIALOGUE_CLIP_RANGE = f"{MIN_DIALOGUE_CLIP_SEC:g}～{MAX_DIALOGUE_CLIP_SEC:g} 秒"
REVIEW_CACHE_VERSION = 4


def within_dialogue_duration(duration: float) -> bool:
    return MIN_DIALOGUE_CLIP_SEC <= duration <= MAX_DIALOGUE_CLIP_SEC


def limit_dialogue_padding(
    start: float,
    end: float,
    cut_start: float,
    cut_end: float,
) -> tuple[float, float]:
    """片段偏长时按比例缩减缓冲，保留完整台词区间。"""
    before = max(0.0, start - cut_start)
    after = max(0.0, cut_end - end)
    if before + after and cut_end - cut_start > MAX_DIALOGUE_CLIP_SEC:
        spare = max(0.0, MAX_DIALOGUE_CLIP_SEC - (end - start))
        scale = min(1.0, spare / (before + after))
        cut_start = start - before * scale
        cut_end = end + after * scale
    return round(cut_start, 3), round(cut_end, 3)


def dialogue_cut_bounds(
    start: float,
    end: float,
    pad_before: float,
    pad_after: float,
    gap_before: float | None = None,
    gap_after: float | None = None,
    *,
    video_end: float = float("inf"),
) -> tuple[float, float]:
    """按相邻台词间隙限制缓冲，计算拟渲染的原片窗口。"""
    def pad(limit, gap):
        if not isinstance(gap, (int, float)) or gap < 0:
            return limit
        return min(limit, gap * 0.65)

    cut_start = max(0.0, start - pad(pad_before, gap_before))
    cut_end = min(video_end, end + pad(pad_after, gap_after))
    return limit_dialogue_padding(start, end, cut_start, cut_end)
