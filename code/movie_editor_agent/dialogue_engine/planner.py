## 	自动规划完整对白剧情
"""根据剧情顺序编排跨电影对白，返回剪辑计划。"""
import math
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from typing import NamedTuple

from .bridge import _follow_up, _key, find_bridges
from .retrieval import (
    INDEX_DIR,
    Candidate,
    DialogueIndex,
    DialogueLine,
    build_index,
    _plain,
    needs_timing_check,
    recall_next,
)
from .timing import (
    DIALOGUE_CLIP_RANGE,
    MAX_DIALOGUE_CLIP_SEC,
    dialogue_cut_bounds,
    within_dialogue_duration,
)


@dataclass(frozen=True)
class PlanConfig:
    beats: tuple[str, ...] = ("身份", "来意", "接龙", "反转")
    min_sec: float = 10.0
    max_sec: float = 14.0
    min_lines: int = 5
    max_lines: int = 48
    movies: tuple[str, ...] = ()
    keywords: tuple[str, ...] = ()
    start_uid: str | None = None
    end_uid: str | None = None
    width: int = 48
    playful: bool = True
    allow_review: bool = False
    verified_uids: tuple[str, ...] = ()
    pad_before: float = 0.12
    pad_after: float = 0.18


@dataclass(frozen=True)
class DialoguePlan:
    steps: tuple[Candidate, ...]
    expected_sec: float
    cut_sec: float
    score: float

    @property
    def items(self) -> list[dict[str, str]]:
        return [
            {
                **c.line.item(),
                "reply_to": c.reasons[0],
            }
            for c in self.steps
        ]


class NoDialoguePlan(ValueError):
    """本次搜索未找到满足约束的对白。"""


class _State(NamedTuple):
    path: tuple[Candidate, ...]
    elapsed: float
    cut: float
    stage: int
    value: float


def _usable(line: DialogueLine, cfg: PlanConfig) -> bool:
    text = line.text.strip()
    duration = round(line.end_sec - line.start_sec, 2)
    return (
        bool(_key(line))
        and line.tag.completeness == "完整"
        and (cfg.allow_review or not line.tag.review_reasons)
        and (not cfg.movies or line.movie_name in cfg.movies)
        and text[-1] not in "，,、：:"
        and math.isfinite(line.start_sec)
        and math.isfinite(line.end_sec)
        and 0 <= line.start_sec < line.end_sec
        and round(line.start_sec, 2) < round(line.end_sec, 2)
        and duration <= MAX_DIALOGUE_CLIP_SEC
        and (not needs_timing_check(text, duration) or line.uid in cfg.verified_uids)
    )


def _timings(lines: list[DialogueLine], cfg: PlanConfig):
    uri = (INDEX_DIR / "movie_lines.sqlite").as_uri() + "?mode=ro"
    sql = """
        SELECT line_uid, gap_before_sec, gap_after_sec
        FROM movie_lines
    """

    with closing(sqlite3.connect(uri, uri=True)) as db:
        gaps = {uid: (b, a) for uid, b, a in db.execute(sql)}

    seconds, cuts = {}, {}

    for line in lines:
        uid = line.uid
        if uid not in gaps:
            raise ValueError(f"原始台词库缺少 {uid}")

        before, after = gaps[uid][0], gaps[line.last_uid][1]
        start, end = round(line.start_sec, 2), round(line.end_sec, 2)
        est_start, est_end = dialogue_cut_bounds(start, end, cfg.pad_before, cfg.pad_after)
        cut_start, cut_end = dialogue_cut_bounds(
            start, end, cfg.pad_before, cfg.pad_after, before, after,
        )
        cut_duration = round(cut_end - cut_start, 3)
        if within_dialogue_duration(cut_duration):
            seconds[uid] = round(est_end - est_start, 3)
            cuts[uid] = cut_duration

    return seconds, cuts


def _events(c: Candidate) -> set[str]:
    events = set()

    for reason in c.reasons:
        if reason.startswith("问答·"):
            events.add(reason.removeprefix("问答·"))

        if reason == "推测来意":
            events.add("来意")

        if reason.startswith("接龙「"):
            events.add("接龙")

        if reason in {
            "反问→认同",
            "反向命令",
            "否认→承认",
            "威胁→不在乎",
            "夸奖→嘲讽",
            "正经提问→荒诞回答",
        }:
            events.add("反转")

    if set(c.line.tag.acts) & {"拒绝", "威胁", "挑衅", "反击", "命令"}:
        events.add("冲突")

    return events


def plan_dialogue(
    index: DialogueIndex,
    cfg: PlanConfig = PlanConfig(),
) -> DialoguePlan:
    allowed = {
        "身份",
        "来意",
        "去向",
        "原因",
        "找谁",
        "冲突",
        "接龙",
        "反转",
    }

    if set(cfg.beats) - allowed or ("反转" in cfg.beats and not cfg.playful):
        raise ValueError("剧情节拍无效或与反转开关冲突")

    if not (0 <= cfg.min_sec <= cfg.max_sec and 2 <= cfg.min_lines <= cfg.max_lines):
        raise ValueError("时长或句数范围无效")

    if cfg.start_uid is not None and cfg.start_uid == cfg.end_uid:
        raise ValueError("起点和终点不能重复")

    if cfg.width < 1 or not all(0 <= p <= 0.5 for p in (cfg.pad_before, cfg.pad_after)):
        raise ValueError("搜索宽度或缓冲秒数无效")
    lines = [line for line in index.by_uid.values() if _usable(line, cfg)]
    seconds, cuts = _timings(lines, cfg)
    lines = [line for line in lines if line.uid in cuts]

    pool = build_index(lines, use_vectors=False)
    pool.vectors = index.vectors
    bank = pool.by_uid

    for uid in (cfg.start_uid, cfg.end_uid):
        if uid is not None and uid not in bank:
            raise ValueError(f"指定台词不可用 {uid}，请检查台词完整性及单段 {DIALOGUE_CLIP_RANGE} 的限制")

    if len({line.movie_name for line in lines}) < 2:
        raise ValueError(f"至少需要两部有可用台词的电影，单段时长需在 {DIALOGUE_CLIP_RANGE} 内")

    keys = {line.uid: line.keys for line in lines}

    questions = [
        line
        for line in lines
        if line.tag.question_mode == "真实询问"
        and set(line.tag.asks) & {"身份", "来意", "去向", "原因"}
        and line.tag.completeness == "完整"
        and not line.tag.review_reasons
    ]

    @cache
    def choices(uid):
        a = bank[uid]

        hits = recall_next(
            pool,
            uid,
            top_k=cfg.width,
            max_per_movie=6,
            playful=cfg.playful,
        )

        by_uid = {c.line.uid: c for c in hits}

        for b in questions:
            if b.movie_name == a.movie_name:
                continue

            extra = _follow_up(a, b)

            if extra and (b.uid not in by_uid or extra.score > by_uid[b.uid].score):
                by_uid[b.uid] = extra

        return tuple(by_uid.values())

    @cache
    def endings(uid):
        if not cfg.end_uid:
            return ()

        bridges = find_bridges(
            pool,
            uid,
            cfg.end_uid,
            min_middle=0,
            max_middle=2,
            top_k=5,
            beam_width=12,
            playful=cfg.playful,
        )

        return tuple(b.steps for b in bridges)

    def preference(line):
        return 1.5 if any(w in line.text for w in cfg.keywords if w) else 0.0

    last_room = 3 * max(seconds.values())
    first = cfg.beats[0] if cfg.beats else None
    body = cfg.beats[:-1]
    final = cfg.beats[-1] if cfg.beats else None

    def opening(line):
        active = bool(set(line.tag.acts) & {"提问", "挑衅", "命令"})
        text = _plain(line.text)
        return (
            first not in line.tag.asks,
            -preference(line),
            first == "身份" and not text.startswith(("你是谁", "您是谁", "你到底是", "你究竟是", "你叫什么", "你是什么人")),
            not active,
            line.tag.question_mode != "真实询问",
            not 5 <= len(text) <= 16,
            not line.text.endswith(("？", "?", "！", "!")),
            -max((pool.weights[w] for w in pool.words.get(line.uid, ())), default=0),
            line.uid,
        )

    starts = (
        [bank[cfg.start_uid]]
        if cfg.start_uid
        else sorted(
            (
                line
                for line in lines
                if line.tag.completeness == "完整" and not line.tag.review_reasons
            ),
            key=opening,
        )
    )

    target = (cfg.min_sec + cfg.max_sec) / 2

    def priority(state):
        # 节拍由下一句回答触发。为已提出目标问题的路径留出一轮回答机会。
        # 此分数只用于保留搜索分支，最终仍按真实接点和实际时长选胜者。
        needed = cfg.beats[state.stage] if state.stage < len(cfg.beats) else None
        last = state.path[-1].line
        asking = needed in last.tag.asks and last.tag.question_mode == "真实询问"
        return state.value + 5 * state.stage + (6 if asking else 0)

    frontier = [
        _State(
            (Candidate(line, 0, ("开场",)),),
            seconds[line.uid],
            cuts[line.uid],
            0,
            preference(line),
        )
        for line in starts
        if line.uid != cfg.end_uid and seconds[line.uid] < cfg.max_sec
    ][: cfg.width]
    best = None

    for _ in range(cfg.max_lines - 1):
        expanded = []

        for path, elapsed, cut, stage, value in frontier:
            tail = path[-1].line.uid
            used = {k for c in path for k in keys[c.line.uid]}
            movies = Counter(c.line.movie_name for c in path)
            recent = Counter(c.reasons[0].split("」")[0] for c in path[-10:])
            texts = {_plain(c.line.text) for c in path}
            recent_words = Counter(w for c in path[-16:] for w in pool.words.get(c.line.uid, ()))
            all_chain_words = Counter(
                c.reasons[0].split("「", 1)[1].split("」", 1)[0]
                for c in path
                if c.reasons[0].startswith("接龙「") and "」" in c.reasons[0]
            )
            running_chain = sum(c.reasons[0].startswith(("接龙", "动作呼应", "句式呼应")) for c in path[-3:])

            moves = [(c,) for c in choices(tail)]

            if cfg.end_uid and round(elapsed + last_room, 2) >= cfg.min_sec:
                moves.extend(endings(tail))

            for move in moves:
                size = len(path) + len(move)

                if size > cfg.max_lines:
                    continue

                new_keys = {k for c in move for k in keys[c.line.uid]}

                if used & new_keys or len(new_keys) < sum(len(keys[c.line.uid]) for c in move):
                    continue

                total, cut_time = elapsed, cut
                score, pos = value, stage
                counts = movies.copy()
                prev = path[-1]
                ready = False
                for c in move:
                    total += seconds[c.line.uid]
                    cut_time += cuts[c.line.uid]

                    events = _events(c)

                    ready = pos == len(body) and (final is None or final in events)

                    if pos < len(body) and body[pos] in events:
                        pos += 1
                        score += 4

                    movie = c.line.movie_name

                    score += c.score + preference(c.line)
                    score += 0.7 if not counts[movie] else -0.3 * counts[movie]

                    counts[movie] += 1

                    repeat = recent[c.reasons[0].split("」")[0]]
                    score -= 2.8 * repeat
                    if _plain(c.line.text) in texts:
                        score -= 5
                    # 同一词的问、答、翻转可连用三句，继续循环或在整剧中二次复用同一接龙词时强力降权。
                    uses = max((recent_words[w] for w in pool.words.get(c.line.uid, ())), default=0)
                    if uses >= 3 and "反转" not in events:
                        score -= 3 * (uses - 2)
                    if c.reasons[0].startswith("接龙「") and "」" in c.reasons[0]:
                        cw = c.reasons[0].split("「", 1)[1].split("」", 1)[0]
                        if all_chain_words[cw] >= 1:
                            score -= 3.5 * all_chain_words[cw]
                    if "接龙" in events and "接龙" in _events(prev) and repeat:
                        score -= 1.5
                    if c.reasons[0] in {"认同→评价", "评价→认同"} and not pool.words.get(c.line.uid):
                        score -= 2.2
                    if c.reasons[0].startswith(("接龙", "动作呼应", "句式呼应")):
                        score -= (0, 0, 1.25, 3.6)[running_chain]
                    if c.reasons[0].startswith(("短回应", "结果评价", "问答", "否认→承认", "威胁→不在乎", "夸奖→嘲讽", "正经提问→荒诞回答")):
                        score += 1

                    if "连续提问" in c.reasons and set(prev.line.tag.asks) & set(
                        c.line.tag.asks
                    ):
                        score -= 3

                    if "反转" in events and cut_time < cfg.min_sec:
                        score -= 2

                    prev = c
                duration = round(total, 2)
                estimate = round(cut_time, 3)

                if max(duration, estimate) > cfg.max_sec:
                    continue

                seq = path + move

                arrived = not cfg.end_uid or seq[-1].line.uid == cfg.end_uid

                enough = (
                    size >= cfg.min_lines and min(duration, estimate) >= cfg.min_sec
                )

                if arrived and ready and enough:
                    quality = score / (size - 1) - 0.25 * abs(cut_time - target)

                    if best is None or quality > best.score:
                        best = DialoguePlan(
                            seq,
                            duration,
                            estimate,
                            quality,
                        )

                if size < cfg.max_lines and seq[-1].line.uid != cfg.end_uid:
                    expanded.append(_State(seq, total, cut_time, pos, score))
        frontier = []
        tails = Counter()

        for state in sorted(expanded, key=priority, reverse=True):
            uid = state.path[-1].line.uid

            if tails[uid] < 2:
                frontier.append(state)
                tails[uid] += 1

            if len(frontier) >= cfg.width:
                break

        if not frontier:
            break

    if best is None:
        hint = "当前搜索范围内没有满足节拍、时长和句数的方案"
        if len(cfg.beats) > 4:
            hint += "（传入的 beats 过多会严格要求按顺序全部命中，请精简至 2~4 个或传空列表 [] 重试）"
        raise NoDialoguePlan(hint)

    return best
