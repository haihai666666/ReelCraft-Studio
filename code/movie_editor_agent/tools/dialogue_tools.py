"""跨电影对白工具，负责素材查询、候选召回、桥接搜索和自动编排。"""

import json
import math
import sqlite3
import uuid
from collections import OrderedDict
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
from statistics import median
from threading import Lock
from typing import Literal

from langchain_core.tools import tool

from ..dialogue_engine.bridge import find_bridges
from ..dialogue_engine.planner import NoDialoguePlan, PlanConfig, _usable, plan_dialogue
from ..dialogue_engine.retrieval import (
    DialogueIndex,
    INDEX_DIR,
    _plain,
    build_index,
    line_key,
    load_annotated_lines,
    load_sample_lines,
    recall_next,
)
from ..dialogue_engine.storage import DB_PATH, AnnotationConfig


Source = Literal["sample", "formal"]
PlanningSource = Literal["auto", "sample", "formal"]

PROFILE = AnnotationConfig(
    model="deepseek-ai/DeepSeek-V3",
)

_DRAFT_LOCK = Lock()
_DRAFTS: OrderedDict[str, dict] = OrderedDict()
_MAX_DRAFTS = 64


def store_dialogue_draft(payload: dict) -> str:
    """缓存自动编排草稿，供 save_mashup_plan 通过 draft_id 直接落盘，避免 LLM 手抄几十条 JSON。"""
    draft_id = f"draft_{uuid.uuid4().hex[:8]}"
    with _DRAFT_LOCK:
        _DRAFTS[draft_id] = payload
        while len(_DRAFTS) > _MAX_DRAFTS:
            _DRAFTS.popitem(last=False)
    return draft_id


def get_dialogue_draft(draft_id: str) -> dict | None:
    """读取缓存的自动编排草稿。"""
    with _DRAFT_LOCK:
        data = _DRAFTS.get((draft_id or "").strip())
        return dict(data) if data is not None else None


def _rejected_cut_uids() -> frozenset[str]:
    """懒加载已持久化的原音轨复核失败 UID（不触发 faster-whisper 权重加载）。"""
    cache_path = INDEX_DIR / "cut_review_cache.sqlite"
    if not cache_path.exists():
        return frozenset()
    try:
        uri = cache_path.as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as db:
            rows = db.execute(
                """
                SELECT DISTINCT line_uid
                FROM cut_review_cache
                WHERE cache_version = 1 AND status = 'needs_review'
                  AND line_uid != '' AND line_uid NOT LIKE '%..%'
                """
            ).fetchall()
            return frozenset(r[0] for r in rows)
    except sqlite3.Error:
        return frozenset()


def _stamp(source):
    """获取当前数据文件的修改时间，用于判断缓存是否失效。"""
    db = INDEX_DIR / "movie_lines.sqlite"
    tags = INDEX_DIR / "bench_33d" / "tags_192.csv" if source == "sample" else DB_PATH
    files = [db, tags, INDEX_DIR / "embeddings.npz"]
    files += [f.with_name(f.name + "-wal") for f in (db, tags) if f.suffix == ".sqlite"]
    return tuple(f.stat().st_mtime_ns if f.exists() else None for f in files)


@lru_cache(maxsize=2)
def _load(source, stamp):
    """读取已标注台词并缓存对白索引。"""
    if source == "sample":
        lines = load_sample_lines()
    else:
        lines = load_annotated_lines(PROFILE) if DB_PATH.exists() else []

    return build_index(lines, use_vectors=bool(lines))


def _run(source: PlanningSource, cfg, action, exclude_uids=None, keep_uids=()):
    """统一处理索引获取、素材筛选、去重和工具异常。"""
    selected: Source = "formal" if source == "auto" else source
    fallback_reason = None
    try:
        rejected_uids = _rejected_cut_uids() - set(keep_uids or ())
        base = _load(selected, _stamp(selected))
        if source == "auto":
            formal_movies = {
                line.movie_name
                for line in base.by_uid.values()
                if _usable(line, cfg) and line.uid not in rejected_uids
            }
            if len(formal_movies) < 2:
                fallback_reason = "当前范围内正式库没有至少两部电影的可用标注，已改用实验样本"
                selected = "sample"
                base = _load(selected, _stamp(selected))
        bank = base.by_uid
        if not bank:
            raise ValueError("当前数据源没有匹配标注，请检查模型、版本和标注进度")

        if set(cfg.verified_uids) - bank.keys():
            raise ValueError("verified_uids 包含当前数据源中不存在的 UID")

        unknown = set(cfg.movies) - {line.movie_name for line in bank.values()}

        if unknown:
            raise ValueError(f"当前数据源没有这些影片 {sorted(unknown)}")

        blocked = set()

        for uid in exclude_uids or ():
            line = bank[uid]
            blocked.add(line_key(line.movie_name, line.text))

        lines = [
            line
            for line in bank.values()
            if _usable(line, cfg)
            and line.uid not in rejected_uids
            and line_key(line.movie_name, line.text) not in blocked
        ]

        pool = build_index(lines, use_vectors=False)
        pool.vectors = base.vectors

        data = action(pool, selected)

        result = dict(
            ok=True,
            loaded=len(bank),
            available=len(lines),
            **data,
        )

    except KeyError as exc:
        result = dict(
            ok=False,
            error=f"当前数据源缺少该 UID 或台词不可用 {exc}",
        )

    except (ValueError, OSError, sqlite3.Error) as exc:
        result = dict(
            ok=False,
            error=str(exc),
        )

    if fallback_reason is not None:
        result["fallback_reason"] = fallback_reason
    return json.dumps(dict(source=selected, **result), ensure_ascii=False)


def _row(line):
    """生成适合 Agent 阅读的精简台词信息。"""
    return {
        "line_uid": line.uid,
        "movie": line.movie_name,
        "text": line.text,
    }


def validate_dialogue_rows(
    source: Source,
    expanded_ranges: list[tuple[int, list[str], str]],
    row_map: dict[str, tuple],
    verified: set[str],
) -> list[str]:
    """保存前核对所有台词的来源与原文，并重新检查单句的完整性与历史音轨复核状态。"""
    bank = _load(source, _stamp(source)).by_uid
    if not bank:
        raise ValueError("当前数据源没有匹配标注，请检查模型、版本和标注进度")
    cfg = PlanConfig(verified_uids=tuple(verified))
    rejected = _rejected_cut_uids()
    errors = []

    for idx, uids, _ in expanded_ranges:
        if len(uids) == 1 and uids[0] in rejected:
            errors.append(
                f"第 {idx + 1} 段 {uids[0]} 已在原片音轨复核中判定为不可靠对齐，禁止继续使用，请更换其他台词"
            )
            continue
        for uid in uids:
            line = bank.get(uid)
            if line is None:
                errors.append(f"第 {idx + 1} 段 {uid} 不在当前标注库中")
            elif line.text != row_map[uid][3]:
                errors.append(f"第 {idx + 1} 段 {uid} 原文已变化")
            # 相邻分句可合成完整表达，由保存工具检查合并后的文本和切点。
            elif len(uids) == 1 and not _usable(line, cfg):
                errors.append(f"第 {idx + 1} 段 {uid} 不在当前可用对白中")

    return errors


def _boundary_review(plan):
    """列出前后间隙过小或缺少间隙记录的台词。"""
    uri = (INDEX_DIR / "movie_lines.sqlite").as_uri() + "?mode=ro"

    sql = """
        SELECT gap_before_sec, gap_after_sec
        FROM movie_lines
        WHERE line_uid = ?
    """

    result = []

    with closing(sqlite3.connect(uri, uri=True)) as db:
        for candidate in plan.steps:
            line = candidate.line
            row = db.execute(sql, (line.uid,)).fetchone()

            if row is None:
                raise ValueError(f"原库缺少 {line.uid}")

            if any(g is None or g < 0.04 for g in row):
                result.append(
                    {
                        "line_uid": line.uid,
                        "start_sec": line.start_sec,
                        "end_sec": line.end_sec,
                        "gaps": row,
                    }
                )

    return result


@tool
def find_dialogue_lines(
    keyword: str,
    source: Source = "sample",
    movies: list[str] | None = None,
    top_k: int = 8,
) -> str:
    """在当前标注库按台词原文片段查找可用 UID。

    sample 使用实验样本，formal 使用正式标注缓存。
    keyword 填写希望查找的真实台词文字或关键词。
    movies 可指定允许使用的电影名称。
    """

    def search(pool, _source):
        word = _plain(keyword)

        if not word or not 1 <= top_k <= 20:
            raise ValueError("请提供有效原文和 1 到 20 的 top_k")

        hits = [line for line in pool.by_uid.values() if word in _plain(line.text)]

        hits.sort(key=lambda line: (len(_plain(line.text)), line.uid))

        return {
            "hits": [_row(line) for line in hits[:top_k]],
        }

    cfg = PlanConfig(movies=tuple(movies or ()))

    return _run(source, cfg, search)


@tool
def search_dialogue_replies(
    source_uid: str,
    source: Source = "sample",
    used_uids: list[str] | None = None,
    movies: list[str] | None = None,
    top_k: int = 5,
    playful: bool = True,
) -> str:
    """给定上一句台词的 UID，召回其他电影中能够接话的候选台词。

    返回候选原文、电影、UID、分数和接话理由。
    used_uids 填写当前作品已经使用的台词。
    playful 为 True 时允许反问认同和反向命令等趣味衔接。
    """

    def search(pool, _source):
        if not 1 <= top_k <= 20:
            raise ValueError("top_k 应在 1 到 20 之间")

        hits = recall_next(
            pool,
            source_uid,
            top_k=top_k,
            playful=playful,
        )

        return {
            "hits": [
                dict(
                    _row(c.line),
                    score=c.score,
                    reasons=c.reasons,
                )
                for c in hits
            ],
        }

    excluded = set(used_uids or ()) - {source_uid}
    cfg = PlanConfig(movies=tuple(movies or ()))

    return _run(source, cfg, search, excluded, keep_uids=(source_uid,))


@tool
def search_dialogue_bridges(
    start_uid: str,
    end_uid: str,
    source: Source = "sample",
    used_uids: list[str] | None = None,
    movies: list[str] | None = None,
    min_middle: int = 1,
    max_middle: int = 3,
    top_k: int = 3,
    playful: bool = True,
) -> str:
    """在两条已经确定的台词之间寻找跨电影过渡台词。

    start_uid 和 end_uid 为前后两句真实 UID。
    used_uids 为当前作品已经使用的台词。
    返回的 middle 仅包含需要插入的中间台词。
    end_reason 表示最后一条中间台词如何接到终点。
    """

    def search(pool, _source):
        if not 1 <= top_k <= 10 or not 0 <= min_middle <= max_middle <= 6:
            raise ValueError("top_k 取 1 到 10，中间句数取 0 到 6")

        paths = find_bridges(
            pool,
            start_uid,
            end_uid,
            min_middle=min_middle,
            max_middle=max_middle,
            top_k=top_k,
            playful=playful,
        )

        return {
            "bridges": [
                {
                    "score": bridge.score,
                    "middle": [
                        dict(
                            _row(c.line),
                            reply_to=c.reasons[0],
                        )
                        for c in bridge.steps[:-1]
                    ],
                    "end_reason": bridge.steps[-1].reasons[0],
                }
                for bridge in paths
            ],
        }

    excluded = set(used_uids or ()) - {start_uid, end_uid}
    cfg = PlanConfig(movies=tuple(movies or ()))

    return _run(source, cfg, search, excluded, keep_uids=(start_uid, end_uid))


def _plan_for_duration(
    pool: DialogueIndex,
    cfg: PlanConfig,
    max_lines: int | None,
    width: int | None,
):
    """按素材时长估算句数，并在原约束内扩大一次搜索范围。"""
    if not (
        math.isfinite(cfg.min_sec)
        and math.isfinite(cfg.max_sec)
        and 0 <= cfg.min_sec <= cfg.max_sec
    ):
        raise ValueError("时长范围无效")

    target = cfg.min_sec + (cfg.max_sec - cfg.min_sec) / 2
    lines = tuple(pool.by_uid.values())
    available = len({line_key(line.movie_name, line.text) for line in lines})
    if max_lines is None:
        if available < cfg.min_lines:
            raise ValueError(f"当前范围只有 {available} 条不重复的可用台词")
        typical_sec = median(line.end_sec - line.start_sec for line in lines)
        # 用台词中位时长估算，并为短回应和剧情节拍留出一些句数。
        estimate = math.ceil(min(available, 1.25 * target / typical_sec + 4))
        initial_lines = max(cfg.min_lines, estimate)
        wider_lines = min(available, math.ceil(initial_lines * 1.5))
    else:
        initial_lines = wider_lines = max_lines

    if width is None:
        initial_width = 48 if target < 30 else 80
        wider_width = 128
    else:
        initial_width = wider_width = width
    initial = replace(cfg, max_lines=initial_lines, width=initial_width)
    wider = replace(cfg, max_lines=wider_lines, width=wider_width)
    try:
        return plan_dialogue(pool, initial)
    except NoDialoguePlan:
        if initial == wider:
            raise
        return plan_dialogue(pool, wider)


@tool
def generate_dialogue_plan(
    source: PlanningSource = "auto",
    beats: list[str] | None = None,
    min_sec: float = 10.0,
    max_sec: float = 14.0,
    min_lines: int = 5,
    max_lines: int | None = None,
    movies: list[str] | None = None,
    keywords: list[str] | None = None,
    start_uid: str | None = None,
    end_uid: str | None = None,
    exclude_uids: list[str] | None = None,
    verified_uids: list[str] | None = None,
    playful: bool = True,
    width: int | None = None,
    pad_before: float = 0.12,
    pad_after: float = 0.18,
) -> str:
    """自动编排一整段跨电影对白，返回剧本预览与 draft_id，暂不保存。

    source 默认 auto，优先用正式标注。当前范围没有足够的可用正式标注时切换到实验样本。
    source 显式指定 sample 或 formal 时只使用对应数据源。返回的 source 是实际使用的数据源。
    beats 可使用身份、来意、去向、原因、找谁、冲突、接龙、反转。建议省略、传空列表 []，或只传 2~4 个核心节拍；切勿一次传满 8 个节拍以免过约束搜空。
    min_sec 和 max_sec 控制目标总时长。
    单个预计切片含安全缓冲须在 0.3～8.5 秒内。
    min_lines 和 max_lines 控制台词数量。仅在用户要求限制句数时设置 max_lines，省略时按时长和素材自动估算。
    movies 限制电影取材范围。
    keywords 仅填电影台词原文里可能实际出现的具体词（如 "女人"、"本事"），切勿填 "搞笑"、"幽默"、"无厘头" 等风格标签。
    start_uid 和 end_uid 可指定真实开场和结尾。
    exclude_uids 用于排除不满意或已经使用的素材。
    verified_uids 仅填写已经核实原片切点的 UID。
    width 控制束搜索宽度，通常省略即可。搜索不到时，工具会自动扩大未指定的搜索参数，保留目标时长和节拍。
    boundary_review 为需要检查切点的台词列表。
    审稿后直接将返回的 draft_id 传给 save_mashup_plan 保存，无需手抄 items（如需微调可附带 replacements 或 remove_uids）。
    """

    default = PlanConfig().beats

    if beats is None:
        beats = default if playful else default[:-1]

    cfg = PlanConfig(
        beats=tuple(beats),
        min_sec=min_sec,
        max_sec=max_sec,
        min_lines=min_lines,
        movies=tuple(movies or ()),
        keywords=tuple(keywords or ()),
        start_uid=start_uid,
        end_uid=end_uid,
        playful=playful,
        pad_before=pad_before,
        pad_after=pad_after,
        verified_uids=tuple(verified_uids or ()),
    )

    def generate(pool, actual_source):
        plan = _plan_for_duration(pool, cfg, max_lines, width)
        save_payload = {
            "items": plan.items,
            "dialogue_source": actual_source,
            "target_min_sec": min_sec,
            "target_max_sec": max_sec,
            "pad_before": pad_before,
            "pad_after": pad_after,
            "verified_uids": [
                c.line.uid for c in plan.steps if c.line.uid in cfg.verified_uids
            ],
        }
        draft_id = store_dialogue_draft(save_payload)

        return {
            "saved": False,
            "draft_id": draft_id,
            "clip_count": len(plan.steps),
            "expected_duration_sec": plan.expected_sec,
            "estimated_cut_sec": plan.cut_sec,
            "preview": [
                {
                    "index": idx + 1,
                    **_row(c.line),
                    "reply_to": c.reasons[0],
                }
                for idx, c in enumerate(plan.steps)
            ],
            "boundary_review": _boundary_review(plan),
            "save_hint": (
                f"确认剧本后直接调用 save_mashup_plan(draft_id='{draft_id}', plan_filename=..., "
                "title=..., output_filename=..., bgm_name=...) 保存，无需手抄 items；"
                "如需局部替换可同时传 replacements 或 remove_uids。"
            ),
        }

    return _run(source, cfg, generate, exclude_uids)
