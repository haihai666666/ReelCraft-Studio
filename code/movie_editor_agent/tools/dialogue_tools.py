"""跨电影对白工具，负责素材查询、候选召回、桥接搜索和自动编排。"""

import json
import math
import sqlite3
import uuid
from collections import OrderedDict
from contextlib import closing
from dataclasses import asdict, replace
from functools import lru_cache
from statistics import median
from threading import Lock
from typing import Literal

from langchain_core.tools import tool

from ..config import WORKSPACE_DIR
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
    merge_vectors,
    recall_next,
)
from ..dialogue_engine.units import resolve_span, review_units
from ..dialogue_engine.timing import REVIEW_CACHE_VERSION
from ..dialogue_engine.review import Script, review_script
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
                WHERE cache_version = ? AND status = 'needs_review'
                  AND line_uid != ''
                """, (REVIEW_CACHE_VERSION,),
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


@lru_cache(maxsize=2)
def _units(source, stamp):
    return review_units(_load(source, stamp).by_uid)


def _plan_used_uids(plan_filename: str) -> set[str]:
    """从已有计划文件读取全部已用台词 UID，避免局部查询重复召回。"""
    cleaned = (plan_filename or "").strip().replace("\\", "/")
    if not cleaned:
        return set()
    for prefix in ("/plans/", "plans/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    path = WORKSPACE_DIR / "plans" / cleaned.split("/")[-1]
    if not path.is_file():
        return set()
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return set()
    clips = doc.get("clips") or doc.get("segments") or []
    return {
        str(c.get("line_uid") or "").strip()
        for c in clips
        if isinstance(c, dict) and c.get("line_uid")
    }


def _head(label):
    return label.split("..", 1)[0]


def _run(source: PlanningSource, cfg, action, exclude_uids=None, keep_uids=(), *, min_movies=2):
    """统一处理索引获取、素材筛选、去重和工具异常。"""
    selected: Source = "formal" if source == "auto" else source
    fallback_reason = None
    try:
        keep = {_head(u) for u in keep_uids}
        rejected_uids = _rejected_cut_uids()
        stamp = _stamp(selected)
        units = _units(selected, stamp)
        def allowed(line):
            anchor = line.uid in keep
            return (_usable(line, replace(cfg, movies=()) if anchor else cfg)
                    and (anchor or line.label not in rejected_uids))
        if source == "auto":
            formal_movies = {
                line.movie_name
                for line in units.lines.values()
                if allowed(line)
            }
            if len(formal_movies) < min_movies:
                fallback_reason = (
                    "当前范围内正式库没有可用标注，已改用实验样本"
                    if min_movies == 1
                    else "当前范围内正式库没有至少两部电影的可用标注，已改用实验样本"
                )
                selected = "sample"
                stamp = _stamp(selected)
                units = _units(selected, stamp)
        base = _load(selected, stamp)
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
            head = _head(uid)
            if head in keep:
                continue
            line = units.lines.get(units.owner.get(head, head)) or bank[head]
            blocked.update(line.keys)

        lines = [
            line
            for line in units.lines.values()
            if allowed(line) and not line.keys & blocked
        ]

        pool = build_index(lines, use_vectors=False)
        merge_vectors(pool, base.vectors)

        data = action(pool, selected)

        result = dict(
            ok=True,
            loaded=len(bank),
            available=len(lines),
            merged=sum(bool(line.parts) for line in lines),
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
        **line.item(),
        "movie": line.movie_name,
        "text": line.text,
    }


def _check_replacement(line, pad_before, pad_after):
    """候选同时执行原声切点定位与实切窗口独立听审预检，避免换入编码后翻车的台词。"""
    from .cut_review import check_segment, hear_window, review_cut
    from .video_tools import _resolve_video_path, _probe_summary
    from ..dialogue_engine.timing import (
        dialogue_cut_bounds,
        limit_dialogue_padding,
        within_dialogue_duration,
    )

    path = _resolve_video_path(line.movie_name)[1]
    duration = _probe_summary(path)["duration_sec"]
    uri = (INDEX_DIR / "movie_lines.sqlite").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        gap, raw = db.execute("SELECT gap_before_sec,raw_asr_text FROM movie_lines WHERE line_uid=?",
                              (line.uid,)).fetchone()
        after = db.execute("SELECT gap_after_sec FROM movie_lines WHERE line_uid=?", (line.last_uid,)).fetchone()[0]
    span = (line.start_sec, line.end_sec)
    proposed = dialogue_cut_bounds(*span, pad_before, pad_after, gap, after, video_end=duration)
    result = review_cut(path, line.text, span, proposed, duration, line_uid=line.label,
                        raw_asr_text="" if line.parts else raw)
    if result.status == "needs_review":
        return False
    cut_s, cut_e = result.start_sec, result.end_sec
    if result.speech_start_sec is not None and result.speech_end_sec is not None:
        cut_s, cut_e = limit_dialogue_padding(
            result.speech_start_sec, result.speech_end_sec, cut_s, cut_e,
        )
    if not within_dialogue_duration(round(cut_e - cut_s, 3)):
        return False
    if result.status == "matched_words":
        heard = hear_window(path, cut_s, cut_e)
        if check_segment(line.text, heard, []):
            return False
    return True


def prepare_dialogue_items(
    source,
    items,
    rules,
    verified,
    previous=None,
    repair_uids=(),
    *,
    prior_labels=None,
):
    """只将当前来源中完整且可用的真实台词交给审稿人，之后仍由保存工具做硬校验。"""
    stamp = _stamp(source)
    units = _units(source, stamp)
    base = _load(source, stamp)
    rejected = _rejected_cut_uids()
    fixes = {_head(u) for u in repair_uids}
    cfg = PlanConfig(**rules["config"], verified_uids=tuple(verified))
    excluded = set()
    for u in rules.get("exclude", ()):
        head = _head(u)
        if head in base.by_uid:
            excluded.update((units.lines.get(units.owner.get(head, head)) or base.by_uid[head]).keys)
    lines = [l for l in units.lines.values() if _usable(l, cfg)
             and l.label not in rejected and not l.keys & excluded]
    bank = {l.uid: l for l in lines}
    ids, seen = [], set()
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("对白条目必须为字典")
        raw = item.get("line_uids") or []
        label = str(item.get("line_uid") or (raw[0] if raw else "")).strip()
        uid, _, tail = label.partition("..")
        end = str(item.get("end_line_uid") or tail or (raw[-1] if len(raw) > 1 else "")).strip()
        if uid in fixes and uid in base.by_uid and uid not in units.lines:
            # 旧计划可能直接取了尾句。只能用它定位待替换位置，不能作为新素材。
            line = base.by_uid[uid]
        else:
            line = resolve_span(base.by_uid, units, uid, end)
        if line.uid not in fixes and (line.label in rejected or line.keys & excluded or not _usable(line, cfg)):
            raise ValueError(f"{uid} 不在当前可用对白中，请检查来源、排除列表及原音轨复核结果")
        if line.keys & seen:
            raise ValueError(f"同片重复台词 {line.label}")
        seen.update(line.keys)
        bank[uid] = line
        ids.append(uid)
    labels = [bank[u].label for u in ids]
    pool = build_index(list(bank.values()), use_vectors=False)
    merge_vectors(pool, base.vectors)
    script = Script(pool, cfg, tuple(ids))
    # 手动替换场景：标记相对原计划新增的边，防止自由接话断链或时长/收尾节拍破坏被静默保存
    if not fixes and prior_labels:
        prior_heads = [_head(u) for u in prior_labels]
        script.original = set(zip(prior_heads, prior_heads[1:]))
        if script.quality(tuple(ids), elastic_sec=True) is None:
            if problem := script.diagnose_invalid(tuple(ids)):
                raise ValueError(problem)
    prior_reviewed = previous and previous.get("status") in {"passed", "revised", "retained"}
    if not fixes and prior_reviewed and previous.get("labels") == labels:
        return script.items(ids), {**previous, "reused": True}
    repairs = []
    if fixes:
        @lru_cache(maxsize=48)
        def check(uid):
            return _check_replacement(bank[uid], cfg.pad_before, cfg.pad_after)

        repairs = script.repair(fixes, lambda line: check(line.uid))
        rules["exclude"].extend(bank[u].label for u in sorted(fixes))
    focus = None
    if repairs and prior_reviewed and previous.get("labels") == labels:
        focus = {i for i, u in enumerate(script.ids, 1) if u not in ids}
    revised, report = review_script(script, focus=focus)
    if repairs:
        report["repairs"] = repairs
    report["labels"] = [bank[x["line_uid"]].label for x in revised]
    if focus is not None:
        report["focus"] = sorted(focus)
        unresolved = set(previous.get("needs_replacement", ())) & set(report["labels"])
        report["needs_replacement"] = sorted(unresolved.union(report.get("needs_replacement", ())))
    return revised, report


def saved_clip_errors(source, clips):
    """旧剧本和手改剧本也不能越过二次审查，时间和原文均以所选标注库为准。"""
    stamp = _stamp(source)
    units = _units(source, stamp)
    raw = _load(source, stamp).by_uid
    seen, errors = set(), {}
    for pos, clip in enumerate(clips):
        try:
            label = str(clip.get("line_uid") or "")
            uid, _, tail = label.partition("..")
            line = resolve_span(raw, units, uid, tail)
            if line.label != label:
                raise ValueError(f"剧本只取了半句，请重新保存完整范围 {line.label}")
            if (line.movie_name != clip.get("movie_name") or _plain(line.text) != _plain(clip.get("text") or "")
                    or abs(float(clip["start_sec"]) - line.start_sec) > .01
                    or abs(float(clip["end_sec"]) - line.end_sec) > .01):
                raise ValueError("剧本原文、来源或时间与标注索引不一致，请重新保存")
            if line.keys & seen:
                raise ValueError("同一电影内的台词重复使用")
            seen.update(line.keys)
        except (KeyError, ValueError, TypeError) as exc:
            errors[pos] = str(exc)
    return errors


def validate_dialogue_rows(
    source: Source,
    expanded_ranges: list[tuple[int, list[str], str]],
    row_map: dict[str, tuple],
    verified: set[str],
) -> list[str]:
    """保存前核对所有台词的来源与原文，并重新检查单句的完整性与历史音轨复核状态。"""
    stamp = _stamp(source)
    bank = _load(source, stamp).by_uid
    units = _units(source, stamp)
    if not bank:
        raise ValueError("当前数据源没有匹配标注，请检查模型、版本和标注进度")
    cfg = PlanConfig(verified_uids=tuple(verified))
    rejected = _rejected_cut_uids()
    errors = []

    for idx, uids, _ in expanded_ranges:
        if problem := units.check(uids):
            errors.append(f"第 {idx + 1} 段 {uids[0]} {problem}")
            continue
        label = uids[0] if len(uids) == 1 else f"{uids[0]}..{uids[-1]}"
        if label in rejected:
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
            if row and line.parts:
                row = (row[0], db.execute(sql, (line.last_uid,)).fetchone()[1])

            if row is None:
                raise ValueError(f"原库缺少 {line.uid}")

            if any(g is None or g < 0.04 for g in row):
                result.append(
                    {
                        **line.item(),
                        "start_sec": line.start_sec,
                        "end_sec": line.end_sec,
                        "gaps": row,
                    }
                )

    return result


@tool
def find_dialogue_lines(
    keyword: str,
    source: PlanningSource = "auto",
    movies: list[str] | None = None,
    top_k: int = 8,
) -> str:
    """在当前标注库按台词原文片段查找可用 UID。

    source 默认 auto，优先查正式库，限定范围内没有可用标注时才用实验样本。
    指定 formal 或 sample 时只查对应库。返回的 source 是实际数据源。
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

    # 查原文只需要一部电影，不能因限定单片而切回样本库。
    return _run(source, cfg, search, min_movies=1)


@tool
def search_dialogue_replies(
    source_uid: str,
    source: PlanningSource = "auto",
    used_uids: list[str] | None = None,
    plan_filename: str = "",
    movies: list[str] | None = None,
    top_k: int = 5,
    playful: bool = True,
) -> str:
    """给定上一句台词的 UID，召回其他电影中能够接话的候选台词。

    source 默认 auto，优先用正式库，当前范围内可用影片不足两部时才用实验样本。
    指定 formal 或 sample 时只查对应库。返回的 source 是实际数据源。
    返回候选原文、电影、UID、分数和接话理由。
    used_uids 或 plan_filename 可用于自动排除当前作品已经使用的台词（传 plan_filename 时自动读取全量已用 UID，无需手动 read_file）。
    playful 为 True 时允许反问认同和反向命令等趣味衔接。
    """

    def search(pool, _source):
        if not 1 <= top_k <= 20:
            raise ValueError("top_k 应在 1 到 20 之间")

        hits = recall_next(
            pool,
            _head(source_uid),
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

    excluded = (set(used_uids or ()) | _plan_used_uids(plan_filename)) - {source_uid}
    cfg = PlanConfig(movies=tuple(movies or ()))

    return _run(source, cfg, search, excluded, keep_uids=(source_uid,))


@tool
def search_dialogue_bridges(
    start_uid: str,
    end_uid: str,
    source: PlanningSource = "auto",
    used_uids: list[str] | None = None,
    plan_filename: str = "",
    movies: list[str] | None = None,
    min_middle: int = 1,
    max_middle: int = 3,
    top_k: int = 3,
    playful: bool = True,
) -> str:
    """在两条已经确定的台词之间寻找跨电影过渡台词。

    source 默认 auto，优先用正式库，当前范围内可用影片不足两部时才用实验样本。
    指定 formal 或 sample 时只查对应库。返回的 source 是实际数据源。
    start_uid 和 end_uid 为前后两句真实 UID。
    used_uids 或 plan_filename 可用于自动排除当前作品已经使用的台词（传 plan_filename 时自动读取全量已用 UID，无需手动 read_file）。
    返回的 middle 仅包含需要插入的中间台词。
    end_reason 表示最后一条中间台词如何接到终点。
    """

    def search(pool, _source):
        if not 1 <= top_k <= 10 or not 0 <= min_middle <= max_middle <= 6:
            raise ValueError("top_k 取 1 到 10，中间句数取 0 到 6")

        paths = find_bridges(
            pool,
            _head(start_uid),
            _head(end_uid),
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

    excluded = (set(used_uids or ()) | _plan_used_uids(plan_filename)) - {start_uid, end_uid}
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
        start_uid=_head(start_uid) if start_uid else None,
        end_uid=_head(end_uid) if end_uid else None,
        playful=playful,
        pad_before=pad_before,
        pad_after=pad_after,
        verified_uids=tuple(verified_uids or ()),
    )

    def generate(pool, actual_source):
        plan = _plan_for_duration(pool, cfg, max_lines, width)
        settings = asdict(cfg)
        settings.pop("verified_uids")
        settings["max_lines"] = max_lines or max(cfg.max_lines, len(plan.steps))
        save_payload = {
            "dialogue_rules": {"config": settings, "exclude": list(exclude_uids or ())},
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
