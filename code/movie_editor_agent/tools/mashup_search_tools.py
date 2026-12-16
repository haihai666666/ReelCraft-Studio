"""跨电影语义检索与确定性剧本落盘工具（基于 SQLite 精确台词库 + numpy 归一化向量）。"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
from pathlib import Path

import numpy as np
from langchain_core.tools import tool
from openai import OpenAI

from movie_editor_agent.config import DATA_DIR, WORKSPACE_DIR, load_env

INDEX_DIR = DATA_DIR / "index"
DB_PATH = INDEX_DIR / "movie_lines.sqlite"
EMB_PATH = INDEX_DIR / "embeddings.npz"

# 句尾若为这些未完结标点，通常说明该条只是半个分句，不能独立硬切
INCOMPLETE_END_PUNCT = set("，,、：:")

# 向量矩阵内存缓存：(mtime, line_uids_array, normalized_vectors)
_EMB_CACHE: tuple[float, np.ndarray, np.ndarray] | None = None


def _load_embeddings() -> tuple[np.ndarray, np.ndarray]:
    """懒加载并按文件修改时间热重载 embeddings.npz。"""
    global _EMB_CACHE
    if not EMB_PATH.exists():
        raise FileNotFoundError(
            "尚未构建语义向量库，请先运行 python scripts/build_line_index.py"
        )

    mtime = EMB_PATH.stat().st_mtime
    if _EMB_CACHE is not None and _EMB_CACHE[0] == mtime:
        return _EMB_CACHE[1], _EMB_CACHE[2]

    data = np.load(EMB_PATH, allow_pickle=False)
    uids = data["line_uids"]
    vecs = data["vectors"].astype(np.float32)
    _EMB_CACHE = (mtime, uids, vecs)
    return uids, vecs


def _embed_query(query: str) -> np.ndarray:
    """调用硅基流动 BAAI/bge-m3 计算单条查询的 L2 归一化向量。"""
    load_env()
    api_key = os.getenv("SILICONFLOW_API_KEY")
    base_url = os.getenv("SILICONFLOW_BASE_URL", "https://api.siliconflow.cn/v1")
    if not api_key:
        raise ValueError("未检测到 SILICONFLOW_API_KEY，请检查 code/.env")

    client = OpenAI(api_key=api_key, base_url=base_url)
    resp = client.embeddings.create(model="BAAI/bge-m3", input=[query])
    vec = np.asarray(resp.data[0].embedding, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, 1e-12)


def _parse_uid(line_uid: str) -> tuple[str, int] | None:
    if ":" not in line_uid:
        return None
    movie, idx_str = line_uid.rsplit(":", 1)
    try:
        return movie, int(idx_str)
    except ValueError:
        return None


def _norm_text_key(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text or "").lower()


def _is_complete_sentence(
    text: str,
    char_count: int,
    gap_before: float | None,
    gap_after: float | None,
    min_chars: int,
    min_gap: float,
) -> bool:
    """过滤半截分句、极短碎词和前后强粘连的未完结片段，防止剪辑腰斩。"""
    stripped = text.strip()
    if not stripped or char_count < min_chars:
        return False
    if stripped[-1] in INCOMPLETE_END_PUNCT:
        return False
    # 若前后静音均为 0 或极小，极可能是长句或歌词中间被强行劈开的一段
    if gap_before is not None and gap_before < min_gap:
        return False
    if gap_after is not None and gap_after < min_gap:
        return False
    return True


@tool
def list_indexed_movies() -> str:
    """查看已完成全片 Whisper 精转并进入跨电影语义索引库的影片列表及可用台词数。"""
    if not DB_PATH.exists():
        return json.dumps(
            {"ok": False, "error": "索引库尚未创建，请先运行 build_line_index.py"},
            ensure_ascii=False,
        )

    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    try:
        rows = conn.execute(
            """
            SELECT m.movie_name, m.line_count,
                   SUM(CASE WHEN l.duration_sec BETWEEN 0.8 AND 4.5
                             AND l.char_count >= 3
                             AND (l.gap_before_sec IS NULL OR l.gap_before_sec >= 0.15)
                             AND (l.gap_after_sec IS NULL OR l.gap_after_sec >= 0.15)
                        THEN 1 ELSE 0 END) AS clean_short_lines
            FROM indexed_movies m
            LEFT JOIN movie_lines l ON m.movie_name = l.movie_name
            GROUP BY m.movie_name
            ORDER BY m.movie_name
            """
        ).fetchall()
    finally:
        conn.close()

    items = [
        {"movie_name": r[0], "total_lines": r[1], "clean_short_lines": r[2] or 0}
        for r in rows
    ]
    return json.dumps(
        {"ok": True, "indexed_movie_count": len(items), "movies": items},
        ensure_ascii=False,
        indent=2,
    )


@tool
def semantic_search_lines(
    intent_query: str,
    exclude_movies: list[str] | None = None,
    exclude_uids: list[str] | None = None,
    movie_name: str = "",
    max_duration: float = 4.5,
    min_duration: float = 0.8,
    min_chars: int = 3,
    min_gap: float = 0.15,
    only_complete: bool = True,
    max_per_movie: int = 3,
    top_k: int = 12,
) -> str:
    """按拟真口语语义跨多部电影检索可直接硬切的完整台词（自动去重、按影片分散返回并附带前后邻句）。

    【HyDE 拟真口语检索原则】
    - `intent_query` 严禁填抽象情绪/主题标签（如“点菜”“悲伤”“冲突”），必须结合当前对话节拍，
      现场原创一句【角色真实会脱口而出的日常口语台词】（例如想搜点菜场面时，不要搜“点菜”，而搜“老板来碗面，多放点辣”）。
    - 严禁重复使用同一个 `intent_query`；进行多轮接龙检索时，请把已选中的台词 ID 传入 `exclude_uids` 避免重复召回。

    Args:
        intent_query: 针对当前对话节拍现场原创的拟真口语台词样例。
        exclude_movies: 可选，要排除的电影名列表（隔剧接龙时传上一句的电影名），例如 ["夏洛特烦恼"]。
        exclude_uids: 可选，要排除的已选台词 line_uid 列表，防止重复召回，例如 ["老炮儿:0569"]。
        movie_name: 可选，限定单部电影；留空 "" 表示跨全部已入库电影搜索。
        max_duration: 单句最大时长（秒），默认 4.5 秒。
        min_duration: 单句最小时长（秒），默认 0.8 秒。
        min_chars: 最少有效字数（默认 3 字，保留短金句、过滤碎词）。
        min_gap: 句前后最小静音间隙（秒，默认 0.15s），防止选到连读半句导致腰斩。
        only_complete: 是否启用完整句硬过滤（默认 True，剔除逗号结尾与强粘连半句）。
        max_per_movie: 跨片搜索时每部电影最多占几条候选（默认 3），避免单部影片霸榜挤掉其他影片。
        top_k: 返回条数（1~25，默认 12）。
    """
    if not intent_query.strip():
        return json.dumps(
            {"ok": False, "error": "intent_query 不能为空。"}, ensure_ascii=False
        )
    if not DB_PATH.exists():
        return json.dumps(
            {"ok": False, "error": "索引库尚未创建，请先运行 build_line_index.py"},
            ensure_ascii=False,
        )

    try:
        uids, vecs = _load_embeddings()
        q_vec = _embed_query(intent_query.strip())
    except Exception as e:
        return json.dumps(
            {"ok": False, "error": f"向量检索失败: {e}"}, ensure_ascii=False
        )

    # 扩大召回池到 Top-360，保证经过完整句、去重与跨片均衡后仍有丰富高质量候选
    scores = vecs @ q_vec
    cand_size = min(360, len(scores))
    top_indices = np.argpartition(scores, -cand_size)[-cand_size:]
    top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

    score_map = {str(uids[i]): round(float(scores[i]), 4) for i in top_indices}
    cand_uids = list(score_map.keys())
    excluded_movies_set = {
        m.strip().strip("《》") for m in (exclude_movies or []) if m.strip()
    }
    excluded_uids_set = {u.strip() for u in (exclude_uids or []) if u and u.strip()}
    target_movie = movie_name.strip().strip("《》")
    safe_k = max(1, min(25, int(top_k)))
    safe_per_movie = max(1, min(12, int(max_per_movie)))

    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    try:
        placeholders = ",".join("?" for _ in cand_uids)
        rows = conn.execute(
            f"""
            SELECT line_uid, movie_name, speaker, text, start_sec, end_sec,
                   duration_sec, gap_before_sec, gap_after_sec, char_count
            FROM movie_lines
            WHERE line_uid IN ({placeholders})
            """,
            cand_uids,
        ).fetchall()

        row_map = {r[0]: r for r in rows}
        selected = []
        overflow = []
        seen_text_keys: set[tuple[str, str]] = set()
        movie_counts: dict[str, int] = {}

        for uid in cand_uids:
            if uid in excluded_uids_set:
                continue
            r = row_map.get(uid)
            if not r:
                continue
            m_name, text, dur = r[1], r[3], float(r[6])
            gap_b, gap_a, c_cnt = r[7], r[8], int(r[9])

            if target_movie and target_movie not in m_name:
                continue
            if m_name in excluded_movies_set:
                continue
            if dur < min_duration or dur > max_duration:
                continue
            if only_complete and not _is_complete_sentence(
                text, c_cnt, gap_b, gap_a, min_chars=min_chars, min_gap=min_gap
            ):
                continue

            # 同片相同台词去重，避免把同一句重复出现两三次占满返回槽位
            t_key = (m_name, _norm_text_key(text))
            if t_key in seen_text_keys:
                continue
            seen_text_keys.add(t_key)

            # 跨片检索时限制单部影片首轮占比，保证多部影片都能露面
            if not target_movie and movie_counts.get(m_name, 0) >= safe_per_movie:
                overflow.append(r)
                continue

            selected.append(r)
            movie_counts[m_name] = movie_counts.get(m_name, 0) + 1
            if len(selected) >= safe_k:
                break

        # 若分散挑选不足 safe_k，用溢出候选补足
        if len(selected) < safe_k and overflow:
            need = safe_k - len(selected)
            selected.extend(overflow[:need])

        # 一次性批量查出选中结果的前后各 1 条邻句，方便模型核验语境与完整度
        neighbor_uids: set[str] = set()
        for r in selected:
            parsed = _parse_uid(r[0])
            if not parsed:
                continue
            m_name, idx_num = parsed
            if idx_num > 0:
                neighbor_uids.add(f"{m_name}:{idx_num - 1:04d}")
            neighbor_uids.add(f"{m_name}:{idx_num + 1:04d}")

        neighbor_map: dict[str, tuple[float, float, str]] = {}
        if neighbor_uids:
            n_list = list(neighbor_uids)
            n_ph = ",".join("?" for _ in n_list)
            n_rows = conn.execute(
                f"SELECT line_uid, start_sec, end_sec, text FROM movie_lines WHERE line_uid IN ({n_ph})",
                n_list,
            ).fetchall()
            neighbor_map = {nr[0]: (nr[1], nr[2], nr[3]) for nr in n_rows}
    finally:
        conn.close()

    results = []
    for r in selected:
        uid = r[0]
        parsed = _parse_uid(uid)
        prev_info, next_info = None, None
        if parsed:
            m_name, idx_num = parsed
            if idx_num > 0:
                pv = neighbor_map.get(f"{m_name}:{idx_num - 1:04d}")
                if pv:
                    prev_info = f"[{pv[0]}-{pv[1]}s] {pv[2]}"
            nv = neighbor_map.get(f"{m_name}:{idx_num + 1:04d}")
            if nv:
                next_info = f"[{nv[0]}-{nv[1]}s] {nv[2]}"

        results.append(
            {
                "line_uid": uid,
                "movie_name": r[1],
                "speaker": r[2],
                "text": r[3],
                "start_sec": r[4],
                "end_sec": r[5],
                "duration_sec": float(r[6]),
                "gap_before_sec": r[7],
                "gap_after_sec": r[8],
                "prev_line": prev_info,
                "next_line": next_info,
                "score": score_map[uid],
            }
        )

    payload: dict = {
        "ok": True,
        "query": intent_query,
        "returned": len(results),
        "matches": results,
    }
    if len(results) < 3:
        payload["hint"] = (
            "满足严格完整句条件的候选较少，建议换一句全新的日常口语重搜，"
            "或适当调大 max_duration / 略降 min_gap。"
        )
    return json.dumps(payload, ensure_ascii=False, indent=2)


@tool
def get_indexed_line_context(line_uid: str, radius: int = 2) -> str:
    """查看某条高精度索引台词（line_uid）前后若干句相邻 Whisper 精校记录。
    当某句精彩台词刚好被拆成相邻两句（例如上句引出+下句爆发），可用此工具查看精确起止时间，
    并在 save_mashup_plan 中用 end_line_uid 合并截取完整一句。

    Args:
        line_uid: 来自 semantic_search_lines 的唯一 ID，例如 "夏洛特烦恼:1308"。
        radius: 向前向后各看几句（1~5，默认 2）。
    """
    parsed = _parse_uid(line_uid.strip())
    if not parsed:
        return json.dumps(
            {
                "ok": False,
                "error": f"无效的 line_uid 格式: '{line_uid}'，示例: '夏洛特烦恼:1308'",
            },
            ensure_ascii=False,
        )
    if not DB_PATH.exists():
        return json.dumps(
            {"ok": False, "error": "索引库尚未创建，请先运行 build_line_index.py"},
            ensure_ascii=False,
        )

    movie_name, center_idx = parsed
    safe_r = max(1, min(5, int(radius)))
    target_uids = [
        f"{movie_name}:{i:04d}"
        for i in range(max(0, center_idx - safe_r), center_idx + safe_r + 1)
    ]

    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    try:
        ph = ",".join("?" for _ in target_uids)
        rows = conn.execute(
            f"""
            SELECT line_uid, speaker, text, start_sec, end_sec,
                   duration_sec, gap_before_sec, gap_after_sec
            FROM movie_lines
            WHERE line_uid IN ({ph})
            ORDER BY start_sec
            """,
            target_uids,
        ).fetchall()
    finally:
        conn.close()

    lines = [
        {
            "line_uid": r[0],
            "is_center": r[0] == line_uid.strip(),
            "speaker": r[1],
            "text": r[2],
            "start_sec": r[3],
            "end_sec": r[4],
            "duration_sec": r[5],
            "gap_before_sec": r[6],
            "gap_after_sec": r[7],
        }
        for r in rows
    ]
    return json.dumps(
        {"ok": True, "movie_name": movie_name, "center_uid": line_uid, "lines": lines},
        ensure_ascii=False,
        indent=2,
    )


def _sanitize_plan_filename(plan_filename: str) -> str:
    cleaned = (plan_filename or "").strip().replace("\\", "/")
    for prefix in ("/plans/", "plans/"):
        if cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    name = Path(cleaned).name
    if not name or name in {".", ".."}:
        name = "mashup_plan.json"
    if not name.lower().endswith(".json"):
        name = f"{name}.json"
    return name


@tool
def save_mashup_plan(
    plan_filename: str,
    title: str,
    items: list[dict],
    output_filename: str = "",
    target_min_sec: float = 0.0,
    target_max_sec: float = 0.0,
    pad_before: float = 0.08,
    pad_after: float = 0.12,
    require_adjacent_different_movies: bool = True,
) -> str:
    """【多电影台词混剪唯一专用落盘与硬校验工具】严禁使用 write_file/read_file 手写混剪 JSON！
    本工具直接从 SQLite 索引库查取真实起止时间，自动拦截重复台词、相邻撞片、半截残句与时长不达标，
    全部校验通过后一次性写入 `/plans/<plan_filename>`，并返回完整剧本预览供主导演验收。

    Args:
        plan_filename: 计划文件名，例如 "cross_movie_argue.json"（自动存入 /plans/ 目录）。
        title: 混剪标题，例如 "跨电影隔剧互怼混剪"。
        items: 按播放顺序排列的台词清单（至少 2 条）。每条为字典：
               - "line_uid": 必填，来自 semantic_search_lines 的唯一 ID，如 "老炮儿:0569"；
               - "end_line_uid": 可选，若某句台词跨相邻 2~3 条索引记录，可填末尾 line_uid 自动合并；
               - "reply_to": 必填，用一句大白话说明该句如何接住上一句的话茬（首句写开场作用）。
        output_filename: 预期输出成片名，例如 "cross_movie_argue.mp4"（留空则自动按 plan_filename 命名）。
        target_min_sec: 用户要求的目标最小时长（秒，如 20.0）；若不限填 0。不足时工具会拦截并给出精确缺口秒数。
        target_max_sec: 用户要求的目标最大时长（秒，如 30.0）；若不限填 0。超出过多时会拦截提示精简。
        pad_before: 每句前缓冲秒数（默认 0.08）。
        pad_after: 每句后缓冲秒数（默认 0.12）。
        require_adjacent_different_movies: 是否强制相邻两句必须来自不同电影（默认 True）。
    """
    if not DB_PATH.exists():
        return json.dumps(
            {"ok": False, "error": "索引库尚未创建，请先运行 build_line_index.py"},
            ensure_ascii=False,
        )
    if not isinstance(items, list) or len(items) < 2:
        return json.dumps(
            {"ok": False, "error": "items 至少需要包含 2 条台词。"},
            ensure_ascii=False,
        )

    safe_pad_b = max(0.0, min(0.5, float(pad_before)))
    safe_pad_a = max(0.0, min(0.5, float(pad_after)))

    # 1. 解析每一条的起止 UID 范围，批量查询 SQLite
    expanded_ranges: list[tuple[int, list[str], str]] = []
    all_uids_needed: set[str] = set()

    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            return json.dumps(
                {"ok": False, "error": f"第 {idx + 1} 项不是合法字典。"},
                ensure_ascii=False,
            )

        raw_uids = item.get("line_uids")
        start_uid = str(item.get("line_uid") or "").strip()
        end_uid = str(item.get("end_line_uid") or "").strip()
        reply_to = str(item.get("reply_to") or "").strip()

        if isinstance(raw_uids, list) and raw_uids and not start_uid:
            start_uid = str(raw_uids[0]).strip()
            if len(raw_uids) > 1:
                end_uid = str(raw_uids[-1]).strip()

        parsed_start = _parse_uid(start_uid)
        if not parsed_start:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"第 {idx + 1} 项的 line_uid 无效：'{start_uid}'（必须来自 semantic_search_lines 返回值）。",
                },
                ensure_ascii=False,
            )

        movie_s, idx_s = parsed_start
        if end_uid and end_uid != start_uid:
            parsed_end = _parse_uid(end_uid)
            if not parsed_end or parsed_end[0] != movie_s:
                return json.dumps(
                    {
                        "ok": False,
                        "error": f"第 {idx + 1} 项的 end_line_uid('{end_uid}') 必须与 line_uid('{start_uid}') 属于同一部电影。",
                    },
                    ensure_ascii=False,
                )
            idx_e = parsed_end[1]
            if idx_e < idx_s or (idx_e - idx_s) > 3:
                return json.dumps(
                    {
                        "ok": False,
                        "error": f"第 {idx + 1} 项合并范围不合理（最多连续合并 4 句）：{start_uid} ~ {end_uid}。",
                    },
                    ensure_ascii=False,
                )
            span_uids = [f"{movie_s}:{k:04d}" for k in range(idx_s, idx_e + 1)]
        else:
            span_uids = [start_uid]

        expanded_ranges.append((idx, span_uids, reply_to))
        all_uids_needed.update(span_uids)

    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    try:
        uid_list = list(all_uids_needed)
        ph = ",".join("?" for _ in uid_list)
        rows = conn.execute(
            f"""
            SELECT line_uid, movie_name, speaker, text, start_sec, end_sec, duration_sec
            FROM movie_lines
            WHERE line_uid IN ({ph})
            """,
            uid_list,
        ).fetchall()
    finally:
        conn.close()

    row_map = {r[0]: r for r in rows}
    missing = [u for u in uid_list if u not in row_map]
    if missing:
        return json.dumps(
            {
                "ok": False,
                "error": f"以下 line_uid 在索引库中不存在（严禁编造）：{missing[:6]}",
            },
            ensure_ascii=False,
        )

    # 2. 逐条构建并执行硬质检（查重、查半句、查相邻撞片）
    resolved_clips: list[dict] = []
    used_uids: set[str] = set()
    used_text_keys: set[tuple[str, str]] = set()
    errors: list[str] = []

    for idx, span_uids, reply_to in expanded_ranges:
        span_rows = [row_map[u] for u in span_uids]
        m_name = span_rows[0][1]
        speaker = next((r[2] for r in span_rows if r[2] and r[2] != "未知"), span_rows[0][2])
        start_sec = float(span_rows[0][4])
        end_sec = float(span_rows[-1][5])
        dur = round(end_sec - start_sec, 2)
        merged_text = " ".join(r[3].strip() for r in span_rows if r[3].strip())
        uid_label = span_uids[0] if len(span_uids) == 1 else f"{span_uids[0]}..{span_uids[-1]}"

        # 查重（UID 级 & 同片同台词级）
        dup_uids = [u for u in span_uids if u in used_uids]
        t_key = (m_name, _norm_text_key(merged_text))
        if dup_uids:
            errors.append(
                f"第 {idx + 1} 句重复使用了台词 {dup_uids}（「{merged_text}」），严禁重复，请换新句。"
            )
        elif t_key in used_text_keys:
            errors.append(
                f"第 {idx + 1} 句在《{m_name}》中与前面台词文本重复（「{merged_text}」），请换不同台词。"
            )
        used_uids.update(span_uids)
        used_text_keys.add(t_key)

        # 查完整句与单段时长
        if not merged_text or merged_text[-1] in INCOMPLETE_END_PUNCT:
            errors.append(
                f"第 {idx + 1} 句({uid_label}) 以未完结标点结尾（「{merged_text}」），请更换或用 end_line_uid 合并下一句。"
            )
        if dur < 0.3 or dur > 8.5:
            errors.append(
                f"第 {idx + 1} 句({uid_label}) 时长 {dur}s 不合理（应在 0.3~8.5s 之间）。"
            )

        # 查相邻撞片
        if require_adjacent_different_movies and resolved_clips:
            prev_movie = resolved_clips[-1]["movie_name"]
            if m_name == prev_movie:
                errors.append(
                    f"第 {idx + 1} 句与第 {idx} 句相邻撞片（均来自《{m_name}》），请调换顺序或更换其他电影。"
                )

        resolved_clips.append(
            {
                "index": idx + 1,
                "line_uid": uid_label,
                "movie_name": m_name,
                "speaker": speaker,
                "scene": f"《{m_name}》{speaker}",
                "quote": merged_text,
                "text": merged_text,
                "start_sec": round(start_sec, 2),
                "end_sec": round(end_sec, 2),
                "duration_sec": dur,
                "reply_to": reply_to or ("开场立题" if idx == 0 else "承接上句"),
                "boundary_check": f"接话逻辑：{reply_to or '承接上句'}",
            }
        )

    # 3. 精确计算时长并做目标区间硬拦截
    raw_total_sec = round(sum(c["duration_sec"] for c in resolved_clips), 2)
    expected_duration_sec = round(
        sum(c["duration_sec"] + safe_pad_b + safe_pad_a for c in resolved_clips), 2
    )

    if target_min_sec > 0 and expected_duration_sec < target_min_sec - 0.5:
        shortfall = round(target_min_sec - expected_duration_sec, 2)
        est_more = max(1, math.ceil(shortfall / 1.7))
        errors.append(
            f"总时长不足：当前 {len(resolved_clips)} 句预计成片 {expected_duration_sec}s"
            f"（纯台词 {raw_total_sec}s），距目标下限 {target_min_sec}s 还差 {shortfall}s"
            f"（建议再补约 {est_more} 句；可将 already_used_uids 传入 semantic_search_lines 的 exclude_uids 防重）。"
        )
    if target_max_sec > 0 and expected_duration_sec > target_max_sec + 1.5:
        excess = round(expected_duration_sec - target_max_sec, 2)
        errors.append(
            f"总时长偏长：当前 {len(resolved_clips)} 句预计成片 {expected_duration_sec}s，"
            f"超出目标上限 {target_max_sec}s 约 {excess}s，请精简 1~2 句后重试。"
        )

    script_preview = [
        f"{c['index']}. [{c['movie_name']}|{c['speaker']}|{c['duration_sec']}s] {c['text']}  ← {c['reply_to']}"
        for c in resolved_clips
    ]

    if errors:
        return json.dumps(
            {
                "ok": False,
                "saved": False,
                "validation_errors": errors,
                "current_clip_count": len(resolved_clips),
                "raw_total_sec": raw_total_sec,
                "expected_duration_sec": expected_duration_sec,
                "already_used_uids": sorted(used_uids),
                "current_script_preview": script_preview,
            },
            ensure_ascii=False,
            indent=2,
        )

    # 4. 全部校验通过，落盘到 WORKSPACE_DIR/plans/<safe_name>
    safe_plan_name = _sanitize_plan_filename(plan_filename)
    plans_dir = WORKSPACE_DIR / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    plan_file_path = plans_dir / safe_plan_name

    out_video = (output_filename or "").strip()
    if not out_video:
        out_video = f"{Path(safe_plan_name).stem}.mp4"
    elif not out_video.lower().endswith(".mp4"):
        out_video = f"{out_video}.mp4"

    unique_movies = list(dict.fromkeys(c["movie_name"] for c in resolved_clips))
    plan_doc = {
        "title": title.strip() or Path(safe_plan_name).stem,
        "movie": f"跨电影混剪（{len(unique_movies)}部：{' / '.join(unique_movies)}）",
        "final_output": out_video,
        "expected_duration_sec": expected_duration_sec,
        "raw_total_sec": raw_total_sec,
        "clip_count": len(resolved_clips),
        "assembly": {
            "transition": "0秒极速硬切（16:9满屏 + loudnorm响度统一）",
            "expected_duration_sec": expected_duration_sec,
            "pad_before": safe_pad_b,
            "pad_after": safe_pad_a,
        },
        "clips": resolved_clips,
    }
    plan_file_path.write_text(
        json.dumps(plan_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return json.dumps(
        {
            "ok": True,
            "saved": True,
            "plan_filename": safe_plan_name,
            "plan_path": f"/plans/{safe_plan_name}",
            "output_filename": out_video,
            "clip_count": len(resolved_clips),
            "unique_movies": unique_movies,
            "raw_total_sec": raw_total_sec,
            "expected_duration_sec": expected_duration_sec,
            "script_preview": script_preview,
        },
        ensure_ascii=False,
        indent=2,
    )
