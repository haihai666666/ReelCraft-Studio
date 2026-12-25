"""跨电影语义检索与确定性剧本落盘工具（基于 SQLite 精确台词库 + numpy 归一化向量）。"""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
from langchain_core.tools import tool
from openai import OpenAI

from movie_editor_agent.config import DATA_DIR, WORKSPACE_DIR, load_env, resolve_mashup_bgm
from movie_editor_agent.dialogue_engine.retrieval import line_key, needs_timing_check
from movie_editor_agent.dialogue_engine.timing import (
    DIALOGUE_CLIP_RANGE,
    dialogue_cut_bounds,
    within_dialogue_duration,
)
from movie_editor_agent.tools.dialogue_tools import (
    Source,
    get_dialogue_draft,
    prepare_dialogue_items,
    validate_dialogue_rows,
)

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


def _clip_brief(text: str, limit: int = 22) -> str:
    s = (text or "").strip().replace("\n", " ")
    return s if len(s) <= limit else s[:limit] + "…"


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

    items = [f"{r[0]}(总{r[1]}句/干净短句{r[2] or 0})" for r in rows]
    return json.dumps(
        {"ok": True, "count": len(items), "movies": items},
        ensure_ascii=False,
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
    top_k: int = 8,
) -> str:
    """按拟真口语语义跨多部电影检索可直接硬切的完整台词（紧凑单行返回，自动去重且按影片均衡分布）。

    【检索原则】
    - `intent_query` 严禁填抽象标签（如“点菜”“悲伤”），必须现场原创一句角色真实口语（如想搜点菜，搜“老板来碗面，多放点辣”）。
    - 可在同一轮针对不同对话阶段**并发调用 3~4 次不同口语查询**以大幅减少轮次与 Token。
    - `exclude_movies` 仅需填上一句的 1 部电影名（或并发批搜时留空 `[]`），切勿排除全部电影！

    Args:
        intent_query: 针对当前对话节拍现场原创的拟真口语台词样例。
        exclude_movies: 可选，要排除的电影名列表（通常只排 1 部，切勿排完所有电影）。
        exclude_uids: 可选，要排除的已选台词 line_uid 列表，防止重复召回。
        movie_name: 可选，限定单部电影；留空 "" 表示跨全部已入库电影搜索。
        max_duration: 单句最大时长（秒），默认 4.5 秒。
        min_duration: 单句最小时长（秒），默认 0.8 秒。
        min_chars: 最少有效字数（默认 3 字）。
        min_gap: 句前后最小静音间隙（秒，默认 0.15s）。
        only_complete: 是否启用完整句硬过滤（默认 True）。
        max_per_movie: 跨片搜索时单部影片最多占几条（默认 3）。
        top_k: 返回条数（1~15，默认 8）。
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

    excluded_movies_set = {
        m.strip().strip("《》") for m in (exclude_movies or []) if m and m.strip()
    }
    excluded_uids_set = {u.strip() for u in (exclude_uids or []) if u and u.strip()}
    target_movie = movie_name.strip().strip("《》")
    safe_k = max(1, min(15, int(top_k)))
    safe_per_movie = max(1, min(8, int(max_per_movie)))

    # 防呆：禁止 exclude_movies 把库里全部电影排除光，避免空搜浪费轮次
    conn = sqlite3.connect(str(DB_PATH), timeout=10.0)
    try:
        all_indexed = {
            r[0]
            for r in conn.execute("SELECT movie_name FROM indexed_movies").fetchall()
        }
        if not target_movie and all_indexed and not (all_indexed - excluded_movies_set):
            return json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"exclude_movies 排除了全部 {len(all_indexed)} 部已入库电影导致无片可搜！"
                        "隔剧混剪只需保证【相邻两句不同电影】，传 exclude_movies=[上一句电影名] 或留空 [] 即可，请勿累计排除全部电影。"
                    ),
                },
                ensure_ascii=False,
            )

        try:
            uids, vecs = _load_embeddings()
            q_vec = _embed_query(intent_query.strip())
        except Exception as e:
            return json.dumps(
                {"ok": False, "error": f"向量检索失败: {e}"}, ensure_ascii=False
            )

        scores = vecs @ q_vec
        cand_size = min(360, len(scores))
        top_indices = np.argpartition(scores, -cand_size)[-cand_size:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        score_map = {str(uids[i]): round(float(scores[i]), 3) for i in top_indices}
        cand_uids = list(score_map.keys())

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

            t_key = (m_name, _norm_text_key(text))
            if t_key in seen_text_keys:
                continue
            seen_text_keys.add(t_key)

            if not target_movie and movie_counts.get(m_name, 0) >= safe_per_movie:
                overflow.append(r)
                continue

            selected.append(r)
            movie_counts[m_name] = movie_counts.get(m_name, 0) + 1
            if len(selected) >= safe_k:
                break

        if len(selected) < safe_k and overflow:
            selected.extend(overflow[: safe_k - len(selected)])

        # 仅取前后邻句的精简文本，控制返回体积
        neighbor_uids: set[str] = set()
        for r in selected:
            parsed = _parse_uid(r[0])
            if not parsed:
                continue
            m_name, idx_num = parsed
            if idx_num > 0:
                neighbor_uids.add(f"{m_name}:{idx_num - 1:04d}")
            neighbor_uids.add(f"{m_name}:{idx_num + 1:04d}")

        neighbor_map: dict[str, str] = {}
        if neighbor_uids:
            n_list = list(neighbor_uids)
            n_ph = ",".join("?" for _ in n_list)
            n_rows = conn.execute(
                f"SELECT line_uid, text FROM movie_lines WHERE line_uid IN ({n_ph})",
                n_list,
            ).fetchall()
            neighbor_map = {nr[0]: nr[1] for nr in n_rows}
    finally:
        conn.close()

    # 紧凑单行格式，相比展开 JSON 节省 ~75% 上下文 Token
    hits = []
    for r in selected:
        uid, m_name, speaker, text = r[0], r[1], r[2], r[3]
        s_sec, e_sec, dur = r[4], r[5], float(r[6])
        parsed = _parse_uid(uid)
        pv_txt, nv_txt = "", ""
        if parsed:
            pm, pidx = parsed
            if pidx > 0:
                pv_txt = _clip_brief(neighbor_map.get(f"{pm}:{pidx - 1:04d}", ""))
            nv_txt = _clip_brief(neighbor_map.get(f"{pm}:{pidx + 1:04d}", ""))
        ctx = f" | 前:{pv_txt} / 后:{nv_txt}" if (pv_txt or nv_txt) else ""
        hits.append(
            f"{uid} | {m_name} | {speaker} | {s_sec}-{e_sec}s({dur}s) | {text}{ctx}"
        )

    payload: dict = {"ok": True, "q": intent_query, "n": len(hits), "hits": hits}
    if len(hits) < 3:
        payload["hint"] = "满足完整句条件的候选较少，请换一句全新的日常口语重搜。"
    return json.dumps(payload, ensure_ascii=False)


@tool
def get_indexed_line_context(line_uid: str, radius: int = 2) -> str:
    """查看某条高精度索引台词（line_uid）前后若干句相邻 Whisper 精校记录。
    当某句精彩台词刚好被拆成相邻两句时，可用此工具查清起止并在 save_mashup_plan 中用 end_line_uid 合并截取。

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
        f"{'*' if r[0] == line_uid.strip() else ' '}{r[0]} | {r[3]}-{r[4]}s({r[5]}s,gap_a={r[7]}) | {r[1]}: {r[2]}"
        for r in rows
    ]
    return json.dumps(
        {"ok": True, "movie": movie_name, "center": line_uid, "lines": lines},
        ensure_ascii=False,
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


def _item_uid_matches(item: dict, target_uid: str) -> bool:
    uid = str(item.get("line_uid") or "").strip()
    end_uid = str(item.get("end_line_uid") or "").strip()
    label = f"{uid}..{end_uid}" if (end_uid and end_uid != uid) else uid
    return target_uid in (uid, label)


def _apply_item_patches(
    base_items: list[dict],
    replacements: list[dict] | None,
    remove_uids: list[str] | None,
) -> tuple[list[dict], list[str]]:
    """在现有草稿或计划 items 上原地执行删除与替换，避免整本重写。"""
    patched = [dict(x) for x in base_items]
    patch_errors: list[str] = []

    for raw_rem in remove_uids or ():
        rem_uid = str(raw_rem or "").strip()
        if not rem_uid:
            continue
        before_len = len(patched)
        patched = [x for x in patched if not _item_uid_matches(x, rem_uid)]
        if len(patched) == before_len:
            patch_errors.append(f"remove_uids 中的 '{rem_uid}' 未在当前计划中找到。")

    for rep in replacements or ():
        if not isinstance(rep, dict):
            patch_errors.append("replacements 中存在非字典项。")
            continue
        old_uid = str(rep.get("old_uid") or "").strip()
        if not old_uid:
            patch_errors.append("replacements 中的替换项缺少 old_uid。")
            continue
        match_idx = next(
            (i for i, item in enumerate(patched) if _item_uid_matches(item, old_uid)),
            None,
        )
        if match_idx is None:
            patch_errors.append(f"replacements 中的 old_uid='{old_uid}' 未在当前计划中找到。")
            continue

        new_items_raw = rep.get("new_items")
        if isinstance(new_items_raw, list):
            inserted = [dict(x) for x in new_items_raw if isinstance(x, dict)]
            patched[match_idx : match_idx + 1] = inserted
            continue

        new_uid = str(rep.get("new_uid") or rep.get("line_uid") or "").strip()
        if not new_uid:
            # 空 new_uid 视为删除该条
            patched.pop(match_idx)
            continue

        new_entry: dict = {
            "line_uid": new_uid,
            "reply_to": str(rep.get("reply_to") or "").strip(),
        }
        new_end = str(rep.get("end_line_uid") or "").strip()
        if new_end:
            new_entry["end_line_uid"] = new_end
        patched[match_idx] = new_entry

    return patched, patch_errors


@tool
def save_mashup_plan(
    plan_filename: str,
    title: str = "",
    items: list[dict] | None = None,
    draft_id: str = "",
    base_plan_filename: str = "",
    replacements: list[dict] | None = None,
    remove_uids: list[str] | None = None,
    output_filename: str = "",
    target_min_sec: float = 0.0,
    target_max_sec: float = 0.0,
    pad_before: float = 0.12,
    pad_after: float = 0.18,
    require_adjacent_different_movies: bool = True,
    bgm_name: str = "",
    bgm_start_sec: float | None = None,
    bgm_volume: float | None = None,
    bgm_ducking: bool | None = None,
    verified_uids: list[str] | None = None,
    dialogue_source: Source | None = None,
    repair_uids: list[str] | None = None,
) -> str:
    """【多电影台词混剪唯一专用落盘与硬校验工具】严禁使用 write_file/read_file 手写混剪 JSON！
    网页端自动对白在落盘前通读全剧，对薄弱接点比较真实候选并局部重排。以保存后的 script_preview 为准。
    支持三种保存方式（优先使用前两种，避免手抄几十条 JSON）：
    1. 传 `draft_id`（来自 generate_dialogue_plan）直接保存刚编排好的剧本，可选附带 `replacements` / `remove_uids` 微调；
    2. 传 `base_plan_filename`（已有计划文件名）+ `replacements` / `remove_uids` 原地局部修补，自动继承原计划的标题、成片名、配乐与来源；
    3. 手动传入完整 `items` 列表（每项含 line_uid、reply_to，跨相邻句可加 end_line_uid）。

    Args:
        plan_filename: 本次保存的目标计划文件名。
        title: 混剪标题（使用 base_plan_filename 时可留空自动继承）。
        items: 可选，完整台词清单；使用 draft_id 或 base_plan_filename 时可省略。
        draft_id: 可选，generate_dialogue_plan 返回的草稿 ID，自动加载全部 items 与编排参数。
        base_plan_filename: 可选，已有计划文件名（如 "funny_mashup_plan.json"），用于原地修改而不重跑全剧。
        replacements: 可选，局部替换列表，每项为 {"old_uid": "旧UID", "new_uid": "新UID", "reply_to": "新接话理由"}（也支持 "new_items": [...] 一次替换多句，或空 new_uid 删除该句）。
        remove_uids: 可选，需要从草稿/原计划中直接删除的 line_uid 列表。
        output_filename: 本次任务的预期输出成片名（使用 base_plan_filename 时可留空继承）。
        target_min_sec: 用户指定的目标最小时长（秒；不限填 0，draft_id/base_plan 可自动继承）。
        target_max_sec: 用户指定的目标最大时长（秒；不限填 0，draft_id/base_plan 可自动继承）。
        pad_before: 每句前缓冲秒数（默认 0.12）。
        pad_after: 每句后缓冲秒数（默认 0.18）。
        require_adjacent_different_movies: 是否强制相邻两句不同电影（默认 True）。
        bgm_name: 可选，配乐名称（来自 list_bgms）；使用 base_plan_filename 时留空自动继承原配乐，传 "none" 可清除配乐。
        bgm_start_sec: 可选，音频切入秒数。省略时沿用同曲计划，新选 LOSER_BGM 从 8.95 秒切入，其他曲目从 0 秒切入。
        bgm_volume: 可选，BGM 相对音量（0.05~0.50）。省略时沿用同曲计划，新配乐默认 0.24。
        bgm_ducking: 可选，是否自动压低配乐。省略时沿用同曲计划，新配乐默认关闭。
        verified_uids: 可选，已用原片核实切点的台词 UID，只豁免异常语速筛查。
        dialogue_source: 自动对白计划来源（sample 或 formal）；传 draft_id 或 base_plan_filename 时自动继承。
        repair_uids: 渲染或审稿打回的 line_uid 列表。配合 base_plan_filename 一次局部修补多处，先复核替换片段的原声，再对修订稿审稿。
    """
    if not DB_PATH.exists():
        return json.dumps(
            {"ok": False, "error": "索引库尚未创建，请先运行 build_line_index.py"},
            ensure_ascii=False,
        )

    eff_title = (title or "").strip()
    eff_output = (output_filename or "").strip()
    eff_source = dialogue_source
    eff_min_sec = float(target_min_sec)
    eff_max_sec = float(target_max_sec)
    eff_pad_b = float(pad_before)
    eff_pad_a = float(pad_after)
    eff_verified = list(verified_uids) if verified_uids is not None else None
    base_bgm = None
    prior = {}

    working_items: list[dict] | None = list(items) if isinstance(items, list) and items else None

    if working_items is None and (draft_id or "").strip():
        draft = get_dialogue_draft(draft_id)
        if draft is None:
            return json.dumps(
                {
                    "ok": False,
                    "error": f"找不到草稿 draft_id='{draft_id}'（可能已过期或服务已重启），请重新调用 generate_dialogue_plan。",
                },
                ensure_ascii=False,
            )
        working_items = [dict(x) for x in draft.get("items") or ()]
        prior = draft
        if eff_source is None:
            eff_source = draft.get("dialogue_source")
        if eff_min_sec <= 0 and draft.get("target_min_sec"):
            eff_min_sec = float(draft["target_min_sec"])
        if eff_max_sec <= 0 and draft.get("target_max_sec"):
            eff_max_sec = float(draft["target_max_sec"])
        if eff_pad_b == 0.12 and "pad_before" in draft:
            eff_pad_b = float(draft["pad_before"])
        if eff_pad_a == 0.18 and "pad_after" in draft:
            eff_pad_a = float(draft["pad_after"])
        if eff_verified is None and draft.get("verified_uids"):
            eff_verified = list(draft["verified_uids"])

    elif working_items is None and (base_plan_filename or "").strip():
        base_name = _sanitize_plan_filename(base_plan_filename)
        base_path = WORKSPACE_DIR / "plans" / base_name
        if not base_path.exists():
            return json.dumps(
                {"ok": False, "error": f"找不到基础计划文件: /plans/{base_name}"},
                ensure_ascii=False,
            )
        try:
            base_doc = json.loads(base_path.read_text(encoding="utf-8"))
        except Exception as exc:
            return json.dumps(
                {"ok": False, "error": f"解析基础计划文件失败: {exc}"},
                ensure_ascii=False,
            )
        raw_clips = base_doc.get("clips") or base_doc.get("segments") or []
        prior = base_doc
        working_items = []
        for clip in raw_clips:
            if not isinstance(clip, dict):
                continue
            raw_uid = str(clip.get("line_uid") or "").strip()
            entry: dict = {"reply_to": str(clip.get("reply_to") or "").strip()}
            if ".." in raw_uid:
                s_uid, e_uid = raw_uid.split("..", 1)
                entry["line_uid"] = s_uid.strip()
                entry["end_line_uid"] = e_uid.strip()
            else:
                entry["line_uid"] = raw_uid
            working_items.append(entry)

        if not eff_title:
            eff_title = str(base_doc.get("title") or "").strip()
        if not eff_output:
            eff_output = str(base_doc.get("final_output") or "").strip()
        if eff_source is None and base_doc.get("dialogue_source") in ("sample", "formal"):
            eff_source = base_doc["dialogue_source"]
        if eff_min_sec <= 0 and base_doc.get("target_min_sec"):
            eff_min_sec = float(base_doc["target_min_sec"])
        if eff_max_sec <= 0 and base_doc.get("target_max_sec"):
            eff_max_sec = float(base_doc["target_max_sec"])
        base_assembly = base_doc.get("assembly") or {}
        if isinstance(base_assembly, dict):
            if eff_pad_b == 0.12 and "pad_before" in base_assembly:
                eff_pad_b = float(base_assembly["pad_before"])
            if eff_pad_a == 0.18 and "pad_after" in base_assembly:
                eff_pad_a = float(base_assembly["pad_after"])
            base_bgm = base_assembly.get("bgm")

    if working_items is None:
        return json.dumps(
            {
                "ok": False,
                "error": "请提供 items、draft_id 或 base_plan_filename 之一。",
            },
            ensure_ascii=False,
        )

    if replacements or remove_uids:
        working_items, patch_errors = _apply_item_patches(
            working_items, replacements, remove_uids
        )
        if patch_errors:
            return json.dumps(
                {
                    "ok": False,
                    "saved": False,
                    "validation_errors": patch_errors,
                },
                ensure_ascii=False,
            )

    if len(working_items) < 2:
        return json.dumps(
            {"ok": False, "error": "items 至少需要包含 2 条台词。"},
            ensure_ascii=False,
        )

    items = working_items
    title = eff_title
    output_filename = eff_output
    dialogue_source = eff_source
    target_min_sec = eff_min_sec
    target_max_sec = eff_max_sec
    verified_uids = eff_verified

    safe_pad_b = max(0.0, min(0.5, eff_pad_b))
    safe_pad_a = max(0.0, min(0.5, eff_pad_a))

    script_review = None
    if dialogue_source is not None:
        if prior.get("dialogue_source", dialogue_source) != dialogue_source:
            return json.dumps({"ok": False, "error": "禁止在同一剧本中切换对白来源"}, ensure_ascii=False)
        inherited = prior.get("dialogue_rules") or {}
        config = {"beats": (), "min_lines": 2, "max_lines": max(48, len(items)),
                  **inherited.get("config", {}), "min_sec": target_min_sec,
                  "max_sec": target_max_sec or 8.5 * max(48, len(items)),
                  "pad_before": safe_pad_b, "pad_after": safe_pad_a}
        removed = [str(u) for u in remove_uids or ()]
        removed.extend(str(rep.get("old_uid")) for rep in replacements or () if isinstance(rep, dict))
        retained = {str(x.get("line_uid") or "").split("..")[0] for x in items if isinstance(x, dict)}
        excluded = [*inherited.get("exclude", []), *(u for u in removed if u.split("..")[0] not in retained)]
        rules = {"config": config, "exclude": list(dict.fromkeys(excluded))}
        prior_labels = None
        if (replacements or remove_uids) and prior:
            prior_clips = prior.get("clips") or prior.get("segments") or []
            if prior_clips:
                prior_labels = [str(c.get("line_uid") or "").strip() for c in prior_clips if isinstance(c, dict)]
            elif prior.get("items"):
                prior_labels = [str(x.get("line_uid") or "").strip() for x in prior["items"] if isinstance(x, dict)]
        try:
            items, script_review = prepare_dialogue_items(
                dialogue_source,
                items,
                rules,
                verified_uids or (),
                prior.get("script_review"),
                repair_uids or (),
                prior_labels=prior_labels,
            )
        except (TypeError, ValueError, OSError, sqlite3.Error, RuntimeError, subprocess.SubprocessError) as exc:
            return json.dumps({"ok": False, "saved": False, "validation_errors": [str(exc)]}, ensure_ascii=False)
    elif repair_uids:
        return json.dumps({"ok": False, "saved": False, "error": "自动换句需要带来源的对白计划"}, ensure_ascii=False)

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
                    "error": f"第 {idx + 1} 项的 line_uid 无效：'{start_uid}'。",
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
            SELECT line_uid, movie_name, speaker, text, start_sec, end_sec,
                   duration_sec, gap_before_sec, gap_after_sec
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

    resolved_clips: list[dict] = []
    used_uids: set[str] = set()
    used_text_keys: set[tuple[str, str]] = set()
    verified = set(verified_uids or ())
    errors: list[str] = []
    estimated_durations: list[float] = []

    if dialogue_source is not None:
        if verified - all_uids_needed:
            errors.append("verified_uids 包含计划外的 UID，请仅保留实际选用且已复核的台词。")
        try:
            errors.extend(
                validate_dialogue_rows(dialogue_source, expanded_ranges, row_map, verified)
            )
        except (ValueError, OSError, sqlite3.Error) as exc:
            return json.dumps(
                {"ok": False, "saved": False, "error": str(exc)}, ensure_ascii=False
            )

    for idx, span_uids, reply_to in expanded_ranges:
        span_rows = [row_map[u] for u in span_uids]
        m_name = span_rows[0][1]
        speaker = next(
            (r[2] for r in span_rows if r[2] and r[2] != "未知"), span_rows[0][2]
        )
        separator = "" if dialogue_source else " "
        merged_text = separator.join(r[3].strip() for r in span_rows if r[3].strip())
        uid_label = (
            span_uids[0]
            if len(span_uids) == 1
            else f"{span_uids[0]}..{span_uids[-1]}"
        )

        span_text_keys: set[tuple[str, str]] = set()
        invalid_timing = False
        for row in span_rows:
            uid, movie, _, text, start, end = row[:6]
            key = line_key(movie, text)
            if uid in used_uids or key in used_text_keys or key in span_text_keys:
                errors.append(
                    f"第 {idx + 1} 段重复使用了《{movie}》的台词 {uid}（「{text}」），请换新句。"
                )
            used_uids.add(uid)
            if key is None:
                errors.append(f"台词 {uid} 没有可用文本。")
            else:
                span_text_keys.add(key)

            if not (
                all(isinstance(t, (int, float)) and math.isfinite(t) for t in (start, end))
                and 0 <= start < end
            ):
                errors.append(f"台词 {uid} 起止时间无效。")
                invalid_timing = True
            elif uid not in verified and needs_timing_check(text, round(end - start, 2)):
                errors.append(f"台词 {uid} 语速异常，请核实原片切点或换句。")

        merged_key = line_key(m_name, merged_text)
        if len(span_rows) > 1 and merged_key in used_text_keys:
            errors.append(
                f"第 {idx + 1} 段合并后的台词 {uid_label} 与《{m_name}》前面的台词重复（「{merged_text}」）。"
            )
        if merged_key is not None:
            span_text_keys.add(merged_key)
        used_text_keys.update(span_text_keys)

        if not merged_text or merged_text[-1] in INCOMPLETE_END_PUNCT:
            errors.append(
                f"第 {idx + 1} 句({uid_label}) 以未完结标点结尾（「{merged_text}」），请更换或用 end_line_uid 合并下一句。"
            )
        if invalid_timing:
            continue
        start_sec = round(span_rows[0][4], 2)
        end_sec = round(span_rows[-1][5], 2)
        dur = round(end_sec - start_sec, 2)
        if dur <= 0:
            errors.append(f"第 {idx + 1} 段（{uid_label}）起止时间无效。")
            continue
        cut_start, cut_end = dialogue_cut_bounds(
            start_sec, end_sec, safe_pad_b, safe_pad_a, span_rows[0][7], span_rows[-1][8],
        )
        cut_duration = round(cut_end - cut_start, 3)
        if not within_dialogue_duration(cut_duration):
            errors.append(
                f"第 {idx + 1} 段（{uid_label}）预计切片 {cut_duration:g} 秒，"
                f"单段必须在 {DIALOGUE_CLIP_RANGE} 内，请更换完整台词。"
            )
        est_start, est_end = dialogue_cut_bounds(start_sec, end_sec, safe_pad_b, safe_pad_a)
        estimated_durations.append(round(est_end - est_start, 3))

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
                "start_sec": start_sec,
                "end_sec": end_sec,
                "duration_sec": dur,
                "gap_before_sec": span_rows[0][7],
                "gap_after_sec": span_rows[-1][8],
                "reply_to": reply_to or ("开场立题" if idx == 0 else "承接上句"),
                "boundary_check": f"接话逻辑：{reply_to or '承接上句'}",
            }
        )

    raw_total_sec = round(sum(c["duration_sec"] for c in resolved_clips), 2)
    expected_duration_sec = round(sum(estimated_durations), 2)

    all_clips_timed = len(resolved_clips) == len(expanded_ranges)
    if all_clips_timed and target_min_sec > 0 and expected_duration_sec < target_min_sec - 0.5:
        shortfall = round(target_min_sec - expected_duration_sec, 2)
        est_more = max(1, math.ceil(shortfall / 1.7))
        errors.append(
            f"总时长不足：当前 {len(resolved_clips)} 句预计成片 {expected_duration_sec}s"
            f"（纯台词 {raw_total_sec}s），距目标下限 {target_min_sec}s 还差 {shortfall}s（建议再补约 {est_more} 句）。"
        )
    if all_clips_timed and target_max_sec > 0 and expected_duration_sec > target_max_sec + 1.5:
        excess = round(expected_duration_sec - target_max_sec, 2)
        errors.append(
            f"总时长偏长：当前 {len(resolved_clips)} 句预计成片 {expected_duration_sec}s，"
            f"超出目标上限 {target_max_sec}s 约 {excess}s，请精简 1~2 句后重试。"
        )

    bgm_cfg: dict | None = None
    try:
        bgm = resolve_mashup_bgm(
            bgm_name, saved=base_bgm, start_sec=bgm_start_sec, volume=bgm_volume, ducking=bgm_ducking,
        )
        if bgm:
            bgm_cfg = bgm.plan_settings()
    except (OSError, ValueError, TypeError) as e:
        errors.append(f"BGM 配置校验失败: {e}")

    script_preview = [
        f"{c['index']}. [{c['line_uid']}|{c['movie_name']}|{c['speaker']}|{c['start_sec']}-{c['end_sec']}s({c['duration_sec']}s)] {c['text']} ← {c['reply_to']}"
        for c in resolved_clips
    ]

    if errors:
        return json.dumps(
            {
                "ok": False,
                "saved": False,
                "validation_errors": errors,
                "script_review": script_review,
                "current_clip_count": len(resolved_clips),
                "expected_duration_sec": expected_duration_sec,
                "already_used_uids": sorted(used_uids),
            },
            ensure_ascii=False,
        )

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
    assembly_doc: dict = {
        "transition": (
            f"0秒极速硬切（16:9满屏 + loudnorm响度统一 + BGM:{bgm_cfg['name']}@{bgm_cfg['start_sec']}s）"
            if bgm_cfg
            else "0秒极速硬切（16:9满屏 + loudnorm响度统一）"
        ),
        "expected_duration_sec": expected_duration_sec,
        "pad_before": safe_pad_b,
        "pad_after": safe_pad_a,
    }
    if bgm_cfg:
        assembly_doc["bgm"] = bgm_cfg

    plan_doc = {
        "title": title.strip() or Path(safe_plan_name).stem,
        "movie": f"跨电影混剪（{len(unique_movies)}部：{' / '.join(unique_movies)}）",
        "final_output": out_video,
        "expected_duration_sec": expected_duration_sec,
        "raw_total_sec": raw_total_sec,
        "clip_count": len(resolved_clips),
        "assembly": assembly_doc,
        "clips": resolved_clips,
    }
    if target_min_sec > 0:
        plan_doc["target_min_sec"] = round(float(target_min_sec), 2)
    if target_max_sec > 0:
        plan_doc["target_max_sec"] = round(float(target_max_sec), 2)
    if dialogue_source is not None:
        plan_doc["dialogue_source"] = dialogue_source
        plan_doc["dialogue_rules"] = rules
        plan_doc["script_review"] = script_review
    plan_file_path.write_text(
        json.dumps(plan_doc, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 完整 script_review 已写入磁盘计划文件；工具返回值在无硬性换句需求时只返精简摘要，避免考据员追着可选建议反复重排。
    review_return = script_review
    if isinstance(script_review, dict) and not script_review.get("needs_replacement") and script_review.get("status") != "fallback":
        review_return = {
            "status": script_review.get("status"),
            "edits_applied": len(script_review.get("edits") or ()),
            "needs_replacement": [],
            "pacing_check": script_review.get("pacing_check"),
            "ready_to_render": True,
            "note": "剧本已通过审稿与硬校验并保存，无需针对普通衔接建议二次重排，可直接交接渲染。",
        }
        if script_review.get("repairs"):
            review_return["repairs"] = script_review["repairs"]
        if script_review.get("usage"):
            review_return["usage"] = script_review["usage"]
        if script_review.get("reused"):
            review_return["reused"] = True

    return json.dumps(
        {
            "ok": True,
            "saved": True,
            "plan_filename": safe_plan_name,
            "plan_path": f"/plans/{safe_plan_name}",
            "output_filename": out_video,
            "clip_count": len(resolved_clips),
            "unique_movies": unique_movies,
            "expected_duration_sec": expected_duration_sec,
            "bgm": bgm_cfg,
            "script_preview": script_preview,
            "script_review": review_return,
        },
        ensure_ascii=False,
    )
