"""剧本解析与多电影台词检索工具层（优先直查全片 Whisper SQLite 精确库，未入库影片自动回退 TXT）。"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_core.tools import tool

from movie_editor_agent.config import DATA_DIR, discover_movies, resolve_movie

INDEX_DB_PATH = DATA_DIR / "index" / "movie_lines.sqlite"


@dataclass(frozen=True)
class DialogueLine:
    """单条清洗后的台词结构。"""

    line_id: int
    time_str: str
    start_sec: int
    speaker: str
    text: str


# 角色别名归一化表（后续可扩展为按电影配置的字典）
SPEAKER_ALIASES = {
    "洛": "夏洛",
}

PURE_TIME_RE = re.compile(r"^(\d{2}:\d{2}:\d{2})$")
DIRTY_TIME_RE = re.compile(r"^[^:：]{1,15}\s+(\d{2}:\d{2}:\d{2})$")
DIALOGUE_RE = re.compile(r"^([^:：]{1,15})[:：]\s*(.+)$")

# 缓存已解析的台词：key = 电影名, value = (文件修改时间mtime, 台词列表)
_TRANSCRIPT_CACHE: dict[str, tuple[float, list[DialogueLine]]] = {}


def _time_str_to_seconds(time_str: str) -> int:
    h, m, s = map(int, time_str.split(":"))
    return h * 3600 + m * 60 + s


def _seconds_to_time_str(sec: int | float) -> str:
    h, rem = divmod(max(0, int(sec)), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _load_text_safely(path: Path) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030"):
        try:
            return path.read_text(encoding=enc)
        except UnicodeDecodeError:
            continue
    raise UnicodeDecodeError("utf-8", b"", 0, 1, f"无法解码台词文件: {path}")


def parse_transcript(txt_path: Path) -> list[DialogueLine]:
    """容错解析电影台词 TXT 为结构化列表。"""
    raw_text = _load_text_safely(txt_path)
    dialogues: list[DialogueLine] = []
    pending_time: str | None = None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_time = PURE_TIME_RE.match(line) or DIRTY_TIME_RE.match(line)
        if m_time:
            pending_time = m_time.group(1)
            continue

        m_dlg = DIALOGUE_RE.match(line)
        if m_dlg:
            speaker = m_dlg.group(1).strip()
            text = m_dlg.group(2).strip()
            speaker = SPEAKER_ALIASES.get(speaker, speaker)
        else:
            speaker = "未知"
            text = line

        if pending_time is None:
            time_str, start_sec = "00:00:00", 0
        else:
            time_str = pending_time
            start_sec = _time_str_to_seconds(time_str)
            pending_time = None

        dialogues.append(
            DialogueLine(
                line_id=len(dialogues),
                time_str=time_str,
                start_sec=start_sec,
                speaker=speaker,
                text=text,
            )
        )

    return dialogues


def load_movie_dialogues(movie_name: str) -> tuple[str, list[DialogueLine]]:
    """根据电影名解析（并缓存）台词列表，返回 (标准电影名, 台词列表)。"""
    asset = resolve_movie(movie_name)
    if not asset.transcript_path or not asset.transcript_path.exists():
        raise FileNotFoundError(f"电影《{asset.name}》暂无对应的台词文本文件。")

    mtime = asset.transcript_path.stat().st_mtime
    cached = _TRANSCRIPT_CACHE.get(asset.name)
    if cached and cached[0] == mtime:
        return asset.name, cached[1]

    dialogues = parse_transcript(asset.transcript_path)
    _TRANSCRIPT_CACHE[asset.name] = (mtime, dialogues)
    return asset.name, dialogues


def _get_indexed_movies_map() -> dict[str, int]:
    """返回已完成全片 Whisper SQLite 建库的影片 -> 精确句数字典。"""
    if not INDEX_DB_PATH.exists():
        return {}
    conn = sqlite3.connect(str(INDEX_DB_PATH), timeout=10.0)
    try:
        rows = conn.execute(
            "SELECT movie_name, line_count FROM indexed_movies"
        ).fetchall()
        return {r[0]: int(r[1]) for r in rows}
    except sqlite3.Error:
        return {}
    finally:
        conn.close()


# ============================================================
# 以下是暴露给 DeepAgents 使用的 4 个 @tool 工具
# ============================================================


@tool
def list_movies() -> str:
    """列出本地媒体库中当前可用的所有电影，及是否已完成全片 Whisper 精确索引（asr_indexed）。"""
    movies = discover_movies()
    if not movies:
        return json.dumps(
            {"ok": False, "movies": [], "error": "本地媒体库为空。"}, ensure_ascii=False
        )

    indexed_map = _get_indexed_movies_map()
    items = []
    for name, asset in movies.items():
        info: dict = {
            "movie_name": name,
            "has_video": bool(asset.video_path and asset.video_path.exists()),
            "has_transcript": bool(
                asset.transcript_path and asset.transcript_path.exists()
            ),
            "asr_indexed": name in indexed_map,
        }
        if name in indexed_map:
            info["indexed_lines"] = indexed_map[name]
        elif info["has_transcript"]:
            _, dlgs = load_movie_dialogues(name)
            info["dialogue_count"] = len(dlgs)
        items.append(info)

    return json.dumps({"ok": True, "total": len(items), "movies": items}, ensure_ascii=False)


@tool
def get_movie_outline(movie_name: str, chunk_minutes: int = 10) -> str:
    """按时间切片生成指定电影的分场剧情概览（Outline），用于模糊剧情的粗定位。

    Args:
        movie_name: 电影名称，例如 "夏洛特烦恼"。
        chunk_minutes: 每个时间切片的分钟数（3~30之间，默认 10 分钟）。
    """
    try:
        canonical_name, dialogues = load_movie_dialogues(movie_name)
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    if not dialogues:
        return json.dumps(
            {"ok": False, "error": f"《{canonical_name}》台词为空。"},
            ensure_ascii=False,
        )

    safe_chunk_min = max(3, min(30, int(chunk_minutes)))
    chunk_sec = safe_chunk_min * 60

    buckets: dict[int, list[DialogueLine]] = {}
    for d in dialogues:
        idx = d.start_sec // chunk_sec
        buckets.setdefault(idx, []).append(d)

    sections = []
    for idx in sorted(buckets):
        items = buckets[idx]
        start_s = idx * chunk_sec
        end_s = (idx + 1) * chunk_sec
        speaker_counts = Counter(d.speaker for d in items if d.speaker != "未知")
        top_speakers = [name for name, _ in speaker_counts.most_common(5)]

        if len(items) <= 3:
            sample_items = items
        else:
            sample_items = [items[0], items[len(items) // 2], items[-1]]

        samples = [
            f"[{d.start_sec}s] {d.speaker}:{d.text[:32]}" for d in sample_items
        ]
        sections.append(
            f"{_seconds_to_time_str(start_s)}~{_seconds_to_time_str(end_s)}({start_s}-{end_s}s) "
            f"人物:{','.join(top_speakers)} | 示例:{' ; '.join(samples)}"
        )

    return json.dumps(
        {"ok": True, "movie": canonical_name, "sections": sections},
        ensure_ascii=False,
    )


@tool
def search_dialogue(
    keyword: str = "",
    movie_name: str = "",
    character: str = "",
    limit: int = 10,
) -> str:
    """在台词库中按关键词和可选角色搜索台词。
    【自动升级】若影片已进入全片 Whisper 精确索引库（asr_indexed=true），自动直查毫秒级全量对白库（不漏句、含精确起止秒数），无需再反复猜测旧 TXT 漏词！

    Args:
        keyword: 台词关键词，多个核心词可用空格分隔（AND匹配），例如 "写过 诗" 或 "马什么梅"。
        movie_name: 可选，限定搜索哪部电影（例如 "夏洛特烦恼"）；留空 "" 表示搜索全库。
        character: 可选，说话人过滤（模糊包含匹配），留空表示不限制。
        limit: 最多返回条数（1~20之间，默认 10）。
    """
    terms = [t.strip() for t in keyword.split() if t.strip()]
    char_filter = character.strip()
    if not terms and not char_filter:
        return json.dumps(
            {"ok": False, "error": "请至少提供 keyword 或 character 中的一项。"},
            ensure_ascii=False,
        )

    indexed_map = _get_indexed_movies_map()
    try:
        if movie_name.strip():
            canonical_name = resolve_movie(movie_name).name
            target_names = [canonical_name]
        else:
            all_assets = discover_movies()
            target_names = [
                name
                for name, asset in all_assets.items()
                if (name in indexed_map)
                or (asset.transcript_path and asset.transcript_path.exists())
            ]
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    safe_limit = max(1, min(20, int(limit)))
    matches: list[str] = []
    any_indexed = False
    all_indexed = True

    conn = sqlite3.connect(str(INDEX_DB_PATH), timeout=10.0) if INDEX_DB_PATH.exists() else None
    try:
        for m_name in target_names:
            if conn is not None and m_name in indexed_map:
                any_indexed = True
                sql = [
                    "SELECT line_uid, start_sec, end_sec, gap_after_sec, speaker, text",
                    "FROM movie_lines WHERE movie_name = ?",
                ]
                params: list = [m_name]
                if char_filter:
                    sql.append("AND speaker LIKE ?")
                    params.append(f"%{char_filter}%")
                for t in terms:
                    sql.append("AND (text LIKE ? OR raw_asr_text LIKE ?)")
                    params.extend([f"%{t}%", f"%{t}%"])
                sql.append("ORDER BY start_sec LIMIT ?")
                params.append(safe_limit + 5)

                rows = conn.execute(" ".join(sql), params).fetchall()
                for r in rows:
                    matches.append(
                        f"{r[0]} | {m_name} | {r[1]}-{r[2]}s(gap_a={r[3]}) | {r[4]}: {r[5]}"
                    )
            else:
                all_indexed = False
                try:
                    _, dlgs = load_movie_dialogues(m_name)
                except FileNotFoundError:
                    continue
                for item in dlgs:
                    if char_filter and char_filter not in item.speaker:
                        continue
                    if terms and not all(t in item.text for t in terms):
                        continue
                    matches.append(
                        f"txt:{item.line_id} | {m_name} | {item.start_sec}s({item.time_str}) | {item.speaker}: {item.text}"
                    )
    finally:
        if conn is not None:
            conn.close()

    if not matches:
        return json.dumps(
            {
                "ok": True,
                "asr_indexed": all_indexed and any_indexed,
                "total": 0,
                "matches": [],
                "hint": "未找到匹配台词。建议缩短 keyword、去掉 character 限制，或用 semantic_search_lines 按口语语义搜索。",
            },
            ensure_ascii=False,
        )

    sliced = matches[:safe_limit]
    res: dict = {
        "ok": True,
        "asr_indexed": all_indexed and any_indexed,
        "total": len(matches),
        "matches": sliced,
    }
    if all_indexed and any_indexed:
        res["tip"] = "结果来自全片 Whisper 毫秒级精确索引库，可直接用 get_dialogue_context 查看完整前后场景与精确起止秒数。"
    return json.dumps(res, ensure_ascii=False)


@tool
def get_dialogue_context(
    movie_name: str, center_sec: float, window_sec: int = 35
) -> str:
    """获取某部电影在指定时间点前后窗口内的连续对话与场景边界。
    【自动升级】若影片已进入全片 Whisper SQLite 索引库，直接返回毫秒级精校逐句起止时间与句后停顿（asr_verified=true），
    可直接用于确定精确剪辑入出点，无需再重复调用 transcribe_audio_window！

    Args:
        movie_name: 电影名称，例如 "夏洛特烦恼"。
        center_sec: 查询中心时间点（秒），通常取自 search_dialogue 或 get_movie_outline。
        window_sec: 前后展开的半径秒数（5~120之间，默认 35 秒）。
    """
    try:
        canonical_name = resolve_movie(movie_name).name
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    safe_center = max(0.0, float(center_sec))
    safe_window = max(5, min(120, int(window_sec)))
    start_bound = round(max(0.0, safe_center - safe_window), 2)
    end_bound = round(safe_center + safe_window, 2)

    indexed_map = _get_indexed_movies_map()
    if INDEX_DB_PATH.exists() and canonical_name in indexed_map:
        conn = sqlite3.connect(str(INDEX_DB_PATH), timeout=10.0)
        try:
            in_rows = conn.execute(
                """
                SELECT line_uid, start_sec, end_sec, gap_after_sec, speaker, text
                FROM movie_lines
                WHERE movie_name = ? AND start_sec BETWEEN ? AND ?
                ORDER BY start_sec
                """,
                (canonical_name, start_bound, end_bound),
            ).fetchall()
            prev_row = conn.execute(
                """
                SELECT start_sec, end_sec, speaker, text
                FROM movie_lines
                WHERE movie_name = ? AND start_sec < ?
                ORDER BY start_sec DESC LIMIT 1
                """,
                (canonical_name, start_bound),
            ).fetchone()
            next_row = conn.execute(
                """
                SELECT start_sec, end_sec, speaker, text
                FROM movie_lines
                WHERE movie_name = ? AND start_sec > ?
                ORDER BY start_sec ASC LIMIT 1
                """,
                (canonical_name, end_bound),
            ).fetchone()
        finally:
            conn.close()

        lines = [
            f"[{r[1]}-{r[2]}s | gap_after={r[3]}s] {r[4]}: {r[5]}" for r in in_rows
        ]
        return json.dumps(
            {
                "ok": True,
                "movie": canonical_name,
                "source": "whisper_sqlite_index",
                "asr_verified": True,
                "window_sec": [start_bound, end_bound],
                "prev_before_window": (
                    f"[{prev_row[0]}-{prev_row[1]}s] {prev_row[2]}: {prev_row[3]}"
                    if prev_row
                    else None
                ),
                "lines": lines,
                "next_after_window": (
                    f"[{next_row[0]}-{next_row[1]}s] {next_row[2]}: {next_row[3]}"
                    if next_row
                    else None
                ),
                "cutting_tip": (
                    "以上时间戳已由全片 Whisper 精校到 0.01s，无需再调用 transcribe_audio_window！"
                    "直接取目标首句 start_sec - 0.3s 至末句 end_sec + 0.4s，确保不侵入下一场无关台词的 start_sec。"
                ),
            },
            ensure_ascii=False,
        )

    # 未入库影片回退至原始 TXT
    try:
        _, dialogues = load_movie_dialogues(canonical_name)
    except FileNotFoundError as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    in_window = [
        asdict(d) for d in dialogues if start_bound <= d.start_sec <= end_bound
    ]
    before_list = [d for d in dialogues if d.start_sec < start_bound]
    after_list = [d for d in dialogues if d.start_sec > end_bound]

    return json.dumps(
        {
            "ok": True,
            "movie": canonical_name,
            "source": "raw_txt",
            "asr_verified": False,
            "window_sec": [start_bound, end_bound],
            "prev_before_window": asdict(before_list[-1]) if before_list else None,
            "lines": in_window,
            "next_after_window": asdict(after_list[0]) if after_list else None,
            "cutting_tip": "本片尚未建全片 Whisper 索引，定界前请调用一次 transcribe_audio_window 做毫秒级听音精校。",
        },
        ensure_ascii=False,
    )
