# 电影解析脚本--升级为面向100部电影可拓展、且专门针对第0步痛点做过优化的工具库
# ① 用langchain的@tool 取代手写Pydantic JSON拼装： @tool 装饰的函数，langchain自动提取函数名，类型标注，和文档字符串，生成Tool Schema；
# ② 新增get_movie_outline 按照每10分钟为一个时间切片，自动汇总每个时间段的高频说话人+首/中/尾 3条代表性台词，子智能体只要调一次get_movie_outline,就能像看电影目录一样看透全片
"""剧本解析与多电影台词检索工具层（供 script-researcher 子智能体使用）。"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_core.tools import tool

from movie_editor_agent.config import discover_movies, resolve_movie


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


def _seconds_to_time_str(sec: int) -> str:
    h, rem = divmod(max(0, sec), 3600)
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

        # 1. 识别时间戳行（兼容独立行和 "夏洛   00:07:54" 脏行）
        m_time = PURE_TIME_RE.match(line) or DIRTY_TIME_RE.match(line)
        if m_time:
            pending_time = m_time.group(1)
            continue

        # 2. 解析说话人与台词（兼容中英文冒号与缺失说话人）
        m_dlg = DIALOGUE_RE.match(line)
        if m_dlg:
            speaker = m_dlg.group(1).strip()
            text = m_dlg.group(2).strip()
            speaker = SPEAKER_ALIASES.get(speaker, speaker)
        else:
            speaker = "未知"
            text = line

        # 3. 绑定时间戳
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


# ============================================================
# 以下是暴露给 DeepAgents 使用的 4 个 @tool 工具
# ============================================================


@tool
def list_movies() -> str:
    """列出本地媒体库中当前可用的所有电影，以及是否具备视频文件、台词文件和台词总条数。"""
    movies = discover_movies()
    if not movies:
        return json.dumps(
            {"ok": False, "movies": [], "error": "本地媒体库为空。"}, ensure_ascii=False
        )

    items = []
    for name, asset in movies.items():
        info: dict = {
            "movie_name": name,
            "has_video": bool(asset.video_path and asset.video_path.exists()),
            "has_transcript": bool(
                asset.transcript_path and asset.transcript_path.exists()
            ),
        }
        if info["has_transcript"]:
            _, dlgs = load_movie_dialogues(name)
            info["dialogue_count"] = len(dlgs)
            if dlgs:
                info["time_span"] = f"{dlgs[0].time_str} ~ {dlgs[-1].time_str}"
        items.append(info)

    return json.dumps(
        {"ok": True, "total": len(items), "movies": items}, ensure_ascii=False, indent=2
    )


@tool
def get_movie_outline(movie_name: str, chunk_minutes: int = 10) -> str:
    """按时间切片生成指定电影的分场剧情概览（Outline）。
    当用户描述的是一段模糊剧情（例如“在教室念诗”“某场冲突戏”）而不是精确台词原话时，
    请优先调用此工具快速锁定目标场景所在的时间段，再配合搜索和上下文工具精确定位。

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

        # 统计本段最活跃的前 6 位角色
        speaker_counts = Counter(d.speaker for d in items if d.speaker != "未知")
        top_speakers = [name for name, _ in speaker_counts.most_common(6)]

        # 均匀抽取本段首、中、尾最多 3 条代表性台词
        if len(items) <= 3:
            sample_items = items
        else:
            sample_indices = [0, len(items) // 2, len(items) - 1]
            sample_items = [items[i] for i in sample_indices]

        samples = [
            f"[{d.time_str}/{d.start_sec}s] {d.speaker}: {d.text}" for d in sample_items
        ]
        sections.append(
            {
                "time_range": f"{_seconds_to_time_str(start_s)} ~ {_seconds_to_time_str(end_s)}",
                "sec_range": [start_s, end_s],
                "dialogue_count": len(items),
                "active_speakers": top_speakers,
                "sample_lines": samples,
            }
        )

    return json.dumps(
        {
            "ok": True,
            "movie_name": canonical_name,
            "chunk_minutes": safe_chunk_min,
            "sections": sections,
        },
        ensure_ascii=False,
        indent=2,
    )


@tool
def search_dialogue(
    keyword: str = "",
    movie_name: str = "",
    character: str = "",
    limit: int = 10,
) -> str:
    """在台词库中按关键词和可选角色搜索台词，返回匹配的台词及其时间戳(start_sec)。

    Args:
        keyword: 台词关键词，多个核心词可用空格分隔（AND匹配），例如 "写过 诗" 或 "马什么梅"。
        movie_name: 可选，限定搜索哪部电影（例如 "夏洛特烦恼"）；留空字符串 "" 表示搜索全库所有电影。
        character: 可选，说话人过滤（模糊包含匹配），例如 "夏洛"、"王老师"；留空表示不限制。
        limit: 最多返回条数（1~30之间，默认 10）。
    """
    terms = [t.strip() for t in keyword.split() if t.strip()]
    char_filter = character.strip()
    if not terms and not char_filter:
        return json.dumps(
            {"ok": False, "error": "请至少提供 keyword 或 character 中的一项。"},
            ensure_ascii=False,
        )

    try:
        if movie_name.strip():
            canonical_name, _ = load_movie_dialogues(movie_name)
            target_names = [canonical_name]
        else:
            target_names = [
                name
                for name, asset in discover_movies().items()
                if asset.transcript_path and asset.transcript_path.exists()
            ]
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    safe_limit = max(1, min(30, int(limit)))
    matches = []

    for m_name in target_names:
        _, dlgs = load_movie_dialogues(m_name)
        for item in dlgs:
            if char_filter and char_filter not in item.speaker:
                continue
            if terms and not all(t in item.text for t in terms):
                continue
            row = asdict(item)
            row["movie_name"] = m_name
            matches.append(row)

    if not matches:
        return json.dumps(
            {
                "ok": True,
                "total_matches": 0,
                "matches": [],
                "hint": "未找到匹配台词。建议：1) 改用 get_movie_outline 先看整片大纲锁定时间段；2) 缩短 keyword 或去掉 character 限制重搜。",
            },
            ensure_ascii=False,
            indent=2,
        )

    sliced = matches[:safe_limit]
    res: dict = {
        "ok": True,
        "total_matches": len(matches),
        "returned": len(sliced),
        "matches": sliced,
    }
    if len(matches) > safe_limit:
        res["hint"] = (
            f"共有 {len(matches)} 条匹配，当前仅返回前 {safe_limit} 条，可补充 keyword 或限定 character/movie_name。"
        )
    return json.dumps(res, ensure_ascii=False, indent=2)


@tool
def get_dialogue_context(movie_name: str, center_sec: int, window_sec: int = 40) -> str:
    """获取某部电影在指定时间点前后一定窗口内的连续对话，以及窗口前后的边界锚点。

    Args:
        movie_name: 电影名称，例如 "夏洛特烦恼"。
        center_sec: 查询中心时间点（秒），通常取自 search_dialogue 或 get_movie_outline。
        window_sec: 前后展开的半径秒数（5~180之间，默认 40 秒）。
    """
    try:
        canonical_name, dialogues = load_movie_dialogues(movie_name)
    except (ValueError, FileNotFoundError) as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    safe_center = max(0, int(center_sec))
    safe_window = max(5, min(180, int(window_sec)))
    start_bound = max(0, safe_center - safe_window)
    end_bound = safe_center + safe_window

    in_window = [
        asdict(d) for d in dialogues if start_bound <= d.start_sec <= end_bound
    ]
    before_list = [d for d in dialogues if d.start_sec < start_bound]
    after_list = [d for d in dialogues if d.start_sec > end_bound]

    return json.dumps(
        {
            "ok": True,
            "movie_name": canonical_name,
            "query_center_sec": safe_center,
            "window_range_sec": [start_bound, end_bound],
            "prev_dialogue_before_window": (
                asdict(before_list[-1]) if before_list else None
            ),
            "dialogues_in_window": in_window,
            "next_dialogue_after_window": asdict(after_list[0]) if after_list else None,
        },
        ensure_ascii=False,
        indent=2,
    )
