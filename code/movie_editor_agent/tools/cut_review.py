"""用原片音轨复核对白切点，并检查片段边缘的短暂换镜。"""

from __future__ import annotations

import math
import re
import sqlite3
import threading
from contextlib import closing
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np

from faster_whisper.vad import VadOptions, get_speech_timestamps

from movie_editor_agent.config import DATA_DIR
from movie_editor_agent.dialogue_engine.retrieval import _plain, keyword_kind
from movie_editor_agent.dialogue_engine.timing import REVIEW_CACHE_VERSION, within_dialogue_duration
from movie_editor_agent.render_run import check_cancelled, run_media
from movie_editor_agent.tools.asr_tools import _ASR_LOCK, _get_whisper_model

try:
    from pypinyin import Style, lazy_pinyin

    _HAS_PYPINYIN = True
except ImportError:
    _HAS_PYPINYIN = False


_RATE = 16000
PICTURE_FPS = 25
_CONTEXT = 2.0
_VOICED_MARGIN = 0.06
_SOUND_ALIASES = str.maketrans("呀她說對這個為麼裡國開來過沒錯", "啊他说对这个为么里国开来过没错")
CACHE_DB_PATH = DATA_DIR / "index" / "cut_review_cache.sqlite"
_CACHE_LOCK = threading.Lock()


@dataclass(frozen=True)
class Word:
    text: str
    start: float
    end: float
    probability: float


@dataclass(frozen=True)
class Evidence:
    words: tuple[Word, ...]
    speech: tuple[tuple[float, float], ...]
    language: str
    language_probability: float


@dataclass(frozen=True)
class CutReview:
    status: str
    start_sec: float
    end_sec: float
    speech_start_sec: float | None
    speech_end_sec: float | None
    language: str
    transcript: str
    reason: str


@lru_cache(maxsize=192)
def _evidence(
    path: Path, start: float, end: float, file_stamp: tuple[int, int]
) -> Evidence:
    """只在本机读取该切点附近的原片音轨，文件变化时重新识别。"""
    audio = run_media(
        [
            "ffmpeg", "-v", "error", "-ss", f"{start:.3f}", "-i", str(path),
            "-t", f"{end - start:.3f}", "-map", "0:a:0",
            "-ac", "1", "-ar", str(_RATE), "-f", "f32le", "-",
        ],
        capture_output=True, timeout=45, check=True,
    )
    pcm = np.frombuffer(audio.stdout, dtype=np.float32)
    if not pcm.size:
        return Evidence((), (), "", 0.0)

    with _ASR_LOCK:
        check_cancelled()
        model, _ = _get_whisper_model()
        segments, info = model.transcribe(
            pcm, language=None, beam_size=4, temperature=0,
            word_timestamps=True, vad_filter=False,
            condition_on_previous_text=False,
        )
        words = tuple(
            Word(w.word.strip(), float(w.start) + start, float(w.end) + start, w.probability)
            for seg in segments for w in (seg.words or ()) if _plain(w.word)
        )
        speech = tuple(
            (start + x["start"] / _RATE, start + x["end"] / _RATE)
            for x in get_speech_timestamps(
                pcm, VadOptions(min_speech_duration_ms=80, min_silence_duration_ms=160, speech_pad_ms=0)
            )
        )
    return Evidence(words, speech, info.language, info.language_probability)


def _normalize(text: str) -> str:
    # 这几组同音字不影响用音轨定位台词边界。
    return _plain(text).translate(_SOUND_ALIASES)


@lru_cache(maxsize=4096)
def _syllables(text: str) -> tuple[str, ...]:
    """用拼音音节抹平 Whisper 偶发输出的繁体/同音字差异，保留音节级严格匹配。"""
    if not _HAS_PYPINYIN:
        return ()
    norm = _normalize(text)
    if not norm or not re.search(r"[\u4e00-\u9fff]", norm):
        return ()
    return tuple(lazy_pinyin(norm, style=Style.NORMAL))


def _heard_near(words: tuple[Word, ...], start: float, end: float) -> str:
    near = [w.text for w in words if w.end >= start - 0.35 and w.start <= end + 0.35]
    return "".join(near)[:80]


def _init_cache_db(db: sqlite3.Connection) -> None:
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS cut_review_cache (
            cache_version INTEGER NOT NULL,
            video_name TEXT NOT NULL,
            video_size INTEGER NOT NULL,
            video_mtime_ns INTEGER NOT NULL,
            text TEXT NOT NULL,
            indexed_start REAL NOT NULL,
            indexed_end REAL NOT NULL,
            line_uid TEXT NOT NULL DEFAULT '',
            status TEXT NOT NULL,
            speech_start_sec REAL,
            speech_end_sec REAL,
            left_sec REAL,
            right_sec REAL,
            language TEXT NOT NULL DEFAULT '',
            transcript TEXT NOT NULL DEFAULT '',
            reason TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (
                cache_version, video_name, video_size, video_mtime_ns,
                text, indexed_start, indexed_end
            )
        )
        """
    )
    db.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_cut_review_uid_status
        ON cut_review_cache(cache_version, status, line_uid)
        """
    )


def _cache_lookup(
    video_name: str,
    file_stamp: tuple[int, int],
    text: str,
    indexed: tuple[float, float],
) -> tuple | None:
    if not CACHE_DB_PATH.exists():
        return None
    key = (
        REVIEW_CACHE_VERSION,
        video_name,
        file_stamp[0],
        file_stamp[1],
        text,
        round(indexed[0], 3),
        round(indexed[1], 3),
    )
    try:
        with closing(sqlite3.connect(str(CACHE_DB_PATH), timeout=10.0)) as db:
            _init_cache_db(db)
            return db.execute(
                """
                SELECT status, speech_start_sec, speech_end_sec, left_sec, right_sec,
                       language, transcript, reason
                FROM cut_review_cache
                WHERE cache_version = ? AND video_name = ? AND video_size = ?
                  AND video_mtime_ns = ? AND text = ?
                  AND indexed_start = ? AND indexed_end = ?
                """,
                key,
            ).fetchone()
    except sqlite3.Error:
        return None


def _cache_store(
    video_name: str,
    file_stamp: tuple[int, int],
    text: str,
    indexed: tuple[float, float],
    line_uid: str,
    status: str,
    speech_start: float | None,
    speech_end: float | None,
    left: float | None,
    right: float | None,
    language: str,
    transcript: str,
    reason: str,
) -> None:
    CACHE_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    uid_clean = (line_uid or "").strip()
    try:
        with _CACHE_LOCK, closing(sqlite3.connect(str(CACHE_DB_PATH), timeout=15.0)) as db:
            _init_cache_db(db)
            with db:
                if uid_clean:
                    db.execute(
                        "DELETE FROM cut_review_cache WHERE cache_version = ? AND line_uid = ?",
                        (REVIEW_CACHE_VERSION, uid_clean),
                    )
                db.execute(
                    """
                    INSERT OR REPLACE INTO cut_review_cache (
                        cache_version, video_name, video_size, video_mtime_ns,
                        text, indexed_start, indexed_end, line_uid,
                        status, speech_start_sec, speech_end_sec, left_sec, right_sec,
                        language, transcript, reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        REVIEW_CACHE_VERSION,
                        video_name,
                        file_stamp[0],
                        file_stamp[1],
                        text,
                        round(indexed[0], 3),
                        round(indexed[1], 3),
                        uid_clean,
                        status,
                        speech_start,
                        speech_end,
                        left,
                        right,
                        language,
                        transcript,
                        reason,
                    ),
                )
    except sqlite3.Error:
        pass


_CONFUSABLE_INITIALS = (
    ("zh", "z"),
    ("ch", "c"),
    ("sh", "s"),
    ("l", "n", "r"),
    ("f", "h"),
    ("b", "p"),
    ("d", "t"),
    ("g", "k"),
)


def _near_syllable(x: str, y: str) -> bool:
    """判断两个拼音音节是否属于常见口音/Whisper 单字音近混淆（如 l/n、r/n、平翘舌、前后鼻音）。"""
    if x == y:
        return True
    if not x or not y:
        return False
    for group in _CONFUSABLE_INITIALS:
        hx = next((g for g in group if x.startswith(g)), None)
        hy = next((g for g in group if y.startswith(g)), None)
        if hx and hy:
            return True
    rx, ry = x.rstrip("g"), y.rstrip("g")
    return len(rx) >= 2 and len(ry) >= 2 and rx[-2:] == ry[-2:]


def _spoken(text: str):
    return _syllables(text) or tuple(_normalize(text))


def _matches_edges(target: str, heard: str) -> bool:
    """首尾不能靠中间的高相似度补分。允许同音字、相同位置轻声助词，以及长句单字口音音近偏差。"""
    a, b = _spoken(target), _spoken(heard)
    if not a or not b:
        return False
    if a == b:
        return True
    if min(len(a), len(b)) < 3:
        return False
    soft = {"a", "ya", "ne", "la", "le", "ba", "ma", "o", "ei", "啊", "呀", "呢", "啦", "了", "吧", "吗", "哦", "呗"}
    if a[-1] in soft and b[-1] in soft:
        a, b = a[:-1], b[:-1]
    elif len(a) >= 6 and len(b) >= 5 and a[-1] in soft and len(b) <= len(a):
        # 较长整句末尾的轻声语气词（如“啊/呀/呢”）常被独立听审省略，在主体首尾与全句实词吻合时允许豁免。
        a_trim = a[:-1]
        if a_trim[:2] == b[:2] and a_trim[-2:] == b[-2:] and SequenceMatcher(None, a_trim, b, autojunk=False).ratio() >= 0.80:
            return True
    if len(a) != len(b) and (a[:len(b)] == b or b[:len(a)] == a or
                            a[-len(b):] == b or b[-len(a):] == a):
        return False
    n = 2 if len(a) >= 6 else 1
    ratio = SequenceMatcher(None, a, b, autojunk=False).ratio()
    if a[:n] == b[:n] and a[-n:] == b[-n:]:
        return ratio >= (.80 if len(a) < 9 else .76)
    # >=10 音节长句：在严格排除吞头/吞尾/邻句渗入后，允许首端或尾端单字常见音近混淆（另一端与紧邻音节须完全吻合）
    if len(a) >= 10 and len(b) >= 10:
        if len(a) == len(b):
            near_bonus = sum(0.5 for x, y in zip(a, b) if x != y and _near_syllable(x, y)) / len(a)
            eff_ratio = ratio + near_bonus
            head_1_ok = (
                (_near_syllable(a[0], b[0]) and a[1:3] == b[1:3])
                or (a[0] == b[0] and _near_syllable(a[1], b[1]) and a[2:4] == b[2:4])
            ) and a[-2:] == b[-2:]
            tail_1_ok = a[:2] == b[:2] and (
                (_near_syllable(a[-1], b[-1]) and a[-3:-1] == b[-3:-1])
                or (a[-1] == b[-1] and _near_syllable(a[-2], b[-2]) and a[-4:-2] == b[-4:-2])
            )
            if (head_1_ok or tail_1_ok) and eff_ratio >= 0.85 and ratio >= 0.82:
                return True
        elif abs(len(a) - len(b)) == 1 and a[0] == b[0] and a[-2:] == b[-2:] and ratio >= 0.90:
            # 句首首字与句尾两字均严格一致，仅句内多/少 1 个口语虚字（如“你姑妈…” vs “你这姑妈…”）
            return True
    return False


def _match_words(wanted: str, words: tuple[Word, ...], start: float, end: float, speech=()):
    """在索引时间附近找连续词，避免匹配到邻近的同一句。"""
    target = _normalize(wanted)
    target_py = _syllables(wanted)
    best = None
    for first, word in enumerate(words):
        late = word.start > start + .55
        # 短答的索引有时包含前面的停顿。只有索引内确有独立语音段才允许后移。
        if late and not (len(target) <= 4 and word.start < end and
                         any(start + .35 < s < end and s-.18 <= word.start <= s+.20
                             and e <= end+.25 for s, e in speech)):
            continue
        if word.end < start - .28:
            continue
        text = ""
        for last in range(first, len(words)):
            tail = words[last]
            text += _normalize(tail.text)
            if len(text) > len(target) + max(2, len(target) // 3):
                break
            if tail.start > end + .36:
                break
            if tail.end < end - (1.9 if len(target) >= 6 else .6):
                continue
            score = SequenceMatcher(None, target, text, autojunk=False).ratio()
            min_score = 1.0 if len(target) <= 3 else .8 if len(target) < 9 else .74
            if score < min_score and target_py:
                heard_py = _syllables(text)
                if heard_py:
                    py_score = SequenceMatcher(None, target_py, heard_py, autojunk=False).ratio()
                    score = max(score, py_score)
            if (score < min_score or not _matches_edges(target, text)
                    or median(w.probability for w in words[first:last + 1]) < .42):
                continue
            distance = abs(word.start - start) + abs(tail.end - end)
            rank = score + .45 * (_spoken(target) == _spoken(text)) - .08 * min(2.5, distance)
            if best is None or rank > best[0]:
                best = (rank, first, last)
    return None if best is None else best[1:]


def _locate(path, stamp, text, raw, indexed, duration):
    """优先保留上下文定位。识别漏句时换窗口再听，仍要求首尾和置信度通过。"""
    start, end = indexed
    first = None
    for before, after, method in ((_CONTEXT, _CONTEXT, "常规"), (3.85, 3.65, "扩展"), (.25, .25, "局部")):
        check_cancelled()
        evidence = _evidence(path, round(max(0., start-before), 3),
                             round(min(duration, end+after), 3), stamp)
        first = first or evidence
        words = evidence.words
        match = _match_words(text, words, start, end, evidence.speech)
        if match is None and raw and _normalize(raw) != _normalize(text) and _matches_edges(text, raw):
            match = _match_words(raw, words, start, end, evidence.speech)
            if match and not _matches_edges(text, "".join(w.text for w in words[match[0]:match[1]+1])):
                match = None
        if match is None:
            continue
        head, tail = words[match[0]], words[match[1]]
        # 重复转写有时把整串尾词叠在同一时刻，文字再吻合也没有可用的切点。
        aligned = words[match[0]:match[1]+1]
        if head.end <= head.start or tail.end <= tail.start or sum(w.end <= w.start for w in aligned) > 1:
            continue
        if head.start < start - .72 or tail.end > end + 1.20:
            continue
        # 快速重复的音节容易被模型缩并或扩写，跨进相邻发言时只能重听独立窗口。
        if re.fullmatch(r"(.{1,4})\1{1,}", _normalize(text)) and (
            head.start < start - .25 or tail.end > end + .15
        ):
            continue
        return evidence, match, method
    return first, None, ""


def _foreign_bounds(evidence: Evidence, start: float, end: float):
    # 外语对白与中文译文无法逐字匹配。要求语言证据和索引区间内的独立说话段。
    if evidence.language_probability < .72 or not evidence.words:
        return None
    speech = evidence.speech
    selected = [i for i, (s, e) in enumerate(speech) if min(e, end) - max(s, start) >= .12]
    if not selected or selected != list(range(selected[0], selected[-1] + 1)):
        return None
    first, last = selected[0], selected[-1]
    left = speech[first - 1][1] if first else 0.0
    right = speech[last + 1][0] if last + 1 < len(speech) else math.inf
    spoken_start, spoken_end = speech[first][0], speech[last][1]
    if not (start - .6 <= spoken_start <= start + .6 and end - .55 <= spoken_end <= end + 1.1):
        return None
    words = [
        w for w in evidence.words
        if w.start < spoken_end and w.end > spoken_start and w.probability >= .35
    ]
    if not words:
        return None
    spoken_start = max(left, min(spoken_start, max(words[0].start, spoken_start - .28)))
    spoken_end = min(right, max(spoken_end, min(words[-1].end, spoken_end + .16)))
    return spoken_start, spoken_end, left, right, "".join(w.text + " " for w in words).strip()


def _build_cut_review(
    status: str,
    proposed: tuple[float, float],
    duration: float,
    spoken_start: float | None,
    spoken_end: float | None,
    left: float | None,
    right: float | None,
    language: str,
    transcript: str,
    reason: str,
) -> CutReview:
    if status == "needs_review" or spoken_start is None or spoken_end is None:
        return CutReview("needs_review", *proposed, None, None, language, transcript, reason)
    left_bound = 0.0 if left is None else left
    right_bound = duration if right is None else right
    if status == "matched_local":
        # 缓存仅保存原片证据，每次用当前计划的缓冲和间隙重新限幅。
        left_bound = max(left_bound, proposed[0])
        right_bound = min(right_bound, proposed[1])
        spoken_start = max(spoken_start, left_bound)
        spoken_end = min(spoken_end, right_bound)
        if spoken_end <= spoken_start:
            return CutReview("needs_review", *proposed, None, None, language, transcript, "独立音频与当前范围不重合")
        status = "matched_words"
    # 保留已有的安静缓冲。两句紧连时收在词边界，不跨进邻句。
    cut_start = max(0.0, left_bound, spoken_start - .30, min(proposed[0], spoken_start - _VOICED_MARGIN))
    cut_end = min(duration, right_bound, spoken_end + .32, max(proposed[1], spoken_end + _VOICED_MARGIN))
    return CutReview(
        status, round(cut_start, 3), round(cut_end, 3),
        round(spoken_start, 3), round(spoken_end, 3), language, transcript, reason,
    )


def review_cut(
    path: Path,
    text: str,
    indexed: tuple[float, float],
    proposed: tuple[float, float],
    duration: float,
    *,
    line_uid: str = "",
    raw_asr_text: str = "",
) -> CutReview:
    start, end = indexed
    stat = path.stat()
    file_stamp = (stat.st_size, stat.st_mtime_ns)
    if end - start + 7.5 > 120:
        return CutReview("needs_review", *proposed, None, None, "", "", "台词音频窗口过长")

    cached = _cache_lookup(path.name, file_stamp, text, indexed)
    if cached is not None:
        return _build_cut_review(
            cached[0], proposed, duration, cached[1], cached[2],
            cached[3], cached[4], cached[5], cached[6], cached[7],
        )

    evidence, match, window = _locate(path, file_stamp, text, raw_asr_text, indexed, duration)
    words = evidence.words

    if match is not None:
        first, last = match
        spoken_start, spoken_end = words[first].start, words[last].end
        left = words[first - 1].end if first else 0.0
        right = words[last + 1].start if last + 1 < len(words) else duration
        matched = words[first:last + 1]
        transcript = "".join(w.text for w in matched)
        # Whisper 在很短的台词附近可能把静音吸收到首字或尾字。用独立语音段限制异常延伸。
        islands = [(s, e) for s, e in evidence.speech if min(e, end) - max(s, start) >= .1]
        if islands:
            voice_start, voice_end = islands[0][0], islands[-1][1]
            prev_end = max((e for _, e in evidence.speech if e < voice_start), default=None)
            if (prev_end is not None and voice_start - prev_end >= .28
                    and 0 <= voice_start - spoken_start <= .10 and left >= spoken_start - .025):
                left = max(prev_end + .06, spoken_start - .08)
            if start - .55 <= voice_start <= start + .38 and spoken_start < voice_start - .35:
                spoken_start = voice_start
            if voice_end <= end + .28 and spoken_end > voice_end + .38:
                spoken_end = min(spoken_end, max(voice_end + .09, end))
            # 下个词的时间戳可能抢走尾音。仅在索引内有独立语音段和后续静音时恢复。
            if (spoken_end <= right < voice_end <= min(end, right + .16)
                    and any(.16 <= s - voice_end <= .8 for s, _ in evidence.speech)):
                spoken_end = voice_end
                right = min(end, voice_end + .04)
            # 句末短助词常被 Whisper 拉长到下个说话人开口，取助词附近的语音岛。
            tail = words[last]
            if tail.end - tail.start > .65 and len(_normalize(tail.text)) == 1:
                nearby = next((e for s, e in islands if s <= tail.start + .12 <= e + .18), None)
                if nearby and nearby + .38 < spoken_end:
                    spoken_end = min(spoken_end, max(nearby + .12, tail.start + .22))
        method = "matched_local" if window == "局部" else "matched_words"
        reason = f"原音轨{window}窗口匹配，待编码后核对实切音频"
    elif evidence.language not in ("", "zh", "yue") and (foreign := _foreign_bounds(evidence, start, end)):
        spoken_start, spoken_end, left, right, transcript = foreign
        method = "translated_speech"
        reason = "按索引时间与独立外语语音段校准边界"
    else:
        heard = _heard_near(words, start, end)
        reason = (
            f"原音轨实际听到「{heard}」，与剧本「{text}」未可靠对齐，必须换句"
            if heard
            else f"原音轨在该区间未识别出与「{text}」匹配的台词，必须换句"
        )
        _cache_store(
            path.name, file_stamp, text, indexed, line_uid,
            "needs_review", None, None, None, None, evidence.language, heard, reason,
        )
        return CutReview(
            "needs_review", *proposed, None, None, evidence.language, heard, reason,
        )

    if (
        spoken_start < start - .72 or spoken_end > end + 1.20
        or spoken_start < left - .025 or spoken_end > right + .025
        or spoken_start >= spoken_end
    ):
        reason = f"词级时间戳与邻句冲突或偏离索引过大（听到「{transcript}」），必须换句"
        _cache_store(
            path.name, file_stamp, text, indexed, line_uid,
            "needs_review", None, None, None, None, evidence.language, transcript, reason,
        )
        return CutReview(
            "needs_review", *proposed, None, None, evidence.language, transcript, reason,
        )
    # 短句的首音常被分给前一个词。只恢复原索引内至多 60ms，并用实际成片二次听审。
    if (method == "matched_words" and end - start <= 1.2
            and 0 < spoken_start - start <= .10 and left > start):
        left = max(start, left - .06)
    _cache_store(
        path.name, file_stamp, text, indexed, line_uid,
        method, spoken_start, spoken_end, left, right, evidence.language, transcript, reason,
    )
    return _build_cut_review(
        method, proposed, duration, spoken_start, spoken_end, left, right,
        evidence.language, transcript, reason,
    )


def _segment_pcm(path: Path):
    audio = run_media(
        ["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ac", "1",
         "-ar", str(_RATE), "-f", "f32le", "-"],
        capture_output=True, timeout=30, check=True,
    )
    return np.frombuffer(audio.stdout, dtype=np.float32)


def _collapse_hallucination_repeats(text: str) -> str:
    """截断 Whisper 在静音尾段偶发的连续短语复读循环（4 次及以上连续重复短语折叠为 1 次）。"""
    if not text:
        return ""
    return re.sub(r"(.{2,12}?)\1{3,}", r"\1", text)


def hear_segment(path: Path) -> str:
    """仅听编码后的独立音频，不给原文提示，也不带前后片段，避免上下文补全漏字。"""
    return _isolated_transcript(_segment_pcm(path).tobytes())


def hear_window(path: Path, start_sec: float, end_sec: float) -> str:
    """直接截取原片指定区间的单声道 PCM 执行同款独立听审（用于自动换句预检）。"""
    dur = round(end_sec - start_sec, 3)
    if dur <= 0:
        return ""
    audio = run_media(
        [
            "ffmpeg", "-v", "error", "-ss", f"{start_sec:.3f}", "-t", f"{dur:.3f}",
            "-i", str(path), "-map", "0:a:0", "-ac", "1", "-ar", str(_RATE), "-f", "f32le", "-",
        ],
        capture_output=True, timeout=30, check=True,
    )
    return _isolated_transcript(audio.stdout)


@lru_cache(maxsize=96)
def _isolated_transcript(audio: bytes):
    pcm = np.frombuffer(audio, dtype=np.float32)
    if not pcm.size:
        return ""
    pad_samples = _RATE // 5
    max_valid_start = (len(pcm) + pad_samples) / _RATE + 0.15
    with _ASR_LOCK:
        check_cancelled()
        model, _ = _get_whisper_model()
        segments, _ = model.transcribe(
            np.pad(pcm, pad_samples),
            language="zh",
            beam_size=4,
            temperature=(0.0, 0.2),
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=True,
            compression_ratio_threshold=2.0,
            no_speech_threshold=0.6,
            hallucination_silence_threshold=0.8,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
        )
        kept = [
            s.text.strip()
            for s in segments
            if s.text and s.start <= max_valid_start and getattr(s, "no_speech_prob", 0.0) < 0.85
        ]
        return _collapse_hallucination_repeats("".join(kept))[:120]


def hear_in_sequence(files: list[Path], pos: int) -> str:
    """短应答独听置信度低时，拼接已编码的实际邻段，只提取本段内的词。"""
    before = _segment_pcm(files[pos-1]) if pos else np.empty(0, dtype=np.float32)
    middle = _segment_pcm(files[pos])
    after = _segment_pcm(files[pos+1]) if pos+1 < len(files) else np.empty(0, dtype=np.float32)
    lo, hi = len(before) / _RATE, (len(before) + len(middle)) / _RATE
    with _ASR_LOCK:
        check_cancelled()
        model, _ = _get_whisper_model()
        segments, _ = model.transcribe(
            np.concatenate([before, middle, after]),
            language="zh",
            beam_size=4,
            temperature=(0.0, 0.2),
            condition_on_previous_text=False,
            vad_filter=False,
            word_timestamps=True,
            compression_ratio_threshold=2.0,
            no_speech_threshold=0.6,
            repetition_penalty=1.15,
            no_repeat_ngram_size=4,
        )
        return "".join(w.word.strip() for s in segments for w in s.words or ()
                       if lo <= (w.start + w.end) / 2 < hi and w.end > w.start)


def mark_cut_rejected(
    path: Path,
    text: str,
    indexed: tuple[float, float],
    line_uid: str,
    transcript: str,
    reason: str,
) -> None:
    """编码后独立听审仍无法满足首尾/主体对齐时，将失败结果写回缓存，防止后续重复选入。"""
    try:
        stat = path.stat()
    except OSError:
        return
    _cache_store(
        path.name,
        (stat.st_size, stat.st_mtime_ns),
        text,
        indexed,
        line_uid,
        "needs_review",
        None,
        None,
        None,
        None,
        "zh",
        transcript,
        reason,
    )


def suggest_cut_adjustments(
    target: str,
    heard: str,
    cut_start: float,
    cut_end: float,
    speech_start: float | None,
    speech_end: float | None,
    duration: float,
    *,
    max_attempts: int = 2,
) -> list[tuple[float, float]]:
    """根据编码后听审偏差（吞头/吞尾/带入邻句）生成最多 2 组边界微调方案供重切复验。"""
    a, b = _spoken(target), _spoken(heard)
    n = 2 if len(a) >= 6 else 1
    proposals: list[tuple[float, float]] = []
    if not b:
        proposals.append((cut_start - 0.14, cut_end + 0.16))
        proposals.append((cut_start - 0.24, cut_end + 0.26))
    else:
        head_bleed = bool(a and len(b) > len(a) and (b[-len(a):] == a or (b[-n:] == a[-n:] and b[:n] != a[:n])))
        tail_bleed = bool(a and len(b) > len(a) and (b[:len(a)] == a or (b[:n] == a[:n] and b[-n:] != a[-n:])))
        head_clipped = bool(a and len(b) < len(a) and (a[-len(b):] == b or (b[-n:] == a[-n:] and b[:n] != a[:n])))
        tail_clipped = bool(a and len(b) < len(a) and (a[:len(b)] == b or (b[:n] == a[:n] and b[-n:] != a[-n:])))

        if head_clipped and tail_clipped:
            proposals.append((cut_start - 0.14, cut_end + 0.14))
        if head_bleed:
            cap = (speech_start + 0.04) if speech_start is not None else cut_end - 0.3
            proposals.append((min(cap, cut_start + 0.12), cut_end))
            proposals.append((min(cap, cut_start + 0.22), cut_end))
        if tail_bleed:
            floor = (speech_end - 0.04) if speech_end is not None else cut_start + 0.3
            proposals.append((cut_start, max(floor, cut_end - 0.12)))
            proposals.append((cut_start, max(floor, cut_end - 0.22)))
        if head_clipped:
            proposals.append((cut_start - 0.14, cut_end))
            proposals.append((cut_start - 0.26, cut_end))
        if tail_clipped:
            proposals.append((cut_start, cut_end + 0.14))
            proposals.append((cut_start, cut_end + 0.28))

    if not proposals:
        proposals.append((cut_start - 0.12, cut_end + 0.14))
        if speech_start is not None and speech_end is not None:
            proposals.append((speech_start - 0.06, speech_end + 0.08))
        else:
            proposals.append((cut_start + 0.08, cut_end - 0.08))

    valid: list[tuple[float, float]] = []
    seen = {(round(cut_start, 3), round(cut_end, 3))}
    for s, e in proposals:
        s = round(max(0.0, s), 3)
        e = round(min(duration, e), 3)
        dur = round(e - s, 3)
        if (s, e) in seen or not within_dialogue_duration(dur):
            continue
        seen.add((s, e))
        valid.append((s, e))
        if len(valid) >= max_attempts:
            break
    return valid


def check_segment(text: str, heard: str, links: list[str]) -> str:
    """接龙需要两侧实际保留该词，包括“动了手”一类的提炼词。"""
    if not _matches_edges(text, heard):
        return f"切片独立识别为「{heard}」，句首、句尾或主体与「{text}」不符"
    for word in links:
        if not keyword_kind(_normalize(heard), _normalize(word)):
            target, spoken = _spoken(word), _spoken(heard)
            if not any(spoken[i:i+len(target)] == target for i in range(len(spoken))):
                return f"切片中未能听清接龙词「{word}」"
    return ""


def chain_words(clips: list[dict], index: int) -> list[str]:
    words = []
    for i in (index, index+1):
        if 0 < i < len(clips):
            match = re.match("接龙「([^」]+)」", str(clips[i].get("reply_to", "")))
            if match:
                words.append(match[1])
    return words


def picture_edges(
    path: Path,
    cut_start: float,
    duration: float,
    speech_start: float,
    speech_end: float,
) -> tuple[int, int, int]:
    """返回片头、片尾需要替换的帧数及预计总帧数，保留段内正常换镜。"""
    frame_count = round(duration * PICTURE_FPS)
    # 只分析中央画面，避免把底部硬字幕换行识别成换镜；阈值 0.15 兼顾暗场景换镜。
    detector = (
        f"fps={PICTURE_FPS},scale=160:90:force_original_aspect_ratio=increase,"
        r"crop=160:90,crop=160:62:0:10,select=gte(scene\,0.15),"
        "metadata=print:key=lavfi.scene_score:file=-"
    )
    result = run_media(
        [
            "ffmpeg", "-hide_banner", "-v", "error", "-threads", "1", "-filter_threads", "1",
            "-ss", f"{cut_start:.3f}", "-t", f"{duration:.3f}", "-i", str(path),
            "-map", "0:v:0", "-an", "-sn", "-vf", detector, "-f", "null", "-",
        ],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30, check=True,
    )
    cuts = [
        round(float(t) * PICTURE_FPS)
        for t in re.findall(r"\bpts_time:([0-9]+(?:\.[0-9]+)?)", result.stdout)
    ]
    # 只处理台词边缘的硬切，并限制前后补帧长度。
    head_limit = min(8, frame_count // 4, round((speech_start - cut_start + .10) * PICTURE_FPS))
    tail_limit = min(8, frame_count // 4)
    late_speech = round((speech_end - cut_start - .30) * PICTURE_FPS)
    head = max((n for n in cuts if 0 < n <= head_limit), default=0)
    tail = max(
        (frame_count - n for n in cuts if n >= late_speech and 0 < frame_count - n <= tail_limit),
        default=0,
    )
    return head, tail, frame_count
