"""用原片音轨复核对白切点，并检查片段边缘的短暂换镜。"""

from __future__ import annotations

import math
import re
import subprocess
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path
from statistics import median

import numpy as np
from faster_whisper.vad import VadOptions, get_speech_timestamps

from movie_editor_agent.dialogue_engine.retrieval import _plain
from movie_editor_agent.tools.asr_tools import _ASR_LOCK, _get_whisper_model


_RATE = 16000
PICTURE_FPS = 25
_CONTEXT = 2.0
_VOICED_MARGIN = 0.06
_SOUND_ALIASES = str.maketrans("呀她說對這個為麼裡國開來過沒", "啊他说对这个为么里国开来过没")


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
    audio = subprocess.run(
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


def _match_words(wanted: str, words: tuple[Word, ...], start: float, end: float):
    """在索引时间附近找连续词，避免匹配到邻近的同一句。"""
    target = _normalize(wanted)
    best = None
    for first, word in enumerate(words):
        if word.end < start - .28 or word.start > start + .55:
            continue
        text = ""
        for last in range(first, len(words)):
            tail = words[last]
            text += _normalize(tail.text)
            if len(text) > len(target) + max(2, len(target) // 3):
                break
            if tail.start > end + .36:
                break
            if tail.end < end - .6:
                continue
            score = SequenceMatcher(None, target, text, autojunk=False).ratio()
            min_score = 1.0 if len(target) <= 3 else .8 if len(target) < 9 else .74
            if score < min_score or median(w.probability for w in words[first:last + 1]) < .42:
                continue
            distance = abs(word.start - start) + abs(tail.end - end)
            rank = score - .16 * min(2.5, distance)
            if best is None or rank > best[0]:
                best = (rank, first, last)
    return None if best is None else best[1:]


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


def review_cut(
    path: Path,
    text: str,
    indexed: tuple[float, float],
    proposed: tuple[float, float],
    duration: float,
) -> CutReview:
    start, end = indexed
    stat = path.stat()
    window_start = round(max(0.0, start - _CONTEXT), 3)
    window_end = round(min(duration, end + _CONTEXT), 3)
    if window_end - window_start > 120:
        return CutReview("needs_review", *proposed, None, None, "", "", "台词音频窗口过长")
    evidence = _evidence(path, window_start, window_end, (stat.st_size, stat.st_mtime_ns))
    words = evidence.words
    match = _match_words(text, words, start, end)

    if match is not None:
        first, last = match
        spoken_start, spoken_end = words[first].start, words[last].end
        left = words[first - 1].end if first else 0.0
        right = words[last + 1].start if last + 1 < len(words) else duration
        matched = words[first:last + 1]
        transcript = "".join(w.text for w in matched)
        target = _normalize(text)
        heard = _normalize(transcript)
        # 若识别漏掉的字其实在匹配窗口旁边，保留索引内的这部分发音。
        if heard != target and target.startswith(heard):
            suffix = target[len(heard):]
            for position in range(last + 1, len(words)):
                word = words[position]
                if word.start >= end or not suffix.startswith(_normalize(word.text)):
                    break
                suffix = suffix[len(_normalize(word.text)):]
                spoken_end = max(spoken_end, min(end, word.end))
                right = words[position + 1].start if position + 1 < len(words) else duration
                if not suffix:
                    break
        # Whisper 在很短的台词附近可能把静音吸收到首字或尾字。用独立语音段限制异常延伸。
        islands = [(s, e) for s, e in evidence.speech if min(e, end) - max(s, start) >= .1]
        if islands:
            voice_start, voice_end = islands[0][0], islands[-1][1]
            if start - .55 <= voice_start <= start + .38 and spoken_start < voice_start - .35:
                spoken_start = voice_start
            if voice_end <= end + .28 and spoken_end > voice_end + .38:
                spoken_end = min(spoken_end, max(voice_end + .09, end))
        method = "matched_words"
        reason = "在原音轨定位到匹配台词和相邻词"
    elif evidence.language not in ("", "zh", "yue") and (foreign := _foreign_bounds(evidence, start, end)):
        spoken_start, spoken_end, left, right, transcript = foreign
        method = "translated_speech"
        reason = "按索引时间与独立外语语音段校准边界"
    else:
        return CutReview(
            "needs_review", *proposed, None, None, evidence.language,
            "", "原音轨与剧本台词未可靠对齐，需换句或进一步核实",
        )

    if (
        spoken_start < start - .72 or spoken_end > end + 1.20
        or spoken_start < left - .025 or spoken_end > right + .025
        or spoken_start >= spoken_end
    ):
        return CutReview(
            "needs_review", *proposed, None, None, evidence.language,
            transcript, "词级时间戳与邻句有冲突或偏离索引过大",
        )
    # 保留已有的安静缓冲。两句紧连时收在词边界，不跨进邻句。
    cut_start = max(0.0, left, min(proposed[0], spoken_start - _VOICED_MARGIN))
    cut_end = min(duration, right, max(proposed[1], spoken_end + _VOICED_MARGIN))
    return CutReview(
        method, round(cut_start, 3), round(cut_end, 3),
        round(spoken_start, 3), round(spoken_end, 3), evidence.language, transcript, reason,
    )


def picture_edges(
    path: Path,
    cut_start: float,
    duration: float,
    speech_start: float,
    speech_end: float,
) -> tuple[int, int, int]:
    """返回片头、片尾需要替换的帧数及预计总帧数，保留段内正常换镜。"""
    frame_count = round(duration * PICTURE_FPS)
    # 只分析中央画面，避免把底部硬字幕换行识别成换镜。
    detector = (
        f"fps={PICTURE_FPS},scale=160:90:force_original_aspect_ratio=increase,"
        r"crop=160:90,crop=160:62:0:10,select=gte(scene\,0.22),"
        "metadata=print:key=lavfi.scene_score:file=-"
    )
    result = subprocess.run(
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
    tail_limit = min(6, frame_count // 4)
    late_speech = round((speech_end - cut_start - .22) * PICTURE_FPS)
    head = max((n for n in cuts if 0 < n <= head_limit), default=0)
    tail = max(
        (frame_count - n for n in cuts if n >= late_speech and 0 < frame_count - n <= tail_limit),
        default=0,
    )
    return head, tail, frame_count
