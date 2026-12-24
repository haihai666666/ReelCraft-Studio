"""局部高精度语音听音精校工具（基于faster-whisper,解决稀疏TXT漏洞与边界不准问题）。"""

from __future__ import annotations

import json
import os
import sys
import sysconfig
import tempfile
import threading
import time
from pathlib import Path

from movie_editor_agent.render_run import RunCancelled, check_cancelled, run_media

# 必须在导入 faster_whisper 之前配置国内镜像，防止首次拉取模型权重超时
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")


def _register_cuda_dll_paths() -> None:
    """将虚拟环境内的 nvidia / torch / conda CUDA DLL 目录加入 PATH，供 Windows 下 CTranslate2 加载 cublas64_12.dll。"""
    purelib = Path(sysconfig.get_paths()["purelib"])
    candidates = [
        purelib / "nvidia" / "cublas" / "bin",
        purelib / "nvidia" / "cudnn" / "bin",
        purelib / "torch" / "lib",
        Path(sys.prefix) / "Library" / "bin",
    ]
    current_path = os.environ.get("PATH", "")
    extra = []
    for p in candidates:
        if p.exists():
            p_str = str(p)
            if p_str not in current_path:
                extra.append(p_str)
            if hasattr(os, "add_dll_directory"):
                try:
                    os.add_dll_directory(p_str)
                except OSError:
                    pass
    if extra:
        os.environ["PATH"] = os.pathsep.join(extra) + os.pathsep + current_path


_register_cuda_dll_paths()

from faster_whisper import WhisperModel
from langchain_core.tools import tool

from movie_editor_agent.config import PROJECT_ROOT, load_env, resolve_movie

WHISPER_DIR = PROJECT_ROOT / "models" / "whisper"

MAX_ASR_WINDOW_SEC = 120.0  # 单次局部听音上限（秒），防实时对话卡太久
HARD_PUNCT = set("。？！?!；;﹔")
PAUSE_SPLIT_SEC = 0.40  # 词间静音超过 0.4 秒自动分句

# 单例模型缓存 + GPU 互斥锁（防止子智能体并发调用时把 4GB 显存打爆 OOM）
_ASR_LOCK = threading.Lock()
_WHISPER_CACHE: dict[str, tuple[WhisperModel, str]] = {}


def _clean_text(text: str) -> str:
    """清洗 Whisper 输出中的怪异标点（如全角小分号 ﹔）与多余空白。"""
    cleaned = text.strip().replace("﹔", "。")
    return cleaned


def _get_whisper_model(model_size: str | None = None) -> tuple[WhisperModel, str]:
    """懒加载并缓存 faster-whisper 模型（RTX 3050 CUDA 优先，自动降级 CPU int8）。"""
    load_env()
    size = (model_size or os.getenv("WHISPER_MODEL_SIZE") or "medium").strip()

    if size in _WHISPER_CACHE:
        return _WHISPER_CACHE[size]

    kwargs = {"download_root": str(WHISPER_DIR), "local_files_only": True}
    try:
        model = WhisperModel(size, device="cuda", compute_type="int8_float16", **kwargs)
        device_label = f"cuda (int8_float16, {size})"
    except Exception:
        model = WhisperModel(size, device="cpu", compute_type="int8", **kwargs)
        device_label = f"cpu (int8, {size})"

    _WHISPER_CACHE[size] = (model, device_label)
    return model, device_label


def _split_into_fine_sentences(
    segments,
    offset_sec: float,
    include_words: bool = False,
) -> list[dict]:
    """利用词级时间戳（seg.words）将 Whisper 合并的长句按标点与停顿拆分为单句级精准时间轴。"""
    utterances: list[dict] = []

    for seg in segments:
        words = list(seg.words or [])
        if not words:
            text = _clean_text(seg.text)
            if text:
                utterances.append(
                    {
                        "start_sec": round(offset_sec + seg.start, 2),
                        "end_sec": round(offset_sec + seg.end, 2),
                        "text": text,
                    }
                )
            continue

        buf = []
        for idx, w in enumerate(words):
            buf.append(w)
            w_text = w.word.strip()
            next_gap = (words[idx + 1].start - w.end) if idx + 1 < len(words) else 0.0
            ends_with_punct = bool(w_text) and (w_text[-1] in HARD_PUNCT)
            is_last = idx == len(words) - 1

            if ends_with_punct or next_gap >= PAUSE_SPLIT_SEC or is_last:
                joined = _clean_text("".join(x.word for x in buf))
                if joined:
                    # 过滤 Whisper 停顿切分产生的孤立纯标点幽灵行，粘回上一句且不拉长 end_sec
                    if not joined.strip("。？！?!，,；;、. "):
                        if utterances and utterances[-1]["text"][-1] not in HARD_PUNCT:
                            utterances[-1]["text"] += joined
                    else:
                        item: dict = {
                            "start_sec": round(offset_sec + buf[0].start, 2),
                            "end_sec": round(offset_sec + buf[-1].end, 2),
                            "text": joined,
                        }
                        if include_words:
                            item["words"] = [
                                {
                                    "word": _clean_text(x.word),
                                    "start_sec": round(offset_sec + x.start, 2),
                                    "end_sec": round(offset_sec + x.end, 2),
                                }
                                for x in buf
                                if _clean_text(x.word)
                            ]
                        utterances.append(item)
                buf = []

    # 计算每句时长与句后静音停顿（方便 Agent 找到最干净的下刀点）
    for i, u in enumerate(utterances):
        u["duration_sec"] = round(u["end_sec"] - u["start_sec"], 2)
        u["gap_after_sec"] = (
            round(utterances[i + 1]["start_sec"] - u["end_sec"], 2)
            if i + 1 < len(utterances)
            else None
        )

    return utterances


@tool
def transcribe_audio_window(
    movie_name: str,
    start_sec: float,
    end_sec: float,
) -> str:
    """对电影指定时间窗口的真实音轨做本地 Whisper 毫秒级听音精校（兜底工具）。
    若 `get_dialogue_context` 返回 `asr_verified: true` 且当前切点证据充足，直接复用已验证起止时间。仅对未入库、疑似漏词或切点证据不足的必要区间调用本工具。

    Args:
        movie_name: 电影名称，例如 "夏洛特烦恼"。
        start_sec: 听音窗口起始秒数（>= 0）。
        end_sec: 听音窗口结束秒数（单次窗口长度不超过 120 秒）。
    """
    try:
        asset = resolve_movie(movie_name)
        if not asset.video_path or not asset.video_path.exists():
            return json.dumps(
                {"ok": False, "error": f"电影《{asset.name}》缺少视频文件。"},
                ensure_ascii=False,
            )
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    if start_sec < 0 or end_sec <= start_sec:
        return json.dumps(
            {"ok": False, "error": "参数错误：请确保 0 <= start_sec < end_sec。"},
            ensure_ascii=False,
        )

    dur = round(end_sec - start_sec, 3)
    if dur > MAX_ASR_WINDOW_SEC:
        return json.dumps(
            {
                "ok": False,
                "error": f"听音窗口过长（{dur}秒），单次上限为 {MAX_ASR_WINDOW_SEC} 秒，请缩小区间或分段探测。",
            },
            ensure_ascii=False,
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    try:
        # 1. FFmpeg 快速抽取 16kHz 单声道 WAV
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{dur:.3f}",
            "-i",
            str(asset.video_path),
            "-vn",
            "-af",
            "aresample=async=1",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-c:a",
            "pcm_s16le",
            str(wav_path),
        ]
        proc = run_media(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if proc.returncode != 0 or not wav_path.exists():
            return json.dumps(
                {
                    "ok": False,
                    "error": "FFmpeg 抽取音频失败",
                    "stderr_tail": proc.stderr[-400:],
                },
                ensure_ascii=False,
            )

        # 2. 加锁执行 Whisper 推理（防止多工具并发打爆 4GB 显存）
        t0 = time.perf_counter()
        with _ASR_LOCK:
            check_cancelled()
            model, device_used = _get_whisper_model()
            segments_gen, _ = model.transcribe(
                str(wav_path),
                language="zh",
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 300},
                word_timestamps=True,
                condition_on_previous_text=False,  # 切断跨窗幻觉滚雪球与解码卡死
                hallucination_silence_threshold=1.0,  # 配合 word_timestamps 自动抑制静音/配乐段幻觉
                no_speech_threshold=0.6,
                initial_prompt="普通话简体中文。",  # 极简风格锚定，避免长指令句被 Whisper 背诵复读
            )
            seg_list = []
            for segment in segments_gen:
                check_cancelled()
                seg_list.append(segment)
        elapsed = round(time.perf_counter() - t0, 2)

        utterances = _split_into_fine_sentences(
            seg_list, offset_sec=start_sec, include_words=False
        )
        compact_lines = [
            f"[{u['start_sec']}-{u['end_sec']}s | gap_after={u['gap_after_sec']}s] {u['text']}"
            for u in utterances
        ]

        return json.dumps(
            {
                "ok": True,
                "movie": asset.name,
                "window_sec": [start_sec, end_sec],
                "asr_elapsed_sec": elapsed,
                "count": len(compact_lines),
                "lines": compact_lines,
                "cutting_tip": (
                    "请依据以上精确起止秒数定界：首句 start_sec - 0.3s，末句 end_sec + 0.4s，"
                    "并确保不侵入下一场无关对话的 start_sec。"
                ),
            },
            ensure_ascii=False,
        )
    except RunCancelled:
        raise
    except Exception as e:
        return json.dumps(
            {"ok": False, "error": f"局部语音识别异常: {e}"}, ensure_ascii=False
        )
    finally:
        if wav_path.exists():
            try:
                wav_path.unlink()
            except OSError:
                pass
