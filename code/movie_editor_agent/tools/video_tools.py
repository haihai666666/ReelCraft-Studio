"""多电影视频探测、裁剪、多段混剪拼接与动图导出工具层（供 video-editor 子智能体使用）。"""

from __future__ import annotations

import json
import math
import sqlite3
import subprocess
import tempfile
from contextlib import closing
from dataclasses import asdict, replace
from pathlib import Path

from langchain_core.tools import tool

from movie_editor_agent.render_run import publish_media, run_media
from movie_editor_agent.config import (
    BGM_DATA_DIR,
    OUTPUT_DIR,
    WORKSPACE_DIR,
    discover_bgms,
    ensure_directories,
    resolve_mashup_bgm,
    resolve_movie,
)
from movie_editor_agent.dialogue_engine.retrieval import INDEX_DIR, line_key
from movie_editor_agent.dialogue_engine.timing import (
    DIALOGUE_CLIP_RANGE,
    MAX_DIALOGUE_CLIP_SEC,
    dialogue_cut_bounds,
    limit_dialogue_padding,
    within_dialogue_duration,
)

MAX_CLIP_SECONDS = 45.0  # 单次裁剪时长上限（秒）
MAX_GIF_SECONDS = 15.0  # 单次动图时长上限（秒）


### 内部辅助函数（_ 开头，仅供本文件复用）
def _run_ffprobe(video_path: Path) -> dict:
    """内部辅助：调用 ffprobe 获取视频原始 JSON 元数据。"""
    cmd = [
        "ffprobe",
        "-v",
        "quiet",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(video_path),
    ]
    proc = run_media(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe 执行失败: {proc.stderr[-400:]}")
    return json.loads(proc.stdout)


def _probe_summary(video_path: Path) -> dict:
    """提取ffprobe原始json里面的视频核心摘要信息：时长、宽高、帧率、音视频编码与是否有音轨。"""
    meta = _run_ffprobe(video_path)
    fmt = meta.get("format", {})
    streams = meta.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), {})
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration_sec = float(fmt.get("duration", 0.0))
    fps_raw = v_stream.get("r_frame_rate", "0/1")
    num, den = (
        map(float, fps_raw.split("/")) if "/" in fps_raw else (float(fps_raw), 1.0)
    )
    fps = round(num / den, 2) if den else 0.0

    return {
        "duration_sec": duration_sec,
        "video_duration_sec": float(v_stream.get("duration") or duration_sec),
        "audio_duration_sec": float((a_stream or {}).get("duration") or duration_sec),
        "width": int(v_stream.get("width", 1280)),
        "height": int(v_stream.get("height", 720)),
        "fps": fps,
        "video_codec": v_stream.get("codec_name"),
        "audio_codec": a_stream.get("codec_name") if a_stream else None,
        "has_audio": a_stream is not None,
    }


## 转换秒数->xx:xx:xx:xx
def _format_seconds(sec: float) -> str:
    total = int(max(0.0, sec))
    ms = max(0.0, sec) - total
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s + ms:05.2f}"


## 路径安全网关
def _safe_output_path(filename: str, default_stem: str, suffix: str) -> Path:
    """清洗输出文件名，强制落盘在 OUTPUT_DIR 下，防止路径穿越。"""
    ensure_directories()
    safe_name = Path(filename).name.strip()
    if not safe_name:
        safe_name = f"{default_stem}{suffix}"
    if not safe_name.lower().endswith(suffix):
        safe_name = f"{Path(safe_name).stem}{suffix}"
    return OUTPUT_DIR / safe_name


def _resolve_video_path(movie_name: str) -> tuple[str, Path]:
    asset = resolve_movie(movie_name)
    if not asset.video_path or not asset.video_path.exists():
        raise FileNotFoundError(f"电影《{asset.name}》缺少对应的视频文件。")
    return asset.name, asset.video_path


# ============================================================
# 以下是暴露给 DeepAgents 使用的 4 个 @tool 视频工具
# ============================================================
## 注意：暴露给agent的工具函数设计原则：绝不让异常直接崩溃，
# 而是用 try...except 或前置 if 校验，把错误翻译成 {"ok": false, "error": "原因 + 建议"} 返回给大模型，让它自己改参数重试。


@tool
def get_video_info(movie_name: str) -> str:
    """获取指定电影的视频元数据（总时长 duration_sec、分辨率、帧率、编码等）。

    Args:
        movie_name: 电影名称，例如 "夏洛特烦恼"。
    """
    try:
        canonical_name, video_path = _resolve_video_path(movie_name)
        info = _probe_summary(video_path)
        return json.dumps(
            {
                "ok": True,
                "movie_name": canonical_name,
                "duration_sec": round(info["duration_sec"], 2),
                "duration_str": _format_seconds(info["duration_sec"]),
                "width": info["width"],
                "height": info["height"],
                "fps": info["fps"],
                "video_codec": info["video_codec"],
                "audio_codec": info["audio_codec"],
            },
            ensure_ascii=False,
            indent=2,
        )
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)


@tool
def cut_video_clip(
    movie_name: str,
    start_sec: float,
    end_sec: float,
    output_filename: str,
) -> str:
    """从指定电影中精确裁剪一段视频并保存到输出目录。单次裁剪上限为 45 秒。

    Args:
        movie_name: 电影名称，例如 "夏洛特烦恼"。
        start_sec: 起始时间（秒，必须 >= 0）。
        end_sec: 结束时间（秒，必须 > start_sec，且单次总长 <= 45 秒）。
        output_filename: 输出文件名，例如 "clip_1.mp4"。
    """
    try:
        canonical_name, video_path = _resolve_video_path(movie_name)
        total_duration = _probe_summary(video_path)["duration_sec"]
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    # 前置校验（返回可读错误供 Agent 自愈，不抛异常）
    if start_sec < 0:
        return json.dumps(
            {"ok": False, "error": f"参数错误：start_sec({start_sec}) 不能小于 0。"},
            ensure_ascii=False,
        )
    if end_sec <= start_sec:
        return json.dumps(
            {
                "ok": False,
                "error": f"参数错误：end_sec({end_sec}) 必须大于 start_sec({start_sec})。",
            },
            ensure_ascii=False,
        )
    if start_sec >= total_duration:
        return json.dumps(
            {
                "ok": False,
                "error": f"时间越界：start_sec({start_sec}) 超出《{canonical_name}》总时长 {total_duration:.2f} 秒。",
            },
            ensure_ascii=False,
        )
    if end_sec > total_duration:
        return json.dumps(
            {
                "ok": False,
                "error": f"时间越界：end_sec({end_sec}) 超出《{canonical_name}》总时长 {total_duration:.2f} 秒，请缩小 end_sec 后重试。",
            },
            ensure_ascii=False,
        )

    clip_duration = round(end_sec - start_sec, 3)
    if clip_duration > MAX_CLIP_SECONDS:
        return json.dumps(
            {
                "ok": False,
                "error": (
                    f"片段过长：请求时长 {clip_duration} 秒超过单次上限 {MAX_CLIP_SECONDS} 秒。"
                    f"你可以缩小单段时长，或拆成两段剪出后再用 concat_video_clips 合并。"
                ),
            },
            ensure_ascii=False,
        )

    out_path = _safe_output_path(
        output_filename, f"clip_{int(start_sec)}_{int(end_sec)}", ".mp4"
    )

    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".render-") as stage_dir:
        staged = Path(stage_dir) / out_path.name
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-i",
            str(video_path),
            "-t",
            f"{clip_duration:.3f}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "23",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(staged),
        ]

        try:
            proc = run_media(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return json.dumps(
                {"ok": False, "error": "FFmpeg 裁剪超时（>120秒）。"}, ensure_ascii=False
            )

        if proc.returncode != 0 or not staged.exists() or staged.stat().st_size == 0:
            return json.dumps(
                {
                    "ok": False,
                    "error": "FFmpeg 裁剪失败",
                    "stderr_tail": proc.stderr[-600:],
                },
                ensure_ascii=False,
            )

        actual_dur = round(_probe_summary(staged)["duration_sec"], 2)
        publish_media(staged, out_path)

    return json.dumps(
        {
            "ok": True,
            "movie_name": canonical_name,
            "output_filename": out_path.name,
            "output_path": str(out_path),
            "requested_range_sec": [start_sec, end_sec],
            "actual_duration_sec": actual_dur,
            "file_size_kb": round(out_path.stat().st_size / 1024, 1),
        },
        ensure_ascii=False,
        indent=2,
    )


## 裁剪下来的视频进行拼接
@tool
def concat_video_clips(
    clip_filenames: list[str],
    output_filename: str,
    crossfade_sec: float = 0.5,
) -> str:
    """将输出目录中的多个已裁剪 MP4 片段按顺序拼接成一个完整视频（支持跨电影不同分辨率自动归一化与叠化转场）。

    Args:
        clip_filenames: 按播放顺序排列的片段文件名列表（至少 2 个），例如 ["clip_1.mp4", "clip_2.mp4"]。
        output_filename: 合并后的成片文件名，例如 "montage.mp4"。
        crossfade_sec: 片段间的淡入淡出转场秒数（0.0 表示直接硬切，推荐 0.0 或 0.5，上限 1.5 秒）。
    """
    ensure_directories()
    if len(clip_filenames) < 2:
        return json.dumps(
            {
                "ok": False,
                "error": "拼接失败：clip_filenames 至少需要提供 2 个片段文件名。",
            },
            ensure_ascii=False,
        )

    if crossfade_sec < 0 or crossfade_sec > 1.5:
        return json.dumps(
            {"ok": False, "error": "参数错误：crossfade_sec 必须在 0.0 ~ 1.5 秒之间。"},
            ensure_ascii=False,
        )

    # 1. 校验每个片段存在并读取元数据
    clip_paths: list[Path] = []
    summaries: list[dict] = []
    for raw_name in clip_filenames:
        p = OUTPUT_DIR / Path(raw_name).name
        if not p.exists():
            return json.dumps(
                {
                    "ok": False,
                    "error": f"找不到待拼接片段 '{p.name}'（请确认已先调用 cut_video_clip 生成该文件）。",
                },
                ensure_ascii=False,
            )
        info = _probe_summary(p)
        if crossfade_sec > 0 and info["duration_sec"] <= crossfade_sec * 2 + 0.2:
            return json.dumps(
                {
                    "ok": False,
                    "error": (
                        f"片段 '{p.name}' 时长仅 {info['duration_sec']:.2f} 秒，不足以支持 {crossfade_sec} 秒转场。"
                        f"请调小 crossfade_sec（或设为 0.0 硬切）后重试。"
                    ),
                },
                ensure_ascii=False,
            )
        clip_paths.append(p)
        summaries.append(info)

    # 2. 统一目标画布（取首个片段宽高并保证为偶数）
    target_w = summaries[0]["width"] - (summaries[0]["width"] % 2)
    target_h = summaries[0]["height"] - (summaries[0]["height"] % 2)

    # 3. 构造 filter_complex 归一化所有输入流
    cmd = ["ffmpeg", "-y"]
    for p in clip_paths:
        cmd.extend(["-i", str(p)])

    filter_parts: list[str] = []
    for i, info in enumerate(summaries):
        filter_parts.append(
            f"[{i}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
            f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=25,"
            f"format=yuv420p,setpts=PTS-STARTPTS,settb=AVTB[v{i}]"
        )
        if info["has_audio"]:
            filter_parts.append(
                f"[{i}:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,asetpts=PTS-STARTPTS[a{i}]"
            )
        else:
            filter_parts.append(
                f"anullsrc=channel_layout=stereo:sample_rate=44100:d={info['duration_sec']:.3f}[a{i}]"
            )

    n = len(clip_paths)
    if crossfade_sec == 0:
        inputs_concat = "".join(f"[v{i}][a{i}]" for i in range(n))
        filter_parts.append(f"{inputs_concat}concat=n={n}:v=1:a=1[outv][outa]")
    else:
        cum_dur = summaries[0]["duration_sec"]
        prev_v, prev_a = "v0", "a0"
        for i in range(1, n):
            offset = max(0.0, cum_dur - crossfade_sec)
            next_v = "outv" if i == n - 1 else f"vx{i}"
            next_a = "outa" if i == n - 1 else f"ax{i}"
            filter_parts.append(
                f"[{prev_v}][v{i}]xfade=transition=fade:duration={crossfade_sec:.3f}:offset={offset:.3f}[{next_v}]"
            )
            filter_parts.append(
                f"[{prev_a}][a{i}]acrossfade=d={crossfade_sec:.3f}[{next_a}]"
            )
            cum_dur = cum_dur + summaries[i]["duration_sec"] - crossfade_sec
            prev_v, prev_a = next_v, next_a

    out_path = _safe_output_path(output_filename, "montage", ".mp4")

    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".render-") as stage_dir:
        staged = Path(stage_dir) / out_path.name
        cmd.extend(
            [
                "-filter_complex",
                ";".join(filter_parts),
                "-map",
                "[outv]",
                "-map",
                "[outa]",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "23",
                "-c:a",
                "aac",
                "-movflags",
                "+faststart",
                str(staged),
            ]
        )

        try:
            proc = run_media(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=240,
            )
        except subprocess.TimeoutExpired:
            return json.dumps(
                {"ok": False, "error": "FFmpeg 拼接超时（>240秒）。"}, ensure_ascii=False
            )

        if proc.returncode != 0 or not staged.exists() or staged.stat().st_size == 0:
            return json.dumps(
                {
                    "ok": False,
                    "error": "FFmpeg 拼接失败",
                    "stderr_tail": proc.stderr[-800:],
                },
                ensure_ascii=False,
            )

        actual_dur = round(_probe_summary(staged)["duration_sec"], 2)
        publish_media(staged, out_path)

    return json.dumps(
        {
            "ok": True,
            "output_filename": out_path.name,
            "output_path": str(out_path),
            "clip_count": n,
            "crossfade_sec": crossfade_sec,
            "actual_duration_sec": actual_dur,
            "file_size_kb": round(out_path.stat().st_size / 1024, 1),
        },
        ensure_ascii=False,
        indent=2,
    )


## 工具：生成动图表情包
@tool
def export_gif(
    movie_name: str,
    start_sec: float,
    end_sec: float,
    output_filename: str,
    width: int = 480,
    fps: int = 12,
) -> str:
    """从指定电影截取一小段生成高清动图（GIF 表情包）。单次动图时长上限为 15 秒。

    Args:
        movie_name: 电影名称，例如 "夏洛特烦恼"。
        start_sec: 起始时间（秒，>= 0）。
        end_sec: 结束时间（秒，总时长 <= 15 秒）。
        output_filename: 输出文件名，例如 "ma_shenme_mei.gif"。
        width: 动图宽度像素（240~800，默认 480）。
        fps: 动图帧率（5~20，默认 12）。
    """
    try:
        canonical_name, video_path = _resolve_video_path(movie_name)
        total_duration = _probe_summary(video_path)["duration_sec"]
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    if start_sec < 0 or end_sec <= start_sec:
        return json.dumps(
            {"ok": False, "error": "参数错误：请确保 0 <= start_sec < end_sec。"},
            ensure_ascii=False,
        )
    if end_sec > total_duration:
        return json.dumps(
            {
                "ok": False,
                "error": f"时间越界：end_sec({end_sec}) 超出电影总时长 {total_duration:.2f} 秒。",
            },
            ensure_ascii=False,
        )

    dur = round(end_sec - start_sec, 3)
    if dur > MAX_GIF_SECONDS:
        return json.dumps(
            {
                "ok": False,
                "error": f"动图过长：请求时长 {dur} 秒超过上限 {MAX_GIF_SECONDS} 秒，请缩小到 15 秒以内重试。",
            },
            ensure_ascii=False,
        )

    safe_w = max(240, min(800, int(width)))
    safe_fps = max(5, min(20, int(fps)))
    out_path = _safe_output_path(output_filename, f"gif_{int(start_sec)}", ".gif")

    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".render-") as stage_dir:
        staged = Path(stage_dir) / out_path.name
        vf = f"fps={safe_fps},scale={safe_w}:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"
        cmd = [
            "ffmpeg",
            "-y",
            "-ss",
            f"{start_sec:.3f}",
            "-t",
            f"{dur:.3f}",  # ← 移到 -i 之前：输入端读满 6 秒立刻发 EOF
            "-i",
            str(video_path),
            "-an",  # ← GIF 无声音，跳过音轨解码提速
            "-vf",
            vf,
            "-loop",
            "0",
            str(staged),
        ]

        try:
            proc = run_media(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=120,
            )
        except subprocess.TimeoutExpired:
            return json.dumps(
                {"ok": False, "error": "FFmpeg 动图导出超时。"}, ensure_ascii=False
            )

        if proc.returncode != 0 or not staged.exists() or staged.stat().st_size == 0:
            return json.dumps(
                {
                    "ok": False,
                    "error": "FFmpeg 动图导出失败",
                    "stderr_tail": proc.stderr[-600:],
                },
                ensure_ascii=False,
            )
        publish_media(staged, out_path)

    return json.dumps(
        {
            "ok": True,
            "movie_name": canonical_name,
            "output_filename": out_path.name,
            "output_path": str(out_path),
            "duration_sec": dur,
            "width": safe_w,
            "fps": safe_fps,
            "file_size_kb": round(out_path.stat().st_size / 1024, 1),
        },
        ensure_ascii=False,
        indent=2,
    )


@tool
def list_bgms() -> str:
    """列出本地 BGM 曲库（data/bgm_data/）中所有可用的背景音乐文件及其实测时长。"""
    ensure_directories()
    bgms = discover_bgms()
    items = []
    for name, path in bgms.items():
        dur_sec = None
        try:
            dur_sec = round(_probe_summary(path)["duration_sec"], 2)
        except Exception:
            pass
        items.append(
            {
                "bgm_name": name,
                "filename": path.name,
                "duration_sec": dur_sec,
                "duration_str": _format_seconds(dur_sec) if dur_sec is not None else None,
            }
        )
    return json.dumps(
        {
            "ok": True,
            "bgm_dir": str(BGM_DATA_DIR),
            "total": len(items),
            "bgms": items,
        },
        ensure_ascii=False,
        indent=2,
    )


def _mix_bgm_into_video(
    src_video: Path,
    dst_video: Path,
    bgm_path: Path,
    bgm_start_sec: float,
    bgm_volume: float,
    bgm_ducking: bool,
) -> tuple[bool, str]:
    """将指定 BGM 从 bgm_start_sec 切入混音进视频（-c:v copy 无损画面，自动响度对齐 + 侧链闪避保人声）。"""
    src_info = _probe_summary(src_video)
    video_dur = float(src_info["video_duration_sec"] or src_info["duration_sec"])
    bgm_dur = _probe_summary(bgm_path)["duration_sec"]

    if bgm_start_sec < 0 or bgm_start_sec >= max(0.0, bgm_dur - 0.5):
        return (
            False,
            f"BGM 切入点 bgm_start_sec={bgm_start_sec}s 越界（该音频总时长 {bgm_dur:.2f}s）。",
        )

    safe_vol = max(0.05, min(0.5, float(bgm_volume)))
    fade_in = min(0.15, video_dur * 0.1)
    fade_out = min(0.9, video_dur * 0.2)
    fade_out_st = max(0.0, video_dur - fade_out)

    remaining_bgm = bgm_dur - bgm_start_sec
    cmd = ["ffmpeg", "-y", "-i", str(src_video)]

    if remaining_bgm >= video_dur + 0.5:
        cmd.extend(
            [
                "-ss",
                f"{bgm_start_sec:.3f}",
                "-t",
                f"{video_dur + 0.5:.3f}",
                "-i",
                str(bgm_path),
            ]
        )
        bgm_prep = (
            "[1:a]aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            "asetpts=PTS-STARTPTS,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11,volume={safe_vol:.3f},"
            f"atrim=0:{video_dur:.3f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:st=0:d={fade_in:.3f},"
            f"afade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[bgm_low]"
        )
    else:
        cmd.extend(["-stream_loop", "-1", "-i", str(bgm_path)])
        bgm_prep = (
            f"[1:a]atrim=start={bgm_start_sec:.3f},asetpts=PTS-STARTPTS,"
            f"atrim=0:{video_dur:.3f},asetpts=PTS-STARTPTS,"
            "aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            f"loudnorm=I=-16:TP=-1.5:LRA=11,volume={safe_vol:.3f},"
            f"afade=t=in:st=0:d={fade_in:.3f},"
            f"afade=t=out:st={fade_out_st:.3f}:d={fade_out:.3f}[bgm_low]"
        )

    if bgm_ducking:
        filter_complex = (
            "[0:a]aresample=44100:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            "asetpts=PTS-STARTPTS,asplit=2[dlg_main][dlg_sc];"
            f"{bgm_prep};"
            "[bgm_low][dlg_sc]sidechaincompress=threshold=0.04:ratio=3.5:attack=25:release=250:makeup=1[bgm_duck];"
            "[dlg_main][bgm_duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.95,apad,atrim=0:{video_dur:.3f},asetpts=PTS-STARTPTS[outa]"
        )
    else:
        filter_complex = (
            "[0:a]aresample=44100:async=1:first_pts=0,aformat=sample_fmts=fltp:channel_layouts=stereo,"
            "asetpts=PTS-STARTPTS[dlg_main];"
            f"{bgm_prep};"
            "[dlg_main][bgm_low]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"alimiter=limit=0.95,apad,atrim=0:{video_dur:.3f},asetpts=PTS-STARTPTS[outa]"
        )

    cmd.extend(
        [
            "-filter_complex",
            filter_complex,
            "-map",
            "0:v:0",
            "-map",
            "[outa]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            str(dst_video),
        ]
    )

    try:
        proc = run_media(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
    except subprocess.TimeoutExpired:
        return False, "FFmpeg BGM 混音超时（>120秒）。"

    if proc.returncode != 0 or not dst_video.exists() or dst_video.stat().st_size == 0:
        return False, f"FFmpeg BGM 混音失败: {proc.stderr[-500:]}"
    return True, ""


def _check_dialogue_reuse(
    validated: list[tuple[str, Path, float, float]],
) -> None:
    """切片覆盖至少一半原句时，按电影与标准化文本检查台词复用。"""
    index_path = INDEX_DIR / "movie_lines.sqlite"
    if not index_path.is_file():
        return

    sql = """
        SELECT line_uid, text
        FROM movie_lines
        WHERE movie_name = :movie AND end_sec > start_sec
          AND start_sec < :stop AND end_sec > :start
          AND min(end_sec, :stop) - max(start_sec, :start)
              >= (end_sec - start_sec) * 0.5
    """
    seen: dict[tuple[str, str], int] = {}
    uri = index_path.as_uri() + "?mode=ro"
    # FFmpeg 以毫秒接收起点和时长，为索引与切点的精度差留出 1 毫秒。
    tolerance = 0.001
    with closing(sqlite3.connect(uri, uri=True)) as db:
        for idx, (movie, _, start, duration) in enumerate(validated, 1):
            end = start + duration
            params = {"movie": movie, "start": start - tolerance, "stop": end + tolerance}
            for uid, text in db.execute(sql, params):
                key = line_key(movie, text)
                if key is None:
                    continue
                if key in seen:
                    first = seen[key]
                    location = f"第 {idx} 段内" if first == idx else f"第 {first}、{idx} 段"
                    raise ValueError(f"{location}重复使用《{movie}》的台词「{text}」（{uid}）。")
                seen[key] = idx


def _load_raw_asr_map(clips: list[dict]) -> dict[str, str]:
    """批量查询计划中单句 UID 对应的 raw_asr_text，供 cut_review 在 TXT 正字差异时回退参考。"""
    index_path = INDEX_DIR / "movie_lines.sqlite"
    uids = [
        str(c.get("line_uid") or "").strip()
        for c in clips
        if isinstance(c, dict) and c.get("line_uid") and ".." not in str(c.get("line_uid"))
    ]
    if not uids or not index_path.is_file():
        return {}
    uri = index_path.as_uri() + "?mode=ro"
    ph = ",".join("?" for _ in uids)
    try:
        with closing(sqlite3.connect(uri, uri=True, timeout=5.0)) as db:
            rows = db.execute(
                f"SELECT line_uid, raw_asr_text FROM movie_lines WHERE line_uid IN ({ph})",
                uids,
            ).fetchall()
            return {r[0]: str(r[1] or "") for r in rows}
    except sqlite3.Error:
        return {}


def _revision_request(clips, pending, name, source, stage):
    for item in pending:
        pos = item["index"] - 1
        for side, j in (("prev", pos - 1), ("next", pos + 1)):
            neighbor = clips[j] if 0 <= j < len(clips) else {}
            item[f"{side}_uid"] = neighbor.get("line_uid")
            item[f"{side}_text"] = neighbor.get("text")
    return json.dumps({
        "ok": False, "error": f"{stage}未通过，已停止交付，请修复相应片段后重新保存并渲染。",
        "plan_filename": name or None, "dialogue_source": source,
        "used_uids": [c.get("line_uid") for c in clips], "needs_cut_review": pending,
        "checked_clip_count": len(clips),
        "repair_uids": [item["line_uid"] for item in pending],
        "action_required": "优先调用 save_mashup_plan(plan_filename=原计划名, base_plan_filename=原计划名, "
                           "repair_uids=返回的UID列表) 自动修补。若指定范围缺句，请按提示补全；"
                           "如无可行局部解，再按两侧 UID 搜索桥接并传 replacements。",
    }, ensure_ascii=False)


@tool
def render_mashup_clips(
    clips: list[dict] | None = None,
    output_filename: str = "mashup_dialogue.mp4",
    pad_before: float = 0.12,
    pad_after: float = 0.18,
    plan_filename: str = "",
    bgm_name: str = "",
    bgm_start_sec: float | None = None,
    bgm_volume: float | None = None,
    bgm_ducking: bool | None = None,
) -> str:
    """将多部不同电影的台词片段渲染成【0秒极速硬切】的隔剧对话混剪视频（可选叠加 BGM 与自动人声闪避）。
    自动完成：满屏 16:9 (1280x720) 无黑边统一画幅、loudnorm 人声响度统一、20ms 音频防爆音微淡化、可选 BGM 混音与侧链闪避、自动清理临时文件。
    优先传入已校验落盘的 `plan_filename`，也可直接提供片段列表。切片覆盖已索引台词至少一半时，检查同片重复。
    每个最终片段必须在 0.3～8.5 秒内，不为满足时长而截断台词。

    带 dialogue_source 的剧本在渲染前逐句检查原片音轨。缺乏可靠切点时返回待复核 UID。
    成片保留原画与硬字幕；检测到片段边缘的短暂换镜时，用当前镜头的原帧补足视频时长。

    Args:
        clips: 可选，手动传入片段列表（至少 2 段），每项需含 movie_name、start_sec、end_sec；若已提供 plan_filename 可省略。
        output_filename: 用户指定或本次任务确定的成片文件名。
        pad_before: 每句开头前保留的极短缓冲秒数（0.0~0.5，默认 0.12 秒，防快起音吞首字）。
        pad_after: 每句结尾后保留的极短缓冲秒数（0.0~0.5，默认 0.18 秒，防快语速吞尾字）。
        plan_filename: /plans/ 目录下本次使用的混剪计划文件名，直接从磁盘读取。
        bgm_name: 可选，BGM 名称（来自 list_bgms）。留空沿用计划，传 "none" 可取消配乐。
        bgm_start_sec: 可选，音频切入秒数。省略时沿用同曲计划，新选 LOSER_BGM 从 8.95 秒切入，其他曲目从 0 秒切入。
        bgm_volume: 可选，响度归一化后的音量比例（0.05~0.50）。省略时沿用同曲计划，新配乐默认 0.24。
        bgm_ducking: 可选，是否自动压低配乐。省略时沿用同曲计划，新配乐默认关闭。
    """
    resolved_clips = clips
    review_dialogue = False
    plan_source = None
    resolved_plan_name = ""
    plan_bgm = None

    if plan_filename and plan_filename.strip():
        cleaned = plan_filename.strip().replace("\\", "/")
        for prefix in ("/plans/", "plans/"):
            if cleaned.startswith(prefix):
                cleaned = cleaned[len(prefix) :]
        plan_path = WORKSPACE_DIR / "plans" / Path(cleaned).name
        if not plan_path.exists():
            return json.dumps(
                {"ok": False, "error": f"未找到剪辑方案文件: /plans/{plan_path.name}"},
                ensure_ascii=False,
            )
        try:
            plan_data = json.loads(plan_path.read_text(encoding="utf-8"))
        except Exception as e:
            return json.dumps(
                {"ok": False, "error": f"解析计划文件失败: {e}"},
                ensure_ascii=False,
            )
        resolved_plan_name = plan_path.name
        resolved_clips = plan_data.get("clips") or plan_data.get("segments")
        plan_source = plan_data.get("dialogue_source")
        review_dialogue = plan_source in ("sample", "formal")
        assembly = plan_data.get("assembly") or {}
        if isinstance(assembly, dict):
            if "pad_before" in assembly and pad_before == 0.12:
                pad_before = float(assembly["pad_before"])
            if "pad_after" in assembly and pad_after == 0.18:
                pad_after = float(assembly["pad_after"])
            plan_bgm = assembly.get("bgm")
        if (not output_filename or output_filename == "mashup_dialogue.mp4") and plan_data.get("final_output"):
            output_filename = str(plan_data["final_output"])

    if not isinstance(resolved_clips, list) or len(resolved_clips) < 2:
        return json.dumps(
            {
                "ok": False,
                "error": "未提供有效的 clips 列表（至少需要 2 个片段），请传入 plan_filename 或 clips。",
            },
            ensure_ascii=False,
        )

    # 预先校验 BGM 文件与切入点（快速失败，避免白跑几十秒视频渲染）
    try:
        bgm = resolve_mashup_bgm(
            bgm_name, saved=plan_bgm, start_sec=bgm_start_sec, volume=bgm_volume, ducking=bgm_ducking,
        )
        if bgm:
            bgm_info = _probe_summary(bgm.path)
            if bgm.start_sec >= max(0.0, bgm_info["duration_sec"] - 0.5):
                return json.dumps(
                    {
                        "ok": False,
                        "error": f"BGM 切入点 bgm_start_sec={bgm.start_sec}s 越界（{bgm.name} 总时长 {bgm_info['duration_sec']:.2f}s）。",
                    },
                    ensure_ascii=False,
                )
    except Exception as e:
        return json.dumps({"ok": False, "error": str(e)}, ensure_ascii=False)

    clips = resolved_clips

    safe_pad_b = max(0.0, min(0.5, float(pad_before)))
    safe_pad_a = max(0.0, min(0.5, float(pad_after)))

    # 1. 预先校验全部片段的电影路径与时间边界（若计划含静音间隙，自动限幅防止吞入相邻句字头）
    validated: list[tuple[str, Path, float, float]] = []
    duration_cache: dict[str, float] = {}
    cut_audit: list[dict] = []
    fps = 25
    if review_dialogue:
        from movie_editor_agent.tools.cut_review import (
            PICTURE_FPS,
            _matches_edges,
            _spoken,
            chain_words,
            check_segment,
            hear_in_sequence,
            hear_segment,
            hear_window,
            mark_cut_rejected,
            picture_edges,
            review_cut,
            suggest_cut_adjustments,
        )
        from movie_editor_agent.tools.dialogue_tools import saved_clip_errors
        if not all(isinstance(c, dict) for c in clips):
            return json.dumps({"ok": False, "error": "剧本片段结构无效"}, ensure_ascii=False)
        try:
            problems = saved_clip_errors(plan_source, clips)
            report = plan_data.get("script_review") or {}
            if not isinstance(report, dict):
                raise ValueError("剧本的审稿数据格式异常")
            replacements = set(report.get("needs_replacement") or ())
            for i, clip in enumerate(clips):
                if clip.get("line_uid") in replacements:
                    problems.setdefault(i, "审稿发现疑似错听或残句，尚未找到可靠替换，请先换句")
        except (OSError, sqlite3.Error, ValueError, TypeError) as exc:
            return json.dumps({"ok": False, "error": f"完整性复核失败 {exc}"}, ensure_ascii=False)
        if problems:
            pending = [dict(index=i+1, line_uid=clips[i].get("line_uid"), text=clips[i].get("text"),
                            reason=reason) for i, reason in problems.items()]
            return _revision_request(clips, pending, resolved_plan_name, plan_source, "剧本完整性检查")
        fps = PICTURE_FPS
        raw_asr_map = _load_raw_asr_map(clips)
    for idx, c in enumerate(clips):
        try:
            m_name, v_path = _resolve_video_path(str(c["movie_name"]))
            s_sec = float(c["start_sec"])
            e_sec = float(c["end_sec"])
        except Exception as e:
            return json.dumps(
                {"ok": False, "error": f"第 {idx + 1} 段参数异常: {e}"},
                ensure_ascii=False,
            )

        if m_name not in duration_cache:
            duration_cache[m_name] = _probe_summary(v_path)["duration_sec"]
        total_dur = duration_cache[m_name]

        if not (
            all(math.isfinite(t) for t in (s_sec, e_sec, total_dur))
            and 0 <= s_sec < e_sec <= total_dur
        ):
            return json.dumps(
                {
                    "ok": False,
                    "error": f"第 {idx + 1} 段《{m_name}》的时间无效或超出原片范围。",
                },
                ensure_ascii=False,
            )
        cut_start, cut_end = dialogue_cut_bounds(
            s_sec, e_sec, safe_pad_b, safe_pad_a, c.get("gap_before_sec"), c.get("gap_after_sec"),
            video_end=total_dur,
        )
        if review_dialogue:
            text = str(c.get("text") or "").strip()
            if not text:
                return json.dumps({"ok": False, "error": f"第 {idx + 1} 段缺少待复核台词"}, ensure_ascii=False)
            uid_str = str(c.get("line_uid") or "").strip()
            try:
                review = review_cut(
                    v_path,
                    text,
                    (s_sec, e_sec),
                    (cut_start, cut_end),
                    total_dur,
                    line_uid=uid_str,
                    raw_asr_text=raw_asr_map.get(uid_str, ""),
                )
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                return json.dumps(
                    {"ok": False, "error": f"第 {idx + 1} 段原音轨复核失败: {exc}",
                     "line_uid": c.get("line_uid")},
                    ensure_ascii=False,
                )
            initial_cut = [cut_start, cut_end]
            cut_start, cut_end = review.start_sec, review.end_sec
            if review.speech_start_sec is not None and review.speech_end_sec is not None:
                cut_start, cut_end = limit_dialogue_padding(
                    review.speech_start_sec, review.speech_end_sec, cut_start, cut_end,
                )
                review = replace(review, start_sec=cut_start, end_sec=cut_end)
            cut_audit.append({
                "index": idx + 1, "line_uid": uid_str, "movie_name": m_name, "text": text,
                "indexed_sec": [s_sec, e_sec], "initial_cut_sec": initial_cut,
                **asdict(review),
            })
        seg_dur = round(cut_end - cut_start, 3)
        if not within_dialogue_duration(seg_dur):
            reason = f"第 {idx + 1} 段《{m_name}》切片 {seg_dur:g} 秒，单段须为 {DIALOGUE_CLIP_RANGE}，请换句。"
            if review_dialogue:
                return _revision_request(
                    clips,
                    [{"index": idx + 1, "line_uid": c.get("line_uid"), "text": c.get("text"), "reason": reason}],
                    resolved_plan_name,
                    plan_source,
                    "原音轨切点复核",
                )
            return json.dumps(
                {
                    "ok": False, "error": reason,
                    "needs_cut_review": [{"index": idx + 1, "line_uid": c.get("line_uid"), "reason": reason}],
                },
                ensure_ascii=False,
            )
        validated.append((m_name, v_path, cut_start, seg_dur))

    if review_dialogue:
        pending = []
        for item in cut_audit:
            if item["status"] != "needs_review":
                continue
            pending.append({
                "index": item["index"],
                "line_uid": item["line_uid"],
                "movie_name": item["movie_name"],
                "text": item["text"],
                "heard_transcript": item["transcript"],
                "reason": item["reason"],
            })
        if pending:
            # 既然本轮需打回换句，顺便快速筛查其余常规片段的独立听审，一次合并上报，省去二次整片编码后再打回
            for pos, item in enumerate(cut_audit):
                if item["status"] != "matched_words" or len(_spoken(item["text"])) < 4:
                    continue
                _, v_p, c_s, s_d = validated[pos]
                try:
                    w_heard = hear_window(v_p, c_s, c_s + s_d)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError):
                    continue
                if w_reason := check_segment(item["text"], w_heard, chain_words(clips, pos)):
                    pending.append({
                        "index": item["index"],
                        "line_uid": item["line_uid"],
                        "movie_name": item["movie_name"],
                        "text": item["text"],
                        "heard_transcript": w_heard,
                        "reason": w_reason,
                    })
            pending.sort(key=lambda x: x["index"])
            return _revision_request(clips, pending, resolved_plan_name, plan_source, "原音轨切点复核")

    try:
        _check_dialogue_reuse(validated)
    except (ValueError, sqlite3.Error) as exc:
        return json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=False)

    out_path = _safe_output_path(output_filename, "mashup_dialogue", ".mp4")

    # 2. 在临时目录逐段标准化（满屏 16:9 + loudnorm 响度统一 + 20ms 防爆音）再无损硬切拼接
    with tempfile.TemporaryDirectory(dir=out_path.parent, prefix=".render-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        staged = tmp_path / "delivery" / out_path.name
        staged.parent.mkdir()
        seg_files: list[Path] = []

        def _encode_one(idx: int, m_name: str, v_path: Path, cut_start: float, seg_dur: float, target_out: Path):
            fade_d = min(0.02, seg_dur / 4.0)
            fade_out_st = max(0.0, seg_dur - fade_d)
            vf = (
                "scale=1280:720:force_original_aspect_ratio=increase,"
                f"crop=1280:720,setsar=1,fps={fps},format=yuv420p"
            )
            edge_frames = {"head": 0, "tail": 0}
            if review_dialogue:
                entry = cut_audit[idx]
                if entry["speech_start_sec"] is not None:
                    head, tail, count = picture_edges(
                        v_path, cut_start, seg_dur, entry["speech_start_sec"], entry["speech_end_sec"],
                    )
                    if head or tail:
                        edge_frames = {"head": head, "tail": tail}
                        # 用本段首尾的安全帧补齐画面，维持原音轨时长。
                        vf += (
                            f",trim=start_frame={head}:end_frame={count - tail},setpts=PTS-STARTPTS,"
                            f"tpad=start={head}:stop={tail}:start_mode=clone:stop_mode=clone"
                        )
            af = (
                f"aresample=44100,aformat=sample_fmts=fltp:channel_layouts=stereo,"
                f"loudnorm=I=-16:TP=-1.5:LRA=11,"
                f"afade=t=in:st=0:d={fade_d:.3f},"
                f"afade=t=out:st={fade_out_st:.3f}:d={fade_d:.3f}"
            )
            # 接近上限时按完整视频帧收尾，音轨仍保留经校验的原片区间。
            near_ceiling = seg_dur > MAX_DIALOGUE_CLIP_SEC - 1 / fps
            if review_dialogue or near_ceiling:
                # loudnorm 可能将最后一个处理块补满，不能把末尾补出的静音带入下段。
                af += f",atrim=duration={seg_dur:.3f},asetpts=PTS-STARTPTS"
            if near_ceiling:
                max_frames = math.floor(MAX_DIALOGUE_CLIP_SEC * fps)
                vf += f",trim=end_frame={max_frames},setpts=PTS-STARTPTS"
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{cut_start:.3f}",
                "-t",
                f"{seg_dur:.3f}",
                "-i",
                str(v_path),
                "-vf",
                vf,
                "-af",
                af,
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-crf",
                "22",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-video_track_timescale",
                "25000",
            ]
            if near_ceiling:
                cmd.extend(["-t", f"{seg_dur:.3f}"])
            cmd.append(str(target_out))
            proc = run_media(
                cmd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
            if proc.returncode != 0 or not target_out.exists():
                raise RuntimeError(f"FFmpeg 渲染失败: {proc.stderr[-400:]}")
            media = _probe_summary(target_out)
            return media, edge_frames

        for idx, (m_name, v_path, cut_start, seg_dur) in enumerate(validated):
            seg_out = tmp_path / f"seg_{idx:03d}.mp4"
            try:
                media, edge_frames = _encode_one(idx, m_name, v_path, cut_start, seg_dur, seg_out)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
                return json.dumps(
                    {"ok": False, "error": f"第 {idx + 1} 段《{m_name}》渲染或画面切点检查失败: {exc}"},
                    ensure_ascii=False,
                )
            encoded_sec = media["duration_sec"]
            if not within_dialogue_duration(encoded_sec):
                reason = (
                    f"第 {idx + 1} 段《{m_name}》编码后 {encoded_sec:g} 秒，"
                    f"单段须为 {DIALOGUE_CLIP_RANGE}，请调整安全缓冲或换句。"
                )
                if review_dialogue:
                    return _revision_request(
                        clips,
                        [{"index": idx + 1, "line_uid": clips[idx].get("line_uid"), "text": clips[idx].get("text"), "reason": reason}],
                        resolved_plan_name,
                        plan_source,
                        "编码后独立听审",
                    )
                return json.dumps(
                    {
                        "ok": False, "error": reason,
                        "needs_cut_review": [{"index": idx + 1, "line_uid": clips[idx].get("line_uid"), "reason": reason}],
                    },
                    ensure_ascii=False,
                )
            if review_dialogue:
                entry = cut_audit[idx]
                entry["picture_edge_frames"] = edge_frames
                entry["encoded_duration_sec"] = encoded_sec
                entry["chain_words"] = chain_words(clips, idx)
                delta = round(abs(media["video_duration_sec"] - media["audio_duration_sec"]), 6)
                entry["av_delta_sec"] = round(delta, 3)
                reason = ""
                if not media["has_audio"] or not media["video_codec"] or delta > 2 / fps:
                    reason = "编码后缺少音视频轨或音画时长偏差超过两帧"
                elif entry["status"] == "matched_words":
                    try:
                        heard = hear_segment(seg_out)
                    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                        return json.dumps({"ok": False, "error": f"第 {idx+1} 段独立听审失败 {exc}"}, ensure_ascii=False)
                    entry["encoded_transcript"] = heard
                    reason = check_segment(entry["text"], heard, entry["chain_words"])
                    # 编码后首尾吞字或带入邻句时，自适应微调切点并重切复验（至多 2 次）
                    if reason:
                        total_dur = duration_cache[m_name]
                        for retry_idx, (adj_s, adj_e) in enumerate(
                            suggest_cut_adjustments(
                                entry["text"],
                                heard,
                                cut_start,
                                cut_start + seg_dur,
                                entry["speech_start_sec"],
                                entry["speech_end_sec"],
                                total_dur,
                            ),
                            start=1,
                        ):
                            adj_dur = round(adj_e - adj_s, 3)
                            retry_out = tmp_path / f"seg_{idx:03d}_r{retry_idx}.mp4"
                            try:
                                r_media, r_edges = _encode_one(idx, m_name, v_path, adj_s, adj_dur, retry_out)
                                r_delta = abs(r_media["video_duration_sec"] - r_media["audio_duration_sec"])
                                if (
                                    not within_dialogue_duration(r_media["duration_sec"])
                                    or not r_media["has_audio"]
                                    or not r_media["video_codec"]
                                    or r_delta > 2 / fps
                                ):
                                    continue
                                r_heard = hear_segment(retry_out)
                                r_reason = check_segment(entry["text"], r_heard, entry["chain_words"])
                            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
                                continue
                            if not r_reason:
                                retry_out.replace(seg_out)
                                entry["start_sec"] = adj_s
                                entry["end_sec"] = adj_e
                                entry["picture_edge_frames"] = r_edges
                                entry["encoded_duration_sec"] = r_media["duration_sec"]
                                entry["av_delta_sec"] = round(r_delta, 3)
                                entry["encoded_transcript"] = r_heard
                                entry["cut_adjusted"] = True
                                reason = ""
                                break
                elif entry["status"] == "translated_speech" and entry["chain_words"]:
                    reason = "外语原声无法验证中文接龙词，请更换为实际说出接龙词的片段"
                if reason:
                    pending.append(dict(index=idx+1, line_uid=entry["line_uid"], text=entry["text"],
                                        heard_transcript=entry.get("encoded_transcript"), reason=reason))
            seg_files.append(seg_out)

        if review_dialogue and pending:
            for issue in list(pending):
                pos = issue["index"] - 1
                entry = cut_audit[pos]
                if "encoded_transcript" not in entry:
                    continue
                try:
                    joined = hear_in_sequence(seg_files, pos)
                except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                    return json.dumps({"ok": False, "error": f"第 {pos+1} 段拼接听审失败 {exc}"}, ensure_ascii=False)
                entry["sequence_transcript"] = joined
                if not check_segment(entry["text"], joined, entry["chain_words"]):
                    pending.remove(issue)
        if review_dialogue and pending:
            # 将切点调整与串联听审后仍存在固有音轨对齐失败的片段写回缓存，防止后续重复选入
            for issue in pending:
                pos = issue["index"] - 1
                entry = cut_audit[pos]
                final_heard = entry.get("sequence_transcript") or entry.get("encoded_transcript") or ""
                if "encoded_transcript" in entry and not _matches_edges(entry["text"], final_heard):
                    mark_cut_rejected(
                        validated[pos][1],
                        entry["text"],
                        tuple(entry["indexed_sec"]),
                        entry["line_uid"],
                        final_heard,
                        issue["reason"],
                    )
            return _revision_request(clips, pending, resolved_plan_name, plan_source, "编码后独立听审")

        # 3. 写入 concat 清单，0 秒硬切无损合并
        concat_txt = tmp_path / "list.txt"
        concat_txt.write_text(
            "\n".join(f"file '{p.name}'" for p in seg_files),
            encoding="utf-8",
        )
        merge_target = (tmp_path / "merged_no_bgm.mp4") if bgm else staged
        merge_cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_txt),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            str(merge_target),
        ]
        proc = run_media(
            merge_cmd,
            cwd=tmp_dir,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=90,
        )
        if proc.returncode != 0 or not merge_target.exists():
            return json.dumps(
                {
                    "ok": False,
                    "error": "多段硬切合并失败",
                    "stderr_tail": proc.stderr[-400:],
                },
                ensure_ascii=False,
            )

        # 4. 可选叠加 BGM，按本次解析出的配置决定是否开启侧链闪避。
        if bgm:
            ok_mix, mix_err = _mix_bgm_into_video(
                src_video=merge_target,
                dst_video=staged,
                bgm_path=bgm.path,
                bgm_start_sec=bgm.start_sec,
                bgm_volume=bgm.volume,
                bgm_ducking=bgm.ducking,
            )
            if not ok_mix:
                return json.dumps(
                    {"ok": False, "error": mix_err},
                    ensure_ascii=False,
                )

        final_media = _probe_summary(staged)
        actual_dur = round(final_media["duration_sec"], 2)
        if review_dialogue and (not final_media["has_audio"] or not final_media["video_codec"] or
                                abs(final_media["video_duration_sec"] - final_media["audio_duration_sec"]) > 2 / fps):
            return json.dumps({"ok": False, "error": "成片缺少音视频轨或音画时长偏差超过两帧，未交付"}, ensure_ascii=False)
        publish_media(staged, out_path)

    result_payload: dict = {
        "ok": True,
        "output_filename": out_path.name,
        "output_path": str(out_path),
        "clip_count": len(validated),
        "actual_duration_sec": actual_dur,
        "file_size_kb": round(out_path.stat().st_size / 1024, 1),
    }
    if bgm:
        result_payload["bgm"] = {
            "bgm_name": bgm.name,
            "bgm_start_sec": bgm.start_sec,
            "bgm_volume": bgm.volume,
            "bgm_ducking": bgm.ducking,
        }
    if review_dialogue:
        review_path = out_path.with_suffix(".cut_review.json")
        summary = {
            "checked": len(cut_audit),
            "matched_words": sum(item["status"] == "matched_words" for item in cut_audit),
            "encoded_checked": sum("encoded_transcript" in item for item in cut_audit),
            "av_delta_sec": round(abs(final_media["video_duration_sec"] - final_media["audio_duration_sec"]), 3),
            "translated_speech": sum(item["status"] == "translated_speech" for item in cut_audit),
            "picture_edges_adjusted": sum(any(item["picture_edge_frames"].values()) for item in cut_audit),
            "cut_adjusted": sum(bool(item.get("cut_adjusted")) for item in cut_audit),
            "pending": pending,
        }
        review_path.write_text(
            json.dumps({"summary": summary, "clips": cut_audit}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        result_payload["cut_review"] = {**summary, "report_path": str(review_path)}
    return json.dumps(
        result_payload,
        ensure_ascii=False,
        indent=2,
    )
