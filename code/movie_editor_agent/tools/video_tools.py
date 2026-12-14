"""多电影视频探测、裁剪、多段混剪拼接与动图导出工具层（供 video-editor 子智能体使用）。"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from langchain_core.tools import tool

from movie_editor_agent.config import OUTPUT_DIR, ensure_directories, resolve_movie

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
    proc = subprocess.run(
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
        str(out_path),
    ]

    try:
        proc = subprocess.run(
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

    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        return json.dumps(
            {
                "ok": False,
                "error": "FFmpeg 裁剪失败",
                "stderr_tail": proc.stderr[-600:],
            },
            ensure_ascii=False,
        )

    actual_dur = round(_probe_summary(out_path)["duration_sec"], 2)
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
            str(out_path),
        ]
    )

    try:
        proc = subprocess.run(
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

    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        return json.dumps(
            {
                "ok": False,
                "error": "FFmpeg 拼接失败",
                "stderr_tail": proc.stderr[-800:],
            },
            ensure_ascii=False,
        )

    actual_dur = round(_probe_summary(out_path)["duration_sec"], 2)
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
        str(out_path),
    ]

    try:
        proc = subprocess.run(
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

    if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        return json.dumps(
            {
                "ok": False,
                "error": "FFmpeg 动图导出失败",
                "stderr_tail": proc.stderr[-600:],
            },
            ensure_ascii=False,
        )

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
