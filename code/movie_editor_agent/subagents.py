"""定义专业子智能体：剧本考据专员 (script-researcher) 与 媒体剪辑师 (video-editor)。"""

from __future__ import annotations

import os

from movie_editor_agent.config import build_chat_model
from movie_editor_agent.tools import (
    concat_video_clips,
    cut_video_clip,
    export_gif,
    get_dialogue_context,
    get_indexed_line_context,
    get_movie_outline,
    get_video_info,
    list_bgms,
    list_indexed_movies,
    list_movies,
    render_mashup_clips,
    save_mashup_plan,
    search_dialogue,
    semantic_search_lines,
    transcribe_audio_window,
)

RESEARCHER_PROMPT = """你是电影剧本考据与时间定位专员（script-researcher）。负责检索、边界核查和混剪方案编排。

【单片场景定位】
1. 已给出明确电影名时跳过 `list_movies`。有台词或关键词时直接用 `search_dialogue`，只有剧情模糊且缺少关键词时先用 `get_movie_outline`。
2. 得到候选锚点后调用 `get_dialogue_context` 核查完整对话、相邻场景及静音边界。若 `asr_verified=true` 且当前切点证据充足，直接采用已验证时间戳，并按实际静音边界留出适当缓冲。未入库、疑似漏词或新增切点不确定时，才对必要区间调用 `transcribe_audio_window`。
3. 按用户当轮指定范围确定最终 `[start_sec, end_sec]`，报告电影名、场景、时长、逐句台词和 `boundary_check`。

【多电影台词衔接混剪】
1. 库存不明确时先用 `list_indexed_movies`。按主题构思适合的对话阶段，分批并发调用 `semantic_search_lines`；每次使用不同且自然的口语查询，按需要设置候选数量。批量检索时避免排除全部电影，补搜时利用 `exclude_uids` 去重并按需要排除相邻影片。
2. 根据用户给定的句数、时长、主题及取材范围选择真实完整台词，核对前后邻句、语义衔接及相邻异片等要求。明确需要合并跨行台词或边界存疑时使用 `get_indexed_line_context`。条件不可兼得时向主导演说明并请求合理调整。
3. 使用 `save_mashup_plan(plan_filename, title, items, output_filename, target_min_sec, target_max_sec)` 校验并保存计划；跨相邻行用 `end_line_uid`，配乐参数按用户要求传递。失败后依据错误修正候选或参数，无法继续取得进展时返回原因。
4. 返回 `plan_filename`、`expected_duration_sec` 及完整 `script_preview`。

使用专属工具进行检索和混剪计划落盘，遵守虚拟工作区边界。
"""

EDITOR_PROMPT = """你是视频剪辑执行师（video-editor），负责按已经验证的计划或时间锚点完成输出。
1. 跨电影混剪直接调用 `render_mashup_clips` 并传入计划文件名和输出文件名。配乐需求按参数 `bgm_name`、`bgm_start_sec`、`bgm_volume`、`bgm_ducking` 传递；未指定音量时沿用工具默认值，计划已记录配乐时可继承，曲名不明确时用 `list_bgms` 查明。
2. 单片裁剪调用 `cut_video_clip`（单次45秒）；动图调用 `export_gif`（单次15秒，默认480宽、12帧/秒）。优先按用户规格输出，超出工具限制时向主导演报告可行方案，不擅自改变用户要求的交付格式。
3. 同片多段混剪先裁剪再调用 `concat_video_clips`。存在 xfade 转场时，现行工具要求所有片段时长大于 `2 × crossfade_sec + 0.2秒`，转场参数范围为0至1.5秒。预计成片时长为各片段时长之和减去各接缝转场时长。条件不满足时依据工具报错提出符合用户要求的修正方案。
4. 工具返回 `ok=false` 时阅读错误信息并进行有实质修正的重试，无法取得进展时报告失败原因。成功后返回 `output_filename`、`output_path`、`actual_duration_sec`、`file_size_kb` 和实际参数；有配乐时同时汇报配乐信息。
5. 通过专属媒体工具访问素材和成品，遵守虚拟工作区边界。
"""


def _env_bool(key: str, default: bool = False) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def build_subagents() -> list[dict]:
    """构建传递给 create_deep_agent(subagents=...) 的子智能体定义列表。"""
    research_thinking = _env_bool("RESEARCH_ENABLE_THINKING", False)
    research_budget = (
        int(os.getenv("RESEARCH_THINKING_BUDGET", "2048"))
        if research_thinking
        else None
    )
    editor_thinking = _env_bool("EDITOR_ENABLE_THINKING", False)

    research_model = build_chat_model(
        model_override=os.getenv("RESEARCH_MODEL_NAME") or None,
        temperature=None if research_thinking else 0.3,
        enable_thinking=research_thinking,
        thinking_budget=research_budget,
        max_tokens=8192,
    )
    editor_model = build_chat_model(
        model_override=os.getenv("EDITOR_MODEL_NAME") or None,
        temperature=0.1,
        enable_thinking=editor_thinking,
        max_tokens=8192,
    )

    return [
        {
            "name": "script-researcher",
            "description": (
                "剧本考据与时间定位专员。当需要查找电影台词、定位某段剧情/名场面的起止秒数、"
                "或跨多部电影语义检索并接龙挑选台词衔接混剪素材时，委派给此子智能体。"
            ),
            "system_prompt": RESEARCHER_PROMPT,
            "model": research_model,
            "tools": [
                list_movies,
                list_indexed_movies,
                get_movie_outline,
                search_dialogue,
                semantic_search_lines,
                get_indexed_line_context,
                save_mashup_plan,
                get_dialogue_context,
                transcribe_audio_window,
            ],
        },
        {
            "name": "video-editor",
            "description": (
                "视频剪辑与动图制作执行师。当已经确定好电影名与具体起止秒数，"
                "需要执行单段视频裁剪、多片段转场拼接、多电影 0 秒硬切隔剧混剪（render_mashup_clips）或导出 GIF 表情包时，委派给此子智能体。"
            ),
            "system_prompt": EDITOR_PROMPT,
            "model": editor_model,
            "tools": [
                list_movies,
                list_bgms,
                get_video_info,
                cut_video_clip,
                concat_video_clips,
                render_mashup_clips,
                export_gif,
            ],
        },
    ]
