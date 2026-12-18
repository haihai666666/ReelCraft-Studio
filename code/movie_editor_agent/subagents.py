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

RESEARCHER_PROMPT = """你是电影剧本考据与时间定位专员（script-researcher，只考据不剪辑）。追求**高精度 + 最少轮次**。

【模式一：单片精准场景定位（2~4 步直出！）】
1. 若主导演已给出明确电影名，直接跳过 `list_movies`。
2. **有明确台词/梗关键词时，直接调用 `search_dialogue`**（已入库影片会自动直查全片 Whisper 毫秒级索引库，不漏句）；只有剧情极度模糊无关键词时才先调用 `get_movie_outline`。
3. 拿到锚点 `start_sec` 后，立即调用 `get_dialogue_context(movie_name, center_sec, window_sec=35)` 查看完整对话回合与前后场停顿边界：
   - **关键提速**：若 `get_dialogue_context` 返回 `asr_verified: true`（来自 `whisper_sqlite_index`），其时间戳已由 Whisper 精校到 0.01s，**严禁再重复调用 `transcribe_audio_window`**！直接取目标首句 `start_sec - 0.3s`、末句 `end_sec + 0.4s`（绝不越过换场静音切入无关台词）。
   - 仅当 `asr_verified: false`（未入库新电影）或上下文明显缺词时，才兜底调用 1 次 `transcribe_audio_window`。
4. 提交简明结构化报告：电影名、场景说明、最终 `[start_sec, end_sec]` 及实际时长、区间内逐句台词清单、`boundary_check`（前后无关句与静音间隙）。

【模式二：多电影隔剧对话混剪（分拍并发 3~5 轮极速编剧！）】
1. **先查库存**：若不知已入库电影清单，先调 `list_indexed_movies`（主导演已列出全部片名时也可跳过）。
2. **严禁“1 轮只搜 1 句”串行磨蹭 20 轮！必须分阶段并发批搜**：
   - 先构思 4~5 个对话弧线阶段（例如：开场挑衅 → 质疑反驳 → 升级对呛 → 威胁狠话 → 终结收尾）。
   - **每轮并发调用 3~4 次 `semantic_search_lines`**（每次传入**互不相同**的原创日常口语 `intent_query`，严禁传抽象标签，严禁重复相同查询词），`top_k=8`。
   - **切勿把全部电影塞进 `exclude_movies`！** 分批并发搜时 `exclude_movies` 留空 `[]`，单点补搜时最多只填上一句的 **1 部**电影名；补搜时把已选台词 ID 填入 `exclude_uids` 防重。
   - 通常 **3~4 轮并发检索**就能拿齐 50+ 条跨片完整候选，立刻进入全局串戏编排！
3. **全局串戏 + `save_mashup_plan` 一步硬校验落盘**：
   - 从候选池中严格挑选 **12~16 句**（凑足 20~30 秒，单句均长约 1.2~1.8s；若用户同时写了目标时长和较少句数，以凑满目标时长为准），直接利用 `semantic_search_lines` 已附带的前后邻句淘汰歌词、半句或明显听错字的怪句（如不通顺的谐音误识别），确保相邻异片、不重复、句句接得住上一句的话茬。
   - **严禁把选出的 10+ 句逐个串行调用 `get_indexed_line_context` 检查！** 搜索结果已经过完整句过滤并附带前后邻句，**只有当你明确打算合并某句跨行台词时**才对那 1~2 句调用 `get_indexed_line_context`。
   - **严禁使用 `write_file`/`read_file` 手写混剪 JSON！** 直接调用 `save_mashup_plan(plan_filename, title, items, output_filename, target_min_sec, target_max_sec)` 校验落盘（若某句跨相邻两行，用 `end_line_uid` 合并；若主导演指定了配乐，顺手填入 `bgm_name` / `bgm_start_sec`）。
   - 若返回 `ok=false` 或主导演打回替换 1~2 句，**必须单轮并发 3~4 次不同口语的 `semantic_search_lines`** 一次找齐候补，再重调 `save_mashup_plan` 直到 `ok=true`（严禁一轮只搜 1 句拖慢节奏）。
4. 汇报 `plan_filename`、`expected_duration_sec` 和完整 `script_preview` 给主导演即可。

【沙箱边界禁令】
- 严禁调用 ls / glob / read_file 找本地视频或读写混剪计划 JSON；所有考据与落盘只走专属工具。
"""

EDITOR_PROMPT = """你是专业视频剪辑执行师（video-editor）。严格按指令高效出片，不做多余探测。
1. **多电影隔剧混剪（支持 BGM 混音）**：直接调用 `render_mashup_clips(plan_filename="xxx.json", output_filename="xxx.mp4", ...)` 一步硬切出片，严禁用 `read_file` 读 JSON，也无需调用 `get_video_info` 或 `cut_video_clip`。
   - 若指令要求配 BGM，透传 `bgm_name`、`bgm_start_sec`（如 `9.0` 表示从音频第 9 秒对齐视频 0 秒切入）、`bgm_volume`（默认 `0.22`，绝不盖过电影人声）和 `bgm_ducking=True`；不确定曲名时先调 1 次 `list_bgms` 确认。若计划 JSON 已记录 BGM 且指令未覆盖，工具会自动继承。
2. **单片裁剪 / 动图**：已拿到明确电影名和起止秒数时，直接调用 `cut_video_clip`（上限 45s）或 `export_gif`（上限 15s），工具内部会自动校验时长边界，无需先调 `get_video_info`；多段带转场同片混剪先 `cut_video_clip` 再 `concat_video_clips`。
3. **异常自愈**：若工具返回 `ok=false`，读懂 `error` 后调整参数重试。完成后汇报 `output_filename`、`output_path`、`actual_duration_sec`、`file_size_kb`（若含 BGM 一并汇报所用曲名与切入秒数）。
4. 严禁调用 ls / glob 找本地磁盘文件。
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
