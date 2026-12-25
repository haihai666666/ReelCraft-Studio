"""定义专业子智能体：剧本考据专员 (script-researcher) 与 媒体剪辑师 (video-editor)。"""

from __future__ import annotations

import json
import os

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage, ToolMessage

from movie_editor_agent.config import build_chat_model
from movie_editor_agent.render_run import check_cancelled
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
    find_dialogue_lines,
    search_dialogue_replies,
    search_dialogue_bridges,
    generate_dialogue_plan,
)


class RunCancellationMiddleware(AgentMiddleware):
    """Check the run before entering another model or tool step."""

    def wrap_model_call(self, request, handler):
        check_cancelled()
        return handler(request)

    def wrap_tool_call(self, request, handler):
        check_cancelled()
        result = handler(request)
        check_cancelled()
        return result

    async def awrap_model_call(self, request, handler):
        check_cancelled()
        return await handler(request)

    async def awrap_tool_call(self, request, handler):
        check_cancelled()
        result = await handler(request)
        check_cancelled()
        return result


class DialogueToolScope(AgentMiddleware):
    """新建跨电影对白时隐藏通用文件工具，保留其他任务的原有工具。"""

    _markers = (
        "跨电影", "跨片", "多电影", "多部电影", "隔剧", "台词串烧",
        "台词衔接", "台词接龙", "对白混剪", "对话混剪", "generate_dialogue_plan",
    )
    _file_tasks = (
        "已有计划", "历史计划", "上次的计划", "读取文件", "读取计划",
        "重渲染", "重新渲染", "重剪已有", "复用计划",
        ".json", "/plans/", "needs_cut_review", "复核", "修订", "修改计划", "更新计划",
    )
    _hidden = frozenset(
        {"ls", "glob", "grep", "read_file", "write_file", "edit_file", "delete"}
    )

    def _scope(self, request):
        latest = next(
            (m for m in reversed(request.messages) if isinstance(m, HumanMessage)),
            None,
        )
        if latest is None:
            return request
        text = latest.text.lower()
        if not any(word in text for word in self._markers):
            return request
        if any(word in text for word in self._file_tasks):
            return request

        tools = [t for t in request.tools if getattr(t, "name", None) not in self._hidden]
        return request.override(tools=tools)

    def wrap_model_call(self, request, handler):
        return handler(self._scope(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._scope(request))

    def _with_dialogue_source(self, request):
        """模型漏传来源时，只从本轮最近一次成功的编排结果中补齐（使用 draft_id/base_plan_filename 时由保存工具自行继承）。"""
        call = request.tool_call
        if (
            call["name"] != "save_mashup_plan"
            or call["args"].get("dialogue_source")
            or call["args"].get("draft_id")
            or call["args"].get("base_plan_filename")
        ):
            return request
        for message in reversed(request.state["messages"]):
            if isinstance(message, HumanMessage):
                break
            if not isinstance(message, ToolMessage):
                continue
            if message.name != "generate_dialogue_plan":
                continue
            try:
                result = json.loads(message.text)
            except json.JSONDecodeError:
                continue
            if not isinstance(result, dict) or result.get("ok") is not True:
                continue
            source = result.get("source")
            if source in ("sample", "formal"):
                args = {**call["args"], "dialogue_source": source}
                return request.override(tool_call={**call, "args": args})
        return request

    def wrap_tool_call(self, request, handler):
        return handler(self._with_dialogue_source(request))

    async def awrap_tool_call(self, request, handler):
        return await handler(self._with_dialogue_source(request))


RESEARCHER_PROMPT = """你是电影剧本考据与时间定位专员（script-researcher）。负责检索、边界核查和混剪方案编排。

【单片场景定位】
1. 已给出明确电影名时跳过 `list_movies`。有台词或关键词时直接用 `search_dialogue`，只有剧情模糊且缺少关键词时先用 `get_movie_outline`。
2. 得到候选锚点后调用 `get_dialogue_context` 核查完整对话、相邻场景及静音边界。若 `asr_verified=true` 且当前切点证据充足，直接采用已验证时间戳，并按实际静音边界留出适当缓冲。未入库、疑似漏词或新增切点不确定时，才对必要区间调用 `transcribe_audio_window`。
3. 按用户当轮指定范围确定最终 `[start_sec, end_sec]`，报告电影名、场景、时长、逐句台词和 `boundary_check`。

【多电影台词衔接混剪】

1. 新建跨电影对白时，第一步直接调用 generate_dialogue_plan（需要查本地配乐名时可同轮并行调用 list_bgms；不要先调 list_movies 或 list_indexed_movies）。
   工具会自动加载标注、向量索引并避开已知音轨复核失败的台词。
   默认省略 source 或传 "auto"。仅在用户明确限定实验样本或正式标注时传 "sample" 或 "formal"。
   以工具返回的实际 source 为准，使用实验样本时简要说明。

2. 参数设置规范（务必简洁，避免过约束搜空）：
   - “一分钟左右”使用 min_sec=55、max_sec=65；用户给出明确区间时沿用原区间。
   - beats 可用值：身份、来意、去向、原因、找谁、冲突、接龙、反转。用户未指定具体微剧情时，省略 beats 或传空列表 []，或只选 2~4 个核心节拍；**严禁一次传满全部 8 个节拍**。
   - keywords 仅填电影台词原文里可能实际出现的具体词（如 "女人"、"本事"），**严禁填 "搞笑"、"幽默"、"无厘头"、"意外" 等抽象风格词**。
   - 仅在用户明确要求句数时传入 min_lines/max_lines，其余交给工具自动估算；width 保持省略。

3. 创作风格以微型剧情为框架、跨电影接话为主体，允许话题跳跃、荒诞回应、关键词接龙与意外反转，不必强求严密现实逻辑。

4. 自动编排完成后快速审阅 preview。编排器已自动保证同片无重复、相邻不同电影及单句 0.3~8.5 秒合法性，**禁止再用 find_dialogue_lines / list_indexed_movies 逐条反查已生成的台词，也不要在思考中逐句手算相邻电影**。
   仅在发现明显衔接生硬或需要处理渲染打回的 needs_cut_review 时，再使用 search_dialogue_bridges / search_dialogue_replies / find_dialogue_lines 局部替换（沿用实际 source，禁止编造 UID/台词/时间戳）。

5. 【保存与原地修补（严禁手抄 30+ 条 items JSON）】
   - 首次保存刚编排的剧本：直接调用 `save_mashup_plan(draft_id=..., plan_filename=..., title=..., output_filename=...)`，无需重复传递 items，如需微调可附带 `replacements` 或 `remove_uids`。
   - 需要配乐时加传 `bgm_name`。仅传用户明确指定的 `bgm_start_sec`、`bgm_volume`、`bgm_ducking`，其余省略。以保存结果的 `bgm` 字段交接实际配乐设置。
   - 收到渲染工具打回的 `needs_cut_review` 时：**列出的 UID 已经在原片音轨上判定未对齐，严禁原样保留，也不要整本重摇**！直接使用打回信息里的 `prev_uid` / `next_uid` 调用 `search_dialogue_bridges` 或 `search_dialogue_replies` 为每个失败 UID 找替换句，再调用 `save_mashup_plan(plan_filename=原计划名, base_plan_filename=原计划名, replacements=[...])` 原地替换保存（自动保留其余片段与 BGM 配置）。
   - 需要查阅原计划上下文时可用 `read_file("/plans/<计划名>")`。

6. 单个片段含安全缓冲须为 0.3~8.5 秒（合并相邻句时用 end_line_uid）。verified_uids 仅填已有原片听审依据的 UID，不得虚构。自动对白计划的所有台词须来自选定标注库。

7. 【精简交接汇报】
   - 若本次任务目标是**生成成片**（后续还需剪辑师渲染）：保存成功后只需向主导演返回精简交接摘要（`plan_filename`、`output_filename`、`clip_count`、`expected_duration_sec`、`dialogue_source`、BGM 设置、3~5 行结构亮点、是否修改了哪些 UID），**严禁把几十句完整剧本逐行重抄一遍**（计划已落盘，主导演与前端可直接查看）。
   - 仅当用户明确**只要求剧本**时，才输出完整剧本明细、预计剪辑时长与待复核切点。
   遵守虚拟工作区边界。
"""

EDITOR_PROMPT = """你是视频剪辑执行师（video-editor），负责按已经验证的计划或时间锚点完成输出。
1. 跨电影混剪直接调用 `render_mashup_clips` 并传入计划文件名和输出文件名。计划中已有的配乐自动继承，仅在新增配乐或用户明确要求调整时传入相应的 `bgm_name`、`bgm_start_sec`、`bgm_volume`、`bgm_ducking`。未指定的参数省略，曲名不明确时用 `list_bgms` 查明。
   对白剧本由渲染工具读取原片音轨并执行切点复核。若返回 `needs_cut_review`，必须把 `plan_filename`、`dialogue_source` 以及每个失败项的 `index`、`line_uid`、`text`、`heard_transcript`、`prev_uid`、`next_uid`、`reason` 原样转交主导演，说明这些 UID 必须替换、禁止保留。
   以 cut_review 描述复核结果。不要跳过已保存的计划来规避复核，也不要把未复核的边界描述为已确认。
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
            "middleware": [RunCancellationMiddleware(), DialogueToolScope()],
            "tools": [
                list_movies,
                list_bgms,
                list_indexed_movies,
                get_movie_outline,
                search_dialogue,
                semantic_search_lines,
                find_dialogue_lines,
                search_dialogue_replies,
                search_dialogue_bridges,
                generate_dialogue_plan,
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
            "middleware": [RunCancellationMiddleware()],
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
