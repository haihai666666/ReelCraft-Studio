"""定义专业子智能体：剧本考据专员 (script-researcher) 与 媒体剪辑师 (video-editor)。"""

from __future__ import annotations

import json
import os

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage, ToolMessage

from movie_editor_agent.config import build_chat_model, discover_bgms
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
        "needs_cut_review", "repair_uids",
    )
    _repair_tasks = (
        "needs_cut_review", "repair_uids", "局部修补", "自动修补", "台词对齐", "打回的",
    )
    _file_tasks = (
        "已有计划", "历史计划", "上次的计划", "读取文件", "读取计划",
        "重渲染", "重新渲染", "重剪已有", "复用计划",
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
        if any(word in text for word in self._file_tasks) and not any(
            word in text for word in self._repair_tasks
        ):
            return request

        tools = [t for t in request.tools if getattr(t, "name", None) not in self._hidden]
        return request.override(tools=tools)

    def wrap_model_call(self, request, handler):
        return handler(self._scope(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._scope(request))

    def _with_dialogue_source(self, request):
        """模型漏传 draft_id / 来源 / 显式指定的 BGM 时，从本轮上下文安全补齐，避免 DeepSeek-V3.2 漏参死循环。"""
        call = request.tool_call
        if call["name"] != "save_mashup_plan":
            return request

        args = dict(call["args"] or {})
        changed = False
        need_draft = not (
            args.get("items") or args.get("draft_id") or args.get("base_plan_filename")
        )
        need_source = not (
            args.get("dialogue_source") or args.get("draft_id") or args.get("base_plan_filename")
        )
        need_bgm = not args.get("bgm_name") and not args.get("base_plan_filename")

        if not (need_draft or need_source or need_bgm):
            return request

        latest_human_text = ""
        latest_draft_id = ""
        latest_source = ""
        for message in reversed(request.state["messages"]):
            if isinstance(message, HumanMessage):
                latest_human_text = message.text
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
            if not latest_draft_id and isinstance(result.get("draft_id"), str):
                latest_draft_id = result["draft_id"].strip()
            if not latest_source and result.get("source") in ("sample", "formal"):
                latest_source = result["source"]

        if need_draft and latest_draft_id:
            args["draft_id"] = latest_draft_id
            changed = True
            need_source = False
        if need_source and latest_source:
            args["dialogue_source"] = latest_source
            changed = True
        if need_bgm and latest_human_text:
            no_bgm_markers = ("不要bgm", "无bgm", "不配乐", "不要配乐", "取消配乐", "去掉配乐", "不加bgm")
            lowered = latest_human_text.casefold()
            if not any(m in lowered for m in no_bgm_markers):
                matched = [
                    name for name in discover_bgms()
                    if name and name.casefold() in lowered
                ]
                if len(matched) == 1:
                    args["bgm_name"] = matched[0]
                    changed = True

        if not changed:
            return request
        return request.override(tool_call={**call, "args": args})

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
   新建剧本和独立查词、接话、桥接时默认省略 source 或传 "auto"，优先使用正式库。用户明确限定数据源时按要求传 "sample" 或 "formal"。
   修补已有剧本时，用原计划或渲染反馈中的 dialogue_source 作为查询工具的 source，保持同一剧本的数据源一致。
   以工具返回的实际 source 为准，使用实验样本时简要说明。

2. 参数设置规范（务必简洁，避免过约束搜空）：
   - “一分钟左右”使用 min_sec=55、max_sec=65；用户给出明确区间时沿用原区间。
   - beats 可用值：身份、来意、去向、原因、找谁、冲突、接龙、反转。用户未指定具体微剧情时，省略 beats 或传空列表 []，或只选 2~4 个核心节拍；**严禁一次传满全部 8 个节拍**。
   - keywords 仅填电影台词原文里可能实际出现的具体词（如 "女人"、"本事"），**严禁填 "搞笑"、"幽默"、"无厘头"、"意外" 等抽象风格词**。
   - 仅在用户明确要求句数时传入 min_lines/max_lines，其余交给工具自动估算；width 保持省略。

3. 创作风格以微型剧情为框架、跨电影接话为主体，允许话题跳跃、荒诞回应、关键词接龙与意外反转，不必强求严密现实逻辑。
   不要单靠“怎么、这样、这个”等泛词硬接。优先用具体事物、相同动作、问答、句式呼应和否认后的反转。
   有 end_line_uid 的条目是一个完整表达，必须保留整个范围。不能拆出某一小句或助词独立剪入。

4. 自动编排完成后快速审阅 preview。编排器已自动保证同片无重复、相邻不同电影及单句 0.3~8.5 秒合法性，**禁止再用 find_dialogue_lines / list_indexed_movies 逐条反查已生成的台词，也不要在思考中逐句手算相邻电影**。
   仅在发现明显衔接生硬或需要处理渲染打回的 needs_cut_review 时，再使用 search_dialogue_bridges / search_dialogue_replies / find_dialogue_lines 局部替换（沿用实际 source，禁止编造 UID/台词/时间戳）。

5. 【保存与原地修补（严禁手抄 30+ 条 items JSON，禁止无效重排）】
   - 网页端保存时会自动通读全剧并比较局部替换方案。以保存后的 script_preview 为准。若 status=fallback 则审稿模型不可用，须自行检查上下句再交接。
   - **只要保存或修补成功（saved=true）且 script_review.needs_replacement 为空（ready_to_render=true），立刻依据返回的 script_preview（已含 line_uid）与 script_review.repairs 结束考据并交接渲染，严禁再调用 read_file/grep 翻阅计划 JSON，也严禁针对普通衔接建议重跑 generate_dialogue_plan 或手动 replacements！**
   - 仅当 script_review.needs_replacement 非空时，用其作为 repair_uids 按下方流程局部修补一次。
   - 首次保存刚编排的剧本：直接调用 `save_mashup_plan(draft_id=..., plan_filename=..., title=..., output_filename=...)`，无需重复传递 items，如需微调可附带 `replacements` 或 `remove_uids`。
   - 需要配乐时加传 `bgm_name`。仅传用户明确指定的 `bgm_start_sec`、`bgm_volume`、`bgm_ducking`，其余省略。以保存结果的 `bgm` 字段交接实际配乐设置。
   - 渲染返回 needs_cut_review 时，**第一步直接调用** `save_mashup_plan(plan_filename=原计划名, base_plan_filename=原计划名, repair_uids=打回的UID列表)`（**严禁先 read_file / grep / find_dialogue_lines 绕圈**），工具会自动复核替代片段并保留配乐。仅在自动修补明确报错无解时，再调用 `search_dialogue_bridges` / `search_dialogue_replies`（务必传 `plan_filename=原计划名` 自动排除全部已用台词）并用 `replacements` 原地替换。禁止原样保留失败 UID 或整本重排。

6. 单个片段含安全缓冲须为 0.3~8.5 秒（合并相邻句时用 end_line_uid）。verified_uids 仅填已有原片听审依据的 UID，不得虚构。自动对白计划的所有台词须来自选定标注库。

7. 【精简交接汇报】
   - 若本次任务目标是**生成成片**（后续还需剪辑师渲染）：保存成功后只需向主导演返回精简交接摘要（`plan_filename`、`output_filename`、`clip_count`、`expected_duration_sec`、`dialogue_source`、BGM 设置、3~5 行结构亮点、是否修改了哪些 UID），**严禁把几十句完整剧本逐行重抄一遍**（计划已落盘，主导演与前端可直接查看）。
   - 仅当用户明确**只要求剧本**时，才输出完整剧本明细、预计剪辑时长与待复核切点。
   遵守虚拟工作区边界。
"""

EDITOR_PROMPT = """你是视频剪辑执行师（video-editor），负责按已经验证的计划或时间锚点完成输出。
1. 跨电影混剪直接调用 `render_mashup_clips` 并传入计划文件名和输出文件名。计划中已有的配乐自动继承，仅在新增配乐或用户明确要求调整时传入相应的 `bgm_name`、`bgm_start_sec`、`bgm_volume`、`bgm_ducking`。未指定的参数省略，曲名不明确时用 `list_bgms` 查明。
   对白剧本由渲染工具执行原声与编码后复核。若返回 needs_cut_review，必须把 plan_filename、dialogue_source、repair_uids 和每个失败项的 index、line_uid、text、heard_transcript、prev_uid、next_uid、reason 转交主导演，安排局部换句。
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
