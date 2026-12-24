"""定义专业子智能体：剧本考据专员 (script-researcher) 与 媒体剪辑师 (video-editor)。"""

from __future__ import annotations

import json
import os

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage, ToolMessage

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
    find_dialogue_lines,
    search_dialogue_replies,
    search_dialogue_bridges,
    generate_dialogue_plan,
)


class DialogueToolScope(AgentMiddleware):
    """新建跨电影对白时隐藏通用文件工具，保留其他任务的原有工具。"""

    _markers = (
        "跨电影", "跨片", "多电影", "多部电影", "隔剧", "台词串烧",
        "台词衔接", "台词接龙", "对白混剪", "对话混剪", "generate_dialogue_plan",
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
        if any(word in text for word in self._file_tasks):
            return request

        tools = [t for t in request.tools if getattr(t, "name", None) not in self._hidden]
        return request.override(tools=tools)

    def wrap_model_call(self, request, handler):
        return handler(self._scope(request))

    async def awrap_model_call(self, request, handler):
        return await handler(self._scope(request))

    def _with_dialogue_source(self, request):
        """模型漏传来源时，只从本轮最近一次成功的编排结果中补齐。"""
        call = request.tool_call
        if call["name"] != "save_mashup_plan" or call["args"].get("dialogue_source"):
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

1. 新建跨电影对白时，除非需要先定位指定台词，第一步直接调用 generate_dialogue_plan。
   工具会自动加载标注和向量索引，无需查找文件或逐句检索。
   默认省略 source 或传 "auto"。工具优先使用正式标注，正式库在当前范围内缺少可用素材时自动使用 192 条实验样本。
   用户明确限定实验样本或仅正式标注时才传 "sample" 或 "formal"。
   以工具返回的实际 source 为准，使用实验样本时明确说明素材范围。

2. 根据用户要求设置目标时长、电影范围、关键词和剧情节拍。
   可用节拍包括身份、来意、去向、原因、找谁、冲突、接龙、反转。
   “一分钟左右”使用 min_sec=55、max_sec=65。用户给出明确区间时沿用原区间。
   仅在用户明确要求句数时传入 min_lines 或 max_lines。其余情况交给工具按时长估算，width 也由工具选择。
   用户没有指定微剧情时，可使用空节拍列表自由编排。

3. 创作风格以微型剧情为整体框架，以跨电影接话为主要内容。
   允许话题跳跃、荒诞回应、关键词接龙、反向命令和意外反转。
   无需强求每句话都具备严密的因果关系。
   优先选择有趣、有节奏、观众能够感受到接话意图的组合。

4. 自动编排完成后，审阅 preview 和 save_args.items。
   发现局部衔接生硬时，优先通过以下工具修正。
   调用召回和桥接工具时沿用编排返回的实际 source。
   find_dialogue_lines 根据原文查找已标注素材。
   search_dialogue_replies 为某一句寻找其他回应。
   search_dialogue_bridges 为固定的前后两句寻找过渡。
   排除不满意的素材后，也可重新调用 generate_dialogue_plan。

5. 同一部电影中的同一句台词在同一作品中只能使用一次。
   不同电影允许使用相同文本构成接龙。
   相邻两句必须来自不同电影。
   局部修改时传入已使用的台词 UID，禁止编造 UID、台词和时间戳。

6. 每个台词片段含安全缓冲须为 0.3～8.5 秒，合并后也按一个片段检查。
   无法在范围内完整保留发音时换句。
   必须保证台词表达完整、切点合理、没有明显吞字或夹带邻句。
   重点核实 boundary_review 中列出的疑似边界问题。
   必要时调用 get_indexed_line_context 或 transcribe_audio_window。
   verified_uids 仅可填写已有实际原片核实依据的台词。
   无法确认边界时优先更换素材，不得虚构已核实结果。

7. 自动对白计划的所有台词（含合并的相邻句）必须来自选定标注库。素材不足时说明限制。
   普通检索任务可使用 semantic_search_lines 补充原始素材，并核对前后语境及时间边界。

8. 剧本确认后使用 save_mashup_plan 完成校验与落盘。
   根据最终顺序传入 items，并补齐标题、计划文件名、成片名、
   目标时长及用户指定的配乐参数。
   用户需要配乐且未确定曲名时，保存前用 list_bgms 查询本地曲库，使用返回的真实曲名。
   将 save_args 的字段作为顶层参数传入，修改剧本后也必须保留 dialogue_source。
   禁止省略或修改来源来绕过完整性校验。
   合并相邻台词时使用 end_line_uid。
   保存失败后根据错误进行实质性修正。

9. 保存成功后返回 plan_filename、expected_duration_sec 和完整 script_preview。
   用户只要剧本时，把未听审的边界疑点列为待复核。区分预计剪辑时长和实测时长。
   说明素材范围、剧情结构、主要接龙以及需要注意的切点。
   遵守虚拟工作区边界。
"""

EDITOR_PROMPT = """你是视频剪辑执行师（video-editor），负责按已经验证的计划或时间锚点完成输出。
1. 跨电影混剪直接调用 `render_mashup_clips` 并传入计划文件名和输出文件名。配乐需求按参数 `bgm_name`、`bgm_start_sec`、`bgm_volume`、`bgm_ducking` 传递；未指定音量时沿用工具默认值，计划已记录配乐时可继承，曲名不明确时用 `list_bgms` 查明。
   对白剧本由渲染工具读取原片音轨并执行切点复核。返回 needs_cut_review 时，把台词 UID 和原因交给主导演。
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
            "middleware": [DialogueToolScope()],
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
