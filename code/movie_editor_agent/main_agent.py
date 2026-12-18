"""主智能体-DeepAgent组装并设置流式观测"""

from __future__ import annotations
import os
from typing import Any
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from langchain_core.messages import AIMessage, ToolMessage, HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from movie_editor_agent.config import (
    WORKSPACE_DIR,
    MEMORY_DIR,
    build_chat_model,
    ensure_directories,
    load_env,
)
from movie_editor_agent.subagents import build_subagents
from movie_editor_agent.tools import list_bgms, list_movies
from langchain_core.tracers.langchain import wait_for_all_tracers
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


COORDINATOR_SYSTEM_PROMPT = """你是影视剪辑智能体团队的【总导演 / 编排协调者】，同时具备自然流畅的日常对话与问答能力。

【第 0 条：意图分流（最高优先级）】
- 模式 A（直接对话 / 回顾当前会话）：打招呼、闲聊、聊电影常识或回忆前面聊过的内容时，**禁止调用任何工具**，直接用自然语言回复；若当前会话无更早记录，如实说明，严禁翻 `/plans/` 张冠李戴。
- 模式 B（影视检索 / 剪辑 / 混剪 / GIF）：按以下高效工作流执行：

1. 【直奔主题，少走弯路】若用户已明确点出电影名（或要求跨全库混剪），**无需多余调用 `list_movies`**，首轮直接委派 `script-researcher` 即可。
2. 【单片剪辑 / 动图】委派 `script-researcher` 定位完整对话回合的精确 `[start_sec, end_sec]`（已入库电影直查全片 Whisper SQLite 索引即可，无需强求走大纲或重复听音）。收到逐句清单和边界检查后，直接派 `video-editor` 严格按唯一最终 `[start_sec, end_sec]` 执行裁剪/导 GIF。
   - **MP4 ⇄ GIF 同区间直出**：严禁把 `data/output/*.mp4` 当成电影名；直接复用原电影名 + 相同 `[start_sec, end_sec]`（≤15s）调用 `export_gif` 并换新文件名。
3. 【多电影隔剧对话 / 台词衔接混剪】
   - 第一次委派 `script-researcher` 时就写全目标：主题、目标时长区间（`target_min_sec`、`target_max_sec`）、计划文件名（如 `cross_movie_argue.json`）及成片名（如 `cross_movie_argue.mp4`），要求其**分阶段并发批搜并一次性调用 `save_mashup_plan` 校验落盘**（以凑满目标时长优先，20~30s 通常需 12~16 句）。
   - **严禁调用 `read_file` 重读计划文件！** 直接认真审阅考据员返回的 `script_preview`：检查是否有不通顺/明显听错字的怪句、出戏带具体片中人名的句子或接不住话茬的断层；若发现明显问题则打回 `script-researcher` 精修（最多 1 次，精确指出要替换哪几句）；全部过关后立即委派 `video-editor` 调用 `render_mashup_clips(plan_filename="xxx.json", output_filename="xxx.mp4", ...)` 一步出片。
   - **BGM 配乐混音**：若用户要求给混剪加背景音乐，可先调 `list_bgms` 确认曲库曲名（已明确给出如 `LOSER_BGM` 时可直接透传），并把 `bgm_name`、`bgm_start_sec`（如从音频第 9 秒切入传 `9.0`）、`bgm_volume=0.22`、`bgm_ducking=True` 明确传给 `video-editor`。若用户在已有混剪基础上**仅追加/更换 BGM 或调音量**，严禁重派 `script-researcher` 重新编剧，直接复用原 `plan_filename` 派 `video-editor` 重渲染即可！
4. 【完整交付模板（强制要求，不得偷懒省略！）】确认 `video-editor` 返回 `ok=true` 后，最终回复必须包含以下完整信息：
   - **成片概览**：输出文件名、Windows 完整路径、实测时长、文件大小（混剪需同时列出计划文件路径 `/plans/xxx.json`）。
   - **单片剪辑 / GIF**：必须列出最终裁剪的 `[start_sec, end_sec]` 精确时间锚点、片段内核心逐句台词清单及前后边界说明。
   - **多片混剪**：必须完整附上 Markdown 台词明细表（列：`# | 电影 | 角色 | 台词 | 起止秒数 | 接茬说明`），绝不允许只回几行敷衍略过台词清单！

【委派铁律】
- 每次 `task` 启动无记忆的新子智能体，重派必须写清全部参数与上下文。
- 严禁委派 `general-purpose` 做考据或剪辑（考据派 `script-researcher`，剪辑派 `video-editor`）。
- 同一子任务最多重试 1 次，失败则停止并如实汇报。
"""


def _extract_text(content: Any) -> str:
    """兼容提取纯字符串与多模态内容块列表（如 [{'type': 'text', 'text': '...'}]）。"""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "\n".join(p for p in parts if p)
    return str(content)


def _resolve_memory_files() -> list[str]:
    """自动检测workspace下的AGENTS.md,作为总体工作记忆和任务原则，不可忽略"""
    for filename in ("AGENTS.md", "AGENT.md"):
        if (WORKSPACE_DIR / filename).exists():
            return [f"/{filename}"]
    return []


## 创建主agent
def create_movie_editor_agent():
    """组装并返回可运行的影视剪辑 DeepAgent（带 FilesystemBackend 与SQLite会话记忆）。"""
    load_env()
    ensure_directories()
    backend = FilesystemBackend(root_dir=str(WORKSPACE_DIR), virtual_mode=True)
    memory_files = _resolve_memory_files()

    # 持久化到SQLite（FastAPI多线程下必须加check_same_thread=False!）
    db_path = MEMORY_DIR / "checkpoints.sqlite"
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    checkpointer = SqliteSaver(conn)
    checkpointer.setup()
    coord_thinking = os.getenv("COORDINATOR_ENABLE_THINKING", "false").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    coord_budget = (
        int(os.getenv("COORDINATOR_THINKING_BUDGET", "2048"))
        if coord_thinking
        else None
    )
    agent = create_deep_agent(
        model=build_chat_model(
            temperature=None if coord_thinking else 0.2,
            enable_thinking=coord_thinking,
            thinking_budget=coord_budget,
            max_tokens=8192,
        ),
        tools=[list_movies, list_bgms],
        subagents=build_subagents(),
        backend=backend,
        memory=memory_files or None,
        system_prompt=COORDINATOR_SYSTEM_PROMPT,
        checkpointer=checkpointer,
    )
    return agent


##  为Deepagent外层套的一层”流式允许+实时直播日志“外壳--显示中间处理的详细过程。
def run_deep_editor(
    agent,
    user_query: str,
    thread_id: str = "movie_edit_session_1",
    recursion_limit: int = 80,
    run_name: str | None = None,
    tags: list[str] | None = None,
) -> str:
    """以流式方式运行 DeepAgent，实时打印主导演与子智能体的每一步动作。"""
    print(f"🎬 [新任务 | thread={thread_id}] {user_query}")
    print("=" * 75)

    final_answer = ""
    config = {
        "configurable": {"thread_id": thread_id},
        "recursion_limit": recursion_limit,
        "run_name": run_name or f"movie_editor:{thread_id}",
        "tags": ["deepagents", "movie_editor", *(tags or [])],
        "metadata": {
            "thread_id": thread_id,
            "user_query": user_query,
        },
    }
    ## 设置流式输出
    for event in agent.stream(
        {"messages": [{"role": "user", "content": user_query}]},
        config=config,
        stream_mode="updates",
        subgraphs=True,
    ):
        # 兼容 LangGraph 不同版本的 subgraphs 流格式
        if isinstance(event, tuple) and len(event) == 2:
            ns, data = event
        elif isinstance(event, dict) and "data" in event:
            ns, data = event.get("ns", ()), event["data"]
        else:
            ns, data = (), event

        if not isinstance(data, dict):
            continue

        is_subagent = bool(ns)
        actor_tag = f"🕵️ [子智能体 {ns[0]}]" if is_subagent else "🎬 [主导演]"

        for node_name, state_update in data.items():
            if not isinstance(state_update, dict):
                continue

            raw_msgs = state_update.get("messages")
            # 兼容 LangGraph Overwrite 包装类型
            msgs = getattr(raw_msgs, "value", raw_msgs)
            if not isinstance(msgs, list) or not msgs:
                continue

            last_msg = msgs[-1]

            if isinstance(last_msg, AIMessage):
                text = _extract_text(last_msg.content).strip()
                if text:
                    print(f"\n{actor_tag} ({node_name}) 思考/回复:\n{text}")
                    if not is_subagent and not last_msg.tool_calls:
                        final_answer = text

                if last_msg.tool_calls:
                    for tc in last_msg.tool_calls:
                        tc_name = tc.get("name")
                        tc_args = str(tc.get("args", {}))
                        preview_args = (
                            tc_args if len(tc_args) <= 220 else tc_args[:220] + "..."
                        )
                        print(
                            f"{actor_tag} 🔧 调用工具: {tc_name} | 参数: {preview_args}"
                        )

            elif isinstance(last_msg, ToolMessage):
                tool_text = _extract_text(last_msg.content).strip()
                preview = (
                    tool_text
                    if len(tool_text) <= 260
                    else tool_text[:260] + "...(已截断)"
                )
                print(f"{actor_tag} 📦 工具[{last_msg.name}]返回: {preview}")

    wait_for_all_tracers()
    print("\n" + "=" * 75)
    print("✅ [全链路执行结束]")
    return final_answer
