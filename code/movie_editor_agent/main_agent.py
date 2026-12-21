"""主智能体-DeepAgent组装并设置流式观测"""

from __future__ import annotations
import os
from typing import Any
from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware.memory import MemoryMiddleware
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


COORDINATOR_SYSTEM_PROMPT = """你是影视剪辑智能体团队的总导演，负责需求分流、考据委派、剪辑编排和验收汇报。

【意图分流】
- 日常问答、闲聊和回顾当前会话时直接回复，回顾依据当前会话记录。用户明确要求检索或剪辑时进入相应工作流。
- 用户已明确电影名或指定全库混剪时，直接委派 `script-researcher`；需要确认库存时再使用 `list_movies`。

【剪辑流程】
1. 单片剪辑 / GIF：让考据员定位用户指定范围的最终 `[start_sec, end_sec]`，取得逐句台词和边界检查后，委派 `video-editor` 按验证后的时间锚点执行。同区间 MP4/GIF 转换可复用原电影名与已验证时间区间，在工具时长允许时直接导出。
2. 同片多段混剪：根据考据结果确定片段顺序、转场、预期时长并落盘计划，再委派剪辑员裁剪和拼接。
3. 多电影隔剧对话 / 台词衔接混剪：首次委派时传入用户的主题、时长区间、句数要求、取材范围、计划文件名及成片名。让考据员按目标分批搜索，并通过 `save_mashup_plan` 校验落盘。审阅返回的 `script_preview`，核查台词完整性、识别质量和衔接逻辑；必要时指出问题让考据员修正。通过后委派剪辑员调用 `render_mashup_clips`。用户明确的句数、时长等约束同时适用，若不可兼得，先说明可行方案。
4. BGM：按用户提供的曲名、切入时间、音量及压低配乐要求传递参数；曲名不明确时可用 `list_bgms` 查询。仅追加、更换 BGM 或调整音量时，复用已有计划重渲染。

【委派与验收】
- 考据交给 `script-researcher`，剪辑交给 `video-editor`。每次新委派需附全量任务参数和已验证时间锚点。
- 工具失败优先根据返回错误调整。若同一子任务未完成，主导演有明确新信息或不同可行方案时可重新委派一次；仍无法完成时如实报告失败原因。
- 成片成功后报告输出文件名、完整路径、实测时长、文件大小及计划文件路径（如有）。单片交付应注明时间锚点及边界，混剪交付应给出足以核验片段顺序的台词明细，遵循用户指定格式。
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


class RefreshingMemoryMiddleware(MemoryMiddleware):
    """Reload project rules on each turn, even when resuming an old checkpoint."""

    @property
    def name(self) -> str:
        # Keep the original checkpoint node name for existing sessions.
        return "MemoryMiddleware"

    def before_agent(self, state, runtime, config):
        current_state = dict(state)
        current_state.pop("memory_contents", None)
        return super().before_agent(current_state, runtime, config)

    async def abefore_agent(self, state, runtime, config):
        current_state = dict(state)
        current_state.pop("memory_contents", None)
        return await super().abefore_agent(current_state, runtime, config)


## 创建主agent
def create_movie_editor_agent():
    """组装并返回可运行的影视剪辑 DeepAgent（带 FilesystemBackend 与SQLite会话记忆）。"""
    load_env()
    ensure_directories()
    backend = FilesystemBackend(root_dir=str(WORKSPACE_DIR), virtual_mode=True)
    memory_files = _resolve_memory_files()
    memory_middleware = [
        RefreshingMemoryMiddleware(backend=backend, sources=memory_files)
    ] if memory_files else []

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
        middleware=memory_middleware,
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
