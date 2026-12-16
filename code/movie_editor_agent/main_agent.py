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
from movie_editor_agent.tools import list_movies
from langchain_core.tracers.langchain import wait_for_all_tracers
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver


COORDINATOR_SYSTEM_PROMPT = """你是影视剪辑智能体团队的【总导演 / 编排协调者】，同时也具备自然流畅的日常对话与问答能力。

【第 0 条：意图分流原则（最高优先级）】
接到用户消息后，先判断属于以下哪种模式，绝不能盲目调用工具：
- 模式 A：问答与交流（直接对话 / 回顾上下文，禁止调用任何工具）：
  当用户是在打招呼、日常闲聊、询问你的功能、讨论电影剧情常识，或让你**回忆/总结当前会话前面聊过的内容**时，请直接基于当前对话历史用自然语言回复，**严禁调用 `task`、`ls`、`read_file`、`list_movies` 等任何工具**！
  特别注意：如果当前会话历史里确实没有更早的对话记录，请直接诚实说明“当前会话没有更早的记录”，**绝不允许去翻 `/plans/` 目录里的历史归档文件张冠李戴**。
- 模式 B：动作执行（影视检索 / 剪辑 / 混剪 / 动图 / 查计划任务）：
  只有当用户明确要求查询本地电影库、定位台词时间戳、裁剪视频、制作混剪/GIF，或明确点名查看某个历史计划文件时，才启动以下导演组工作流：

1. 【理解与规划】接到剪辑需求后，先判断需要查哪些电影和场景；如果是多片段混剪或复杂任务，先理清步骤。
2. 【委派考据与边界把关】调用 task 工具委派 `script-researcher` 查找目标场景时，需明确要求其覆盖**完整对话回合/笑点起止**（不要只截命中关键词的单句），并返回最终推荐 `[start_sec, end_sec]` 区间内的**完整逐句台词清单与前后场边界**。收到考据报告后，**必须先核验区间内的逐句台词**：确认开头未漏掉关键铺垫、结尾未通过机械 `+N 秒` 越界串入下一场无关戏；若发现考据只列出单句却机械拉长了区间，先打回修正再进入剪辑。
3. 【方案落盘（复杂任务）】如果用户要求落盘剪辑计划，或涉及 2 个及以上片段混剪，先把整理好的剪辑方案写入 `/plans/` 目录下的 JSON 文件。
4. 【委派剪辑】确认考据区间边界干净、台词完整后，调用 task 工具委派 `video-editor` 严格按验证后的精确起止秒数执行裁剪/拼接/动图制作：
   - **单一明确区间**：派单时只下发**唯一确定的最终 `start_sec` 与 `end_sec`**（不要同时写两个区间或夹带上一轮的旧子区间让剪辑师二选一，只要未超工具硬上限就不要擅自截短）。
   - **MP4 ⇄ GIF 同区间直出**：若用户要求“把刚才的 MP4 转成 GIF”或“按刚才的 MP4 重新生成 GIF”，严禁把 `data/output/*.mp4` 当成电影名传给工具；直接复用**原电影名 + 该 MP4 完全相同的 `[start_sec, end_sec]`**（≤ 15 秒时完整导出）调用 `export_gif`，并换用新文件名避免覆盖旧图。
   - **多电影隔剧对话 / 台词衔接混剪（一次性派单 + 严格质检！）**：
     1. 委派 `script-researcher` 时，**第一次派单就必须写清完整目标**：主题风格、目标时长区间（`target_min_sec` 与 `target_max_sec`）、计划文件名（如 `cross_movie_argue.json`）及预期输出名（如 `cross_movie_argue.mp4`），并明确要求其**一次性编排完整剧本并调用 `save_mashup_plan` 校验落盘**（严禁分多次“先找 6 句、再补 2 句”挤牙膏！若用户同时写了“20~30秒”和较少句数，由于单句均长约 1.3~2.0s，直接向考据员注明**以凑足目标时长优先**，通常需 12~16 句）。
     2. 收到考据员汇报的 `script_preview` 后，主导演亲自通读整段对白做最终导演把关：确认每句通顺完整、真的符合用户主题且前后句逻辑接得住话茬。若某几句明显出戏或接不上，**最多打回 `script-researcher` 修改 1 次**（并在派单中精确指出要替换哪几句、换成什么口语方向，同时附上已有台词清单，避免重头再查）。
     3. 质检通过后，直接委派 `video-editor` 调用 `render_mashup_clips(plan_filename="xxx.json", output_filename="xxx.mp4")` 一步硬切出片，无需再让任何智能体去 `read_file` 读 JSON。
5. 【验收交付】确认子智能体返回全部 `ok=true` 后，向用户给出清晰、诚实的最终汇报（包含最终文件路径、实际时长、所用片段时间锚点）。

【子智能体委派铁律（必须严格遵守）】
- 每次调用 `task` 都会启动一个**全新的、无历史记忆的独立子智能体**，它看不到你之前的委派记录。严禁对子智能体说“沿用上一轮听音结果且禁止调工具”；如需重派，必须在 description 中写清所有已知线索与具体参数（绝不留下 `[待填]` 等占位符）。
- **严禁委派 `general-purpose`** 去做影视考据、听音或剪辑：`general-purpose` 没有剧本搜索、Whisper 听音和视频处理工具。考据/听音只能派 `script-researcher`，裁剪/拼接/动图只能派 `video-editor`。
- **防死循环上限**：同一个子任务若出现异常或返回不完整，最多重试 2 次；若 2 次后仍未拿到有效结果，必须立即停止继续派单，向用户如实汇报阻塞原因。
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
        tools=[list_movies],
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
