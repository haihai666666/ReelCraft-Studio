"""FastAPI + SSE 后端接口层：将 movie_editor_agent 暴露为前后端分离的 Web 服务。"""

## 后端接口实现与前端链接
from __future__ import annotations

import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from pydantic import BaseModel, Field

# 确保无论从哪个目录启动 uvicorn，都能正常导入 movie_editor_agent
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from movie_editor_agent.config import (  # noqa: E402
    OUTPUT_DIR,
    PROJECT_ROOT,
    WORKSPACE_DIR,
    discover_movies,
    ensure_directories,
    load_env,
)
from movie_editor_agent.main_agent import (  # noqa: E402
    _extract_text,
    create_movie_editor_agent,
)
from movie_editor_agent.tools.transcript_tools import load_movie_dialogues  # noqa: E402

load_env()
ensure_directories()

FRONTEND_DIR = PROJECT_ROOT / "frontend"
PLANS_DIR = WORKSPACE_DIR / "plans"
MEDIA_EXTENSIONS = {".mp4", ".gif", ".webm", ".mov"}

SCRIPT_TOOLS = {
    "get_movie_outline",
    "search_dialogue",
    "get_dialogue_context",
    "transcribe_audio_window",
}
VIDEO_TOOLS = {"get_video_info", "cut_video_clip", "concat_video_clips", "export_gif"}
MEDIA_PRODUCER_TOOLS = {"cut_video_clip", "concat_video_clips", "export_gif"}

ACTOR_LABELS = {
    "coordinator": "🎬 主导演",
    "script-researcher": "🕵️ 剧本考据员",
    "video-editor": "✂️ 剪辑执行师",
    "subagent": "🤖 子智能体",
}

app = FastAPI(title="ReelCraft Studio API", version="1.0.0")

# 允许本地开发跨域（如果前端单独挂在 Live Server 5500 等端口也能直接调）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 懒加载单例 Agent（保留 MemorySaver，支持同一 thread_id 多轮追问修改）
_EDITOR_AGENT = None


def get_editor_agent():
    global _EDITOR_AGENT
    if _EDITOR_AGENT is None:
        _EDITOR_AGENT = create_movie_editor_agent()
    return _EDITOR_AGENT


MAX_RECURSION_LIMIT = 45
MAX_CONSECUTIVE_FS_ERRORS = 8


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户的剪辑需求")
    thread_id: str = Field(
        default="studio_default", min_length=1, description="会话 thread_id"
    )
    recursion_limit: int = Field(default=40, ge=10, le=80)


def _sse(event: str, payload: dict[str, Any]) -> str:
    """编码单帧标准 SSE 消息。"""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _infer_subagent_role(
    ns_key: str,
    msgs: list[Any],
    ns_role_map: dict[str, str],
    pending_roles: list[str],
) -> str:
    """结合工具特征与主导演委派顺序，识别子智能体真实角色。"""
    # 1. 优先根据本步调用/返回的工具名强识别
    for m in msgs:
        if isinstance(m, AIMessage) and m.tool_calls:
            for tc in m.tool_calls:
                tname = tc.get("name", "")
                if tname in VIDEO_TOOLS:
                    ns_role_map[ns_key] = "video-editor"
                    return "video-editor"
                if tname in SCRIPT_TOOLS:
                    ns_role_map[ns_key] = "script-researcher"
                    return "script-researcher"
        elif isinstance(m, ToolMessage):
            if m.name in VIDEO_TOOLS:
                ns_role_map[ns_key] = "video-editor"
                return "video-editor"
            if m.name in SCRIPT_TOOLS:
                ns_role_map[ns_key] = "script-researcher"
                return "script-researcher"

    # 2. 已有记录直接复用
    if ns_key in ns_role_map:
        return ns_role_map[ns_key]

    # 3. 首次出现时从主导演刚委派的 subagent_type 队列认领
    if pending_roles:
        role = pending_roles.pop(0)
        ns_role_map[ns_key] = role
        return role

    ns_role_map[ns_key] = "subagent"
    return "subagent"


# =========================================================
# REST API 路由
# =========================================================


@app.get("/api/health")
def api_health() -> dict[str, Any]:
    return {"ok": True, "service": "movie-editor-deepagent"}


@app.get("/api/movies")
def api_movies() -> dict[str, Any]:
    """返回本地媒体库已扫描到的电影列表与台词统计。"""
    movies = discover_movies()
    items = []
    for name, asset in movies.items():
        has_video = bool(asset.video_path and asset.video_path.exists())
        has_transcript = bool(asset.transcript_path and asset.transcript_path.exists())
        info: dict[str, Any] = {
            "movie_name": name,
            "has_video": has_video,
            "has_transcript": has_transcript,
            "dialogue_count": 0,
            "time_span": "",
        }
        if has_transcript:
            try:
                _, dlgs = load_movie_dialogues(name)
                info["dialogue_count"] = len(dlgs)
                if dlgs:
                    info["time_span"] = f"{dlgs[0].time_str} ~ {dlgs[-1].time_str}"
            except Exception:
                pass
        items.append(info)
    return {"ok": True, "movies": items}


@app.get("/api/outputs")
def api_outputs() -> dict[str, Any]:
    """扫描 data/output/ 返回已生成的 MP4 和 GIF 成品画廊（按修改时间倒序）。"""
    ensure_directories()
    files = [
        p
        for p in OUTPUT_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in MEDIA_EXTENSIONS
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    outputs = []
    for p in files:
        stat = p.stat()
        media_type = "gif" if p.suffix.lower() == ".gif" else "video"
        outputs.append(
            {
                "filename": p.name,
                "media_type": media_type,
                "url": f"/media/{quote(p.name)}",
                "download_url": f"/api/download/{quote(p.name)}",
                "size_kb": round(stat.st_size / 1024, 1),
                "modified_at": datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        )
    return {"ok": True, "outputs": outputs}


@app.get("/api/plans")
def api_plans() -> dict[str, Any]:
    """扫描 agent_workspace/plans/ 返回导演落盘的剪辑计划列表。"""
    ensure_directories()
    files = [
        p
        for p in PLANS_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in {".json", ".md"}
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    plans = []
    for p in files:
        stat = p.stat()
        raw_text = p.read_text(encoding="utf-8", errors="replace")
        content: Any = raw_text
        title = p.name
        segment_count = None

        if p.suffix.lower() == ".json":
            try:
                parsed = json.loads(raw_text)
                content = parsed
                if isinstance(parsed, dict):
                    title = parsed.get("project") or parsed.get("title") or p.name
                    segs = parsed.get("segments") or parsed.get("clips")
                    if isinstance(segs, list):
                        segment_count = len(segs)
            except json.JSONDecodeError:
                pass

        plans.append(
            {
                "filename": p.name,
                "title": title,
                "segment_count": segment_count,
                "modified_at": datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
                "content": content,
            }
        )
    return {"ok": True, "plans": plans}


@app.get("/api/download/{filename}")
def api_download(filename: str):
    """带 Content-Disposition: attachment 的安全文件下载接口。"""
    safe_name = Path(filename).name
    target = (OUTPUT_DIR / safe_name).resolve()
    if (
        target.parent != OUTPUT_DIR.resolve()
        or not target.exists()
        or not target.is_file()
    ):
        raise HTTPException(status_code=404, detail=f"找不到文件: {safe_name}")
    return FileResponse(
        path=target,
        filename=safe_name,
        media_type="application/octet-stream",
    )


# =========================================================
# 核心 SSE 流式对话接口
# =========================================================


@app.post("/api/chat/stream")
def api_chat_stream(req: ChatRequest):
    """流式运行 DeepAgent，将主导演/双子智能体思考、工具调用与新产媒体实时推送给前端。"""

    def event_stream():
        start_ts = time.perf_counter()
        yield _sse("status", {"message": "导演组已接单，正在调度团队分析需求..."})

        ns_role_map: dict[str, str] = {}
        pending_roles: list[str] = []
        final_answer = ""
        stream_iter = None
        consecutive_fs_errors = 0
        aborted_by_guard = False

        try:
            agent = get_editor_agent()
            effective_recursion_limit = min(req.recursion_limit, MAX_RECURSION_LIMIT)
            config = {
                "configurable": {"thread_id": req.thread_id},
                "recursion_limit": effective_recursion_limit,
                "run_name": f"web_studio:{req.thread_id}",
                "tags": ["deepagents", "movie-editor", "web-ui"],
                "metadata": {
                    "thread_id": req.thread_id,
                    "user_query": req.message,
                },
            }

            stream_iter = agent.stream(
                {"messages": [{"role": "user", "content": req.message}]},
                config=config,
                stream_mode="updates",
                subgraphs=True,
            )

            for event in stream_iter:
                if isinstance(event, tuple) and len(event) == 2:
                    ns, data = event
                elif isinstance(event, dict) and "data" in event:
                    ns, data = event.get("ns", ()), event["data"]
                else:
                    ns, data = (), event

                if not isinstance(data, dict):
                    continue

                is_subagent = bool(ns)
                ns_key = str(ns[0]) if is_subagent else ""

                for node_name, state_update in data.items():
                    if not isinstance(state_update, dict):
                        continue

                    raw_msgs = state_update.get("messages")
                    msgs = getattr(raw_msgs, "value", raw_msgs)
                    if not isinstance(msgs, list) or not msgs:
                        continue

                    if is_subagent:
                        actor = _infer_subagent_role(
                            ns_key, msgs, ns_role_map, pending_roles
                        )
                    else:
                        actor = "coordinator"
                    actor_label = ACTOR_LABELS.get(actor, "🤖 智能体")

                    for msg in msgs:
                        if isinstance(msg, AIMessage):
                            text = _extract_text(msg.content).strip()
                            has_tools = bool(msg.tool_calls)

                            # 主导演不再调用工具时，其输出即为最终答复
                            if not is_subagent and not has_tools and text:
                                final_answer = text
                                yield _sse("final_answer", {"text": final_answer})
                            elif text:
                                yield _sse(
                                    "actor_text",
                                    {
                                        "actor": actor,
                                        "actor_label": actor_label,
                                        "node": node_name,
                                        "text": text,
                                    },
                                )

                            if has_tools:
                                for tc in msg.tool_calls:
                                    tc_name = tc.get("name", "")
                                    tc_args = tc.get("args", {})
                                    # 记录主导演即将委派给哪个子智能体
                                    if (
                                        not is_subagent
                                        and tc_name == "task"
                                        and isinstance(tc_args, dict)
                                    ):
                                        sub_type = tc_args.get("subagent_type")
                                        if sub_type in (
                                            "script-researcher",
                                            "video-editor",
                                        ):
                                            pending_roles.append(sub_type)

                                    yield _sse(
                                        "tool_call",
                                        {
                                            "actor": actor,
                                            "actor_label": actor_label,
                                            "tool_name": tc_name,
                                            "args": tc_args,
                                        },
                                    )

                        elif isinstance(msg, ToolMessage):
                            tool_text = _extract_text(msg.content).strip()
                            parsed_json = None
                            ok_flag = None
                            try:
                                parsed_json = json.loads(tool_text)
                                if (
                                    isinstance(parsed_json, dict)
                                    and "ok" in parsed_json
                                ):
                                    ok_flag = bool(parsed_json["ok"])
                            except Exception:
                                pass

                            preview = (
                                tool_text
                                if len(tool_text) <= 320
                                else tool_text[:320] + "...(已截断)"
                            )
                            yield _sse(
                                "tool_result",
                                {
                                    "actor": actor,
                                    "actor_label": actor_label,
                                    "tool_name": msg.name or "",
                                    "ok": ok_flag,
                                    "preview": preview,
                                },
                            )

                            # 捕获新生成的 MP4 / GIF，立刻推给前端渲染内嵌播放器
                            if (
                                msg.name in MEDIA_PRODUCER_TOOLS
                                and isinstance(parsed_json, dict)
                                and parsed_json.get("ok") is True
                                and parsed_json.get("output_filename")
                            ):
                                fname = str(parsed_json["output_filename"])
                                m_type = (
                                    "gif" if fname.lower().endswith(".gif") else "video"
                                )
                                yield _sse(
                                    "media_created",
                                    {
                                        "filename": fname,
                                        "media_type": m_type,
                                        "url": f"/media/{quote(fname)}",
                                        "download_url": f"/api/download/{quote(fname)}",
                                        "duration_sec": parsed_json.get(
                                            "actual_duration_sec"
                                        )
                                        or parsed_json.get("duration_sec"),
                                        "size_kb": parsed_json.get("file_size_kb"),
                                        "tool_name": msg.name,
                                    },
                                )

                            # 若写入了剪辑计划文件，通知前端刷新右侧计划列表
                            if (
                                msg.name in ("write_file", "edit_file")
                                and "/plans/" in tool_text
                            ):
                                yield _sse("plan_updated", {"detail": preview})

                            # 熔断保护：检测子智能体陷入 ls/glob 沙箱路径死循环
                            if msg.name in ("ls", "glob", "read_file") and (
                                "path_not_found" in tool_text
                                or "not supported" in tool_text
                            ):
                                consecutive_fs_errors += 1
                                if consecutive_fs_errors >= MAX_CONSECUTIVE_FS_ERRORS:
                                    aborted_by_guard = True
                                    yield _sse(
                                        "error",
                                        {
                                            "message": (
                                                f"已触发防死循环熔断：{actor_label} 连续 {consecutive_fs_errors} 次"
                                                "访问无效沙箱路径。请检查 subagents.py 的沙箱禁令提示词。"
                                            )
                                        },
                                    )
                                    break
                            else:
                                consecutive_fs_errors = 0

                    if aborted_by_guard:
                        break
                if aborted_by_guard:
                    break

        except GeneratorExit:
            # 客户端断开连接或点击停止时，静默退出（严禁再 yield）
            return
        except Exception as exc:
            yield _sse("error", {"message": f"{type(exc).__name__}: {exc}"})
            elapsed = round(time.perf_counter() - start_ts, 2)
            yield _sse("done", {"thread_id": req.thread_id, "elapsed_sec": elapsed})
        else:
            elapsed = round(time.perf_counter() - start_ts, 2)
            yield _sse("done", {"thread_id": req.thread_id, "elapsed_sec": elapsed})
        finally:
            if stream_iter is not None:
                try:
                    stream_iter.close()
                except Exception:
                    pass
            try:
                wait_for_all_tracers()
            except Exception:
                pass

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# =========================================================
# 静态资源挂载（顺序必须在 /api 路由之后！）
# =========================================================

# 1. 挂载输出视频/GIF目录，FastAPI StaticFiles 原生支持 HTTP Range 拖动进度条
app.mount("/media", StaticFiles(directory=str(OUTPUT_DIR)), name="media")

# 2. 挂载独立的前端目录，访问 http://127.0.0.1:8000 即可打开工作台
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
