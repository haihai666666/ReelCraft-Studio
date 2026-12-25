"""FastAPI + SSE 后端接口层：将 movie_editor_agent 暴露为前后端分离的 Web 服务。"""

## 后端接口实现与前端链接
from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.tracers.langchain import wait_for_all_tracers
from pydantic import BaseModel, Field

# 确保无论从哪个目录启动 uvicorn，都能正常导入 movie_editor_agent
CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from movie_editor_agent.config import (  # noqa: E402
    LOGS_DIR,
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
from movie_editor_agent.render_run import RenderRun, RunCancelled, current_run  # noqa: E402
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
    "list_indexed_movies",
    "semantic_search_lines",
    "get_indexed_line_context",
    "save_mashup_plan",
    "find_dialogue_lines",
    "search_dialogue_replies",
    "search_dialogue_bridges",
    "generate_dialogue_plan",
}
# 共享的 list_bgms 沿用当前角色，只有剪辑专用工具用于识别剪辑执行师。
VIDEO_TOOLS = {
    "get_video_info",
    "cut_video_clip",
    "concat_video_clips",
    "render_mashup_clips",
    "export_gif",
}
MEDIA_PRODUCER_TOOLS = {
    "cut_video_clip",
    "concat_video_clips",
    "render_mashup_clips",
    "export_gif",
}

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
_AGENT_LOCK = Lock()
_RUNS: dict[str, RenderRun] = {}
_WORKERS: set[asyncio.Task] = set()
_RUN_HISTORY_SECONDS = 3600


def get_editor_agent():
    global _EDITOR_AGENT
    with _AGENT_LOCK:
        if _EDITOR_AGENT is None:
            _EDITOR_AGENT = create_movie_editor_agent()
        return _EDITOR_AGENT


MAX_RECURSION_LIMIT = 45
MAX_CONSECUTIVE_FS_ERRORS = 8
MAX_LOG_TEXT_CHARS = 12000


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户的剪辑需求")
    thread_id: str = Field(
        default="studio_default", min_length=1, description="会话 thread_id"
    )
    recursion_limit: int = Field(default=40, ge=10, le=80)


def _sse(event: str, payload: dict[str, Any]) -> str:
    """编码单帧标准 SSE 消息。"""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _clip_for_log(text: str, limit: int = MAX_LOG_TEXT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...(日志截断，原长 {len(text)} 字符)"


def _clip_for_console(text: str, limit: int = 140) -> str:
    compact = " ".join(text.split())
    if len(compact) <= limit:
        return compact
    return compact[:limit] + "..."


def _extract_usage(msg: AIMessage) -> dict[str, int] | None:
    """从 AIMessage 中提取标准 token 消耗（兼容 usage_metadata 与 response_metadata）。"""
    usage = getattr(msg, "usage_metadata", None)
    if isinstance(usage, dict) and any(
        k in usage for k in ("input_tokens", "output_tokens", "total_tokens")
    ):
        return {
            "input_tokens": int(usage.get("input_tokens", 0) or 0),
            "output_tokens": int(usage.get("output_tokens", 0) or 0),
            "total_tokens": int(usage.get("total_tokens", 0) or 0),
        }

    resp_meta = getattr(msg, "response_metadata", None)
    if isinstance(resp_meta, dict):
        tu = resp_meta.get("token_usage") or resp_meta.get("usage")
        if isinstance(tu, dict):
            prompt_t = int(tu.get("prompt_tokens", tu.get("input_tokens", 0)) or 0)
            comp_t = int(tu.get("completion_tokens", tu.get("output_tokens", 0)) or 0)
            total_t = int(tu.get("total_tokens", prompt_t + comp_t) or 0)
            if total_t or prompt_t or comp_t:
                return {
                    "input_tokens": prompt_t,
                    "output_tokens": comp_t,
                    "total_tokens": total_t,
                }
    return None


def _extract_reasoning(msg: AIMessage | AIMessageChunk) -> str:
    """提取模型附带的推理链文本（兼容 reasoning_content 字段与内容块列表）。"""
    direct = getattr(msg, "reasoning_content", None)
    if isinstance(direct, str) and direct:
        return direct
    extra = getattr(msg, "additional_kwargs", None)
    if isinstance(extra, dict):
        rc = extra.get("reasoning_content")
        if isinstance(rc, str) and rc:
            return rc
    content = getattr(msg, "content", None)
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") in (
                "reasoning",
                "thinking",
            ):
                val = (
                    block.get("reasoning") or block.get("thinking") or block.get("text")
                )
                if isinstance(val, str) and val:
                    parts.append(val)
        if parts:
            return "".join(parts)
    return ""


class _RunTraceLogger:
    """单次网页请求的本地结构化轨迹记录器（按 thread_id 分目录落盘 + 终端实时精简摘要）。"""

    def __init__(self, thread_id: str, user_query: str, recursion_limit: int) -> None:
        ensure_directories()
        self.start_ts = time.perf_counter()
        self.thread_id = thread_id
        self.user_query = user_query
        self.seq = 0
        self.closed = False

        # 按会话 thread_id 建立独立子目录：data/logs/<thread_id>/01_153012.jsonl
        safe_tid = (
            re.sub(r"[^A-Za-z0-9_-]+", "_", thread_id).strip("_")[:50] or "session"
        )
        self.session_dir = LOGS_DIR / safe_tid
        self.session_dir.mkdir(parents=True, exist_ok=True)

        max_turn = 0
        for existing in self.session_dir.iterdir():
            if existing.is_file() and existing.suffix == ".jsonl":
                m = re.match(r"^(\d+)_", existing.name)
                if m:
                    max_turn = max(max_turn, int(m.group(1)))
        self.turn_index = max_turn + 1

        stamp = datetime.now().strftime("%H%M%S")
        candidate = f"{self.turn_index:02d}_{stamp}.jsonl"
        if (self.session_dir / candidate).exists():
            candidate = f"{self.turn_index:02d}_{stamp}_{uuid.uuid4().hex[:4]}.jsonl"

        self.filename = candidate
        self.rel_path = f"{safe_tid}/{self.filename}"
        self.path = self.session_dir / self.filename
        self._fh = self.path.open("w", encoding="utf-8")

        self.tool_call_counts: dict[str, int] = {}
        self.tool_ok_counts: dict[str, int] = {}
        self.tool_fail_counts: dict[str, int] = {}
        self.actor_llm_calls: dict[str, int] = {}
        self.token_usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        self.media_created: list[dict[str, Any]] = []
        self.errors: list[str] = []

        self._write_record(
            {
                "event": "run_start",
                "thread_id": thread_id,
                "turn_index": self.turn_index,
                "user_query": user_query,
                "recursion_limit": recursion_limit,
                "log_file": self.rel_path,
            }
        )
        print(
            f"\n==================== [TRACE START] {self.rel_path} (第 {self.turn_index} 轮) ====================\n"
            f"thread={thread_id} | query={_clip_for_console(user_query, 160)}",
            flush=True,
        )

    def _elapsed(self) -> float:
        return round(time.perf_counter() - self.start_ts, 2)

    def _prefix(self) -> str:
        now_s = datetime.now().strftime("%H:%M:%S")
        return f"[{now_s} +{self._elapsed():5.1f}s]"

    def _write_record(self, record: dict[str, Any]) -> None:
        if self.closed:
            return
        payload = {
            "seq": self.seq,
            "ts": datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
            "elapsed_sec": self._elapsed(),
            **record,
        }
        self.seq += 1
        try:
            self._fh.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
            self._fh.flush()
        except Exception:
            pass

    def record_llm_turn(
        self,
        actor: str,
        actor_label: str,
        node: str,
        usage: dict[str, int] | None,
        reasoning: str = "",
    ) -> None:
        self.actor_llm_calls[actor] = self.actor_llm_calls.get(actor, 0) + 1
        if usage:
            for k in ("input_tokens", "output_tokens", "total_tokens"):
                self.token_usage[k] += usage.get(k, 0)

        if usage or reasoning:
            rec: dict[str, Any] = {
                "event": "llm_turn",
                "actor": actor,
                "actor_label": actor_label,
                "node": node,
            }
            if usage:
                rec["usage"] = usage
            if reasoning:
                rec["reasoning"] = _clip_for_log(reasoning, 6000)
            self._write_record(rec)

    def record_actor_text(
        self,
        actor: str,
        actor_label: str,
        node: str,
        text: str,
        usage: dict[str, int] | None = None,
    ) -> None:
        self._write_record(
            {
                "event": "actor_text",
                "actor": actor,
                "actor_label": actor_label,
                "node": node,
                "text": _clip_for_log(text),
            }
        )
        u_str = (
            f" | tok={usage['input_tokens']}/{usage['output_tokens']}" if usage else ""
        )
        print(
            f"{self._prefix()} {actor_label} 💭 {_clip_for_console(text, 120)}{u_str}",
            flush=True,
        )

    def record_tool_call(
        self,
        actor: str,
        actor_label: str,
        tool_name: str,
        args: Any,
    ) -> None:
        self.tool_call_counts[tool_name] = self.tool_call_counts.get(tool_name, 0) + 1
        self._write_record(
            {
                "event": "tool_call",
                "actor": actor,
                "actor_label": actor_label,
                "tool_name": tool_name,
                "args": args,
            }
        )
        args_str = _clip_for_console(
            json.dumps(args, ensure_ascii=False, default=str), 160
        )
        print(
            f"{self._prefix()} {actor_label} 🔧 {tool_name}({args_str})",
            flush=True,
        )

    def record_tool_result(
        self,
        actor: str,
        actor_label: str,
        tool_name: str,
        ok: bool | None,
        raw_text: str,
        parsed_json: Any = None,
        duration_sec: float | None = None,
    ) -> None:
        if tool_name == "save_mashup_plan" and isinstance(parsed_json, dict):
            review = parsed_json.get("script_review")
            if isinstance(review, dict) and not review.get("reused") and review.get("usage"):
                for key in self.token_usage:
                    self.token_usage[key] += int(review["usage"].get(key) or 0)
                self._write_record({"event": "script_review", "actor": actor, **review})
        if ok is True:
            self.tool_ok_counts[tool_name] = self.tool_ok_counts.get(tool_name, 0) + 1
        elif ok is False:
            self.tool_fail_counts[tool_name] = (
                self.tool_fail_counts.get(tool_name, 0) + 1
            )
            err_msg = (
                parsed_json.get("error")
                if isinstance(parsed_json, dict) and parsed_json.get("error")
                else _clip_for_console(raw_text, 200)
            )
            self.errors.append(f"[{tool_name}] {err_msg}")

        rec: dict[str, Any] = {
            "event": "tool_result",
            "actor": actor,
            "actor_label": actor_label,
            "tool_name": tool_name,
            "ok": ok,
            "result": (
                parsed_json
                if isinstance(parsed_json, (dict, list))
                and len(raw_text) <= MAX_LOG_TEXT_CHARS
                else _clip_for_log(raw_text)
            ),
        }
        if duration_sec is not None:
            rec["duration_sec"] = duration_sec
        self._write_record(rec)

        ok_tag = "ok=True" if ok is True else ("ok=False" if ok is False else "done")
        dur_tag = f" ({duration_sec:.2f}s)" if duration_sec is not None else ""
        print(
            f"{self._prefix()} {actor_label} 📦 {tool_name} -> {ok_tag}{dur_tag} | {_clip_for_console(raw_text, 120)}",
            flush=True,
        )

    def record_media(self, media_info: dict[str, Any]) -> None:
        self.media_created.append(media_info)
        self._write_record({"event": "media_created", **media_info})
        print(
            f"{self._prefix()} 🎞️ 产出媒体: {media_info.get('filename')} "
            f"(dur={media_info.get('duration_sec')}s, size={media_info.get('size_kb')}KB)",
            flush=True,
        )

    def record_final_answer(self, text: str) -> None:
        self._write_record({"event": "final_answer", "text": _clip_for_log(text)})
        print(
            f"{self._prefix()} ✅ 主导演最终答复 ({len(text)} 字): {_clip_for_console(text, 120)}",
            flush=True,
        )

    def record_error(self, message: str) -> None:
        self.errors.append(message)
        self._write_record({"event": "error", "message": message})
        print(f"{self._prefix()} ❌ ERROR: {message}", flush=True)

    def close(self, status: str) -> dict[str, Any]:
        if self.closed:
            return {}
        summary = {
            "event": "run_summary",
            "status": status,
            "thread_id": self.thread_id,
            "turn_index": self.turn_index,
            "log_file": self.rel_path,
            "total_tool_calls": sum(self.tool_call_counts.values()),
            "tool_call_counts": self.tool_call_counts,
            "tool_ok_counts": self.tool_ok_counts,
            "tool_fail_counts": self.tool_fail_counts,
            "actor_llm_calls": self.actor_llm_calls,
            "token_usage": self.token_usage,
            "media_created": [m.get("filename") for m in self.media_created],
            "error_count": len(self.errors),
            "errors": self.errors,
        }
        self._write_record(summary)
        try:
            self._fh.close()
        except Exception:
            pass
        self.closed = True

        print(
            f"==================== [TRACE END: {status} | {self._elapsed():.2f}s] ====================\n"
            f"工具调用统计 ({summary['total_tool_calls']} 次): {json.dumps(self.tool_call_counts, ensure_ascii=False)}\n"
            f"Token 累计: in={self.token_usage['input_tokens']}, out={self.token_usage['output_tokens']}, total={self.token_usage['total_tokens']}\n"
            f"完整日志文件: {self.path}\n",
            flush=True,
        )
        return summary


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


@app.get("/api/logs")
def api_logs(limit: int = 30) -> dict[str, Any]:
    """返回最近执行的本地结构化轨迹日志列表与汇总统计（递归扫描按 thread_id 分组的子目录）。"""
    ensure_directories()
    files = [p for p in LOGS_DIR.rglob("*.jsonl") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    safe_limit = max(1, min(100, int(limit)))
    items = []
    for p in files[:safe_limit]:
        stat = p.stat()
        rel_path = p.relative_to(LOGS_DIR).as_posix()
        first_rec: dict[str, Any] = {}
        last_rec: dict[str, Any] = {}
        try:
            lines = [
                ln
                for ln in p.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            if lines:
                first_rec = json.loads(lines[0])
                last_rec = json.loads(lines[-1])
        except Exception:
            pass

        items.append(
            {
                "filename": p.name,
                "rel_path": rel_path,
                "path": str(p),
                "thread_id": first_rec.get("thread_id", ""),
                "turn_index": first_rec.get("turn_index"),
                "user_query": first_rec.get("user_query", ""),
                "status": (
                    last_rec.get("status")
                    if last_rec.get("event") == "run_summary"
                    else "incomplete"
                ),
                "elapsed_sec": last_rec.get("elapsed_sec"),
                "total_tool_calls": last_rec.get("total_tool_calls"),
                "tool_call_counts": last_rec.get("tool_call_counts", {}),
                "token_usage": last_rec.get("token_usage", {}),
                "size_kb": round(stat.st_size / 1024, 1),
                "modified_at": datetime.fromtimestamp(stat.st_mtime).strftime(
                    "%Y-%m-%d %H:%M:%S"
                ),
            }
        )
    return {"ok": True, "logs": items}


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


@app.get("/api/chat/runs/{run_id}")
async def chat_run_status(run_id: str):
    run = _RUNS.get(run_id)
    if run is None:
        raise HTTPException(404, "任务不存在或状态已过期")
    return run.snapshot()


@app.post("/api/chat/runs/{run_id}/cancel")
async def cancel_chat_run(run_id: str):
    run = _RUNS.get(run_id)
    if run is None:
        raise HTTPException(404, "任务不存在或状态已过期")
    return run.cancel()


@app.post("/api/chat/stream")
async def api_chat_stream(req: ChatRequest):
    """流式运行 DeepAgent，将主导演/双子智能体思考、工具调用与新产媒体实时推送给前端。"""

    now = time.monotonic()
    for run_id, previous in list(_RUNS.items()):
        if previous.finished_at is not None and now - previous.finished_at > _RUN_HISTORY_SECONDS:
            del _RUNS[run_id]
    if any(r.thread_id == req.thread_id and r.finished_at is None for r in _RUNS.values()):
        raise HTTPException(409, "该会话的上一轮任务仍在处理，请稍后重试")
    run = RenderRun(uuid.uuid4().hex, req.thread_id)
    _RUNS[run.id] = run

    def event_stream():
        start_ts = time.perf_counter()
        effective_recursion_limit = min(req.recursion_limit, MAX_RECURSION_LIMIT)
        trace_logger = _RunTraceLogger(
            thread_id=req.thread_id,
            user_query=req.message,
            recursion_limit=effective_recursion_limit,
        )
        yield _sse(
            "status",
            {
                "message": "导演组已接单，正在调度团队分析需求...",
                "log_file": trace_logger.rel_path,
                "run_id": run.id,
            },
        )

        ns_role_map: dict[str, str] = {}
        pending_roles: list[str] = []
        tool_start_times: dict[str, float] = {}
        tool_args: dict[str, dict[str, Any]] = {}
        announced_prep_tools: set[str] = set()
        final_answer = ""
        stream_iter = None
        consecutive_fs_errors = 0
        aborted_by_guard = False
        run_status = "completed"

        try:
            run.check()
            agent = get_editor_agent()
            run.check()
            config = {
                "configurable": {"thread_id": req.thread_id},
                "recursion_limit": effective_recursion_limit,
                "run_name": f"web_studio:{req.thread_id}",
                "tags": ["deepagents", "movie-editor", "web-ui"],
                "metadata": {
                    "thread_id": req.thread_id,
                    "turn_index": trace_logger.turn_index,
                    "user_query": req.message,
                    "log_file": trace_logger.rel_path,
                },
            }

            # 双流模式：messages 提供 Token 级逐字打字机与思考流；updates 提供节点级完整工具/状态更新
            stream_iter = agent.stream(
                {"messages": [{"role": "user", "content": req.message}]},
                config=config,
                stream_mode=["messages", "updates"],
                subgraphs=True,
            )

            for raw_event in stream_iter:
                run.check()
                # 兼容 LangGraph 双流 + subgraphs 的 3 元组 (ns, mode, data) 及 v2 dict 格式
                if isinstance(raw_event, tuple) and len(raw_event) == 3:
                    ns, mode, data = raw_event
                elif (
                    isinstance(raw_event, dict)
                    and "type" in raw_event
                    and "data" in raw_event
                ):
                    ns, mode, data = (
                        raw_event.get("ns", ()),
                        raw_event["type"],
                        raw_event["data"],
                    )
                elif isinstance(raw_event, tuple) and len(raw_event) == 2:
                    ns, mode, data = raw_event[0], "updates", raw_event[1]
                else:
                    continue

                is_subagent = bool(ns)
                ns_key = str(ns[0]) if is_subagent else ""

                # =================================================
                # 流通道 1：messages —— Token 级实时思考与打字机输出
                # =================================================
                if mode == "messages":
                    if not isinstance(data, tuple) or len(data) < 1:
                        continue
                    msg_chunk = data[0]
                    if not isinstance(msg_chunk, (AIMessageChunk, AIMessage)):
                        continue

                    # 识别当前流式片段属于哪个角色
                    if is_subagent:
                        # 尝试从增量 tool_call_chunks 名称里提前锁定子智能体身份
                        chunk_tcs = getattr(msg_chunk, "tool_call_chunks", None) or []
                        for ctc in chunk_tcs:
                            cname = ctc.get("name") or ""
                            if cname in VIDEO_TOOLS:
                                ns_role_map[ns_key] = "video-editor"
                            elif cname in SCRIPT_TOOLS:
                                ns_role_map[ns_key] = "script-researcher"

                        if ns_key not in ns_role_map:
                            if pending_roles:
                                ns_role_map[ns_key] = pending_roles.pop(0)
                            else:
                                ns_role_map[ns_key] = "subagent"
                        actor = ns_role_map[ns_key]
                    else:
                        actor = "coordinator"
                    actor_label = ACTOR_LABELS.get(actor, "🤖 智能体")

                    # 1) 推理链 Token（如深度思考模型的 reasoning_content）
                    r_delta = _extract_reasoning(msg_chunk)
                    if r_delta:
                        yield _sse(
                            "token_delta",
                            {
                                "actor": actor,
                                "actor_label": actor_label,
                                "kind": "reasoning",
                                "delta": r_delta,
                            },
                        )

                    # 2) 普通文本 Token（主导演最终答复实时打字机 / 子智能体实时思考）
                    t_delta = _extract_text(msg_chunk.content)
                    if t_delta:
                        yield _sse(
                            "token_delta",
                            {
                                "actor": actor,
                                "actor_label": actor_label,
                                "kind": "text",
                                "delta": t_delta,
                            },
                        )

                    # 3) 工具参数开始流式生成时，第一时间通知前端“正在准备调用某工具”
                    for ctc in getattr(msg_chunk, "tool_call_chunks", None) or []:
                        cname = (ctc.get("name") or "").strip()
                        if cname:
                            prep_key = (
                                f"{ns_key}:{ctc.get('id') or ctc.get('index')}:{cname}"
                            )
                            if prep_key not in announced_prep_tools:
                                announced_prep_tools.add(prep_key)
                                yield _sse(
                                    "tool_preparing",
                                    {
                                        "actor": actor,
                                        "actor_label": actor_label,
                                        "tool_name": cname,
                                    },
                                )
                    continue

                # =================================================
                # 流通道 2：updates —— 完整的节点状态、工具调用与工具返回
                # =================================================
                if mode != "updates" or not isinstance(data, dict):
                    continue

                for node_name, state_update in data.items():
                    if not isinstance(state_update, dict):
                        continue

                    # 跳过历史消息修补/压缩类中间件节点，避免将上轮中断残留的历史记录误当作本轮新步骤推送
                    if (
                        "PatchToolCallsMiddleware" in node_name
                        or "SummarizationMiddleware" in node_name
                        or node_name.endswith(".before_agent")
                    ):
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
                            # 本轮 LLM 已完整产出，清理该命名空间的 tool_preparing 去重记录
                            prefix = f"{ns_key}:"
                            announced_prep_tools.difference_update(
                                {
                                    k
                                    for k in announced_prep_tools
                                    if k.startswith(prefix)
                                }
                            )
                            text = _extract_text(msg.content).strip()
                            has_tools = bool(msg.tool_calls)
                            usage = _extract_usage(msg)
                            reasoning = _extract_reasoning(msg)
                            trace_logger.record_llm_turn(
                                actor=actor,
                                actor_label=actor_label,
                                node=node_name,
                                usage=usage,
                                reasoning=reasoning,
                            )

                            # 主导演不再调用工具时，其输出即为最终答复
                            if not is_subagent and not has_tools and text:
                                # 兜底清理部分思考模型在预算耗尽时泄露到正文的残留 </think> 前缀
                                if "</think>" in text:
                                    cleaned_text = text.split("</think>", 1)[1].strip()
                                    if cleaned_text:
                                        text = cleaned_text
                                final_answer = text
                                trace_logger.record_final_answer(final_answer)
                                yield _sse("final_answer", {"text": final_answer})
                            elif text:
                                trace_logger.record_actor_text(
                                    actor=actor,
                                    actor_label=actor_label,
                                    node=node_name,
                                    text=text,
                                    usage=usage,
                                )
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
                                    tc_id = str(tc.get("id") or uuid.uuid4().hex[:8])
                                    tc_name = tc.get("name", "")
                                    tc_args = tc.get("args", {})
                                    tool_start_times[tc_id] = time.perf_counter()
                                    if tc_name in ("render_mashup_clips", "write_file", "edit_file") and isinstance(tc_args, dict):
                                        tool_args[tc_id] = tc_args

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

                                    trace_logger.record_tool_call(
                                        actor=actor,
                                        actor_label=actor_label,
                                        tool_name=tc_name,
                                        args=tc_args,
                                    )
                                    yield _sse(
                                        "tool_call",
                                        {
                                            "tool_call_id": tc_id,
                                            "actor": actor,
                                            "actor_label": actor_label,
                                            "tool_name": tc_name,
                                            "args": tc_args,
                                        },
                                    )

                        elif isinstance(msg, ToolMessage):
                            tool_text = _extract_text(msg.content).strip()
                            tc_id = str(getattr(msg, "tool_call_id", "") or "")
                            t_start = tool_start_times.pop(tc_id, None)
                            args = tool_args.pop(tc_id, {})
                            tool_dur = (
                                round(time.perf_counter() - t_start, 2)
                                if t_start is not None
                                else None
                            )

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

                            trace_logger.record_tool_result(
                                actor=actor,
                                actor_label=actor_label,
                                tool_name=msg.name or "",
                                ok=ok_flag,
                                raw_text=tool_text,
                                parsed_json=parsed_json,
                                duration_sec=tool_dur,
                            )

                            preview = (
                                tool_text
                                if len(tool_text) <= 320
                                else tool_text[:320] + "...(已截断)"
                            )
                            yield _sse(
                                "tool_result",
                                {
                                    "tool_call_id": tc_id,
                                    "actor": actor,
                                    "actor_label": actor_label,
                                    "tool_name": msg.name or "",
                                    "ok": ok_flag,
                                    "duration_sec": tool_dur,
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
                                media_payload = {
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
                                    "plan_filename": Path(str(args.get("plan_filename") or "")).name or None,
                                }
                                trace_logger.record_media(media_payload)
                                yield _sse("media_created", media_payload)

                            # 若写入了剪辑计划文件，通知前端刷新右侧计划列表
                            if (
                                msg.name == "save_mashup_plan"
                                and isinstance(parsed_json, dict)
                                and parsed_json.get("ok") is True
                                and parsed_json.get("saved") is True
                            ) or (
                                msg.name in ("write_file", "edit_file")
                                and "/plans/" in tool_text
                            ):
                                filename = (
                                    parsed_json.get("plan_filename")
                                    if msg.name == "save_mashup_plan"
                                    else Path(str(args.get("file_path") or "")).name
                                )
                                yield _sse(
                                    "plan_updated", {"detail": preview, "filename": filename or None}
                                )

                            # 熔断保护：检测子智能体陷入 ls/glob 沙箱路径死循环
                            if msg.name in ("ls", "glob", "read_file") and (
                                "path_not_found" in tool_text
                                or "not supported" in tool_text
                            ):
                                consecutive_fs_errors += 1
                                if consecutive_fs_errors >= MAX_CONSECUTIVE_FS_ERRORS:
                                    aborted_by_guard = True
                                    run_status = "aborted_by_guard"
                                    guard_msg = (
                                        f"已触发防死循环熔断：{actor_label} 连续 {consecutive_fs_errors} 次"
                                        "访问无效沙箱路径。请检查 subagents.py 的沙箱禁令提示词。"
                                    )
                                    trace_logger.record_error(guard_msg)
                                    yield _sse("error", {"message": guard_msg})
                                    break
                            else:
                                consecutive_fs_errors = 0

                    if aborted_by_guard:
                        break
                if aborted_by_guard:
                    break

        except RunCancelled:
            run_status = "cancelled"
        except GeneratorExit:
            run.cancel()
            run_status = "cancelled"
            raise
        except Exception as exc:
            if run.snapshot()["status"] == "cancelling":
                run_status = "cancelled"
            else:
                run_status = "error"
                err_text = f"{type(exc).__name__}: {exc}"
                trace_logger.record_error(err_text)
                yield _sse("error", {"message": err_text})
        finally:
            if stream_iter is not None:
                try:
                    stream_iter.close()
                except Exception:
                    logging.exception("Could not close the agent stream")
            if run.snapshot()["status"] == "cancelling":
                run_status = "cancelled"
            trace_logger.close(status=run_status)
            try:
                wait_for_all_tracers()
            except Exception:
                pass

        yield _sse(
            "done",
            {
                **run.finish(run_status),
                "thread_id": req.thread_id,
                "elapsed_sec": round(time.perf_counter() - start_ts, 2),
                "log_file": trace_logger.rel_path,
            },
        )

    async def stream_response():
        # Keep the generator and its LangGraph context on one worker thread.
        loop = asyncio.get_running_loop()
        events: asyncio.Queue[str | None] = asyncio.Queue()

        def emit(frame):
            if not loop.is_closed():
                loop.call_soon_threadsafe(events.put_nowait, frame)

        def produce():
            token = current_run.set(run)
            try:
                for frame in event_stream():
                    emit(frame)
            except Exception as exc:
                logging.exception("Chat stream failed")
                state = run.finish("error")
                if state["status"] != "cancelled":
                    emit(_sse("error", {"message": str(exc)}))
                emit(_sse("done", state))
            finally:
                current_run.reset(token)
                emit(None)

        worker = asyncio.create_task(asyncio.to_thread(produce))
        _WORKERS.add(worker)
        worker.add_done_callback(_WORKERS.discard)
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(events.get(), timeout=15)
                except TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if frame is None:
                    break
                yield frame
        finally:
            run.cancel()

    return StreamingResponse(
        stream_response(),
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
