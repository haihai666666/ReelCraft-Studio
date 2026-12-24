import { t } from "./preferences.js?v=5";
import { apiUrl } from "./workspace.js";

const toolLabels = {
  task: "委派工作",
  list_movies: "检查电影库",
  list_bgms: "查找本地配乐",
  get_movie_outline: "查看分场大纲",
  search_dialogue: "检索台词",
  get_dialogue_context: "核对前后台词",
  get_indexed_line_context: "核对原句上下文",
  list_indexed_movies: "检查已索引影片",
  semantic_search_lines: "查找语义相近的台词",
  find_dialogue_lines: "查找指定台词",
  search_dialogue_replies: "查找接话候选",
  search_dialogue_bridges: "查找台词之间的过渡",
  generate_dialogue_plan: "编排跨电影对白",
  transcribe_audio_window: "听审原片切点",
  save_mashup_plan: "保存混剪计划",
  read_file: "读取计划文件",
  write_file: "写入计划文件",
  edit_file: "更新计划文件",
  get_video_info: "读取原片信息",
  cut_video_clip: "裁剪片段",
  concat_video_clips: "拼接剪辑片段",
  render_mashup_clips: "复核切点并渲染混剪",
  export_gif: "导出动图",
  write_todos: "更新任务步骤",
};

export const actorName = actor => t(({
  coordinator: "主导演", "script-researcher": "考据员", "video-editor": "剪辑师",
})[actor] || "导演组");

export function toolLabel(name, args) {
  if (name === "task" && args?.subagent_type) return t("委派给{0}", actorName(args.subagent_type));
  return t(toolLabels[name] || name || "处理任务");
}

export async function streamChat(message, threadId, onEvent) {
  const response = await fetch(apiUrl("/api/chat/stream"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ message, thread_id: threadId, recursion_limit: 80 }),
  });
  if (!response.ok || !response.body) {
    const data = await response.json().catch(() => null);
    throw new Error(typeof data?.detail === "string" ? data.detail : t("连接剪辑服务失败（HTTP {0}）", response.status));
  }
  const decoder = new TextDecoder();
  const reader = response.body.getReader();
  let buffer = "";
  function emit(frame) {
    let event = "message";
    const lines = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) event = line.slice(6).trim();
      if (line.startsWith("data:")) lines.push(line.slice(5).trimStart());
    }
    if (!lines.length) return;
    let payload;
    try {
      payload = JSON.parse(lines.join("\n"));
    } catch {
      return;
    }
    onEvent(event, payload);
  }
  try {
    while (true) {
      const { value, done } = await reader.read();
      buffer += decoder.decode(value, { stream: !done });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || "";
      frames.forEach(emit);
      if (done) break;
    }
    if (buffer.trim()) emit(buffer);
  } finally {
    reader.releaseLock();
  }
}

export function liveStatusText(status) {
  if (status && typeof status === "object") {
    return t(status.preparing ? "{0}正在准备{1}" : "{0}正在{1}",
      actorName(status.actor), toolLabel(status.tool, status.args));
  }
  return t(status || "正在连接剪辑服务");
}

export function reduceRun(message, event, data) {
  switch (event) {
    case "status":
      message.runId = data.run_id || message.runId;
      message.logFile = data.log_file || message.logFile;
      message.liveStatus = "导演组正在接收需求";
      break;
    case "token_delta":
      if (data.actor === "coordinator" && data.kind === "text") {
        message.liveDraft = (message.liveDraft || "") + (data.delta || "");
      }
      break;
    case "actor_text":
      if (data.actor === "coordinator") message.liveDraft = "";
      if (data.text) message.traces.push({ kind: "actor_text", actor: data.actor, text: data.text });
      break;
    case "tool_preparing":
      message.liveStatus = { actor: data.actor, tool: data.tool_name, preparing: true };
      break;
    case "tool_call":
      if (data.actor === "coordinator") message.liveDraft = "";
      message.traces.push({
        kind: "tool_call", actor: data.actor, tool_call_id: data.tool_call_id,
        tool_name: data.tool_name, args: data.args, status: "running",
      });
      message.liveStatus = { actor: data.actor, tool: data.tool_name, args: data.args };
      break;
    case "tool_result": {
      const match = data.tool_call_id && message.traces.find(step => step.tool_call_id === data.tool_call_id);
      const result = {
        status: data.ok === false ? "fail" : "done",
        duration_sec: data.duration_sec,
        result_preview: data.preview,
      };
      if (match) Object.assign(match, result);
      else message.traces.push({ kind: "tool_call", actor: data.actor, tool_name: data.tool_name, ...result });
      const running = message.traces.findLast(step => step.status === "running" && step.tool_name !== "task");
      message.liveStatus = running
        ? { actor: running.actor, tool: running.tool_name, args: running.args }
        : data.ok === false ? "这一步遇到问题，导演组正在处理" : "导演组正在整理结果";
      break;
    }
    case "media_created":
      message.media = message.media.filter(item => item.filename !== data.filename);
      message.media.push({ ...data, ts: Date.now() });
      if (data.plan_filename && !message.plans.includes(data.plan_filename)) message.plans.push(data.plan_filename);
      break;
    case "plan_updated":
      if (data.filename && !message.plans.includes(data.filename)) message.plans.push(data.filename);
      break;
    case "final_answer":
      message.content = data.text || message.content;
      message.liveDraft = "";
      break;
    case "error":
      message.status = "error";
      message.error = data.message || "执行失败";
      message.liveDraft = "";
      break;
    case "done":
      applyRunStatus(message, data);
      message.elapsedSec = data.elapsed_sec ?? message.elapsedSec;
      message.logFile = data.log_file || message.logFile;
      break;
  }
}

export function applyRunStatus(message, data) {
  if (data.status === "cancelled") message.status = "cancelled";
  else if (data.status === "error" || data.status === "aborted_by_guard") message.status = "error";
  else if (data.status === "cancelling") message.status = "cancelling";
  else if (data.status === "completed" || (data.status == null && message.status === "streaming")) message.status = "done";

  if (message.status === "cancelled" || message.status === "error") {
    message.liveDraft = "";
  } else if (message.status === "done") {
    message.content ||= message.liveDraft || "";
    message.liveDraft = "";
  }
  if (["cancelled", "error", "done"].includes(message.status)) {
    for (const step of message.traces) {
      if (step.status === "running") step.status = "unconfirmed";
    }
  }
}
