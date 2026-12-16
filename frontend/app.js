import { escapeHtml, renderMarkdown } from "./markdown.js";

/**
 * 自动判断后端地址：
 * - 当通过 FastAPI (如 http://127.0.0.1:8000) 直接访问页面时，使用同源空前缀 ""
 * - 当通过 Live Server 或双击本地 HTML 打开时，默认指向 http://127.0.0.1:8000
 */
const API_BASE =
  window.location.protocol === "file:" || window.location.port === "5500"
    ? "http://127.0.0.1:8000"
    : "";

const STORAGE_KEY = "reelcraft_studio_sessions_v1";

const ACTOR_LABELS = {
  coordinator: "🎬 主导演",
  "script-researcher": "🕵️ 剧本考据员",
  "video-editor": "✂️ 剪辑执行师",
  subagent: "🤖 子智能体",
};

const STARTER_PROMPTS = [
  {
    icon: "🤣",
    title: "马什么梅 · 6 秒动图表情包",
    sub: "考据精准时间锚点并生成轻量高清 GIF",
    prompt:
      "帮我找出《夏洛特烦恼》里夏洛问大爷'马什么梅'那段经典搞笑对话，截取最精华的 6 秒做成动图表情包，保存为 web_ma_dongmei.gif。",
  },
  {
    icon: "🔥",
    title: "王老师发火名场面 · 转场混剪",
    sub: "全片定位 + 落盘计划 + 0.5 秒叠化拼接",
    prompt:
      "请帮我做一条《夏洛特烦恼》的【王老师发火名场面混剪】：找出电影里王老师发火或训斥学生的 3 个精彩片段，每个 10~15 秒，先在 /plans/web_teacher_montage.json 写好剪辑计划，再分别剪出并用 0.5 秒叠化转场拼成 web_teacher_montage.mp4。",
  },
  {
    icon: "🎞️",
    title: "查电影库与单段高光精剪",
    sub: "快速检索经典段落并剪出可直接播放的 MP4",
    prompt:
      "帮我把《夏洛特烦恼》里夏洛在教室里被王老师当众念情诗那段核心片段剪出来，控制在 35 秒以内，保存为 web_classroom_poem.mp4。",
  },
];

// =========================================================
// 应用状态
// =========================================================
const state = {
  sessions: [],
  activeSessionId: null,
  movies: [],
  outputs: [],
  plans: [],
  outputFilter: "all",
  isStreaming: false,
  abortController: null,
  activePlanModalData: null,
  activePlanView: "storyboard",
};

// DOM 引用
const dom = {
  sidebarLeft: document.getElementById("sidebarLeft"),
  sidebarRight: document.getElementById("sidebarRight"),
  btnToggleLeft: document.getElementById("btnToggleLeft"),
  btnToggleRight: document.getElementById("btnToggleRight"),
  btnNewSession: document.getElementById("btnNewSession"),
  btnRefreshMovies: document.getElementById("btnRefreshMovies"),
  btnRefreshInspector: document.getElementById("btnRefreshInspector"),
  sessionCount: document.getElementById("sessionCount"),
  sessionList: document.getElementById("sessionList"),
  movieList: document.getElementById("movieList"),
  apiStatusDot: document.getElementById("apiStatusDot"),
  apiStatusText: document.getElementById("apiStatusText"),
  activeSessionTitle: document.getElementById("activeSessionTitle"),
  activeThreadPill: document.getElementById("activeThreadPill"),
  chatViewport: document.getElementById("chatViewport"),
  chatContainer: document.getElementById("chatContainer"),
  promptInput: document.getElementById("promptInput"),
  btnSend: document.getElementById("btnSend"),
  btnStop: document.getElementById("btnStop"),
  galleryList: document.getElementById("galleryList"),
  plansList: document.getElementById("plansList"),
  outputFilters: document.getElementById("outputFilters"),
  mediaModal: document.getElementById("mediaModal"),
  mediaModalBadge: document.getElementById("mediaModalBadge"),
  mediaModalTitle: document.getElementById("mediaModalTitle"),
  mediaModalDownload: document.getElementById("mediaModalDownload"),
  mediaModalBody: document.getElementById("mediaModalBody"),
  btnCloseMediaModal: document.getElementById("btnCloseMediaModal"),
  planModal: document.getElementById("planModal"),
  planModalTitle: document.getElementById("planModalTitle"),
  planModalBody: document.getElementById("planModalBody"),
  btnClosePlanModal: document.getElementById("btnClosePlanModal"),
};

// =========================================================
// 工具函数
// =========================================================
function generateThreadId() {
  const now = new Date();
  const stamp = `${now.getHours().toString().padStart(2, "0")}${now
    .getMinutes()
    .toString()
    .padStart(2, "0")}${now.getSeconds().toString().padStart(2, "0")}`;
  const rand = Math.random().toString(36).slice(2, 6);
  return `studio_${stamp}_${rand}`;
}

function formatSizeKb(kb) {
  if (kb == null || Number.isNaN(Number(kb))) return "";
  const val = Number(kb);
  return val >= 1024 ? `${(val / 1024).toFixed(1)} MB` : `${val.toFixed(0)} KB`;
}

function formatElapsed(sec) {
  const s = Math.max(0, Math.floor(sec));
  const mm = String(Math.floor(s / 60)).padStart(2, "0");
  const ss = String(s % 60).padStart(2, "0");
  return `${mm}:${ss}`;
}

function resolveUrl(path) {
  if (!path) return "";
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  return `${API_BASE}${path}`;
}

function scrollToBottom(smooth = false) {
  dom.chatViewport.scrollTo({
    top: dom.chatViewport.scrollHeight,
    behavior: smooth ? "smooth" : "auto",
  });
}

// =========================================================
// 会话持久化管理
// =========================================================
function saveSessions() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.sessions));
  } catch {
    // 忽略浏览器本地存储配额异常
  }
}

function loadSessions() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      if (Array.isArray(parsed) && parsed.length > 0) {
        state.sessions = parsed;
        state.activeSessionId = parsed[0].id;
        return;
      }
    }
  } catch {
    // 忽略损坏缓存
  }
  createNewSession(false);
}

function getActiveSession() {
  return state.sessions.find((s) => s.id === state.activeSessionId) || null;
}

function createNewSession(renderNow = true) {
  if (state.isStreaming) return;
  const threadId = generateThreadId();
  const session = {
    id: threadId,
    threadId,
    title: "新剪辑会话",
    createdAt: new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }),
    messages: [],
  };
  state.sessions.unshift(session);
  state.activeSessionId = session.id;
  saveSessions();
  if (renderNow) {
    renderSessionList();
    renderChat();
    dom.promptInput.focus();
  }
}

function switchSession(sessionId) {
  if (state.isStreaming || sessionId === state.activeSessionId) return;
  state.activeSessionId = sessionId;
  renderSessionList();
  renderChat();
}

function deleteSession(sessionId, ev) {
  ev.stopPropagation();
  if (state.isStreaming) return;
  state.sessions = state.sessions.filter((s) => s.id !== sessionId);
  if (state.sessions.length === 0) {
    createNewSession(false);
  } else if (state.activeSessionId === sessionId) {
    state.activeSessionId = state.sessions[0].id;
  }
  saveSessions();
  renderSessionList();
  renderChat();
}

// =========================================================
// 后端数据拉取（健康检查 / 电影库 / 成品画廊 / 剪辑计划）
// =========================================================
async function checkHealth() {
  try {
    const res = await fetch(resolveUrl("/api/health"));
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    dom.apiStatusDot.className = "status-dot online";
    dom.apiStatusText.textContent = "后端已连接 · FastAPI";
    return true;
  } catch {
    dom.apiStatusDot.className = "status-dot offline";
    dom.apiStatusText.textContent = "未连接后端 (127.0.0.1:8000)";
    return false;
  }
}

async function fetchMovies() {
  try {
    const res = await fetch(resolveUrl("/api/movies"));
    const data = await res.json();
    state.movies = data.movies || [];
    renderMovies();
  } catch {
    dom.movieList.innerHTML = `<div class="empty-hint">连接失败，请先启动 api_server.py</div>`;
  }
}

async function fetchOutputs() {
  try {
    const res = await fetch(resolveUrl("/api/outputs"));
    const data = await res.json();
    state.outputs = data.outputs || [];
    renderGallery();
  } catch {
    dom.galleryList.innerHTML = `<div class="empty-hint">无法拉取成品列表</div>`;
  }
}

async function fetchPlans() {
  try {
    const res = await fetch(resolveUrl("/api/plans"));
    const data = await res.json();
    state.plans = data.plans || [];
    renderPlans();
  } catch {
    dom.plansList.innerHTML = `<div class="empty-hint">无法拉取计划列表</div>`;
  }
}

async function refreshAllWorkspaceData() {
  const online = await checkHealth();
  if (online) {
    await Promise.all([fetchMovies(), fetchOutputs(), fetchPlans()]);
  }
}

// =========================================================
// 渲染：左侧栏 & 右侧栏
// =========================================================
function renderSessionList() {
  dom.sessionCount.textContent = String(state.sessions.length);
  const active = getActiveSession();
  if (active) {
    dom.activeSessionTitle.textContent = active.title;
    dom.activeThreadPill.textContent = `thread: ${active.threadId}`;
  }

  dom.sessionList.innerHTML = state.sessions
    .map(
      (s) => `
      <div class="session-item ${s.id === state.activeSessionId ? "active" : ""}" data-session-id="${escapeHtml(s.id)}">
        <div class="session-item-main">
          <div class="session-item-title">${escapeHtml(s.title)}</div>
          <div class="session-item-meta">${escapeHtml(s.createdAt)} · ${s.messages.length} 条消息</div>
        </div>
        <button class="btn-delete-session" data-delete-id="${escapeHtml(s.id)}" title="删除会话" type="button">✕</button>
      </div>`
    )
    .join("");

  dom.sessionList.querySelectorAll(".session-item").forEach((el) => {
    el.addEventListener("click", () => switchSession(el.dataset.sessionId));
  });
  dom.sessionList.querySelectorAll(".btn-delete-session").forEach((btn) => {
    btn.addEventListener("click", (ev) => deleteSession(btn.dataset.deleteId, ev));
  });
}

function renderMovies() {
  if (!state.movies.length) {
    dom.movieList.innerHTML = `<div class="empty-hint">未检测到电影文件</div>`;
    return;
  }
  dom.movieList.innerHTML = state.movies
    .map(
      (m) => `
      <div class="movie-card" data-movie="${escapeHtml(m.movie_name)}" title="点击快速填充提示词">
        <div class="movie-card-title">🎞️ 《${escapeHtml(m.movie_name)}》</div>
        <div class="movie-card-tags">
          <span class="mini-tag ${m.has_video ? "ok" : ""}">${m.has_video ? "MP4 就绪" : "缺视频"}</span>
          <span class="mini-tag ${m.has_transcript ? "ok" : ""}">${m.dialogue_count ?? 0} 条台词</span>
        </div>
        ${m.time_span ? `<div class="movie-card-span">${escapeHtml(m.time_span)}</div>` : ""}
      </div>`
    )
    .join("");

  dom.movieList.querySelectorAll(".movie-card").forEach((card) => {
    card.addEventListener("click", () => {
      const name = card.dataset.movie;
      dom.promptInput.value = `帮我从《${name}》里找一个最经典的搞笑片段，剪成 12 秒以内的小视频。`;
      autoResizeTextarea();
      dom.promptInput.focus();
    });
  });
}

function renderGallery() {
  const filtered = state.outputs.filter((item) => {
    if (state.outputFilter === "all") return true;
    return item.media_type === state.outputFilter;
  });

  if (!filtered.length) {
    dom.galleryList.innerHTML = `<div class="empty-hint">当前分类下暂无成品</div>`;
    return;
  }

  dom.galleryList.innerHTML = filtered
    .map((item) => {
      const isGif = item.media_type === "gif";
      const mediaUrl = resolveUrl(item.url);
      return `
      <div class="gallery-item" data-filename="${escapeHtml(item.filename)}">
        <div class="gallery-item-top">
          <span class="gallery-item-name" title="${escapeHtml(item.filename)}">${escapeHtml(item.filename)}</span>
          <span class="media-type-badge ${isGif ? "gif" : ""}">${isGif ? "GIF" : "MP4"}</span>
        </div>
        ${isGif ? `<img class="gallery-thumb" src="${escapeHtml(mediaUrl)}" loading="lazy" alt="${escapeHtml(item.filename)}" />` : ""}
        <div class="gallery-item-meta">
          <span>${formatSizeKb(item.size_kb)}</span>
          <span>${escapeHtml(item.modified_at || "")}</span>
        </div>
      </div>`;
    })
    .join("");

  dom.galleryList.querySelectorAll(".gallery-item").forEach((el) => {
    el.addEventListener("click", () => {
      const item = state.outputs.find((x) => x.filename === el.dataset.filename);
      if (item) openMediaModal(item);
    });
  });
}

function renderPlans() {
  if (!state.plans.length) {
    dom.plansList.innerHTML = `<div class="empty-hint">暂无落盘剪辑计划（/plans/*.json）</div>`;
    return;
  }
  dom.plansList.innerHTML = state.plans
    .map(
      (p) => `
      <div class="plan-card" data-plan-file="${escapeHtml(p.filename)}">
        <div class="plan-card-title">📋 ${escapeHtml(p.title || p.filename)}</div>
        <div class="plan-card-sub">
          <span>${escapeHtml(p.filename)}</span>
          <span>${p.segment_count != null ? `${p.segment_count} 个片段` : ""}</span>
        </div>
      </div>`
    )
    .join("");

  dom.plansList.querySelectorAll(".plan-card").forEach((card) => {
    card.addEventListener("click", () => {
      const plan = state.plans.find((p) => p.filename === card.dataset.planFile);
      if (plan) openPlanModal(plan);
    });
  });
}

// =========================================================
// 渲染：聊天主视图 + 折叠协作卡片 + 内嵌媒体播放
// =========================================================
function renderChat() {
  const session = getActiveSession();
  if (!session || session.messages.length === 0) {
    dom.chatContainer.innerHTML = `
      <div class="welcome-view">
        <div class="welcome-badge">🎬 DeepAgents 多智能体影视剪辑工作台</div>
        <h2 class="welcome-title">把一句话剪辑想法，交给你的 AI 导演组</h2>
        <p class="welcome-desc">
          主导演自动拆解任务并落盘剪辑计划，剧本考据员检索台词边界，剪辑师并发调用 FFmpeg 完成裁剪、转场混剪与高清动图制作。
        </p>
        <div class="starter-grid">
          ${STARTER_PROMPTS.map(
            (s, idx) => `
            <div class="starter-card" data-starter-idx="${idx}">
              <div class="starter-icon">${s.icon}</div>
              <div class="starter-title">${escapeHtml(s.title)}</div>
              <div class="starter-sub">${escapeHtml(s.sub)}</div>
            </div>`
          ).join("")}
        </div>
      </div>`;

    dom.chatContainer.querySelectorAll(".starter-card").forEach((card) => {
      card.addEventListener("click", () => {
        const prompt = STARTER_PROMPTS[Number(card.dataset.starterIdx)].prompt;
        dom.promptInput.value = prompt;
        autoResizeTextarea();
        sendMessage();
      });
    });
    return;
  }

  dom.chatContainer.innerHTML = "";
  for (const msg of session.messages) {
    dom.chatContainer.appendChild(buildMessageElement(msg));
  }
  scrollToBottom(false);
}

function buildTraceStepHtml(step) {
  const actor = step.actor || "coordinator";
  const label = step.actor_label || ACTOR_LABELS[actor] || "🤖 智能体";

  if (step.kind === "status") {
    return `
      <div class="trace-step coordinator">
        <span class="actor-chip coordinator">🎬 系统</span>
        <div class="trace-step-content">${escapeHtml(step.text)}</div>
      </div>`;
  }

  if (step.kind === "error") {
    return `
      <div class="trace-step error">
        <span class="actor-chip coordinator">⚠ 异常</span>
        <div class="trace-step-content">${escapeHtml(step.text)}</div>
      </div>`;
  }

  if (step.kind === "actor_text") {
    return `
      <div class="trace-step ${escapeHtml(actor)}">
        <span class="actor-chip ${escapeHtml(actor)}">${escapeHtml(label)}</span>
        <div class="trace-step-content">${escapeHtml(step.text)}</div>
      </div>`;
  }

  if (step.kind === "tool_call") {
    const argsStr = typeof step.args === "string" ? step.args : JSON.stringify(step.args ?? {}, null, 2);
    const durStr = step.duration_sec != null ? ` · ${step.duration_sec}s` : "";
    let statusBadge = "";
    if (step.status === "running") {
      statusBadge = `<span class="tool-status-pill running"><span class="mini-spinner"></span>执行中</span>`;
    } else if (step.status === "ok") {
      statusBadge = `<span class="tool-status-pill ok">✓ OK${escapeHtml(durStr)}</span>`;
    } else if (step.status === "fail") {
      statusBadge = `<span class="tool-status-pill fail">✕ FAIL${escapeHtml(durStr)}</span>`;
    } else if (step.status === "done") {
      statusBadge = `<span class="tool-status-pill ok">✓ 完成${escapeHtml(durStr)}</span>`;
    }

    const tcAttr = step.tool_call_id ? ` data-tool-call-id="${escapeHtml(step.tool_call_id)}"` : "";
    return `
      <div class="trace-step ${escapeHtml(actor)} ${step.status === "running" ? "is-running" : ""}"${tcAttr}>
        <span class="actor-chip ${escapeHtml(actor)}">${escapeHtml(label)}</span>
        <div class="trace-step-content">
          <div class="trace-tool-line">
            <span>🔧 调用工具</span>
            <span class="tool-name-tag">${escapeHtml(step.tool_name)}</span>
            ${statusBadge}
          </div>
          ${argsStr && argsStr !== "{}" ? `<div class="trace-payload">${escapeHtml(argsStr)}</div>` : ""}
          ${
            step.result_preview
              ? `<div class="trace-result-box"><span class="trace-result-label">返回</span>${escapeHtml(step.result_preview)}</div>`
              : ""
          }
        </div>
      </div>`;
  }

  if (step.kind === "tool_result") {
    const durStr = step.duration_sec != null ? ` · ${step.duration_sec}s` : "";
    const okTag =
      step.ok === true
        ? `<span class="tool-status-pill ok">✓ OK${escapeHtml(durStr)}</span>`
        : step.ok === false
        ? `<span class="tool-status-pill fail">✕ FAIL${escapeHtml(durStr)}</span>`
        : durStr
        ? `<span class="tool-status-pill ok">✓ 完成${escapeHtml(durStr)}</span>`
        : "";
    return `
      <div class="trace-step ${escapeHtml(actor)}">
        <span class="actor-chip ${escapeHtml(actor)}">${escapeHtml(label)}</span>
        <div class="trace-step-content">
          <div class="trace-tool-line">
            <span>📦 工具返回</span>
            <span class="tool-name-tag">${escapeHtml(step.tool_name)}</span>
            ${okTag}
          </div>
          ${step.preview ? `<div class="trace-payload">${escapeHtml(step.preview)}</div>` : ""}
        </div>
      </div>`;
  }

  return "";
}

function buildMediaDeckHtml(mediaList) {
  if (!mediaList || mediaList.length === 0) return "";

  // 去重（按 filename 保留最新）
  const uniqueMap = new Map();
  for (const m of mediaList) {
    uniqueMap.set(m.filename, m);
  }
  const allItems = Array.from(uniqueMap.values());

  // 如果本次产生了混剪拼接成片（concat_video_clips）或 GIF，则把多个临时 seg/cut 片段收进折叠条
  const hasMontage = allItems.some((m) => m.tool_name === "concat_video_clips");
  const primaryItems = hasMontage
    ? allItems.filter((m) => m.tool_name !== "cut_video_clip")
    : allItems;
  const tempItems = hasMontage
    ? allItems.filter((m) => m.tool_name === "cut_video_clip")
    : [];

  const primaryHtml = primaryItems
    .map((m) => {
      const isGif = m.media_type === "gif";
      const src = resolveUrl(m.url) + `?t=${encodeURIComponent(m.ts || Date.now())}`;
      const dl = resolveUrl(m.download_url || `/api/download/${encodeURIComponent(m.filename)}`);
      const metaParts = [];
      if (m.duration_sec != null) metaParts.push(`${m.duration_sec}s`);
      if (m.size_kb != null) metaParts.push(formatSizeKb(m.size_kb));

      return `
      <div class="media-card">
        <div class="media-card-header">
          <div class="media-card-info">
            <span class="media-type-badge ${isGif ? "gif" : ""}">${isGif ? "GIF" : "MP4"}</span>
            <span class="media-filename">${escapeHtml(m.filename)}</span>
            <span class="media-meta-text">${escapeHtml(metaParts.join(" · "))}</span>
          </div>
          <div class="media-card-actions">
            <button class="btn-secondary-sm" data-preview-file="${escapeHtml(m.filename)}" type="button">⤢ 放大</button>
            <a class="btn-secondary-sm" href="${escapeHtml(dl)}" download="${escapeHtml(m.filename)}">⬇ 一键下载</a>
          </div>
        </div>
        <div class="media-player-wrap">
          ${
            isGif
              ? `<img src="${escapeHtml(src)}" alt="${escapeHtml(m.filename)}" />`
              : `<video controls preload="metadata" src="${escapeHtml(src)}"></video>`
          }
        </div>
      </div>`;
    })
    .join("");

  const tempHtml =
    tempItems.length > 0
      ? `
      <details class="temp-clips-details">
        <summary>🎞️ 查看本次混剪生成的 ${tempItems.length} 个中间分镜片段</summary>
        <div class="temp-clips-grid">
          ${tempItems
            .map(
              (t) => `
              <div class="temp-clip-chip" data-preview-file="${escapeHtml(t.filename)}" title="点击预览 ${escapeHtml(t.filename)}">
                <span class="temp-clip-name">▶ ${escapeHtml(t.filename)}</span>
                <span class="media-meta-text">${t.duration_sec != null ? `${t.duration_sec}s` : ""}</span>
              </div>`
            )
            .join("")}
        </div>
      </details>`
      : "";

  return `<div class="media-deck">${primaryHtml}${tempHtml}</div>`;
}

function buildMessageElement(msg) {
  const row = document.createElement("div");
  row.className = `msg-row ${msg.role}`;
  row.dataset.msgId = msg.id;

  if (msg.role === "user") {
    row.innerHTML = `<div class="user-bubble">${escapeHtml(msg.content)}</div>`;
    return row;
  }

  const block = document.createElement("div");
  block.className = "assistant-block";

  // 1. 导演组实时协作折叠卡片
  const traceOpen = msg.traceOpen ?? msg.status === "streaming";
  const traceCard = document.createElement("div");
  traceCard.className = `trace-card ${msg.status === "streaming" ? "streaming" : ""} ${traceOpen ? "open" : ""}`;

  let statusIcon = `<span class="trace-check">✓</span>`;
  let statusTitle = `导演组协作完成 · 共 ${(msg.traces || []).length} 步记录`;
  if (msg.status === "streaming") {
    statusIcon = `<span class="trace-spinner"></span>`;
    statusTitle = msg.liveStatus || "导演组正在协同执行中...";
  } else if (msg.status === "error") {
    statusIcon = `<span class="trace-error-icon">✕</span>`;
    statusTitle = "执行过程中出现异常";
  }

  traceCard.innerHTML = `
    <div class="trace-header">
      <div class="trace-header-left">
        ${statusIcon}
        <span class="trace-title">${escapeHtml(statusTitle)}</span>
      </div>
      <div class="trace-header-right">
        <span class="trace-steps-count">${(msg.traces || []).length} 步</span>
        <span class="trace-timer">${formatElapsed(msg.elapsedSec || 0)}</span>
        <span class="trace-chevron">▼</span>
      </div>
    </div>
    <div class="trace-body">
      <div class="trace-steps-list">${(msg.traces || []).map(buildTraceStepHtml).join("")}</div>
      <div class="trace-live-stream ${msg.liveThinking?.text ? "" : "hidden"}">
        <div class="trace-live-header">
          <span class="actor-chip ${escapeHtml(msg.liveThinking?.actor || "coordinator")}">${escapeHtml(msg.liveThinking?.actor_label || "🎬 主导演")}</span>
          <span class="trace-live-tag">${msg.liveThinking?.kind === "reasoning" ? "🧠 实时深度思考" : "✍️ 实时生成中"}</span>
        </div>
        <div class="trace-live-text">${escapeHtml(msg.liveThinking?.text || "")}</div>
      </div>
    </div>
    ${
      msg.logFile
        ? `<div class="trace-footer">
            <span class="trace-log-path">📄 本地日志: <code>data/logs/${escapeHtml(msg.logFile)}</code></span>
            <button class="btn-copy-log" type="button">复制路径</button>
          </div>`
        : ""
    }
  `;

  traceCard.querySelector(".trace-header").addEventListener("click", () => {
    msg.traceOpen = !traceCard.classList.contains("open");
    traceCard.classList.toggle("open", msg.traceOpen);
  });

  const copyBtn = traceCard.querySelector(".btn-copy-log");
  if (copyBtn && msg.logFile) {
    copyBtn.addEventListener("click", async () => {
      const relPath = `data/logs/${msg.logFile}`;
      try {
        await navigator.clipboard.writeText(relPath);
        copyBtn.textContent = "✓ 已复制";
        setTimeout(() => {
          copyBtn.textContent = "复制路径";
        }, 1500);
      } catch {
        window.prompt("复制以下日志路径：", relPath);
      }
    });
  }

  block.appendChild(traceCard);

  // 2. 最终文本回答 / 实时打字机流式区（Markdown 渲染）
  const displayMd = msg.content || msg.liveDraft || "";
  const isDraftStreaming = !msg.content && Boolean(msg.liveDraft) && msg.status === "streaming";
  const mdDiv = document.createElement("div");
  mdDiv.className = `assistant-markdown ${isDraftStreaming ? "is-streaming" : ""} ${displayMd ? "" : "hidden"}`;
  if (displayMd) {
    mdDiv.innerHTML = renderMarkdown(displayMd);
  }
  block.appendChild(mdDiv);

  // 3. 聊天气泡内嵌视频 / GIF 交付区
  if (msg.media && msg.media.length > 0) {
    const wrap = document.createElement("div");
    wrap.innerHTML = buildMediaDeckHtml(msg.media);
    wrap.querySelectorAll("[data-preview-file]").forEach((el) => {
      el.addEventListener("click", () => {
        const fname = el.dataset.previewFile;
        const found = msg.media.find((m) => m.filename === fname);
        if (found) openMediaModal(found);
      });
    });
    block.appendChild(wrap.firstElementChild);
  }

  row.appendChild(block);
  return row;
}

function updateMessageElementInPlace(msg) {
  const existing = dom.chatContainer.querySelector(`[data-msg-id="${CSS.escape(msg.id)}"]`);
  const fresh = buildMessageElement(msg);
  if (existing) {
    existing.replaceWith(fresh);
  } else {
    dom.chatContainer.appendChild(fresh);
  }
  // 如果折叠面板打开且正在流式输出，自动把内部日志滚到底部
  if (msg.status === "streaming") {
    const traceBody = fresh.querySelector(".trace-body");
    if (traceBody) traceBody.scrollTop = traceBody.scrollHeight;
  }
  scrollToBottom(false);
}

// =========================================================
// 发送消息 + SSE 流式消费
// =========================================================
async function sendMessage() {
  const text = dom.promptInput.value.trim();
  if (!text || state.isStreaming) return;

  const session = getActiveSession();
  if (!session) return;

  // 首次发消息自动取前 18 字作为会话标题
  if (session.messages.length === 0) {
    session.title = text.length > 18 ? `${text.slice(0, 18)}…` : text;
  }

  const userMsg = {
    id: `u_${Date.now()}`,
    role: "user",
    content: text,
  };
  const aiMsg = {
    id: `a_${Date.now() + 1}`,
    role: "assistant",
    content: "",
    liveDraft: "",
    liveThinking: null,
    status: "streaming",
    liveStatus: "正在唤醒导演组...",
    traceOpen: true,
    elapsedSec: 0,
    traces: [],
    media: [],
  };

  session.messages.push(userMsg, aiMsg);
  dom.promptInput.value = "";
  autoResizeTextarea();

  state.isStreaming = true;
  state.abortController = new AbortController();
  syncComposerState();
  renderSessionList();
  renderChat();

  const startMs = Date.now();
  const timerId = setInterval(() => {
    aiMsg.elapsedSec = (Date.now() - startMs) / 1000;
    const timerEl = dom.chatContainer.querySelector(
      `[data-msg-id="${CSS.escape(aiMsg.id)}"] .trace-timer`
    );
    if (timerEl) timerEl.textContent = formatElapsed(aiMsg.elapsedSec);
  }, 500);

  try {
    const response = await fetch(resolveUrl("/api/chat/stream"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        message: text,
        thread_id: session.threadId,
        recursion_limit: 80,
      }),
      signal: state.abortController.signal,
    });

    if (!response.ok || !response.body) {
      throw new Error(`后端响应异常 (HTTP ${response.status})，请检查 api_server.py 是否已启动。`);
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      // SSE 规范以空行 (\n\n 或 \r\n\r\n) 分隔每帧事件
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || "";

      for (const frame of frames) {
        if (!frame.trim()) continue;
        const parsed = parseSseFrame(frame);
        if (!parsed) continue;
        handleSseEvent(aiMsg, parsed.event, parsed.data);
      }
    }

    if (aiMsg.status === "streaming") {
      aiMsg.status = "done";
      aiMsg.traceOpen = false;
    }
  } catch (err) {
    if (err.name === "AbortError") {
      aiMsg.status = "done";
      aiMsg.traces.push({ kind: "status", text: "用户手动中断了本次执行。" });
      if (!aiMsg.content) aiMsg.content = "已中断本次剪辑任务。";
    } else {
      aiMsg.status = "error";
      aiMsg.traces.push({ kind: "error", text: err.message || String(err) });
      if (!aiMsg.content) {
        aiMsg.content = `**请求失败**：${err.message || String(err)}\n\n请确认后端已在 \`D:\\agent_project_Role_Play\\code\` 下运行 \`uvicorn api_server:app --reload\`。`;
      }
    }
  } finally {
    clearInterval(timerId);
    aiMsg.elapsedSec = (Date.now() - startMs) / 1000;
    // 清理临时流式草稿与未结束的工具转圈态，避免持久化到 localStorage
    if (!aiMsg.content && aiMsg.liveDraft) {
      aiMsg.content = aiMsg.liveDraft;
    }
    aiMsg.liveDraft = "";
    aiMsg.liveThinking = null;
    for (const st of aiMsg.traces) {
      if (st.kind === "tool_call" && st.status === "running") {
        st.status = aiMsg.status === "error" ? "fail" : "done";
      }
    }
    state.isStreaming = false;
    state.abortController = null;
    syncComposerState();
    updateMessageElementInPlace(aiMsg);
    saveSessions();
    renderSessionList();
    // 任务结束后刷新右侧画廊和剪辑计划
    fetchOutputs();
    fetchPlans();
  }
}

function parseSseFrame(frame) {
  let eventName = "message";
  const dataLines = [];
  for (const line of frame.split(/\r?\n/)) {
    if (line.startsWith("event:")) {
      eventName = line.slice(6).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice(5).trim());
    }
  }
  if (dataLines.length === 0) return null;
  const rawData = dataLines.join("\n");
  try {
    return { event: eventName, data: JSON.parse(rawData) };
  } catch {
    return { event: eventName, data: { text: rawData } };
  }
}

let _draftRafId = null;

function setTraceHeaderStatus(msg) {
  const existing = dom.chatContainer.querySelector(`[data-msg-id="${CSS.escape(msg.id)}"]`);
  if (!existing) return;
  const traceTitle = existing.querySelector(".trace-title");
  const stepsCount = existing.querySelector(".trace-steps-count");
  if (traceTitle && msg.liveStatus) traceTitle.textContent = msg.liveStatus;
  if (stepsCount) stepsCount.textContent = `${msg.traces.length} 步`;
}

function updateLiveThinkingBox(msg) {
  const existing = dom.chatContainer.querySelector(`[data-msg-id="${CSS.escape(msg.id)}"]`);
  if (!existing) return;
  const liveBox = existing.querySelector(".trace-live-stream");
  const traceBody = existing.querySelector(".trace-body");
  if (!liveBox) return;

  if (!msg.liveThinking || !msg.liveThinking.text) {
    liveBox.classList.add("hidden");
    const txtEl = liveBox.querySelector(".trace-live-text");
    if (txtEl) txtEl.textContent = "";
    return;
  }

  liveBox.classList.remove("hidden");
  const chip = liveBox.querySelector(".actor-chip");
  const tag = liveBox.querySelector(".trace-live-tag");
  const txtEl = liveBox.querySelector(".trace-live-text");
  const actor = msg.liveThinking.actor || "coordinator";
  if (chip) {
    chip.className = `actor-chip ${actor}`;
    chip.textContent = msg.liveThinking.actor_label || ACTOR_LABELS[actor] || "🤖 智能体";
  }
  if (tag) {
    tag.textContent = msg.liveThinking.kind === "reasoning" ? "🧠 实时深度思考" : "✍️ 实时生成中";
  }
  if (txtEl) {
    txtEl.textContent = msg.liveThinking.text;
    txtEl.scrollTop = txtEl.scrollHeight;
  }
  if (traceBody) traceBody.scrollTop = traceBody.scrollHeight;
}

function scheduleLiveDraftRender(msg) {
  if (_draftRafId) return;
  _draftRafId = requestAnimationFrame(() => {
    _draftRafId = null;
    const existing = dom.chatContainer.querySelector(`[data-msg-id="${CSS.escape(msg.id)}"]`);
    if (!existing) return;
    const mdDiv = existing.querySelector(".assistant-markdown");
    if (!mdDiv) return;
    if (msg.content) return;
    if (!msg.liveDraft) {
      mdDiv.classList.add("hidden");
      mdDiv.classList.remove("is-streaming");
      mdDiv.innerHTML = "";
      return;
    }
    mdDiv.classList.remove("hidden");
    mdDiv.classList.add("is-streaming");
    mdDiv.innerHTML = renderMarkdown(msg.liveDraft);
    scrollToBottom(false);
  });
}

function clearLiveDraftImmediately(msg) {
  msg.liveDraft = "";
  const existing = dom.chatContainer.querySelector(`[data-msg-id="${CSS.escape(msg.id)}"]`);
  if (!existing) return;
  const mdDiv = existing.querySelector(".assistant-markdown");
  if (mdDiv && !msg.content) {
    mdDiv.classList.add("hidden");
    mdDiv.classList.remove("is-streaming");
    mdDiv.innerHTML = "";
  }
}

function appendTraceStepInPlace(msg, step) {
  const existing = dom.chatContainer.querySelector(`[data-msg-id="${CSS.escape(msg.id)}"]`);
  if (!existing) {
    updateMessageElementInPlace(msg);
    return;
  }
  const listEl = existing.querySelector(".trace-steps-list");
  const traceBody = existing.querySelector(".trace-body");
  if (!listEl) {
    updateMessageElementInPlace(msg);
    return;
  }
  setTraceHeaderStatus(msg);
  listEl.insertAdjacentHTML("beforeend", buildTraceStepHtml(step));
  if (traceBody) traceBody.scrollTop = traceBody.scrollHeight;
  scrollToBottom(false);
}

function updateRunningToolStepInPlace(msg, step) {
  const existing = dom.chatContainer.querySelector(`[data-msg-id="${CSS.escape(msg.id)}"]`);
  if (!existing || !step.tool_call_id) {
    updateMessageElementInPlace(msg);
    return;
  }
  const stepEl = existing.querySelector(
    `.trace-step[data-tool-call-id="${CSS.escape(step.tool_call_id)}"]`
  );
  if (!stepEl) {
    updateMessageElementInPlace(msg);
    return;
  }
  stepEl.outerHTML = buildTraceStepHtml(step);
  setTraceHeaderStatus(msg);
  const traceBody = existing.querySelector(".trace-body");
  if (traceBody) traceBody.scrollTop = traceBody.scrollHeight;
}

function handleSseEvent(aiMsg, eventName, data) {
  switch (eventName) {
    case "status": {
      if (data.log_file) aiMsg.logFile = data.log_file;
      aiMsg.liveStatus = data.message || "处理中...";
      const step = { kind: "status", text: aiMsg.liveStatus };
      aiMsg.traces.push(step);
      appendTraceStepInPlace(aiMsg, step);
      break;
    }

    case "token_delta": {
      const actor = data.actor || "coordinator";
      const actorLabel = data.actor_label || ACTOR_LABELS[actor] || "🤖 智能体";
      const kind = data.kind || "text";
      const delta = data.delta || "";
      if (!delta) break;

      if (actor === "coordinator" && kind === "text") {
        // 主导演正文：直接在主回复区打字机式流式输出
        if (aiMsg.liveThinking) {
          aiMsg.liveThinking = null;
          updateLiveThinkingBox(aiMsg);
        }
        aiMsg.liveStatus = `${actorLabel} 正在生成回复...`;
        setTraceHeaderStatus(aiMsg);
        aiMsg.liveDraft = (aiMsg.liveDraft || "") + delta;
        scheduleLiveDraftRender(aiMsg);
      } else {
        // 深度思考推理链 或 子智能体实时文本：在协作卡片内的实时区逐字滚动
        if (
          !aiMsg.liveThinking ||
          aiMsg.liveThinking.actor !== actor ||
          aiMsg.liveThinking.kind !== kind
        ) {
          aiMsg.liveThinking = { actor, actor_label: actorLabel, kind, text: "" };
        }
        aiMsg.liveThinking.text += delta;
        // 避免单轮超长思考拖慢渲染，仅展示最新 1600 字预览（完整内容仍保留在后端日志）
        if (aiMsg.liveThinking.text.length > 1600) {
          aiMsg.liveThinking.text = "…" + aiMsg.liveThinking.text.slice(-1500);
        }
        aiMsg.liveStatus =
          kind === "reasoning"
            ? `${actorLabel} 正在深度思考中...`
            : `${actorLabel} 正在整理分析...`;
        setTraceHeaderStatus(aiMsg);
        updateLiveThinkingBox(aiMsg);
      }
      break;
    }

    case "tool_preparing": {
      const label = data.actor_label || ACTOR_LABELS[data.actor] || "🤖 智能体";
      aiMsg.liveStatus = `${label} 正在准备调用 ${data.tool_name}...`;
      setTraceHeaderStatus(aiMsg);
      break;
    }

    case "actor_text": {
      // 该轮已落定为中间协作步骤：清空主区草稿与实时思考区
      if (data.actor === "coordinator") {
        clearLiveDraftImmediately(aiMsg);
      }
      aiMsg.liveThinking = null;
      updateLiveThinkingBox(aiMsg);

      aiMsg.liveStatus = `${data.actor_label || "智能体"} 正在推进下一步...`;
      const step = {
        kind: "actor_text",
        actor: data.actor,
        actor_label: data.actor_label,
        text: data.text,
      };
      aiMsg.traces.push(step);
      appendTraceStepInPlace(aiMsg, step);
      break;
    }

    case "tool_call": {
      if (data.actor === "coordinator") {
        clearLiveDraftImmediately(aiMsg);
      }
      aiMsg.liveThinking = null;
      updateLiveThinkingBox(aiMsg);

      const step = {
        kind: "tool_call",
        tool_call_id: data.tool_call_id || "",
        actor: data.actor,
        actor_label: data.actor_label,
        tool_name: data.tool_name,
        args: data.args,
        status: "running",
        duration_sec: null,
        result_preview: "",
      };
      aiMsg.traces.push(step);

      const runningCount = aiMsg.traces.filter(
        (s) => s.kind === "tool_call" && s.status === "running"
      ).length;
      aiMsg.liveStatus =
        runningCount > 1
          ? `${data.actor_label || "智能体"} 正在并行执行 ${runningCount} 个工具 (${data.tool_name})...`
          : `${data.actor_label || "智能体"} 正在执行 ${data.tool_name}...`;
      appendTraceStepInPlace(aiMsg, step);
      break;
    }

    case "tool_result": {
      // 按 tool_call_id 精准配对并就地把 ⏳ 执行中 翻成 ✓ OK (耗时)
      const matched = data.tool_call_id
        ? aiMsg.traces.find(
            (s) => s.kind === "tool_call" && s.tool_call_id === data.tool_call_id
          )
        : null;

      if (matched) {
        matched.status =
          data.ok === true ? "ok" : data.ok === false ? "fail" : "done";
        matched.duration_sec = data.duration_sec ?? null;
        matched.result_preview = data.preview || "";

        const remaining = aiMsg.traces.filter(
          (s) => s.kind === "tool_call" && s.status === "running"
        ).length;
        aiMsg.liveStatus =
          remaining > 0
            ? `还有 ${remaining} 个工具正在执行中...`
            : `${data.actor_label || "智能体"} 已收到 ${data.tool_name} 结果，继续分析中...`;
        updateRunningToolStepInPlace(aiMsg, matched);
      } else {
        const step = {
          kind: "tool_result",
          actor: data.actor,
          actor_label: data.actor_label,
          tool_name: data.tool_name,
          ok: data.ok,
          duration_sec: data.duration_sec ?? null,
          preview: data.preview,
        };
        aiMsg.traces.push(step);
        appendTraceStepInPlace(aiMsg, step);
      }
      break;
    }

    case "media_created":
      aiMsg.media.push({ ...data, ts: Date.now() });
      updateMessageElementInPlace(aiMsg);
      fetchOutputs();
      break;

    case "plan_updated":
      fetchPlans();
      break;

    case "final_answer":
      aiMsg.liveDraft = "";
      aiMsg.liveThinking = null;
      aiMsg.content = data.text || aiMsg.content;
      updateMessageElementInPlace(aiMsg);
      break;

    case "error":
      aiMsg.liveDraft = "";
      aiMsg.liveThinking = null;
      aiMsg.status = "error";
      aiMsg.traces.push({ kind: "error", text: data.message || "后端执行异常" });
      if (!aiMsg.content) aiMsg.content = `**执行报错**：${data.message || "未知错误"}`;
      updateMessageElementInPlace(aiMsg);
      break;

    case "done":
      if (data.log_file) aiMsg.logFile = data.log_file;
      aiMsg.liveDraft = "";
      aiMsg.liveThinking = null;
      if (aiMsg.status === "streaming") {
        aiMsg.status = "done";
        aiMsg.traceOpen = false; // 完成后自动折起思考面板，突出最终汇报与播放器
      }
      if (data.elapsed_sec != null) aiMsg.elapsedSec = data.elapsed_sec;
      updateMessageElementInPlace(aiMsg);
      break;

    default:
      break;
  }
}

function syncComposerState() {
  dom.btnSend.disabled = state.isStreaming;
  dom.btnStop.classList.toggle("hidden", !state.isStreaming);
  dom.promptInput.disabled = state.isStreaming;
}

// =========================================================
// 弹窗：媒体预览 & 剪辑计划检视
// =========================================================
function openMediaModal(item) {
  const isGif = item.media_type === "gif";
  const src = resolveUrl(item.url) + `?t=${Date.now()}`;
  const dl = resolveUrl(item.download_url || `/api/download/${encodeURIComponent(item.filename)}`);

  dom.mediaModalBadge.textContent = isGif ? "GIF" : "MP4";
  dom.mediaModalBadge.style.background = isGif ? "var(--cyan)" : "var(--amber)";
  dom.mediaModalTitle.textContent = item.filename;
  dom.mediaModalDownload.href = dl;
  dom.mediaModalDownload.setAttribute("download", item.filename);

  dom.mediaModalBody.innerHTML = isGif
    ? `<img src="${escapeHtml(src)}" alt="${escapeHtml(item.filename)}" />`
    : `<video controls autoplay src="${escapeHtml(src)}"></video>`;

  dom.mediaModal.classList.remove("hidden");
}

function closeMediaModal() {
  dom.mediaModal.classList.add("hidden");
  dom.mediaModalBody.innerHTML = ""; // 立即停止视频播放释放解码器
}

function openPlanModal(plan) {
  state.activePlanModalData = plan;
  state.activePlanView = "storyboard";
  dom.planModalTitle.textContent = plan.title || plan.filename;
  document.querySelectorAll("[data-plan-view]").forEach((b) => {
    b.classList.toggle("active", b.dataset.planView === "storyboard");
  });
  renderPlanModalBody();
  dom.planModal.classList.remove("hidden");
}

function renderPlanModalBody() {
  const plan = state.activePlanModalData;
  if (!plan) return;
  const content = plan.content;

  if (state.activePlanView === "raw" || typeof content !== "object" || content === null) {
    const formatted =
      typeof content === "string" ? content : JSON.stringify(content, null, 2);
    dom.planModalBody.innerHTML = `<pre class="raw-json-pre">${escapeHtml(formatted)}</pre>`;
    return;
  }

  const segments = content.segments || content.clips || [];
  const finalVideo = content.output?.final_video || content.final_output || "—";
  const expectedDur =
    content.assembly?.expected_duration_sec ?? content.expected_duration_sec ?? "—";
  const transitionText =
    typeof content.assembly?.transition === "string"
      ? content.assembly.transition
      : content.output?.transition
      ? `${content.output.transition.effect || "fade"} (${content.output.transition.duration_sec ?? 0}s)`
      : "—";

  const summaryHtml = `
    <div class="plan-summary-box">
      <div>影片：<strong>${escapeHtml(content.movie || content.movie_name || "—")}</strong></div>
      <div>目标成片：<strong>${escapeHtml(finalVideo)}</strong></div>
      <div>预计时长：<strong>${escapeHtml(String(expectedDur))}s</strong></div>
      <div>转场方式：<strong>${escapeHtml(transitionText)}</strong></div>
    </div>`;

  if (!Array.isArray(segments) || segments.length === 0) {
    dom.planModalBody.innerHTML =
      summaryHtml +
      `<pre class="raw-json-pre">${escapeHtml(JSON.stringify(content, null, 2))}</pre>`;
    return;
  }

  const cardsHtml = segments
    .map((seg, i) => {
      const idx = seg.index ?? i + 1;
      const start = seg.start_sec ?? "?";
      const end = seg.end_sec ?? "?";
      const dur = seg.duration ?? seg.duration_sec ?? (typeof start === "number" && typeof end === "number" ? (end - start).toFixed(1) : "?");
      return `
      <div class="segment-card">
        <div class="segment-top">
          <span class="segment-index">#${escapeHtml(String(idx))} · ${escapeHtml(seg.scene || seg.scene_title || seg.temp_file || "片段")}</span>
          <span class="segment-time">${escapeHtml(String(start))}s → ${escapeHtml(String(end))}s (${escapeHtml(String(dur))}s)</span>
        </div>
        ${seg.quote ? `<div class="segment-quote">「${escapeHtml(seg.quote)}」</div>` : ""}
        ${seg.boundary_check ? `<div class="segment-note">边界核查：${escapeHtml(seg.boundary_check)}</div>` : ""}
      </div>`;
    })
    .join("");

  dom.planModalBody.innerHTML = `${summaryHtml}<div class="storyboard-list">${cardsHtml}</div>`;
}

function closePlanModal() {
  dom.planModal.classList.add("hidden");
  state.activePlanModalData = null;
}

// =========================================================
// 交互绑定与初始化
// =========================================================
function autoResizeTextarea() {
  dom.promptInput.style.height = "auto";
  dom.promptInput.style.height = `${Math.min(dom.promptInput.scrollHeight, 160)}px`;
}

function bindEvents() {
  dom.btnNewSession.addEventListener("click", () => createNewSession(true));
  dom.btnToggleLeft.addEventListener("click", () => dom.sidebarLeft.classList.toggle("collapsed"));
  dom.btnToggleRight.addEventListener("click", () => dom.sidebarRight.classList.toggle("collapsed"));

  dom.btnRefreshMovies.addEventListener("click", fetchMovies);
  dom.btnRefreshInspector.addEventListener("click", () => {
    fetchOutputs();
    fetchPlans();
  });

  // 右侧 Tab 切换
  document.querySelectorAll(".inspector-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".inspector-tabs .tab-btn").forEach((b) =>
        b.classList.toggle("active", b.dataset.tab === target)
      );
      document.getElementById("paneOutputs").classList.toggle("active", target === "outputs");
      document.getElementById("panePlans").classList.toggle("active", target === "plans");
    });
  });

  // 画廊筛选
  dom.outputFilters.querySelectorAll(".filter-pill").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.outputFilter = btn.dataset.filter;
      dom.outputFilters.querySelectorAll(".filter-pill").forEach((b) =>
        b.classList.toggle("active", b.dataset.filter === state.outputFilter)
      );
      renderGallery();
    });
  });

  // 输入框与发送
  dom.promptInput.addEventListener("input", autoResizeTextarea);
  dom.promptInput.addEventListener("keydown", (ev) => {
    if (ev.key === "Enter" && !ev.shiftKey && !ev.isComposing) {
      ev.preventDefault();
      sendMessage();
    }
  });
  dom.btnSend.addEventListener("click", sendMessage);
  dom.btnStop.addEventListener("click", () => state.abortController?.abort());

  // 弹窗关闭与切换
  dom.btnCloseMediaModal.addEventListener("click", closeMediaModal);
  dom.mediaModal.addEventListener("click", (ev) => {
    if (ev.target === dom.mediaModal) closeMediaModal();
  });

  dom.btnClosePlanModal.addEventListener("click", closePlanModal);
  dom.planModal.addEventListener("click", (ev) => {
    if (ev.target === dom.planModal) closePlanModal();
  });

  document.querySelectorAll("[data-plan-view]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.activePlanView = btn.dataset.planView;
      document.querySelectorAll("[data-plan-view]").forEach((b) =>
        b.classList.toggle("active", b.dataset.planView === state.activePlanView)
      );
      renderPlanModalBody();
    });
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      closeMediaModal();
      closePlanModal();
    }
  });
}

async function init() {
  loadSessions();
  bindEvents();
  renderSessionList();
  renderChat();
  await refreshAllWorkspaceData();
}

init();
