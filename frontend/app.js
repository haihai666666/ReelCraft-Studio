import { applyPreferences, changePreference, preferences, t } from "./preferences.js?v=5";
import { inspirationPrompt, renderInspiration } from "./inspiration.js?v=5";
import { escapeHtml as esc, renderMarkdown } from "./markdown.js";
import { icon, initIcons } from "./icons.js?v=5";
import {
  button, createPlayer, download, jsonRequest, mediaDetails, mediaKey, mediaThumb,
  observeThumbnails, outputRows, planInfo, planRows, planView,
} from "./workspace.js?v=5";
import { actorName, applyRunStatus, liveStatusText, reduceRun, streamChat, toolLabel } from "./run-stream.js?v=5";

const $ = id => document.getElementById(id);
const SESSION_KEY = "reelcraft_studio_sessions_v1";
const ACTIVE_KEY = "reelcraft_active_session_v1";
const PANEL_LABELS = { outputs: "成品", plans: "分镜", library: "电影库" };
const starters = [
  ["chat", "跨片对白", "从本地电影库剪一段一分钟左右的搞笑对话，让不同电影里的人物轮流接话。"],
  ["cut", "剪名场面", "帮我剪出《夏洛特烦恼》里王老师发火的一个名场面，保留完整对白。"],
  ["clip", "制作动图", "把《夏洛特烦恼》里「马什么梅」那段最精彩的 6 秒剪成 GIF。"],
  ["plan", "只写剧本", "用本地电影台词写一段从互相质问到意外和解的跨电影对白剧本。"],
];

const englishStarters = [
  "Cut a roughly one-minute comedy conversation from the local film library, taking each speaker's lines from a different movie.",
  "Cut a scene from 《夏洛特烦恼》 (Goodbye Mr. Loser) where Teacher Wang loses his temper. Preserve the full lines.",
  "Make a six-second GIF of the funniest part of the “Ma what Mei?” exchange in 《夏洛特烦恼》 (Goodbye Mr. Loser).",
  "Write a cross-film dialogue script using the local film library. Start with a confrontation and end with an unexpected reconciliation."
];

function readLocal(key, fallback) {
  try { return JSON.parse(localStorage.getItem(key)) ?? fallback; }
  catch { return fallback; }
}

const activeSaved = readLocal(ACTIVE_KEY, null);
const storedSessions = readLocal(SESSION_KEY, []);
const sessions = Array.isArray(storedSessions) ? storedSessions.filter(session => Array.isArray(session?.messages)) : [];
for (const session of sessions) {
  session.title ||= "新建剪辑";
  session.draft ||= { text: "", movies: [], mode: "auto", reference: null };
  for (const message of session.messages) {
    if (message.role === "assistant") {
      message.plans ||= [];
      message.media ||= [];
      message.traces ||= [];
      if (["streaming", "cancelling"].includes(message.status)) {
        message.status = "interrupted";
        message.content ||= message.liveDraft || "";
        message.liveDraft = "";
      }
    }
  }
}

const state = {
  sessions, active: null, job: null, movies: [], outputs: [], plans: [], durations: new Map(),
  errors: {}, pending: {}, panel: { open: false, tab: "outputs", raw: false, expanded: false },
  libraryFilter: "", outputFilter: "", outputType: "all", sidebarOpen: true,
  sidebarOverlay: false, following: true, atQuery: null, movieTrigger: null,
  panelTrigger: null, playback: null, noticeTimer: null,
};

const desktop = matchMedia("(min-width: 721px)");
const panelOverlay = matchMedia("(max-width: 1130px)");
const compactWorkspace = matchMedia("(max-width: 1450px)");
const scrollPositions = new Map();
const views = new Map();
let saveTimer;

function save() {
  try {
    localStorage.setItem(SESSION_KEY, JSON.stringify(state.sessions.filter(item => item.messages.length || item.draft.text || item.draft.movies.length || item.draft.reference)));
    localStorage.setItem(ACTIVE_KEY, JSON.stringify(state.active?.id));
  } catch {
    // The current session remains available in memory if storage is full.
  }
}
function saveSoon() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(save, 250);
}
function newSession() {
  const blank = state.sessions.find(item => !item.messages.length && !item.draft.text && !item.draft.movies.length && !item.draft.reference);
  if (blank) return blank;
  const id = `studio_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 10)}`;
  const session = {
    id, threadId: id, title: "新建剪辑",
    createdAt: new Date().toLocaleTimeString("zh-CN", { hour: "2-digit", minute: "2-digit" }),
    messages: [], draft: { text: "", movies: [], mode: "auto", reference: null },
  };
  state.sessions.unshift(session);
  return session;
}

function toast(message) {
  $("notice").textContent = message;
  $("notice").hidden = false;
  clearTimeout(state.noticeTimer);
  state.noticeTimer = setTimeout(() => { $("notice").hidden = true; }, 4500);
}

const player = createPlayer((item, duration) => {
  state.durations.set(mediaKey(item), duration);
  if (state.playback?.item.filename === item.filename && state.panel.open) {
    const details = $("panelMediaDetails");
    if (details) details.textContent = mediaDetails(item, duration);
  }
});

function selectSession(session) {
  if (!session) return;
  if (state.active) scrollPositions.set(state.active.id, $("viewport").scrollTop);
  if (state.active !== session && state.playback?.surface === "inline") {
    player.pause();
    state.playback = null;
  }
  state.active = session;
  closePicker(false);
  state.sidebarOverlay = false;
  state.panel.plan = session.selectedPlan || null;
  state.panel.raw = false;
  if (state.panel.open && state.panel.tab !== "library") closePanel(false);
  $("prompt").value = session.draft.text;
  $("mode").value = session.draft.mode || "auto";
  renderSessionList();
  renderThread();
  renderComposer();
  syncLayout();
  if (scrollPositions.has(session.id)) $("viewport").scrollTop = scrollPositions.get(session.id);
  else goLatest();
  syncFollowing();
  saveSoon();
}

function renderSessionList() {
  const query = $("sessionSearch").value.trim().toLocaleLowerCase();
  const items = state.sessions.filter(item => item.messages.length && (!query ||
    [item.title, ...item.messages.map(message => message.content)].some(text => String(text || "").toLocaleLowerCase().includes(query))));
  $("sessionList").innerHTML = items.length ? items.map(item => {
    const current = item === state.active;
    return `<div class="session-row ${current ? "is-current" : ""}">
      <button class="session-title" type="button" data-action="select-session" data-value="${esc(item.id)}"
        title="${esc(item.title)}" ${current ? 'aria-current="true"' : ""}>
        <span class="ellipsis">${esc(item.title)}</span>${state.job?.session === item ? `<span class="spin" role="img" aria-label="${t("任务处理中")}">${icon("spinner", 14)}</span>` : `<small>${esc(item.createdAt || "")}</small>`}
      </button></div>`;
  }).join("") : `<p class="empty">${query ? t("没有匹配的会话。") : t("发送首条需求后，会话会出现在这里。")}</p>`;
  $("threadTitle").textContent = state.active.messages.length ? state.active.title : t("新建剪辑");
  $("sessionOptions").hidden = !state.active.messages.length;
  document.querySelector('[data-action="new"]').classList.toggle("is-current", !state.active.messages.length);
}

function syncLayout() {
  const { panel } = state;
  $("studio").classList.toggle("sidebar-closed", !state.sidebarOpen);
  $("studio").classList.toggle("sidebar-overlay", state.sidebarOverlay);
  $("studio").classList.toggle("panel-open", panel.open);
  $("studio").classList.toggle("panel-expanded", panel.open && panel.expanded);
  $("inspector").hidden = !panel.open;
  const panelModal = panel.open && panelOverlay.matches && !panel.expanded;
  const sidebarModal = state.sidebarOverlay && compactWorkspace.matches;
  $("scrim").hidden = !panelModal && !sidebarModal;
  $("stage").inert = panelModal || sidebarModal;
  $("sidebar").inert = panelModal && !sidebarModal;
  $("inspector").inert = sidebarModal;
  const currentlyVisible = sidebarModal || (desktop.matches && state.sidebarOpen && !(panel.open && compactWorkspace.matches));
  for (const el of document.querySelectorAll('[data-action="sessions"]')) {
    el.setAttribute("aria-expanded", String(currentlyVisible));
  }
  document.querySelector('[data-action="panel"]').setAttribute("aria-expanded", String(panel.open));
  const expand = document.querySelector('[data-action="expand-panel"]');
  const expandLabel = t(panel.expanded ? "还原检视面板宽度" : "扩大检视面板");
  expand.setAttribute("aria-pressed", String(panel.expanded));
  expand.setAttribute("aria-label", expandLabel);
  expand.title = expandLabel;
  for (const el of $("studio").querySelectorAll(".rail button")) {
    const selected = panel.open ? el.dataset.action === panel.tab : el.dataset.action === "sessions";
    if (selected) el.setAttribute("aria-current", "page");
    else el.removeAttribute("aria-current");
  }
}

function toggleSidebar() {
  if (!desktop.matches || (state.panel.open && compactWorkspace.matches)) {
    state.sidebarOverlay = !state.sidebarOverlay;
    syncLayout();
    if (state.sidebarOverlay) document.querySelector('[data-action="new"]').focus();
  } else {
    state.sidebarOpen = !state.sidebarOpen;
    syncLayout();
  }
}

function openPanel(tab, trigger = null) {
  if (!state.panel.open || trigger?.closest(".rail")) state.panelTrigger = trigger;
  if (state.panel.tab !== tab) {
    player.pause();
    $("panelScroll").scrollTop = 0;
  }
  state.sidebarOverlay = false;
  state.panel.tab = tab;
  state.panel.open = true;
  closePicker(false);
  syncLayout();
  renderPanel();
  if (panelOverlay.matches && (!$("inspector").contains(document.activeElement))) {
    $("panelTabs").querySelector('[aria-selected="true"]')?.focus();
  }
}

function closePanel(restoreFocus = true) {
  if (state.playback?.surface === "panel") player.pause();
  state.panel.expanded = false;
  state.panel.open = false;
  syncLayout();
  if (restoreFocus) {
    const trigger = state.panelTrigger;
    if (trigger?.isConnected && !trigger.closest("[hidden]") && trigger.getClientRects().length) trigger.focus();
    else document.querySelector('[data-action="panel"]').focus();
  }
  state.panelTrigger = null;
}

function renderPanel({ retainPlayback = false } = {}) {
  const tab = state.panel.tab;
  const tablist = $("panelTabs");
  if (tablist.dataset.current !== tab) {
    const hadFocus = tablist.contains(document.activeElement);
    tablist.dataset.current = tab;
    tablist.innerHTML = Object.entries(PANEL_LABELS).map(([key, label]) => `<button type="button" class="tab" id="tab-${key}" role="tab" data-action="panel-tab" data-value="${key}" aria-controls="panelScroll" aria-selected="${tab === key}" tabindex="${tab === key ? 0 : -1}">${t(label)}</button>`).join("");
    $("panelScroll").setAttribute("aria-labelledby", "tab-" + tab);
    if (hadFocus) $("tab-" + tab).focus();
  }
  const media = state.panel.media;
  const hasPlayer = tab === "outputs" && media;
  $("panelPlayer").hidden = !hasPlayer;
  $("panelFooter").hidden = true;
  if (hasPlayer && state.panel.open && !retainPlayback && !($("previewDialog").open && state.playback?.surface === "fullscreen")) {
    placePanelPlayer(false);
  }
  if (tab === "plans") renderPlansPanel();
  if (tab === "outputs") renderOutputsPanel();
  if (tab === "library") renderLibraryPanel();
  observeThumbnails($("panelContent"));
}

function placePanelPlayer(autoplay) {
  if (!state.panel.media) return;
  state.playback = { surface: "panel", item: state.panel.media };
  player.show(state.panel.media, $("panelPlayer"), autoplay);
}

function renderPlansPanel() {
  const content = $("panelContent");
  const previousPlan = content.dataset.plan;
  const plan = state.plans.find(item => item.filename === state.panel.plan);
  if (!plan) {
    content.dataset.plan = "";
    const message = state.errors.plans || (state.pending.plans && !state.plans.length ? t("正在读取剪辑计划…") :
      state.panel.plan ? t("该计划尚未出现在列表中，可以刷新后再试。") : "");
    content.innerHTML = `<div class="panel-list-heading">${t("已保存的剪辑计划")}</div>${message ? `<p class="empty">${esc(message)}</p>` : ""}${planRows(state.plans)}`;
    return;
  }
  const openClips = previousPlan === plan.filename && !state.panel.raw
    ? [...content.querySelectorAll(".clip-row")].map(row => row.open) : [];
  content.dataset.plan = plan.filename;
  content.innerHTML = button("all-plans", t("全部计划"), "back", "", "quiet-button") + planView(plan, state.panel.raw);
  content.querySelectorAll(".clip-row").forEach((row, index) => { row.open = Boolean(openClips[index]); });
  $("panelFooter").hidden = false;
  const isJSON = plan.content && typeof plan.content === "object";
  const output = planInfo(plan).output;
  const knownOutput = output && state.outputs.some(item => item.filename === output);
  $("panelFooter").innerHTML =
    `${isJSON ? button("raw-plan", state.panel.raw ? t("分镜视图") : t("原始 JSON"), "plan", "", "quiet-button") : ""}
    <div class="actions">${knownOutput ? button("open-output", t("查看成片"), "video", output) : ""}
    ${button("quote-plan", t("引用到对话"), "chat")}${button("render-plan", t("按此计划出片"), "play", "", "action-button primary")}</div>`;
}

function outputTitle(item) {
  const plan = state.plans.find(entry => entry.filename === item.plan_filename) ||
    state.plans.find(entry => planInfo(entry).output === item.filename);
  return plan ? planInfo(plan).title || item.filename : item.filename;
}

function renderOutputsPanel() {
  const media = state.panel.media;
  $("panelContent").dataset.plan = "";
  $("panelContent").innerHTML = `${media ? `<div class="panel-title"><div><h2>${esc(outputTitle(media))}</h2>
    <p class="small">${esc(media.filename)}</p></div><div class="actions">
    ${download(media)}${button("fullscreen", t("放大"), "expand", "", "icon-button icon-only")}</div></div>
    <p class="panel-meta" id="panelMediaDetails">${esc(mediaDetails(media, state.durations.get(mediaKey(media)) ?? media.duration_sec))}</p>` : ""}
    <div class="panel-list-heading">${t("本地成品库")}</div>
    <div class="panel-filters">
      <input class="field" id="outputSearch" type="search" aria-label="${t("搜索成品")}" placeholder="${t("搜索成品")}" value="${esc(state.outputFilter)}">
      <select class="field" id="outputType" aria-label="${t("成品类型")}">
        <option value="all">${t("全部")}</option><option value="video">${t("视频")}</option><option value="gif">GIF</option>
      </select>
    </div><div id="outputRows"></div>`;
  $("outputType").value = state.outputType;
  updateOutputRows();
}

function updateOutputRows() {
  const node = $("outputRows");
  if (!node) return;
  const query = state.outputFilter.trim().toLocaleLowerCase();
  const matching = state.outputs.filter(item => (state.outputType === "all" || item.media_type === state.outputType) &&
    (item.filename + " " + outputTitle(item)).toLocaleLowerCase().includes(query));
  const status = state.errors.outputs || (state.pending.outputs && !state.outputs.length ? t("正在读取成品…") : "");
  node.innerHTML = (status ? `<p class="empty">${esc(status)}</p>` : "") +
    outputRows(matching, state.panel.media?.filename, outputTitle, state.durations);
  observeThumbnails(node);
}

function renderLibraryPanel() {
  $("panelContent").dataset.plan = "";
  $("panelContent").innerHTML = `<div class="panel-filters"><input class="field" type="search" id="librarySearch"
    aria-label="${t("搜索本地电影")}" placeholder="${t("搜索本地电影")}" value="${esc(state.libraryFilter)}"></div><div id="libraryRows"></div>`;
  updateLibraryRows();
}

function updateLibraryRows() {
  const node = $("libraryRows");
  if (!node) return;
  const query = state.libraryFilter.trim().toLocaleLowerCase();
  const matching = state.movies.filter(movie => movie.movie_name.toLocaleLowerCase().includes(query));
  node.innerHTML = matching.map(movie => `<div class="asset-row">
    <button type="button" class="resource-main" data-action="cite-movie" data-value="${esc(movie.movie_name)}" ${movie.has_video ? "" : "disabled"}>
      <span class="file-icon">${icon("video", 20)}</span><span class="file-label">${esc(movie.movie_name)}
      <span class="small">${movie.has_video ? t("视频就绪") : t("缺少视频")}　·　${movie.has_transcript ? esc(t("{0} 条台词", movie.dialogue_count)) : t("无台词文件")}</span></span>
    </button></div>`).join("") || `<p class="empty">${esc(state.errors.movies || (state.pending.movies ? t("正在读取片库…") : t("没有匹配的影片。")))}</p>`;
}

async function refresh(kind) {
  if (state.pending[kind]) {
    state.pending[kind].again = true;
    return state.pending[kind].task;
  }
  const pending = { again: false };
  state.pending[kind] = pending;
  pending.task = (async () => {
    do {
      pending.again = false;
      try {
        const payload = await jsonRequest("/api/" + kind);
        state[kind] = Array.isArray(payload[kind]) ? payload[kind] : [];
        delete state.errors[kind];
      } catch (error) {
        state.errors[kind] = error.message;
      }
    } while (pending.again);
    delete state.pending[kind];
    if (kind === "outputs" && state.panel.open && state.panel.tab === "outputs") updateOutputRows();
    if (kind === "plans") {
      if (state.panel.open && state.panel.tab === "plans") renderPlansPanel();
      if (state.panel.open && state.panel.tab === "outputs") updateOutputRows();
      for (const view of views.values()) updateDeliveries(view);
    }
    if (kind === "movies") {
      updateLibraryRows();
      if (!$("picker").hidden) renderMovieChoices();
    }
  })();
  return pending.task;
}

function connectionLabel(label) {
  $("connectionText").dataset.statusLabel = label;
  $("connectionText").textContent = t(label);
}

async function connect() {
  try {
    await jsonRequest("/api/health");
    $("connectionDot").className = "connection-dot online";
    connectionLabel("已连接本地工作台");
    await Promise.all([refresh("movies"), refresh("plans"), refresh("outputs")]);
  } catch {
    $("connectionDot").className = "connection-dot offline";
    connectionLabel("本地服务未连接 · 点击重试");
  }
}

function renderComposer() {
  const { draft, messages } = state.active;
  const blank = messages.length === 0;
  $("studio").classList.toggle("is-empty", blank);
  $("viewport").hidden = blank;
  $("inspiration").hidden = $("welcome").hidden = $("shortcuts").hidden = !blank;
  $("prompt").placeholder = blank ? t("描述你想剪的画面，或输入 @ 选择影片…") : t("继续提出修改意见…");
  $("movieScope").querySelector("span").textContent = draft.movies.length ? t("已选 {0} 部", draft.movies.length) : t("全部影片");
  $("references").hidden = !draft.movies.length && !draft.reference;
  $("references").innerHTML = [
    ...draft.movies.map(name => chip(name, "remove-movie", name)),
    ...(draft.reference ? [chip(draft.reference.label, "clear-reference")] : []),
  ].join("");
  const ownRun = state.job?.session === state.active;
  $("stop").hidden = !ownRun;
  $("send").hidden = ownRun;
  $("send").disabled = Boolean(state.job) || (!$("prompt").value.trim() && !draft.reference);
  if (ownRun) {
    $("stop").disabled = state.job.stopRequested;
    $("stop").title = state.job.stopRequested ? t("正在取消任务") : t("停止任务");
    $("stop").setAttribute("aria-label", $("stop").title);
  }
  resizePrompt();
}

function chip(text, action, value = "") {
  return `<span class="chip"><span>${esc(text)}</span><button type="button" data-action="${action}" data-value="${esc(value)}" aria-label="${esc(t("移除 {0}", text))}">${icon("close", 12)}</button></span>`;
}

function resizePrompt() {
  $("prompt").style.height = "auto";
  const maxHeight = parseFloat(getComputedStyle($("prompt")).maxHeight) || 175;
  $("prompt").style.height = Math.min(maxHeight, $("prompt").scrollHeight) + "px";
}

function setDraft(text) {
  $("prompt").value = text;
  state.active.draft.text = text;
  renderComposer();
  saveSoon();
}

function openPicker(trigger, query = "") {
  state.movieTrigger = trigger;
  $("picker").hidden = false;
  $("movieSearch").value = query;
  for (const id of ["addMovie", "movieScope"]) $(id).setAttribute("aria-expanded", "true");
  renderMovieChoices();
  if (trigger !== $("prompt")) $("movieSearch").focus();
  if (!state.movies.length) void refresh("movies");
}

function closePicker(restoreFocus = false) {
  if ($("picker").hidden) return;
  $("picker").hidden = true;
  for (const id of ["addMovie", "movieScope"]) $(id).setAttribute("aria-expanded", "false");
  state.atQuery = null;
  if (restoreFocus) state.movieTrigger?.focus();
  state.movieTrigger = null;
}

function renderMovieChoices() {
  const query = $("movieSearch").value.trim().toLocaleLowerCase();
  const matching = state.movies.filter(movie => movie.movie_name.toLocaleLowerCase().includes(query));
  $("movieChoices").innerHTML = matching.map(movie =>
    `<button type="button" class="movie-option" data-action="movie-choice" data-value="${esc(movie.movie_name)}"
      aria-pressed="${state.active.draft.movies.includes(movie.movie_name)}" ${movie.has_video ? "" : "disabled"}>
      ${icon("video")}<span>${esc(movie.movie_name)}</span><small>${movie.has_video ?
        (state.active.draft.movies.includes(movie.movie_name) ? icon("check", 14) : "") : t("缺少视频")}</small></button>`).join("") ||
    `<p class="empty">${esc(state.errors.movies || (state.pending.movies ? t("正在读取片库…") : t("没有匹配的影片。")))}</p>`;
}

function toggleMovie(name, fromPicker = false) {
  const draft = state.active.draft;
  if (draft.movies.includes(name)) draft.movies = draft.movies.filter(movie => movie !== name);
  else draft.movies.push(name);
  if (fromPicker && state.atQuery) {
    const { start, end } = state.atQuery;
    setDraft($("prompt").value.slice(0, start) + $("prompt").value.slice(end));
    closePicker(true);
    $("prompt").setSelectionRange(start, start);
  } else if (!$("picker").hidden) {
    renderMovieChoices();
    if (fromPicker) [...$("movieChoices").querySelectorAll("button")].find(el => el.dataset.value === name)?.focus();
  }
  saveSoon();
  renderComposer();
}

function usePlan(mode, clipIndex) {
  const item = state.plans.find(plan => plan.filename === state.panel.plan);
  if (!item) return;
  const clip = planInfo(item).clips?.[clipIndex];
  const order = clip ? clip.index ?? clip.seq ?? clipIndex + 1 : null;
  const text = clip ? clip.quote || clip.line || clip.text || "" : "";
  const reference = {
    label: `${item.filename}${order ? " · " + t("分镜 {0}", order) : ""}`,
    filename: item.filename,
    order,
    excerpt: text,
  };
  state.active.draft.reference = reference;
  if (mode) {
    state.active.draft.mode = mode;
    $("mode").value = mode;
    if (!$("prompt").value.trim()) setDraft(t("请按这份计划生成成片。"));
  }
  if (panelOverlay.matches || state.panel.expanded) closePanel(false);
  renderComposer();
  $("prompt").focus();
  saveSoon();
}

function elapsed(seconds) {
  const total = Math.max(0, Math.floor(seconds || 0));
  return total < 60 ? t("{0} 秒", total) : t("{0} 分 {1} 秒", Math.floor(total / 60), total % 60);
}

function goLatest() {
  state.following = true;
  $("viewport").scrollTop = $("viewport").scrollHeight;
  $("latest").hidden = true;
}

function syncFollowing() {
  const viewport = $("viewport");
  state.following = viewport.scrollHeight - viewport.clientHeight - viewport.scrollTop <= 24;
  $("latest").hidden = viewport.hidden || state.following;
}

function renderThread() {
  views.clear();
  $("thread").replaceChildren();
  for (const message of state.active.messages) appendMessage(message);
}

function updateUserContext(article, message) {
  const node = article.querySelector(".user-context");
  const reference = message.reference;
  const label = Array.isArray(message.movies)
    ? [
      message.movies.join("、"),
      reference && [reference.filename, reference.order && t("分镜 {0}", reference.order)].filter(Boolean).join(" · "),
      message.mode === "script" ? t("只写剧本") : message.mode === "render" ? t("生成成片") : "",
    ].filter(Boolean).join(" · ")
    : message.contextLabel || "";
  node.textContent = label;
  node.hidden = !label;
}

function appendMessage(message) {
  const article = document.createElement("article");
  article.className = "turn " + (message.role === "user" ? "user" : "assistant");
  if (message.role === "user") {
    const display = message.displayContent ?? message.content;
    article.innerHTML = `<div class="user-message"><span>${esc(display)}</span><span class="small user-context"></span></div>`;
    updateUserContext(article, message);
  } else {
    article.innerHTML = `<section class="activity" aria-label="${t("执行过程")}">
      <div class="activity-head"><button type="button" data-action="activity" aria-expanded="false" aria-controls="events-${esc(message.id)}">
        <span></span>${icon("next", 14)}</button><span class="activity-line"></span></div>
      <div class="current-step"></div>
      <div class="events" id="events-${esc(message.id)}" hidden></div>
      </section><div class="run-feedback" hidden></div><div class="reply" hidden></div><div class="deliveries" hidden></div>
      <div class="reply-actions"></div>`;
    const view = { message, article, content: null, steps: "", media: "", footer: "", feedback: "" };
    views.set(message.id, view);
    updateTurn(view);
  }
  $("thread").append(article);
  observeThumbnails(article);
}

function eventHTML(step, index) {
  const failure = step.kind === "error" || step.status === "fail";
  const running = step.status === "running";
  const iconName = running ? "spinner" : failure ? "alert" :
    step.status === "unconfirmed" ? "stop" : step.kind === "tool_call" ? "check" : "chat";
  const title = step.kind === "tool_call" || step.kind === "tool_result" ? toolLabel(step.tool_name, step.args) :
    step.kind === "actor_text" ? t("协作说明") : step.kind === "error" ? t("执行异常") : step.text || t("接收任务");
  const line = `<span class="event-line"><span class="${running ? "spin" : ""}">${icon(iconName, 14)}</span>
    <span class="role">${esc(actorName(step.actor))}</span><span>${esc(title)}</span>
    ${step.duration_sec != null ? `<span class="when">${esc(t("{0} 秒", step.duration_sec))}</span>` : ""}
    ${failure ? `<span class="when">${t("失败")}</span>` : step.status === "unconfirmed" ? `<span class="when">${t("未确认完成")}</span>` : ""}</span>`;
  const args = step.args && (typeof step.args === "string" ? step.args : JSON.stringify(step.args, null, 2));
  const details = [step.tool_name, args, step.result_preview || step.preview, step.kind === "actor_text" || failure ? step.text : ""].filter(Boolean);
  return details.length ? `<details class="event ${failure ? "error" : ""}" data-step="${index}">
    <summary>${line}</summary><div class="data"><pre>${esc(details.join("\n\n"))}</pre></div></details>` :
    `<div class="event">${line}</div>`;
}

function updateTurn(view) {
  const { message, article } = view;
  const activity = article.querySelector(".activity");
  const activityButton = activity.querySelector("button");
  const running = message.status === "streaming";
  const cancelling = message.status === "cancelling";
  const summary = cancelling ? t("正在取消") : running ? t("已用时") :
    message.status === "cancelled" ? t("已取消 · 用时") :
    message.status === "error" ? t("执行结束 · 用时") : message.status === "interrupted" ? t("连接中断 · 用时") : t("用时");
  activityButton.querySelector("span").textContent = summary + " " + elapsed(message.elapsedSec);
  activityButton.setAttribute("aria-expanded", String(Boolean(message.traceOpen)));
  const events = activity.querySelector(".events");
  events.hidden = !message.traceOpen;
  if (message.traceOpen) {
    const steps = message.traces.map(eventHTML).join("");
    if (view.steps !== steps) {
      const opened = new Set([...events.querySelectorAll("details[open]")].map(el => el.dataset.step));
      const focusedStep = events.contains(document.activeElement) && document.activeElement.closest("[data-step]")?.dataset.step;
      events.innerHTML = steps || `<p class="empty">${t("还没有执行记录。")}</p>`;
      for (const detail of events.querySelectorAll("details")) {
        detail.open = opened.has(detail.dataset.step);
        if (detail.dataset.step === focusedStep) detail.querySelector("summary")?.focus({ preventScroll: true });
      }
      view.steps = steps;
    }
  }
  const current = activity.querySelector(".current-step");
  const live = cancelling ? t(message.cancelLabel || "正在终止媒体进程并清理本轮任务") : liveStatusText(message.liveStatus);
  current.hidden = !running && !cancelling;
  if (!current.hidden) {
    if (!current.firstElementChild) current.innerHTML = `<span class="spin">${icon("spinner", 14)}</span><span></span>`;
    const label = current.lastElementChild;
    if (label.textContent !== live) label.textContent = live;
  }
  activity.setAttribute("aria-label", t("执行过程"));
  const reply = article.querySelector(".reply");
  const text = message.content || (running ? message.liveDraft : "") || "";
  if (view.content !== text) {
    reply.innerHTML = renderMarkdown(text);
    reply.hidden = !text;
    view.content = text;
  }
  const feedback = article.querySelector(".run-feedback");
  const feedbackText = {
    cancelled: t("已取消本轮任务。已完成的文件仍可查看。"),
    error: t(message.error || "本轮执行失败。"),
    interrupted: t(message.error || "连接已中断，任务退出状态暂未确认。"),
  }[message.status] || t(message.cancelError || "");
  if (view.feedback !== feedbackText) {
    feedback.hidden = !feedbackText;
    feedback.classList.toggle("error", message.status === "error" || Boolean(message.cancelError));
    feedback.innerHTML = feedbackText ? `${icon("alert", 15)}<span>${esc(feedbackText)}</span>
      ${["error", "interrupted", "cancelled"].includes(message.status) ? button("restore-prompt", t("带回草稿"), "edit") : ""}` : "";
    view.feedback = feedbackText;
  }
  const footer = (message.content ? button("copy-reply", t("复制回复"), "copy", "", "icon-button icon-only") : "") +
    (message.logFile ? button("copy-log", t("复制日志路径"), "plan", "", "icon-button icon-only") : "");
  if (view.footer !== footer) {
    article.querySelector(".reply-actions").innerHTML = footer;
    view.footer = footer;
  }
  updateDeliveries(view);
}

function resourceMediaHTML(item) {
  return `<div class="resource-card" data-file="${esc(item.filename)}">
    <button type="button" class="resource-main" data-action="play-inline" data-value="${esc(item.filename)}" title="${t("在会话中预览")}">
      ${mediaThumb(item)}<span class="file-label"><span>${esc(outputTitle(item))}</span>
        <span class="small">${esc(mediaDetails(item))}</span></span>
    </button><div class="actions">${button("media-panel", t("侧栏预览"), "panel", item.filename)}${download(item)}</div>
    <div class="preview-slot" hidden></div>
  </div>`;
}

function updateDeliveries(view) {
  const { message, article } = view;
  const node = article.querySelector(".deliveries");
  const final = message.media.some(item => item.tool_name === "concat_video_clips" || item.tool_name === "render_mashup_clips");
  const intermediates = final ? message.media.filter(item => item.tool_name === "cut_video_clip") : [];
  const finalMedia = final ? message.media.filter(item => item.tool_name !== "cut_video_clip") : message.media;
  const planCards = message.plans.map(filename => {
    const entry = state.plans.find(plan => plan.filename === filename);
    const plan = planInfo(entry);
    return `<div class="resource-card"><button type="button" class="resource-main" data-action="open-plan" data-value="${esc(filename)}">
      <span class="file-icon">${icon("plan", 20)}</span>
      <span class="file-label">${esc(plan.title || entry?.title || filename)}<span class="small">${esc([
        t("剪辑计划"), plan.films ? t("{0} 部影片", plan.films) : "", plan.clips?.length ? t("{0} 段", plan.clips.length) : "",
      ].filter(Boolean).join(" · "))}</span></span>
    </button>${button("open-plan", t("查看分镜"), "next", filename, "action-button")}</div>`;
  }).join("");
  const html = planCards + finalMedia.map(resourceMediaHTML).join("") +
    (intermediates.length ? `<details class="intermediates"><summary>${t("{0} 个中间片段", intermediates.length)}</summary>${intermediates.map(resourceMediaHTML).join("")}</details>` : "");
  if (html === view.media) return;
  const inline = state.playback?.surface === "inline" && state.playback.message === message;
  const wasPlaying = inline && player.playing;
  if (inline) player.pause();
  const intermediateOpen = node.querySelector(".intermediates")?.open;
  node.innerHTML = html;
  node.hidden = !html;
  view.media = html;
  if (intermediateOpen && node.querySelector(".intermediates")) node.querySelector(".intermediates").open = true;
  observeThumbnails(node);
  if (inline) showInline(message, state.playback.item, wasPlaying);
}

function showInline(message, item, autoplay) {
  const view = views.get(message.id);
  if (!view) return;
  const card = [...view.article.querySelectorAll(".resource-card[data-file]")].find(el => el.dataset.file === item.filename);
  if (!card) return;
  card.closest("details")?.setAttribute("open", "");
  const target = card.querySelector(".preview-slot");
  target.hidden = false;
  $("thread").querySelectorAll(".preview-slot").forEach(slot => { if (slot !== target) slot.hidden = true; });
  state.playback = { surface: "inline", item, message };
  player.show(item, target, autoplay);
}

function mediaFrom(action, message, filename) {
  const fromMessage = message?.media.find(item => item.filename === filename);
  const fromLibrary = state.outputs.find(item => item.filename === filename);
  if (action === "open-output") return fromLibrary || fromMessage;
  return fromMessage || fromLibrary;
}

function showSelectedMedia(item, trigger) {
  const resume = state.playback?.item.filename === item.filename && player.playing;
  $("thread").querySelectorAll(".preview-slot").forEach(slot => { slot.hidden = true; });
  state.panel.media = item;
  state.panel.plan = item.plan_filename ||
    state.plans.find(plan => planInfo(plan).output === item.filename)?.filename || null;
  state.panel.raw = false;
  openPanel("outputs", trigger);
  if (resume) {
    // Opening the panel may already have mounted the same player.
    $("panelPlayer").querySelector("video")?.play().catch(() => {});
  }
}

function recoverDraft(message) {
  const index = state.active.messages.indexOf(message);
  const user = state.active.messages.slice(0, index).findLast(item => item.role === "user");
  if (!user) return;
  const text = user.displayContent ?? user.content;
  const existing = $("prompt").value;
  if (!existing.trim()) {
    state.active.draft.movies = user.movies || [];
    state.active.draft.mode = user.mode || "auto";
    state.active.draft.reference = user.reference || null;
    $("mode").value = state.active.draft.mode;
  }
  setDraft(existing.trim() ? existing + "\n\n" + text : text);
  $("prompt").focus();
}

function composeRequest(draft) {
  const lines = [draft.text.trim()];
  if (draft.movies.length) lines.push(`仅使用所选影片：${draft.movies.map(movie => `《${movie}》`).join("、")}。`);
  if (draft.reference) {
    const { filename, order, excerpt } = draft.reference;
    lines.push(`以已有计划 /plans/${filename} 为依据。`);
    if (order != null) lines.push(`涉及分镜第 ${order} 段${excerpt ? `「${excerpt}」` : ""}。`);
  }
  if (draft.mode === "script") lines.push("本轮只编排、保存并交付剧本，不渲染或导出媒体。");
  else if (draft.mode === "render") lines.push("本轮需要交付实际成片。");
  return lines.filter(Boolean).join("\n\n");
}

function runPath(job) {
  return "/api/chat/runs/" + encodeURIComponent(job.message.runId);
}

function paintJob(job) {
  if (state.active !== job.session) return;
  const view = views.get(job.message.id);
  if (view) updateTurn(view);
  if (state.following) goLatest();
}

function scheduleJobPaint(job) {
  if (job.frame != null) return;
  job.frame = requestAnimationFrame(() => {
    job.frame = null;
    paintJob(job);
  });
}

async function cancelJob(job) {
  if (job.sendingCancel || !job.message.runId || job.ended) return;
  job.sendingCancel = true;
  try {
    const result = await jsonRequest(runPath(job) + "/cancel", { method: "POST", signal: AbortSignal.timeout(5000) });
    if (job.ended) return;
    applyRunStatus(job.message, result);
    if (result.status === "cancelling") {
      if (result.media_processes === 0) job.message.cancelLabel = "媒体进程已停止，等待剪辑任务退出";
      else void checkMediaStopped(job);
    }
  } catch (error) {
    if (!job.ended) {
      job.stopRequested = false;
      job.message.status = "streaming";
      job.message.cancelError = "未能确认取消请求。可以点击停止重试。";
    }
  } finally {
    job.sendingCancel = false;
    scheduleJobPaint(job);
    renderComposer();
  }
}

async function checkMediaStopped(job) {
  for (let attempt = 0; attempt < 8 && state.job === job && !job.ended; attempt++) {
    await new Promise(resolve => setTimeout(resolve, 350));
    if (state.job !== job || job.ended) return;
    try {
      const data = await jsonRequest(runPath(job), { signal: AbortSignal.timeout(3000) });
      if (data.media_processes === 0 && !job.ended) {
        job.message.cancelLabel = "媒体进程已停止，等待剪辑任务退出";
        scheduleJobPaint(job);
        return;
      }
    } catch {
      return;
    }
  }
}

async function recoverRunStatus(job) {
  if (!job.message.runId) return;
  if (job.stopRequested && !job.ended) await cancelJob(job);
  // A lost stream may close before the worker finishes unwinding.
  for (let attempt = 0; attempt < 10 && !job.ended; attempt++) {
    let data;
    try { data = await jsonRequest(runPath(job), { signal: AbortSignal.timeout(3000) }); }
    catch { return; }
    if (["cancelled", "completed", "error", "aborted_by_guard"].includes(data.status)) {
      applyRunStatus(job.message, data);
      job.ended = true;
      return;
    }
    if (data.status === "cancelling") applyRunStatus(job.message, data);
    scheduleJobPaint(job);
    await new Promise(resolve => setTimeout(resolve, 900));
  }
}

async function send() {
  const session = state.active;
  if (state.job) {
    if (state.job.session !== session) toast(t("有一轮任务正在运行，当前草稿已保留。"));
    return;
  }
  const draft = session.draft;
  if (!draft.text.trim() && !draft.reference) return;
  closePicker(false);
  const content = composeRequest(draft);
  const display = draft.text.trim() || t("引用剪辑计划 {0}", draft.reference.filename);
  const id = Date.now().toString(36);
  const user = {
    id: "u_" + id, role: "user", content, displayContent: display, movies: [...draft.movies],
    mode: draft.mode, reference: draft.reference,
    contextLabel: [draft.movies.length ? draft.movies.join("、") : "", draft.reference?.label,
      { script: t("只写剧本"), render: t("生成成片") }[draft.mode]].filter(Boolean).join("　·　"),
  };
  const message = {
    id: "a_" + id, role: "assistant", content: "", liveDraft: "", status: "streaming",
    elapsedSec: 0, traces: [], media: [], plans: [],
  };
  if (!session.messages.length) session.title = display.length > 34 ? display.slice(0, 34) + "…" : display;
  session.messages.push(user, message);
  draft.reference = null;
  draft.text = "";
  $("prompt").value = "";
  const job = { session, message, startedAt: Date.now(), ended: false, stopRequested: false, frame: null };
  state.job = job;
  renderSessionList();
  appendMessage(user);
  appendMessage(message);
  renderComposer();
  goLatest();
  save();
  const timer = setInterval(() => {
    message.elapsedSec = (Date.now() - job.startedAt) / 1000;
    scheduleJobPaint(job);
  }, 500);
  try {
    await streamChat(content, session.threadId, (event, data) => {
      reduceRun(message, event, data);
      if (event === "status") {
        save();
        if (job.stopRequested) void cancelJob(job);
      }
      if (event === "done") job.ended = true;
      if (event === "plan_updated") void refresh("plans");
      if (event === "media_created") void refresh("outputs");
      if (event !== "token_delta") saveSoon();
      scheduleJobPaint(job);
    });
    if (!job.ended) await recoverRunStatus(job);
  } catch (error) {
    message.error = error.message;
    if (message.runId) await recoverRunStatus(job);
    else message.status = "error";
  } finally {
    clearInterval(timer);
    if (job.frame != null) cancelAnimationFrame(job.frame);
    if (!job.ended && ["streaming", "cancelling"].includes(message.status)) {
      message.status = "interrupted";
      message.error = "连接已中断，任务退出状态暂未确认。";
      message.content ||= message.liveDraft;
      message.liveDraft = "";
    }
    state.job = null;
    renderComposer();
    renderSessionList();
    paintJob(job);
    save();
    void refresh("outputs");
    void refresh("plans");
  }
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast(t("已复制"));
  } catch {
    window.prompt(t("复制下方内容"), text);
  }
}

function openSessionDetails() {
  $("sessionDetails").innerHTML = `<label for="renameSession" class="small">${t("会话名称")}</label>
    <input class="field rename-field" id="renameSession" value="${esc(state.active.title)}" maxlength="100">
    <p class="small">${t("会话编号")}　${esc(state.active.threadId)}</p>
    <div class="actions">${button("rename-session", t("保存名称"), "check", "", "action-button primary")}
      ${button("copy-thread", t("复制会话编号"), "copy")}
      ${button("remove-session", t("从本机列表移除"), "close", "", "action-button danger")}</div>`;
  $("sessionDialog").showModal();
}

function toggleSearch() {
  const search = $("sessionSearch");
  search.hidden = !search.hidden;
  document.querySelector('[data-action="search"]').setAttribute("aria-expanded", String(!search.hidden));
  if (search.hidden) search.value = "";
  else search.focus();
  renderSessionList();
}

function messageFor(target) {
  const article = target.closest(".turn.assistant");
  return [...views.values()].find(view => view.article === article)?.message;
}

const actions = {
  sessions: toggleSidebar,
  search: toggleSearch,
  new() {
    selectSession(newSession());
    $("prompt").focus();
  },
  "select-session"(id) {
    selectSession(state.sessions.find(session => session.id === id));
    if (!desktop.matches) $("prompt").focus();
  },
  "session-options": openSessionDetails,
  "copy-thread"() { void copyText(state.active.threadId); },
  "rename-session"() {
    const title = $("renameSession").value.trim();
    if (!title) return;
    state.active.title = title;
    $("sessionDialog").close();
    renderSessionList();
    save();
  },
  "remove-session"() {
    if (state.job?.session === state.active) return toast(t("请等待任务结束后再移除会话。"));
    const index = state.sessions.indexOf(state.active);
    state.sessions.splice(index, 1);
    $("sessionDialog").close();
    selectSession(state.sessions.find(session => session.messages.length) || newSession());
    save();
  },
  refresh() { void connect(); },
  library(_, trigger) { openPanel("library", trigger); },
  outputs(_, trigger) { openPanel("outputs", trigger); },
  plans(_, trigger) {
    state.panel.plan = null;
    state.panel.raw = false;
    openPanel("plans", trigger);
  },
  "panel-tab"(value, trigger) { openPanel(value, trigger); },
  panel(_, trigger) {
    if (state.panel.open) closePanel();
    else openPanel(state.panel.tab, trigger);
  },
  "close-panel"() { closePanel(); },
  "expand-panel"() {
    state.panel.expanded = !state.panel.expanded;
    syncLayout();
  },
  "reload-panel"() {
    const kind = state.panel.tab === "library" ? "movies" : state.panel.tab;
    void refresh(kind);
    toast(t("正在刷新列表"));
  },
  "cite-movie"(value) {
    if (!state.active.draft.movies.includes(value)) toggleMovie(value);
    if (panelOverlay.matches || state.panel.expanded) closePanel(false);
    $("prompt").focus();
  },
  "open-plan"(value, trigger) {
    state.active.selectedPlan = value;
    state.panel.plan = value;
    state.panel.raw = false;
    openPanel("plans", trigger);
    $("panelScroll").scrollTop = 0;
    if (!state.plans.some(item => item.filename === value)) void refresh("plans");
  },
  "all-plans"() {
    state.panel.plan = null;
    state.active.selectedPlan = null;
    renderPlansPanel();
  },
  "raw-plan"() {
    state.panel.raw = !state.panel.raw;
    renderPlansPanel();
    $("panelScroll").scrollTop = 0;
    $("panelFooter").querySelector('[data-action="raw-plan"]')?.focus();
  },
  "quote-plan"() { usePlan(null); },
  "quote-clip"(value) { usePlan(null, Number(value)); },
  "render-plan"() { usePlan("render"); },
  "open-output"(value, trigger, message) {
    const item = mediaFrom("open-output", message, value);
    if (item) showSelectedMedia(item, trigger);
  },
  "media-panel"(value, trigger, message) {
    const item = mediaFrom("media-panel", message, value);
    if (item) showSelectedMedia(item, trigger);
  },
  "play-inline"(value, _, message) {
    const item = mediaFrom("play-inline", message, value);
    if (item) showInline(message, item, true);
  },
  fullscreen() {
    if (!state.panel.media) return;
    const item = state.panel.media;
    const resume = player.playing;
    $("previewTitle").textContent = outputTitle(item);
    $("previewDialog").showModal();
    state.playback = { surface: "fullscreen", item };
    player.show(item, $("fullscreenPlayer"), resume);
  },
  picker(_, trigger) {
    if ($("picker").hidden) openPicker(trigger);
    else closePicker(true);
  },
  "movie-choice"(value) { toggleMovie(value, true); },
  "remove-movie"(value) {
    toggleMovie(value);
    $("prompt").focus();
  },
  "clear-reference"() {
    state.active.draft.reference = null;
    renderComposer();
    $("prompt").focus();
    saveSoon();
  },
  settings() {
    const dialog = $("settingsDialog");
    dialog.querySelectorAll('input[name="theme"]').forEach(input => { input.checked = input.value === preferences.theme; });
    $("interfaceLanguage").value = preferences.language;
    $("interfaceFont").value = preferences.font;
    dialog.showModal();
  },
  inspiration(value) {
    const idea = inspirationPrompt(value);
    if (idea) addToDraft(idea);
  },
  starter(value) {
    const index = Number(value);
    const starter = starters[index];
    if (!starter) return;
    if (index === 3) {
      state.active.draft.mode = "script";
      $("mode").value = "script";
    }
    addToDraft(preferences.language === "en" ? englishStarters[index] : starter[2]);
  },
  activity(_, __, message) {
    if (!message) return;
    message.traceOpen = !message.traceOpen;
    const view = views.get(message.id);
    if (view) updateTurn(view);
    saveSoon();
  },
  "copy-reply"(_, __, message) { if (message?.content) void copyText(message.content); },
  "copy-log"(_, __, message) { if (message?.logFile) void copyText("data/logs/" + message.logFile); },
  "restore-prompt"(_, __, message) { if (message) recoverDraft(message); },
  latest: goLatest,
  stop() {
    const job = state.job;
    if (!job || job.stopRequested || job.ended) return;
    job.stopRequested = true;
    job.message.cancelError = "";
    job.message.status = "cancelling";
    scheduleJobPaint(job);
    renderComposer();
    // If still connecting, the first status frame supplies the server run ID.
    if (job.message.runId) void cancelJob(job);
  },
};

function addToDraft(text) {
  const existing = $("prompt").value;
  setDraft(existing.trim() ? existing + "\n\n" + text : text);
  $("prompt").focus();
}

function renderWelcome() {
  renderInspiration($("inspirationStrip"));
  $("shortcuts").innerHTML = starters.map(([symbol, label], index) => button("starter", t(label), symbol, index, "shortcut")).join("");
}

function relabelWorkspace() {
  syncLayout();
  renderWelcome();
  renderSessionList();
  renderComposer();
  connectionLabel($("connectionText").dataset.statusLabel || "正在连接本地工作台");
  for (const view of views.values()) updateTurn(view);
  const userMessages = state.active.messages.filter(message => message.role === "user");
  $("thread").querySelectorAll(".turn.user").forEach((article, index) => {
    updateUserContext(article, userMessages[index]);
  });
  $("panelTabs").dataset.current = "";
  if (state.panel.open) renderPanel({ retainPlayback: true });
}

function dismissOverlay() {
  if (state.sidebarOverlay) {
    state.sidebarOverlay = false;
    syncLayout();
    document.querySelector(".rail [data-action='sessions']").focus();
  } else if (state.panel.open) closePanel();
}

function bind() {
  $("settingsDialog").addEventListener("change", event => {
    const { name, value } = event.target;
    if (!["theme", "language", "font"].includes(name)) return;
    changePreference(name, value);
    if (name === "language") relabelWorkspace();
    if (name === "font") resizePrompt();
  });
  document.addEventListener("click", event => {
    const target = event.target.closest("[data-action]");
    if (target && Object.hasOwn(actions, target.dataset.action)) {
      actions[target.dataset.action](target.dataset.value, target, messageFor(target));
    }
    if (!$("picker").hidden && !event.target.closest("#picker, #composer") && !target?.closest('[data-action="picker"]')) {
      closePicker();
    }
  });
  $("scrim").addEventListener("click", dismissOverlay);
  $("composer").addEventListener("submit", event => {
    event.preventDefault();
    void send();
  });
  $("prompt").addEventListener("input", event => {
    state.active.draft.text = $("prompt").value;
    resizePrompt();
    renderComposer();
    saveSoon();
    if (event.isComposing) return;
    const end = $("prompt").selectionStart;
    const match = $("prompt").value.slice(0, end).match(/(?:^|\s)([@＠])([^\s@＠]{0,32})$/u);
    if (match) {
      state.atQuery = { start: end - match[2].length - 1, end };
      openPicker($("prompt"), match[2]);
    } else if (state.movieTrigger === $("prompt")) closePicker();
  });
  $("mode").addEventListener("change", () => {
    state.active.draft.mode = $("mode").value;
    saveSoon();
  });
  $("movieSearch").addEventListener("input", renderMovieChoices);
  $("sessionSearch").addEventListener("input", renderSessionList);
  $("viewport").addEventListener("scroll", syncFollowing, { passive: true });
  new ResizeObserver(() => { if (state.following && !$("viewport").hidden) goLatest(); }).observe($("dock"));
  for (const query of [desktop, panelOverlay, compactWorkspace]) {
    query.addEventListener("change", () => {
      if (!compactWorkspace.matches) state.sidebarOverlay = false;
      syncLayout();
    });
  }
  $("panelContent").addEventListener("input", event => {
    if (event.target.id === "outputSearch") {
      state.outputFilter = event.target.value;
      updateOutputRows();
    }
    if (event.target.id === "librarySearch") {
      state.libraryFilter = event.target.value;
      updateLibraryRows();
    }
  });
  $("panelContent").addEventListener("change", event => {
    if (event.target.id === "outputType") {
      state.outputType = event.target.value;
      updateOutputRows();
    }
  });
  $("previewDialog").addEventListener("close", () => {
    if (state.panel.open && state.panel.tab === "outputs") placePanelPlayer(player.playing);
    else player.pause();
  });
  $("panelTabs").addEventListener("keydown", event => {
    const tabs = [...$("panelTabs").querySelectorAll('[role="tab"]')];
    const index = tabs.indexOf(event.target);
    if (index < 0) return;
    const next = {
      ArrowLeft: (index + tabs.length - 1) % tabs.length,
      ArrowRight: (index + 1) % tabs.length,
      Home: 0,
      End: tabs.length - 1,
    }[event.key];
    if (next == null) return;
    event.preventDefault();
    openPanel(tabs[next].dataset.value);
  });
  document.addEventListener("keydown", event => {
    if (event.isComposing || event.keyCode === 229) return;
    const dialogs = $("settingsDialog").open || $("sessionDialog").open || $("previewDialog").open;
    if (dialogs) return;
    const pickerVisible = !$("picker").hidden;
    if (pickerVisible && (event.target.closest("#picker") || event.target === $("prompt"))) {
      const options = [...$("movieChoices").querySelectorAll("button:enabled")];
      const index = options.indexOf(event.target);
      if (["ArrowDown", "ArrowUp"].includes(event.key)) {
        event.preventDefault();
        const next = event.key === "ArrowDown" ? index + 1 : index < 0 ? options.length - 1 : index - 1;
        if (next < 0) $("movieSearch").focus();
        else options[Math.min(next, options.length - 1)]?.focus();
        return;
      }
      if (event.key === "Enter" && index < 0 && !event.shiftKey) {
        event.preventDefault();
        options[0]?.click();
        return;
      }
    }
    if (event.key === "Escape") {
      if (pickerVisible) closePicker(true);
      else if (state.sidebarOverlay || state.panel.open) dismissOverlay();
      else if (!$("sessionSearch").hidden) toggleSearch();
      return;
    }
    if (event.target === $("prompt") && event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      void send();
    }
  });
  window.addEventListener("pagehide", save);
}

async function restoreInterruptedRuns() {
  const interrupted = state.active.messages.filter(message => message.status === "interrupted" && message.runId);
  await Promise.all(interrupted.map(async message => {
    for (let attempt = 0; attempt < 6; attempt++) {
      let data;
      try {
        data = await jsonRequest(runPath({ message }), { signal: AbortSignal.timeout(3000) });
      } catch {
        return;
      }
      if (["cancelled", "completed", "error", "aborted_by_guard"].includes(data.status)) {
        applyRunStatus(message, data);
        const view = views.get(message.id);
        if (view) updateTurn(view);
        saveSoon();
        return;
      }
      await new Promise(resolve => setTimeout(resolve, 1000));
    }
  }));
}

initIcons();
applyPreferences();
renderWelcome();
bind();
selectSession(state.sessions.find(session => session.id === activeSaved) ||
  state.sessions.find(session => session.messages.length) || newSession());
void connect();
void restoreInterruptedRuns();
