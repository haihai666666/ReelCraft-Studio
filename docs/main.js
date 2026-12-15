/* =========================================================
   ReelCraft Studio — Project Page Interactions
   ========================================================= */

const DEMO_SCENARIOS = [
  {
    id: "montage",
    label: "王老师发火 · 6 段叠化混剪",
    prompt:
      "帮我做一条《夏洛特烦恼》的【王老师发火名场面混剪】：找出王老师发火或训斥学生的经典片段，先在 /plans/teacher_montage.json 写好剪辑计划，再用 0.5 秒叠化转场拼成 teacher_montage.mp4。",
    events: [
      {
        role: "coordinator",
        actor: "主导演 Coordinator",
        tool: "intent_route → 模式 B（多段混剪）",
        text: "识别为多片段混剪任务，先委派剧本考据员检索全片大纲与候选场景。",
      },
      {
        role: "researcher",
        actor: "剧本考据员 script-researcher",
        tool: "get_movie_outline + search_dialogue",
        text: "扫描《夏洛特烦恼》全片分场概览，命中教室轰人、当众念情诗、马冬梅训话、拦截小混混、高考训话等 6 个场景。",
        code: 'matched_scenes: 6 | rejected: "最差一届"（台词库无匹配记录）',
      },
      {
        role: "researcher",
        actor: "剧本考据员 script-researcher",
        tool: "transcribe_audio_window (faster-whisper)",
        text: "对 6 个候选区间执行本地词级听音精校，依据 0.4s 静音停顿确定安全入出点，避免截断半句话。",
        code: "seg1: 806.0~820.0s | seg2: 898.0~912.0s | ... | seg6: 3251.0~3266.0s",
      },
      {
        role: "coordinator",
        actor: "主导演 Coordinator",
        tool: "write_file → /plans/teacher_montage.json",
        text: "将 6 段台词锚点、边界核查说明及 xfade 时长核算公式写入虚拟工作区。",
        code: "expected_duration = 86.0s - (5 * 0.5s) = 83.5s",
      },
      {
        role: "editor",
        actor: "剪辑执行师 video-editor",
        tool: "cut_video_clip ×6 → concat_video_clips",
        text: "逐段裁剪临时片段，调用 FFmpeg xfade=fade:duration=0.5 叠化拼接并执行 ffprobe 时长核验。",
        code: '{"ok": true, "output_filename": "teacher_montage.mp4", "actual_duration_sec": 83.52}',
      },
      {
        role: "system",
        actor: "交付完成",
        tool: "SSE media_created + plan_updated",
        text: "新成片推送至前端内嵌播放器与画廊列表，支持 HTTP Range 拖动预览和下载。",
      },
    ],
    summary: {
      title: "执行结果摘要",
      rows: [
        ["输出文件", "teacher_montage.mp4"],
        ["分镜计划", "/plans/teacher_montage.json"],
        ["片段数量", "6 段 (14s~15s/段)"],
        ["转场参数", "xfade fade · 0.5s × 5"],
        ["理论 / 实测时长", "83.5s / 83.52s"],
      ],
      note: "对应方案文件：code/agent_workspace/plans/teacher_montage.json，可在下方分镜面板查看每段台词与边界检查。",
    },
  },
  {
    id: "gif",
    label: "马什么梅 · 听音精校 GIF 拆分",
    prompt:
      "帮我找出《夏洛特烦恼》里夏洛问大爷「马什么梅」那段完整搞笑对话，精准听音校对后导出成高清 GIF 表情包。",
    events: [
      {
        role: "coordinator",
        actor: "主导演 Coordinator",
        tool: "task → script-researcher",
        text: "委派剧本考据员检索「马冬梅 / 大爷」对话，并通过本地听音精校锁定完整起止时间。",
      },
      {
        role: "researcher",
        actor: "剧本考据员 script-researcher",
        tool: "search_dialogue → transcribe_audio_window",
        text: "原始 TXT 漏记了部分问答；本地 Faster-Whisper 重听 30 秒窗口，还原完整 19.2 秒对话区间。",
        code: "asr_verified: true | window: 19.2s | pause_split: 0.40s",
      },
      {
        role: "coordinator",
        actor: "主导演 Coordinator",
        tool: "export_gif 15s 约束预判",
        text: "完整对话 19.2s 超出单文件 GIF 15s 上限，派单前拆分为上下两段均衡导出。",
        code: "part1: 9.8s (width=480, fps=12) | part2: 9.4s (width=480, fps=12)",
      },
      {
        role: "editor",
        actor: "剪辑执行师 video-editor",
        tool: "export_gif ×2（双遍调色板）",
        text: "通过 FFmpeg palettegen + paletteuse 两遍调色板编码导出两段 GIF，单段控制在 8MB 以内。",
        code: '{"ok": true, "outputs": ["ma_dongmei_meme_part1.gif", "ma_dongmei_meme_part2.gif"]}',
      },
      {
        role: "system",
        actor: "锚点已记录",
        tool: "SqliteSaver checkpoint",
        text: "精校后的时间锚点随会话写入 SQLite，后续追问导出同片段 MP4 时可直接复用，无需重复听音。",
      },
    ],
    summary: {
      title: "执行结果摘要",
      rows: [
        ["输出文件", "part1.gif + part2.gif"],
        ["单段上限", "≤ 15.0s"],
        ["输出参数", "480px · 12fps · 双遍调色板"],
        ["时间戳状态", "Whisper 词级精校"],
        ["多轮记忆", "SQLite 持久化复用"],
      ],
      note: "由于 export_gif 单文件上限为 15s，超出时长的对话会在调度阶段拆分为多段输出，避免执行端反复重试。",
    },
  },
  {
    id: "chat",
    label: "日常追问 · 零工具误调",
    prompt: "你刚才帮我剪的片段里用了哪些参数？另外你支持哪些视频格式？",
    events: [
      {
        role: "coordinator",
        actor: "主导演 Coordinator",
        tool: "intent_route → 模式 A（问答与回顾）",
        text: "识别为上下文追问与能力咨询，跳过工具调用流程，直接基于当前会话历史组织回复。",
      },
      {
        role: "coordinator",
        actor: "主导演 Coordinator",
        tool: "direct_response（SqliteSaver 上下文）",
        text: "读取当前 thread_id 对话记录，列出上一轮剪辑参数及当前支持的 5 种视频封装格式。",
        code: "tool_calls: 0 | formats: .mp4 .mkv .mov .avi .flv",
      },
      {
        role: "system",
        actor: "响应完成",
        tool: "SSE done",
        text: "全程未唤醒子智能体，也不访问历史 /plans/ 目录，降低延迟与无效 Token 消耗。",
      },
    ],
    summary: {
      title: "分流统计",
      rows: [
        ["命中模式", "模式 A · 直接对话"],
        ["工具调用次数", "0 次"],
        ["子智能体调度", "否"],
        ["记忆来源", "当前 thread_id"],
        ["支持格式", "mp4/mkv/mov/avi/flv"],
      ],
      note: "日常问答与上下文追问直接由主控回复，避免误调文件工具或错读其他会话的历史计划。",
    },
  },
];

let activeScenarioId = DEMO_SCENARIOS[0].id;
let replayTimers = [];

function clearReplayTimers() {
  replayTimers.forEach((t) => clearTimeout(t));
  replayTimers = [];
}

function renderEventCard(ev) {
  const div = document.createElement("div");
  div.className = `sim-event ${ev.role}`;
  div.innerHTML = `
    <div class="sim-event-head">
      <span class="sim-actor">${ev.actor}</span>
      <span class="sim-tool">${ev.tool}</span>
    </div>
    <p>${ev.text}</p>
    ${ev.code ? `<div class="sim-code">${ev.code}</div>` : ""}
  `;
  return div;
}

function renderSummaryPanel(summary) {
  const panel = document.getElementById("demoResultPanel");
  const rowsHtml = summary.rows
    .map(
      ([k, v]) => `
      <div class="result-row">
        <span>${k}</span>
        <strong>${v}</strong>
      </div>`
    )
    .join("");

  panel.innerHTML = `
    <div class="result-card">
      <h4>${summary.title}</h4>
      <div class="result-kv">${rowsHtml}</div>
    </div>
    <div class="result-card">
      <h4>实现说明</h4>
      <p class="result-note">${summary.note}</p>
    </div>
  `;
}

function loadScenario(scenarioId, animate = true) {
  clearReplayTimers();
  activeScenarioId = scenarioId;

  const scenario = DEMO_SCENARIOS.find((s) => s.id === scenarioId) || DEMO_SCENARIOS[0];
  document.getElementById("demoPromptText").textContent = scenario.prompt;
  renderSummaryPanel(scenario.summary);

  document.querySelectorAll(".scenario-btn").forEach((btn) => {
    const isActive = btn.dataset.scenario === scenario.id;
    btn.classList.toggle("active", isActive);
    btn.setAttribute("aria-selected", String(isActive));
  });

  const streamEl = document.getElementById("demoStream");
  streamEl.innerHTML = "";

  if (!animate) {
    scenario.events.forEach((ev) => streamEl.appendChild(renderEventCard(ev)));
    return;
  }

  scenario.events.forEach((ev, idx) => {
    const timer = setTimeout(() => {
      streamEl.appendChild(renderEventCard(ev));
    }, idx * 400);
    replayTimers.push(timer);
  });
}

function initDemoSection() {
  const tabsEl = document.getElementById("scenarioTabs");
  DEMO_SCENARIOS.forEach((s) => {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "scenario-btn";
    btn.dataset.scenario = s.id;
    btn.setAttribute("role", "tab");
    btn.textContent = s.label;
    btn.addEventListener("click", () => loadScenario(s.id, true));
    tabsEl.appendChild(btn);
  });

  document.getElementById("btnReplayDemo").addEventListener("click", () => {
    loadScenario(activeScenarioId, true);
  });
  document.getElementById("btnShowAllDemo").addEventListener("click", () => {
    loadScenario(activeScenarioId, false);
  });

  loadScenario(activeScenarioId, false);
}

/* =========================================================
   分镜方案数据（code/agent_workspace/plans/teacher_montage.json）
   ========================================================= */
const REAL_PLAN_DATA = {
  project: "夏洛特烦恼·王老师发火名场面混剪",
  movie: "夏洛特烦恼",
  created_by: "总导演（编排协调者）",
  research_basis:
    "script-researcher 台词检索结果，全部片段均有台词原文与边界核查依据；台词库中不存在'最差一届'类台词，未采用。",
  output: {
    final_video: "teacher_montage.mp4",
    transition: { type: "xfade", effect: "fade", duration_sec: 0.5 },
    temp_dir: "/plans/temp/",
  },
  segments: [
    {
      index: 1,
      start_sec: 806.0,
      end_sec: 820.0,
      duration: 14.0,
      quote: "夏洛我告诉你啊 / 你别在这装 / 滚出去",
      scene: "课堂上王老师当众呵斥夏洛，把他轰出教室",
      boundary_check:
        "开头 806.0 在首句'夏洛我告诉你啊'(808)前留 2 秒，上一句台词在 774，无串音；'滚出去'(816)说完约 818 收尾，下一句台词在 873，结尾干净不腰斩。",
      temp_file: "seg1_806_820.mp4",
    },
    {
      index: 2,
      start_sec: 898.0,
      end_sec: 912.0,
      duration: 14.0,
      quote: "咱们班排名第二的大傻子 / 是如何犯贱的",
      scene: "王老师逼夏洛当全班朗读检讨诗，当众羞辱",
      boundary_check:
        "开头 898.0 在'咱们班排名第二的大傻子'(900)前留 2 秒；台词 901 说完约 903，之后是夏洛上台动作画面（无台词直到 930），结尾 912.0 落在动作里、不切进下一句。",
      temp_file: "seg2_898_912.mp4",
    },
    {
      index: 3,
      start_sec: 1608.0,
      end_sec: 1622.0,
      duration: 14.0,
      quote: "怎么的夏洛，你要加磅啊",
      scene: "重生后的课堂上，马冬梅喊报告进门，王老师嘲讽夏洛",
      boundary_check:
        "开头 1608.0 在该句(1610)前留 2 秒，前一句'报告'(1600)早已说完；句子约 1615 收尾，下一句王老师台词在 1639，结尾 1622.0 干净。",
      temp_file: "seg3_1608_1622.mp4",
    },
    {
      index: 4,
      start_sec: 2241.0,
      end_sec: 2256.0,
      duration: 15.0,
      quote: "马冬梅 / 你说你怎么也开始胡闹起来了 / 老师收过你任何东西吗",
      scene: "王老师把马冬梅叫到一边，训她跟着夏洛胡闹、送东西",
      boundary_check:
        "开头 2241.0 在'马冬梅'(2242)前留 1 秒，上一句在 2217，无串音；'老师收过你任何东西吗'(2252)若语速拖到 2256 之后，结尾可顺延到 2258.0（下一句在 2264，仍安全），不会腰斩问句。",
      temp_file: "seg4_2241_2256.mp4",
    },
    {
      index: 5,
      start_sec: 2706.0,
      end_sec: 2720.0,
      duration: 14.0,
      quote: "手下留情王老师，你教过我 / 我就教你这个了 / 你这是啥头发",
      scene: "王老师拦下打架的小混混八神，反被认师后继续训话",
      boundary_check:
        "开头 2706.0 在八神求情(2708)前留 2 秒，上一句在 2671，干净；'你这是啥头发'(2714)约 2719 说完，2720.0 收尾完整，窗口内其后无更近台词。",
      temp_file: "seg5_2706_2720.mp4",
    },
    {
      index: 6,
      start_sec: 3251.0,
      end_sec: 3266.0,
      duration: 15.0,
      quote: "都抓点紧，人家夏洛天天参加排练 / 高考才是你们唯一的出路（重复两遍）",
      scene: "王老师在教室催学生抓紧学习，反复吼'高考才是唯一的出路'",
      boundary_check:
        "开头 3251.0 在首句(3253)前留 2 秒，上一句在 3182，干净；第二遍吼完约 3265-3266 收尾。注意：下一句马冬梅'夏洛'在 3269，结尾不要超过 3267.0，否则会带进下一个节拍。",
      temp_file: "seg6_3251_3266.mp4",
    },
  ],
  assembly: {
    order: [1, 2, 3, 4, 5, 6],
    transition: "相邻片段间 0.5 秒叠化（xfade fade），共 5 个接缝",
    sum_segment_durations_sec: 86.0,
    transition_overlap_total_sec: 2.5,
    expected_duration_sec: 83.5,
    duration_formula: "86.0 - 5 * 0.5 = 83.5",
  },
};

function fmtTimecode(sec) {
  const total = Math.floor(sec);
  const h = String(Math.floor(total / 3600)).padStart(2, "0");
  const m = String(Math.floor((total % 3600) / 60)).padStart(2, "0");
  const s = String(total % 60).padStart(2, "0");
  return `${h}:${m}:${s}`;
}

function selectSegment(index) {
  const seg = REAL_PLAN_DATA.segments.find((s) => s.index === index) || REAL_PLAN_DATA.segments[0];

  document.querySelectorAll(".track-clip").forEach((el) => {
    el.classList.toggle("active", Number(el.dataset.index) === seg.index);
  });

  const inspector = document.getElementById("segmentInspector");
  inspector.innerHTML = `
    <div class="inspector-col">
      <h4>SEG 0${seg.index} · ${seg.scene}</h4>
      <blockquote class="quote-box">「${seg.quote}」</blockquote>
      <div class="inspector-meta">
        <span class="meta-chip">入点 ${fmtTimecode(seg.start_sec)} (${seg.start_sec.toFixed(1)}s)</span>
        <span class="meta-chip">出点 ${fmtTimecode(seg.end_sec)} (${seg.end_sec.toFixed(1)}s)</span>
        <span class="meta-chip">时长 ${seg.duration.toFixed(1)}s</span>
        <span class="meta-chip">${seg.temp_file}</span>
      </div>
    </div>
    <div class="inspector-col">
      <div class="boundary-card">
        <strong>边界核查记录</strong>
        <p>${seg.boundary_check}</p>
      </div>
    </div>
  `;
}

function initStoryboardSection() {
  const trackEl = document.getElementById("nleTrack");
  REAL_PLAN_DATA.segments.forEach((seg, idx) => {
    const clipBtn = document.createElement("button");
    clipBtn.type = "button";
    clipBtn.className = "track-clip";
    clipBtn.dataset.index = String(seg.index);
    clipBtn.innerHTML = `
      <div class="clip-id">
        <span>SEG 0${seg.index}</span>
        <span>${seg.duration.toFixed(0)}s</span>
      </div>
      <div class="clip-time">${fmtTimecode(seg.start_sec)} → ${fmtTimecode(seg.end_sec)}</div>
    `;
    clipBtn.addEventListener("click", () => selectSegment(seg.index));
    trackEl.appendChild(clipBtn);

    if (idx < REAL_PLAN_DATA.segments.length - 1) {
      const xf = document.createElement("div");
      xf.className = "track-xfade";
      xf.title = "0.5s xfade 叠化";
      xf.textContent = "0.5s";
      trackEl.appendChild(xf);
    }
  });

  document.getElementById("planRawJson").textContent = JSON.stringify(REAL_PLAN_DATA, null, 2);
  selectSegment(1);

  document.querySelectorAll(".seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const view = btn.dataset.view;
      document.querySelectorAll(".seg-btn").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });
      document.getElementById("paneTimeline").classList.toggle("active", view === "timeline");
      document.getElementById("paneJson").classList.toggle("active", view === "json");
    });
  });
}

/* =========================================================
   工具链清单
   ========================================================= */
const TOOLS_DATA = [
  {
    name: "list_movies",
    category: "transcript",
    roleLabel: "媒体库发现",
    desc: "扫描 data/movie_data 与 data/text_data，按影片名自动配对视频与台词文件，返回就绪清单。",
    file: "transcript_tools.py",
    constraint: "多电影索引",
  },
  {
    name: "get_movie_outline",
    category: "transcript",
    roleLabel: "剧本考据",
    desc: "按每 10 分钟切片汇总高频说话人与首/中/尾代表性台词，便于先浏览全片结构再做精搜。",
    file: "transcript_tools.py",
    constraint: "分场粗定位",
  },
  {
    name: "search_dialogue",
    category: "transcript",
    roleLabel: "剧本考据",
    desc: "支持关键词检索、角色别名归一化与编码容错解析，快速定位候选剧情时间戳。",
    file: "transcript_tools.py",
    constraint: "mtime 缓存",
  },
  {
    name: "get_dialogue_context",
    category: "transcript",
    roleLabel: "剧本考据",
    desc: "回溯目标时间点前后连续对话与相邻场次间隔，辅助划定听音精校窗口。",
    file: "transcript_tools.py",
    constraint: "上下文初筛",
  },
  {
    name: "transcribe_audio_window",
    category: "asr",
    roleLabel: "听音精校",
    desc: "调用本地 faster-whisper 输出词级时间戳，按标点与 0.4s 静音停顿分句；CUDA 优先并支持回退 CPU int8。",
    file: "asr_tools.py",
    constraint: "单窗 ≤120s · GPU 锁",
  },
  {
    name: "get_video_info",
    category: "video",
    roleLabel: "视频剪辑",
    desc: "调用 ffprobe 提取影片总时长、分辨率、帧率、音视频编码及音轨信息。",
    file: "video_tools.py",
    constraint: "ffprobe JSON",
  },
  {
    name: "cut_video_clip",
    category: "video",
    roleLabel: "视频剪辑",
    desc: "按起止秒数裁剪单段 MP4 并写入安全输出目录，返回实测时长与文件大小。",
    file: "video_tools.py",
    constraint: "单段 ≤45s",
  },
  {
    name: "concat_video_clips",
    category: "video",
    roleLabel: "视频剪辑",
    desc: "多片段混剪拼接，统一音视频流参数并支持 xfade 叠化转场。",
    file: "video_tools.py",
    constraint: "xfade 叠化",
  },
  {
    name: "export_gif",
    category: "video",
    roleLabel: "视频剪辑",
    desc: "使用 FFmpeg palettegen + paletteuse 两遍调色板优化导出 GIF，兼顾清晰度与体积。",
    file: "video_tools.py",
    constraint: "单文件 ≤15s",
  },
];

function renderTools(category = "all") {
  const grid = document.getElementById("toolsGrid");
  const filtered =
    category === "all" ? TOOLS_DATA : TOOLS_DATA.filter((t) => t.category === category);

  grid.innerHTML = filtered
    .map(
      (t) => `
      <article class="tool-card">
        <div class="tool-head">
          <span class="tool-name">${t.name}</span>
          <span class="tool-role ${t.category}">${t.roleLabel}</span>
        </div>
        <p class="tool-desc">${t.desc}</p>
        <div class="tool-foot">
          <span>${t.file}</span>
          <span>${t.constraint}</span>
        </div>
      </article>`
    )
    .join("");
}

function initToolsSection() {
  renderTools("all");
  document.querySelectorAll(".filter-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".filter-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      renderTools(btn.dataset.category);
    });
  });
}

/* =========================================================
   代码复制与移动端导航
   ========================================================= */
function initCopyButtons() {
  document.querySelectorAll(".copy-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const targetId = btn.dataset.copyTarget;
      const codeEl = document.getElementById(targetId);
      if (!codeEl) return;

      const text = codeEl.textContent || "";
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        document.body.removeChild(ta);
      }

      const prev = btn.textContent;
      btn.textContent = "已复制";
      btn.classList.add("copied");
      setTimeout(() => {
        btn.textContent = prev;
        btn.classList.remove("copied");
      }, 1600);
    });
  });
}

function initMobileMenu() {
  const toggle = document.getElementById("menuToggle");
  const nav = document.getElementById("navLinks");
  if (!toggle || !nav) return;

  toggle.addEventListener("click", () => {
    const isOpen = nav.classList.toggle("open");
    toggle.setAttribute("aria-expanded", String(isOpen));
  });

  nav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", () => {
      nav.classList.remove("open");
      toggle.setAttribute("aria-expanded", "false");
    });
  });
}

/* =========================================================
   工作台截图切换与大图灯箱
   ========================================================= */
function initWorkbenchPreview() {
  const paneMap = {
    main: document.getElementById("wbPaneMain"),
    plan: document.getElementById("wbPanePlan"),
    video: document.getElementById("wbPaneVideo"),
  };
  const hintEl = document.getElementById("wbHint");
  const demoVideo = document.getElementById("workbenchDemoVideo");

  document.querySelectorAll(".wb-tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.wbTab;
      document.querySelectorAll(".wb-tab").forEach((b) => {
        const active = b === btn;
        b.classList.toggle("active", active);
        b.setAttribute("aria-selected", String(active));
      });

      Object.entries(paneMap).forEach(([key, pane]) => {
        if (pane) pane.classList.toggle("active", key === target);
      });

      if (target !== "video" && demoVideo && !demoVideo.paused) {
        demoVideo.pause();
      }
      if (hintEl) {
        hintEl.textContent = target === "video" ? "含原声 · 支持进度拖动" : "点击截图可放大查看";
      }
    });
  });

  const lightbox = document.getElementById("imageLightbox");
  const lightboxImg = document.getElementById("lightboxImg");
  const lightboxCaption = document.getElementById("lightboxCaption");
  const btnClose = document.getElementById("btnCloseLightbox");

  if (!lightbox || !lightboxImg) return;

  const closeLightbox = () => {
    lightbox.classList.add("hidden");
    document.body.style.overflow = "";
  };

  document.querySelectorAll("[data-zoomable]").forEach((img) => {
    img.addEventListener("click", () => {
      lightboxImg.src = img.getAttribute("src") || "";
      lightboxImg.alt = img.getAttribute("alt") || "";
      if (lightboxCaption) lightboxCaption.textContent = img.getAttribute("alt") || "";
      lightbox.classList.remove("hidden");
      document.body.style.overflow = "hidden";
    });
  });

  if (btnClose) btnClose.addEventListener("click", closeLightbox);
  lightbox.addEventListener("click", (e) => {
    if (e.target === lightbox) closeLightbox();
  });
  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && !lightbox.classList.contains("hidden")) {
      closeLightbox();
    }
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initWorkbenchPreview();
  initDemoSection();
  initStoryboardSection();
  initToolsSection();
  initCopyButtons();
  initMobileMenu();
});
