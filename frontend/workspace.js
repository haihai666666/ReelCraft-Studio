import { t } from "./preferences.js?v=5";
import { escapeHtml as esc } from "./markdown.js";
import { icon } from "./icons.js";

const apiBase = location.protocol === "file:" || location.port === "5500" ? "http://127.0.0.1:8000" : "";
export const apiUrl = (path) => apiBase + path;

export async function jsonRequest(path, options) {
  const response = await fetch(apiUrl(path), options);
  if (!response.ok) {
    const data = await response.json().catch(() => null);
    throw new Error(typeof data?.detail === "string" ? data.detail : t("服务响应 HTTP {0}", response.status));
  }
  return response.json();
}

export function button(action, label, symbol, value = "", className = "action-button") {
  return `<button type="button" class="${className}" data-action="${action}" data-value="${esc(value)}"
    title="${esc(label)}" aria-label="${esc(label)}">${icon(symbol)}<span class="btn-label">${esc(label)}</span></button>`;
}

export function download(item, label = t("下载")) {
  const url = apiUrl("/api/download/" + encodeURIComponent(item.filename));
  return `<a class="action-button" href="${esc(url)}" download="${esc(item.filename)}">${icon("download")}<span class="btn-label">${label}</span></a>`;
}

export function planInfo(item) {
  const content = item?.content;
  if (!content || typeof content !== "object") return {};
  const clips = content.clips || content.segments;
  const transition = content.assembly?.transition ?? content.transition ?? content.output?.transition;
  return {
    title: content.title || content.project || content.task_name || item.title || item.filename,
    movie: content.movie || content.movie_name || content.source_movie,
    films: Array.isArray(clips) ? new Set(clips.map(clip => clip.movie_name || clip.movie).filter(Boolean)).size : 0,
    output: content.final_output || content.output?.final_video || content.execution_result?.output_filename ||
      content.execution_result?.output_file?.split(/[\\/]/).pop(),
    duration: content.expected_duration_sec ?? content.assembly?.expected_duration_sec ??
      content.duration_accounting?.expected_duration_sec ?? content.duration_accounting?.expected_total_sec ??
      content.duration_accounting?.expected_final_sec,
    transition: typeof transition === "string" ? transition : transition?.effect || transition?.type,
    source: { sample: t("实验样本"), formal: t("正式标注库") }[content.dialogue_source],
    bgm: content.assembly?.bgm,
    clips: Array.isArray(clips) ? clips : [],
  };
}

export function mediaDetails(item, duration = item.duration_sec) {
  const type = item.filename.split(".").pop().toUpperCase();
  const size = Number.isFinite(item.size_kb) ? (item.size_kb >= 1024
    ? `${(item.size_kb / 1024).toFixed(1)} MB` : `${Math.round(item.size_kb)} KB`) : "";
  return [type, Number.isFinite(duration) ? t("实测 {0} 秒", duration.toFixed(2)) : "", size].filter(Boolean).join("　·　");
}

export const mediaKey = (item) => `${item.filename}|${item.ts || item.modified_at || ""}`;

function mediaUrl(item) {
  const path = apiUrl("/media/" + encodeURIComponent(item.filename));
  const revision = item.ts || item.modified_at;
  return revision ? path + "?v=" + encodeURIComponent(revision) : path;
}

export function mediaThumb(item) {
  if (item.media_type === "gif") {
    return `<img class="thumb" src="${esc(mediaUrl(item))}" loading="lazy" alt="">`;
  }
  return `<span class="file-icon" data-thumb-url="${esc(mediaUrl(item))}">${icon("video")}</span>`;
}

const thumbnails = new Map();
const pendingThumbnails = new Map();
const thumbnailObserver = new IntersectionObserver(entries => {
  for (const { isIntersecting, target } of entries) {
    if (!isIntersecting) continue;
    thumbnailObserver.unobserve(target);
    loadThumbnail(target.dataset.thumbUrl).then(src => {
      if (!src || !target.isConnected) return;
      const img = document.createElement("img");
      img.className = "thumb";
      img.alt = "";
      img.src = src;
      target.replaceWith(img);
    });
  }
});

export function observeThumbnails(root) {
  root.querySelectorAll("[data-thumb-url]").forEach(el => thumbnailObserver.observe(el));
}

function loadThumbnail(url) {
  if (thumbnails.has(url)) return Promise.resolve(thumbnails.get(url));
  if (!pendingThumbnails.has(url)) {
    pendingThumbnails.set(url, new Promise(resolve => {
      const video = document.createElement("video");
      video.muted = true;
      video.preload = "metadata";
      const timer = setTimeout(() => finish(null), 8000);
      function finish(src) {
        clearTimeout(timer);
        video.onloadedmetadata = video.onseeked = video.onerror = null;
        video.removeAttribute("src");
        video.load();
        if (src) {
          if (thumbnails.size >= 80) thumbnails.delete(thumbnails.keys().next().value);
          thumbnails.set(url, src);
        }
        resolve(src);
      }
      video.onloadedmetadata = () => { video.currentTime = Math.min(1.2, video.duration / 2 || 0.1); };
      video.onseeked = () => {
        if (!video.videoWidth || !video.videoHeight) return finish(null);
        const canvas = document.createElement("canvas");
        canvas.width = 252;
        canvas.height = Math.round(252 * video.videoHeight / video.videoWidth);
        try {
          canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
          finish(canvas.toDataURL("image/jpeg", 0.73));
        } catch {
          finish(null);
        }
      };
      video.onerror = () => finish(null);
      video.src = url;
    }).finally(() => pendingThumbnails.delete(url)));
  }
  return pendingThumbnails.get(url);
}

export function createPlayer(onMetadata) {
  let current = null;
  let element = null;
  const positions = new Map();

  function show(item, target, autoplay = false) {
    const key = mediaKey(item);
    if (current === key && element?.parentNode === target) return;
    if (element instanceof HTMLVideoElement && current) {
      if (Number.isFinite(element.currentTime)) positions.set(current, element.currentTime);
      element.pause();
    }
    if (element && current !== key) {
      element.removeAttribute("src");
      if (element instanceof HTMLVideoElement) element.load();
      element.remove();
      element = null;
    }
    const resume = autoplay;
    current = key;
    if (!element) {
      element = document.createElement(item.media_type === "gif" ? "img" : "video");
      element.className = "player";
      if (element instanceof HTMLVideoElement) {
        element.controls = true;
        element.playsInline = true;
        element.preload = "metadata";
        element.setAttribute("aria-label", item.filename);
        element.addEventListener("loadedmetadata", () => {
          if (current !== key) return;
          const position = positions.get(key);
          if (position > 0 && position < element.duration) element.currentTime = position;
          onMetadata(item, element.duration);
        });
      } else {
        element.alt = item.filename;
      }
      element.src = mediaUrl(item);
    }
    if (target.moveBefore && element.isConnected && target.isConnected) {
      target.moveBefore(element, null);
    } else target.replaceChildren(element);
    if (element instanceof HTMLVideoElement) {
      const position = positions.get(key);
      if (element.readyState && position > 0 && position < element.duration) element.currentTime = position;
      if (resume) element.play().catch(() => {});
    }
  }

  function pause() {
    if (element instanceof HTMLVideoElement) {
      positions.set(current, element.currentTime);
      element.pause();
    }
  }

  return { show, pause, get playing() { return element instanceof HTMLVideoElement && !element.paused; } };
}

const seconds = value => Number.isFinite(Number(value)) && value != null ? t("{0} 秒", Number(value).toFixed(2)) : "";
const fileIcon = name => `<span class="file-icon">${icon(name, 20)}</span>`;

export function outputRows(items, selected, title, durations) {
  if (!items.length) return `<p class="empty">${t("当前筛选下没有成品。")}</p>`;
  return items.map(item => `<div class="asset-row">
    <button type="button" class="resource-main ${selected === item.filename ? "selected" : ""}"
      data-action="open-output" data-value="${esc(item.filename)}" title="${esc(item.filename)}">
      ${mediaThumb(item)}
      <span class="file-label">
        <span>${esc(title(item))}</span><span class="small">${esc(mediaDetails(item, durations.get(mediaKey(item)) ?? item.duration_sec))}</span>
      </span>
    </button>
  </div>`).join("");
}

export function planRows(plans) {
  if (!plans.length) return `<p class="empty">${t("还没有已保存的剪辑计划。")}</p>`;
  return plans.map(item => {
    const plan = planInfo(item);
    return `<div class="asset-row"><button type="button" class="resource-main" data-action="open-plan" data-value="${esc(item.filename)}">
      ${fileIcon("plan")}<span class="file-label">${esc(plan.title || item.title || item.filename)}
        <span class="small">${esc([item.filename, item.segment_count != null ? t("{0} 段", item.segment_count) : ""].filter(Boolean).join(" · "))}</span>
      </span>
    </button></div>`;
  }).join("");
}

export function planView(item, raw = false) {
  const plan = planInfo(item);
  const details = [
    plan.films ? t("{0} 部影片", plan.films) : plan.movie,
    plan.clips?.length ? t("{0} 段", plan.clips.length) : "",
    plan.duration != null ? t("预计 {0}", seconds(plan.duration)) : "",
    plan.source,
  ];
  const heading = `<div class="panel-title"><h2>${esc(plan.title || item.title || item.filename)}</h2></div>
    <div class="panel-meta">${esc(details.filter(Boolean).join("　·　"))}</div>`;
  if (raw || !plan.clips?.length) return heading + `<pre>${esc(typeof item.content === "string" ? item.content : JSON.stringify(item.content, null, 2))}</pre>`;

  const bgm = plan.bgm;
  const assembly = [
    plan.transition,
    bgm?.name && [bgm.name, bgm.start_sec != null ? t("切入 {0} 秒", bgm.start_sec) : "", bgm.volume != null ? t("音量 {0}%", Math.round(bgm.volume * 100)) : "", bgm.ducking === true ? t("开启人声闪避") : bgm.ducking === false ? t("关闭人声闪避") : ""].filter(Boolean).join(" · "),
  ].filter(Boolean);
  const clips = plan.clips.map((clip, idx) => {
    const order = clip.index ?? clip.seq ?? idx + 1;
    const clipText = clip.quote || clip.line || clip.text || clip.scene || clip.scene_title || t("片段");
    const source = [clip.movie_name || clip.movie || (plan.films <= 1 ? plan.movie : ""), clip.speaker].filter(Boolean);
    const timings = [clip.start_sec, clip.end_sec].map(value => value == null ? "" : Number(value).toFixed(2));
    const time = timings.every(Boolean) ? timings.join(" – ") + " s" : "";
    return `<details class="clip-row"><summary>
      <span class="small">${esc(String(order).padStart(2, "0"))}</span>
      <span class="clip-copy">${source.length ? `<span class="small">${esc(source.join("　/　"))}</span><br>` : ""}${esc(clipText)}</span>
      <span class="time">${esc(time)}</span>${icon("next", 14)}
      </summary><div class="clip-detail">
        ${[clip.reply_to && t("接话理由　{0}", clip.reply_to), clip.boundary_check && t("计划备注　{0}", clip.boundary_check), clip.line_uid && t("台词编号　{0}", clip.line_uid)].filter(Boolean).map(note => `<p>${esc(note)}</p>`).join("")}
        ${button("quote-clip", t("引用此分镜"), "chat", idx)}
      </div></details>`;
  }).join("");
  return heading + `${assembly.map((line, index) => `<div class="bgm">${icon(index === 0 && plan.transition ? "cut" : "wave")}${esc(line)}</div>`).join("")}
    <div class="panel-list-heading"><span>${t("分镜顺序")}</span><span class="small">${t("原片起止时间")}</span></div>` + clips;
}
