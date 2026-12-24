import { escapeHtml } from "./markdown.js";
import { icon } from "./icons.js?v=5";
import { preferences, t } from "./preferences.js?v=5";

const ideas = [
  {
    key: "dialogue", label: "隔空对话",
    zh: "用本地电影里的已有台词剪一段约 30 秒的隔空对话。第一句是质问，第二句来自另一部电影并意外地接上，结尾让两个人达成和解。",
    en: "Cut a cross-film conversation of about 30 seconds using dialogue from the local film library. Start with an accusation, answer it unexpectedly with a line from another film, and end with a reconciliation.",
  },
  {
    key: "suspense", label: "悬念短片",
    zh: "从本地电影库选出三个片段，剪一段约 20 秒的悬念短片。开头先给出一个线索，中段留下短暂停顿，最后一剪才揭开真相。保留原声。",
    en: "Pick three clips from the local film library for a 20-second suspense cut. Open with a clue, leave a short pause in the middle, and reveal the answer on the final cut. Keep the source audio.",
  },
  {
    key: "comedy", label: "反差喜剧",
    zh: "从本地电影库剪一段 15 秒以内的反差喜剧。先用一句一本正经的台词铺垫，再切到一个出人意料的回应或表情。让笑点落在最后一剪。",
    en: "Cut a comedy scene under 15 seconds from the local film library. Set up a deadpan line, then cut to an unexpected response or reaction. Land the punch line on the final cut.",
  },
];

export function renderInspiration(container) {
  container.innerHTML = ideas.map(({ key, label }) =>
    `<button type="button" class="inspiration-card" data-action="inspiration" data-value="${key}">
      <span class="inspiration-image ${key}" aria-hidden="true"></span>
      <span class="inspiration-caption">${escapeHtml(t(label))}${icon("next", 13)}</span>
    </button>`).join("");
}

export function inspirationPrompt(key) {
  const idea = ideas.find(item => item.key === key);
  return idea?.[preferences.language === "en" ? "en" : "zh"] || "";
}
