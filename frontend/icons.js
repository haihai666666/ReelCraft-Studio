// ReelCraft's line icons share a 24px view box.
const paths = {
  settings: "M12 8.5a3.5 3.5 0 1 0 0 7 3.5 3.5 0 0 0 0-7z M10 3h4l.5 2.2 1.8 1 2.1-.7 2 3.5-1.6 1.5v2l1.6 1.5-2 3.5-2.1-.7-1.8 1L14 21h-4l-.5-2.2-1.8-1-2.1.7-2-3.5L5.2 13v-2L3.6 9.5l2-3.5 2.1.7 1.8-1z",
  chat: "M4 18V5a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H9z",
  edit: "M12 4H5a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2h13a2 2 0 0 0 2-2v-7 M10 14l1-4 8-8a2 2 0 0 1 3 3l-8 8z",
  search: "M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0 M15 15l6 6",
  video: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z M10 9l5 3-5 3z",
  library: "M4 5v14 M8 5v14 M12 5v14 M16 5l4 14",
  plan: "M6 3h8l5 5v11a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z M14 3v6h5 M8 12h7 M8 16h5",
  sidebar: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z M9 4v16",
  panel: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2z M15 4v16",
  folder: "M3 6a2 2 0 0 1 2-2h5l2 2h7a2 2 0 0 1 2 2v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  up: "M12 20V4 M5 11l7-7 7 7",
  down: "M12 4v16 M5 13l7 7 7-7",
  plus: "M12 4v16 M4 12h16",
  chevron: "M6 9l6 6 6-6",
  next: "M9 6l6 6-6 6",
  back: "M15 6l-6 6 6 6",
  copy: "M9 9h11v12H9z M15 6V3H4v12h2",
  close: "M6 6l12 12M6 18L18 6",
  check: "M4 12l5 5L20 6",
  expand: "M14 4h6v6 M4 14v6h6 M20 4l-6 6 M10 14l-6 6",
  download: "M12 3v13M7 11l5 5 5-5M4 16v4h16v-4",
  cut: "M9 6a3 3 0 1 1-6 0 3 3 0 0 1 6 0M9 18a3 3 0 1 1-6 0 3 3 0 0 1 6 0M8 8L21 20 M8 16L21 4",
  play: "M7 4l13 8-13 8z",
  clip: "M3 8h18v10a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z M3 8l-.5-3 17-3 .6 3.5 M7 4l3 3M13 3l3 3",
  wave: "M3 10v4 M7 7v10 M11 4v16 M15 7v10 M19 9v6 M23 11v2",
  reload: "M4 10a8 8 0 1 1 0 5 M4 4v6h6",
  alert: "M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M12 7v6 M12 17v.1",
  stop: "M8 8h8v8H8z",
  more: "M5 12h.1 M12 12h.1 M19 12h.1",
  spinner: "M12 3a9 9 0 1 1-8.6 6.5",
};

export function icon(name, size = 16) {
  return `<svg aria-hidden="true" width="${size}" height="${size}" viewBox="0 0 24 24"
    fill="${name === "stop" ? "currentColor" : "none"}" stroke="currentColor"
    stroke-width="${name === "more" ? 3.2 : 1.65}" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[name] || paths.plan}"/></svg>`;
}

export function initIcons() {
  document.querySelectorAll("[data-icon]").forEach((element) => {
    element.insertAdjacentHTML("afterbegin", icon(element.dataset.icon));
  });
}
