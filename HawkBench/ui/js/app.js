import { windows } from "./windows.js";

import { desktop } from "./desktop.js";
import { controls } from "./controls.js";
import { settings, defaults as prefs } from "./settings.js";
import { voice } from "./coach.js";
import { importTree } from "./tree.js";
import { makeBoard } from "./board.js";
import { user } from "./user_mode.js";
import { workbench } from "./uci_mode.js";
import { chart } from "./charts.js";
const {
  core: { invoke: call },
  event: { listen },
} = window.__TAURI__;
const $ = (id) => document.getElementById(id),
  esc = (x) =>
    String(x ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
const opts = (list, value) =>
  list
    .map(
      (x, i) =>
        `<option value="${i}" ${i == value ? "selected" : ""}>${esc(x)}</option>`,
    )
    .join("");
const btn = (id, t, cls = "") =>
  `<button id="${id}" class="${cls}">${t}</button>`;
const paths = {
  appearance:
    "M12 3a9 9 0 1 0 0 18c4 0-2-6 3-6h3c6 0 3-12-6-12ZM6 12h1m1-5h1m4-1h1m2 4h1",
  settings:
    "M3 6h5m4 0h9M3 12h11m4 0h3M3 18h4m4 0h10M8 4v4h4V4ZM14 10v4h4v-4ZM7 16v4h4v-4Z",
  flip: "M3 8h17l-4-4m5 12H4l4 4",
  first: "M6 5v14m12-14-8 7 8 7",
  prev: "M15 5l-8 7 8 7",
  next: "M9 5l8 7-8 7",
  last: "M18 5v14M6 5l8 7-8 7",
  copy: "M8 8h12v13H8zM4 16V3h12",
  paste: "M8 5H4v16h16V5h-4M8 3h8v5H8ZM8 13h8m-8 4h5",
  editor: "M4 16 17 3l4 4-13 13-5 1ZM14 6l4 4",
};
function icon(k, title) {
  return `<button class="icon" id="${k}" title="${title}" aria-label="${title}"><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="${paths[k]}"/></svg></button>`;
}
let timer;
function toast(t) {
  if ($("popup").open) {
    if (!$("notice"))
      $("popup")
        .querySelector(".head")
        .insertAdjacentHTML(
          "afterend",
          '<div id="notice" role="status"></div>',
        );
    $("notice").textContent = t;
  } else $("toast").textContent = t;
  clearTimeout(timer);
  timer = setTimeout(() => {
    $("toast").textContent = "";
    if ($("notice")) $("notice").remove();
  }, 3600);
}
window.onunhandledrejection = (e) =>
  toast(e.reason?.message || String(e.reason));
window.onerror = (m) => toast(m);
const init = await call("init");
const defaults = {
  profiles: [],
  recent: [],
  theme: 0,
  board: 0,
  set: 0,
  sound: true,
  bar: true,
  book: "",
  tables: init.tables,
  games: [],
  history: [],
  index: 0,
};
const cfg = { ...defaults, ...prefs, ...init.saved };
controls();
if (init.engine && !cfg.profiles.some((p) => p.path === init.engine))
  cfg.profiles.unshift({ name: "RustInHawk", path: init.engine, values: {} });
let saveTimer;
const save = () => {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(() => call("save", { data: cfg }), 130);
};
const tabs = [
  ["Play", "Review", "Board Editor", "Free Analysis"],
  ["Analysis", "Match / SPRT", "Engines", "Console"],
];
const s = {
  cfg,
  start: init.start,
  line: cfg.last || { fen: init.start, moves: [] },
  tab: 0,
  mode: cfg.startup,
  flip: false,
  branches: cfg.branches || [],
  notes: [],
  metrics: [],
  timesByPly: [],
  logs: [],
  arrow: "",
  games: {},
  pv: 1,
};
const profile = () => cfg.profiles[cfg.index];
const pick = (ext, dir = false) =>
  call("plugin:dialog|open", {
    options: {
      directory: dir,
      filters: ext ? [{ name: ext, extensions: ext.split(",") }] : [],
    },
  });
async function load(ext) {
  const path = await pick(ext);
  if (path)
    return new TextDecoder().decode(
      await call("plugin:fs|read_text_file", { path }),
    );
}
async function write(text, ext) {
  const path = await call("plugin:dialog|save", {
    options: { defaultPath: "HawkBench." + ext },
  });
  if (path)
    await call("plugin:fs|write_text_file", new TextEncoder().encode(text), {
      headers: { path: encodeURIComponent(path) },
    });
}
const copy = async (text) => {
  await navigator.clipboard.writeText(text);
  toast("Copied");
};
async function importGame(text) {
  const { line, branches } = await importTree(call, text);
  s.branches = cfg.branches = branches;
  s.finished = false;
  await replace(line);
}
// The Tauri dialog plugin replaces window.confirm with an async API.
function ask(message) {
  const dialog = document.createElement("dialog");
  dialog.className = "prompt";
  dialog.innerHTML =
    '<section class="content stack"><h3></h3><form method="dialog" class="row equal"><button value="cancel" autofocus>Cancel</button><button class="primary" value="yes">Confirm</button></form></section>';
  dialog.querySelector("h3").textContent = message;
  document.body.append(dialog);
  const game = s.line,
    live = s.live;
  return new Promise((resolve) => {
    dialog.onclose = () => {
      dialog.remove();
      resolve(
        dialog.returnValue === "yes" && game === s.line && live === s.live,
      );
    };
    dialog.showModal();
  });
}
const A = {
  ask,
  importGame,
  $,
  s,
  cfg,
  btn,
  opts,
  esc,
  call,
  listen,
  save,
  toast,
  profile,
  pick,
  load,
  write,
  copy,
  render,
  refresh,
  go,
  show,
  move,
  replace,
  chart,
  visible,
  moveList,
};
const board = makeBoard(A);
A.board = board;
const uci = workbench(A);
A.uci = uci;
A.windows = windows(A);
const play = user(A);
A.play = play;
A.settings = settings(A);
A.voice = voice(A);
A.desk = desktop(A);
for (const [k, v] of Object.entries(A.desk.base)) cfg[k] ??= v;
listen("tables", ({ payload: v }) => {
  s.downloaded = v.index;
  if ($("downloadBar")) $("downloadBar").value = v.index;
  s.progress = `${v.index}/${v.total} · ${v.name} · ${(v.bytes / 1048576).toFixed(2)} MiB`;
  if ($("progress")) $("progress").textContent = s.progress;
});
listen("finished", ({ payload: v }) => {
  if (v.key === "tables") {
    s.progress = v.error || "Files verified";
    if (!v.error) {
      s.downloaded = 290;
      if ($("downloadBar")) $("downloadBar").value = 290;
      if (cfg.autoApply) A.settings.apply();
    }
    if ($("progress")) $("progress").textContent = s.progress;
  } else {
    if (v.session !== s.session) return;
    s.running = false;
    s.pausedMatch = false;
    if (s.mode && s.tab === 1) render();
  }
  if (v.key === "tables" || s.mode) toast(v.error || "Completed");
});
function visible() {
  return {
    ...s.line,
    moves: s.line.moves.slice(0, s.ply),
    result: s.ply === s.line.moves.length ? s.line.result : "*",
  };
}
let epoch = 0;
async function refresh() {
  const n = ++epoch;
  const x =
    s.ply === s.line.moves.length
      ? s.full
      : await call("snapshot", { line: visible() });
  if (n !== epoch) return;
  s.displayedPly = s.ply;
  s.x = x;
  board.clear();
  render();
}
function render() {
  A.settings.skin();
  $("user").classList.toggle("on", !s.mode);
  $("uci").classList.toggle("on", !!s.mode);
  const order = s.mode ? [0, 1, 2, 3] : [0, 3, 1, 2];
  $("tabs").innerHTML = order
    .map((i) => btn("tab" + i, tabs[s.mode][i], i === s.tab ? "on" : ""))
    .join("");
  $("newGame").hidden = !!s.mode;
  tabs[s.mode].forEach(
    (_, i) => ($("tab" + i).onclick = () => show(s.mode, i)),
  );
  $("pane").className = s.mode ? "compact" : "";
  if (s.mode) uci.panel();
  else play.panel();
  A.desk.layout();
  board.draw();
  A.windows.refresh();
}
function show(mode, tab) {
  if (!s.mode) {
    if (!s.moving && s.displayedPly != null) s.ply = s.displayedPly;
    if (!play.leave(mode, tab)) return;
    // A pending history lookup or import must never replace a resumed game.
    epoch++;
    replacement++;
  }

  if (s.analyzing && (mode !== 1 || tab !== 0)) uci.stop();
  if (!mode && s.mode) {
    s.autoWatch = false;
    A.windows.closeAll();
    if (s.spectate != null) {
      A.match.detach();
      s.line = structuredClone(s.line);
    }
  }
  if (mode && !s.mode) window.speechSynthesis?.cancel();
  if (mode && tab === 2) A.match.detach();
  s.mode = mode;
  s.tab = tab;
  s.edit = null;
  s.arrow = "";
  s.preview = null;
  render();
  if (!mode) play.enter();
}
async function go(ply) {
  if (s.edit || s.moving || document.querySelector(".prompt[open]")) return;
  const resume = s.analyzing;
  if (resume) uci.stop();
  s.preview = null;
  s.ply = Math.max(0, Math.min(s.line.moves.length, ply));
  s.arrow = "";
  A.match.follow();
  await refresh();
  if (resume && s.mode && !s.tab) uci.analyze();
  else if (!s.mode) play.syncAnalysis();
}
let replacement = 0;
async function replace(line, remember = true) {
  if (remember) A.match.detach();
  const serial = ++replacement;
  const full = await call("snapshot", { line });
  if (serial !== replacement) return;
  s.finished = false;
  if (s.analyzing) uci.stop();
  if (s.live) play.end("*");
  s.paused = false;
  s.preview = null;
  s.line = line;
  s.ply = line.moves.length;
  s.times = null;
  s.full = full;
  s.notes = [];
  s.metrics = [];
  s.secondary = [];
  s.timesByPly = [];
  s.edit = null;
  s.arrow = "";
  s.premove = "";
  if (remember) {
    cfg.last = line;
    save();
  }
  await refresh();
  if (!s.mode) play.syncAnalysis();
}
async function move(u, engine = false) {
  if (s.spectate != null) return A.match.human(u);
  if (
    s.moving ||
    s.edit ||
    s.spectate != null ||
    !(engine ? s.full : s.x).legal.includes(u)
  )
    return;
  const reviewing = engine && s.ply !== s.line.moves.length;
  if (
    s.live &&
    !engine &&
    (s.ply !== s.line.moves.length || s.side !== s.human)
  )
    return;
  if (s.paused) return;
  if (s.live && !engine && cfg.confirmMove && !(await ask("Play " + u + "?")))
    return;
  if (!s.mode && !engine && s.live && s.local) uci.stop();
  if (s.live && !play.settle()) return;
  if (s.live)
    s.timesByPly[s.line.moves.length + 1] = Math.round(
      s.elapsed + (s.anchor - s.moveStart),
    );
  s.moving = true;
  try {
    const resume = s.analyzing;
    if (resume) uci.stop();
    if (!reviewing && s.ply < s.line.moves.length) {
      s.branches.unshift(structuredClone(s.line));
      cfg.branches = s.branches;
      s.notes = [];
      s.metrics.length = s.ply + 1;
      s.timesByPly.length = s.ply + 1;
    }
    const base = reviewing ? s.line : visible();
    const line = {
      ...base,
      moves: [...base.moves, u],
      result: "*",
      samples: (base.samples || []).slice(0, base.moves.length),
    };
    const sample = s.metrics[base.moves.length];
    if (s.live || sample?.pv?.[0] === u) {
      line.samples.length = base.moves.length;
      line.samples.push({
        ...sample,
        side: +(s.full.fen.split(" ")[1] === "b"),
        time: s.timesByPly[base.moves.length + 1] ?? sample?.time,
      });
    }
    s.line = line;
    if (!reviewing) s.ply++;
    s.arrow = "";
    const result = await call("snapshot", { line });
    if (s.line !== line) return;
    s.full = result;
    cfg.last = line;
    save();
    s.animation = u;
    if (!s.mode && s.live && cfg.autoGame && !cfg.muted)
      A.voice.speak(s.full.san.at(-1));
    board.sound(s.full.san.at(-1), s.full.result);
    if (s.live) play.complete();
    await refresh();
    if (resume && s.mode) uci.analyze();
    else if (!s.mode) play.syncAnalysis();
  } finally {
    s.moving = false;
  }
  if (s.live) play.turn();
}
function moveList() {
  const el = $("moves");
  if (!el) return;
  let html = "",
    offset = +(s.line.fen.split(" ")[1] === "b"),
    start = +s.line.fen.split(" ")[5] || 1;
  s.full.san.forEach((m, i) => {
    if ((i + offset) % 2 === 0 || !i)
      html += `<span>${start + Math.floor((i + offset) / 2)}.</span>`;
    if (!i && offset) html += "<i></i>";
    const t = s.line.samples?.[i];
    const annotation = t?.book
      ? "book"
      : t?.depth != null
        ? (t.cp != null
            ? (t.cp > 0 ? "+" : "") + (t.cp / 100).toFixed(2)
            : "M" + t.mate) +
          "/" +
          t.depth +
          " " +
          (t.time / 1000).toFixed(2) +
          "s"
        : "";
    html += `<button data-p="${i + 1}" class="${i + 1 === s.ply ? "on" : ""}">${esc(m)} <small>${s.mode ? (cfg.inline === false ? "" : esc(annotation)) : s.notes[i]?.class || ""}</small></button>`;
  });
  el.innerHTML = html;
  el.onclick = (e) => {
    const b = e.target.closest("button");
    if (b) go(+b.dataset.p);
  };
  // The coach card and dock can change the list height later in this frame.
  requestAnimationFrame(() => {
    const item = el.querySelector(".on");
    if (!item || !el.isConnected) return;
    const top =
      item.getBoundingClientRect().top - el.getBoundingClientRect().top;
    if (top < 0 || top + item.offsetHeight > el.clientHeight)
      el.scrollTop += top - (el.clientHeight - item.offsetHeight) / 2;
  });
  if (s.branches.length && !s.live && s.spectate == null) {
    const sel = document.createElement("select");
    sel.innerHTML =
      "<option>Other lines</option>" +
      s.branches
        .map(
          (l, i) =>
            `<option value="${i}">${l.moves.slice(-5).join(" ")}</option>`,
        )
        .join("");
    sel.onchange = () => {
      if (sel.selectedIndex) {
        const line = s.branches.splice(+sel.value, 1)[0];
        s.branches.unshift(s.line);
        replace(line);
      }
    };
    el.after(sel);
  }
}
$("tools").innerHTML =
  btn("newGame", "+ New Game", "primary") + icon("appearance", "Appearance") + icon("settings", "Settings");
$("newGame").onclick = () => play.newGame();
$("appearance").onclick = () => A.settings.open(1, true);
$("settings").onclick = () => A.settings.open(0);
const acts = {
  flip: [
    "Flip (F)",
    () => {
      s.flip = !s.flip;
      board.draw();
    },
  ],
  first: ["Start", () => go(0)],
  prev: ["Previous", () => go(s.ply - 1)],
  next: ["Next", () => go(s.ply + 1)],
  last: ["End", () => go(Infinity)],
  copy: ["Copy FEN", () => copy(s.x.fen)],
  paste: [
    "Paste FEN or PGN",
    async () => {
      if (
        s.live &&
        cfg.confirm &&
        !(await ask(s.mode ? "End the current game to paste?" : "Pause this game and paste into Free Analysis?"))
      )
        return;
      if (!s.mode) {
        if (s.edit) return $("fenPaste").click();
        return play.loadPosition(await navigator.clipboard.readText());
      }
      await importGame(await navigator.clipboard.readText());
      show(s.mode, 0);
    },
  ],
  editor: ["Board editor", () => show(s.mode, 2)],
};
$("actions").innerHTML = Object.entries(acts)
  .map(([id, [label]]) => icon(id, label))
  .join("");
for (const [id, [, fn]] of Object.entries(acts)) $(id).onclick = fn;
document.onkeydown = (e) => {
  if (
    document.querySelector(".fly, .prompt[open]") ||
    $("popup").open ||
    /INPUT|SELECT|TEXTAREA/.test(e.target.tagName)
  )
    return;
  if (!s.mode && e.ctrlKey && e.key === "n") {
    e.preventDefault();
    return play.newGame();
  }
  const key = {
    ArrowLeft: "prev",
    ArrowRight: "next",
    ArrowUp: "first",
    ArrowDown: "last",
    f: "flip",
    c: e.ctrlKey ? "copy" : "",
  }[e.key];
  if (key) {
    e.preventDefault();
    acts[key][1]();
  }
  if (
    e.code === "Space" &&
    s.mode &&
    !s.tab &&
    !e.target.matches("button:focus-visible")
  ) {
    e.preventDefault();
    $("go")?.click();
  }
};
$("user").onclick = () => show(0, 0);
$("uci").onclick = () => show(1, 0);
document.body.inert = true;
$("status").textContent = "Preparing board…";
try {
  await replace(s.line, false);
} catch (e) {
  toast(String(e));
  await replace({ fen: s.start, moves: [] }, false);
}
document.body.inert = false;
uci.connect();
