import { people, portrait } from "./coach.js";
import { glyph } from "./controls.js";
export const palettes = [
  ["Slate", "#c1ccd4", "#5b7083"],
  ["Walnut", "#f0d4ad", "#976449"],
  ["Parchment", "#ede7cf", "#899b77"],
  ["Midnight", "#b5cbe1", "#406080"],
  ["Classic green", "#ececd1", "#56816b"],
  ["Charcoal", "#c7c6c3", "#68696c"],
  ["Maple", "#fae1ac", "#bc8754"],
  ["Ocean", "#cee3df", "#508182"],
];
const control = {
  kind: 0,
  base: 300000,
  inc: 0,
  moves: 40,
  second: 900000,
  repeat: true,
  limit: 12,
};
export const defaults = {
  light: false,
  accent: "#ff7738",
  coords: 0,
  speed: 160,
  highlight: 0,
  volume: 0.5,
  person: 1,
  voice: "",
  rate: 1,
  pitch: 1,
  speechVolume: 0.9,
  autoReview: false,
  autoGame: false,
  muted: false,
  autoSave: true,
  folder: "",
  confirm: true,
  premoves: true,
  queen: false,
  confirmMove: false,
  bookDepth: 24,
  autoApply: false,
  tc: [control, control],
  startup: 0,
};
const types = [
  "Time + increment",
  "Moves in time · tournament",
  "Fixed time per move",
  "Fixed depth",
  "Fixed nodes",
  "Untimed",
];
// Period notation is moves/minutes. Increment presets use explicit seconds.
const presets = [
  ...[1, 2, 4, 5, 10, 15, 20, 30, 40, 60, 90, 120].map(minutes => [
    "40/" + minutes + " · 40 moves in " + minutes + " min",
    {kind:1, moves:40, base:minutes*60000}
  ]),
  ["40/90 then 30 min + 30s per move", {kind:1, moves:40, base:5400000, repeat:false, second:1800000, inc:30000}],
  ...[[1,.01],[3,.03],[5,.05],[10,.1],[15,.15],[30,.3],[60,.6],[60,1],[120,1],[180,2],[300,3],[600,5],[900,10]].map(([base,inc])=>[
    base+"+"+inc+" · seconds", {base:base*1000,inc:Math.round(inc*1000)}
  ]),
  ...[1,3,5,10,15,30].map(m=>[m+" min · no increment",{base:m*60000}]),
  ...[100,500,1000,5000].map(limit=>[limit+" ms / move",{kind:2,limit}]),
  ...[8,12,16,20].map(limit=>["Depth "+limit,{kind:3,limit}]),
  ...[10000,100000,1000000,10000000].map(limit=>[limit.toLocaleString()+" nodes",{kind:4,limit}])
]
const quick=["40/15","40/4","120+1","10+0.1","3m+2s","Depth 12"]
const duration=ms=>ms%60000?ms/1000+"s":ms/60000+"m"
function label(t) {
  return [
    (t.base % 60000 ? t.base / 1000 + "s" : t.base / 60000 + "m") +
      " + " +
      t.inc / 1000 +
      "s",
    t.moves+" moves / "+duration(t.base)+(t.repeat?" · repeat":" then "+duration(t.second))+(t.inc?" + "+t.inc/1000+"s":""),
    t.limit / 1000 + "s / move",
    "Depth " + t.limit,
    t.limit.toLocaleString() + " nodes",
    "Untimed",
  ][t.kind];
}
export const timeLabel = (tc) =>
  tc
    .map(label)
    .filter((x, i, a) => !i || x !== a[0])
    .join("  /  ");
export function settings(A) {
  const { $, cfg, s, opts, pick, esc, save, call, toast, board } = A,
    d = $("popup");
  function skin() {
    document.body.dataset.theme = cfg.light ? 2 : 0;
    document.body.dataset.coords = cfg.coords;
    document.body.dataset.mark = cfg.highlight;
    const [_, l, b] = palettes[cfg.board] || palettes[0];
    for (const [k, v] of Object.entries({
      light: l,
      dark: b,
      accent: cfg.accent,
    }))
      document.body.style.setProperty("--" + k, v);
    $("eval").hidden = !cfg.bar;
    document.body.classList.toggle("noBar", !cfg.bar);
    document.body.classList.toggle("studio", !!s.mode);
    $("graph")?.redraw?.();
    if (s.full) A.windows.refresh();
  }
  function modal(title, body, cls = "") {
    d.className = cls;
    d.innerHTML = `<div class="head row"><h2>${title}</h2><button id="close" class="icon push" title="Close">${glyph("close")}</button></div>${body}`;
    if (!d.open) d.showModal();
    $("close").onclick = () => d.close();
  }
  function tc(value, done, back = false) {
    let pair = structuredClone(value),
      odds = JSON.stringify(value[0]) !== JSON.stringify(value[1]);
    function draw() {
      const field = (i, k, l, v, min = 0, step = 1) =>
        `<label>${l}<input type="number" min="${min}" step="${step}" data-i="${i}" data-k="${k}" value="${v}" required></label>`;
      const side = (
        t,
        i,
      ) => `<section class="stack card"><h3>${odds ? (i ? "Black" : "White") : "Both sides"}</h3><label>Testing preset<select id="preset${i}">${opts(["Choose or search…",...presets.map(([name])=>name)],0)}</select></label><label>Control type<select id="kind${i}">${opts(types, t.kind)}</select></label>${t.kind < 2 ? `<div class="row equal">${field(i, "minutes", "Minutes", Math.floor(t.base / 60000))}${field(i, "seconds", "Seconds", (t.base % 60000) / 1000, 0, 0.001)}</div>${field(i, "inc", "Increment · seconds", t.inc / 1000, 0, 0.001)}` : t.kind === 5 ? "<small>Engines think until you choose Move now in the Game menu or play panel.</small>" : field(i, "limit", ["", "", "Seconds per move", "Depth · plies", "Node limit"][t.kind], t.kind === 2 ? t.limit / 1000 : t.limit, t.kind === 2 ? 0.001 : 1, t.kind === 2 ? 0.001 : 1)}
 ${t.kind === 1 ? field(i, "moves", "Moves per period", t.moves, 1) + `<label class="row"><input id="repeat${i}" type="checkbox" ${t.repeat ? "checked" : ""}>Repeat period and carry unused time</label>` + (!t.repeat ? field(i, "second", "Final stage · seconds", t.second / 1000, 0.001, 0.001) : "") : ""}</section>`;
      modal(
        "Time control",
        `<form class="content stack" id="timeForm"><div class="row chips">${quick.map((l,i)=>`<button type="button" id="chip${i}">${l}</button>`).join("")}</div><small>40/15 = 40 moves in 15 minutes · 120+1 = 120 seconds + 1 second per move</small><label class="row"><input id="odds" type="checkbox" ${odds ? "checked" : ""}>Different time controls for White and Black</label><div class="columns ${odds ? "two" : ""}">${pair
          .slice(0, odds ? 2 : 1)
          .map(side)
          .join(
            "",
          )}</div><button class="primary">Apply time control</button></form>`,
        "timeWindow",
      );
      $("timeForm").oninput = (e) => {
        const { i, k } = e.target.dataset;
        if (!k) return;
        const t = pair[i],
          v = +e.target.value;
        if (["minutes", "seconds"].includes(k))
          t.base = Math.round(
            (+d.querySelector('[data-i="' + i + '"][data-k=minutes]').value *
              60 +
              +d.querySelector('[data-i="' + i + '"][data-k=seconds]').value) *
              1000,
          );
        else
          t[k] = Math.round(
            v *
              (["second", "inc"].includes(k) || (k === "limit" && t.kind === 2)
                ? 1000
                : 1),
          );
      };
      $("odds").onchange = () => {
        odds = !odds;
        if (odds) pair[1] = { ...pair[0] };
        draw();
      };
      pair.forEach((t, i) => {
        if (!$("kind" + i)) return;
        $("preset"+i).onchange=e=>{
          const selected=presets[+e.target.value-1]
          if(selected){pair[i]={...control,...selected[1]};draw()}
        }
        $("kind" + i).onchange = (e) => {
          t.kind = +e.target.value;
          t.limit = [12, 12, 1000, 12, 100000, 12][t.kind];
          draw();
        };
        if ($("repeat" + i))
          $("repeat" + i).onchange = () => {
            t.repeat = !t.repeat;
            draw();
          };
      });
      $("timeForm").querySelector(".chips").hidden=odds
      quick.forEach((name,i)=>{
        $("chip"+i).onclick=()=>{
          const key=name==="3m+2s"?"180+2":name
          const [,preset]=presets.find(([title])=>title.split(" · ")[0]===key)
          pair=pair.map(()=>({...control,...preset}))
          draw()
        }
      })
      $("timeForm").onsubmit = async (e) => {
        e.preventDefault();
        if (!odds) pair[1] = { ...pair[0] };
        try {
          await call("budget", {
            controls: pair,
            left: [1, 1],
            side: 0,
            played: 0,
          });
        } catch {
          return toast("Enter valid, positive limits");
        }
        d.close();
        done(pair);
        if (back) open(3);
      };
    }
    draw();
  }
  const pages = [
    "General",
    "Appearance",
    "Sound & Coach",
    "Game & Time",
    "Openings & Tables",
    "Shortcuts",
  ];
  const toggle = (k, t) =>
    `<label class="setting">${t}<input type="checkbox" data-key="${k}" ${cfg[k] ? "checked" : ""}></label>`;
  const slide = (k, t, min = 0, max = 1, step = 0.05) =>
    `<label>${t}<input data-key="${k}" type="range" min="${min}" max="${max}" step="${step}" value="${cfg[k]}"></label>`;
  const select = (k, t, list) =>
    `<label>${t}<select data-key="${k}">${opts(list, cfg[k])}</select></label>`;
  const path = (k, t) =>
    `<label>${t}</label><div class="row"><input class="grow" id="path${k}" data-key="${k}" value="${esc(cfg[k])}" placeholder="Default"><button data-path="${k}">Browse…</button></div>`;
  const apply = () => {
    let count = 0;
    for (const p of cfg.profiles)
      if (p.options?.some((o) => o.name === "SyzygyPath")) {
        p.values.SyzygyPath = cfg.tables;
        count++;
      }
    save();
    toast("Updated " + count + " profiles for next launch");
  };
  function open(n = 0, preview = false) {
    pages[2] = s.mode ? "Sound" : "Sound & Coach";
    const content = [
      () =>
        select("startup", "Open HawkBench in", ["User Mode", "UCI Mode"]) +
        toggle("autoSave", "Save completed games automatically") +
        path("folder", "PGN output folder") +
        toggle("confirm", "Confirm actions that end a game"),
      () => `<div class="row spread"><div class="seg">${["Dark", "Light"].map((l, i) => `<button data-light="${i}" class="${i == cfg.light ? "on" : ""}">${glyph(i ? "light" : "dark")} ${l}</button>`).join("")}</div><div class="row">${["#ff7738", "#e6ac45", "#47c49c", "#68b4ef"].map((v) => `<button aria-label="Accent ${v}" class="swatch ${cfg.accent === v ? "picked" : ""}" style="background:${v}" data-accent="${v}"></button>`).join("")}</div></div>
 <h3>Board palette</h3><div class="picker">${palettes.map(([l, a, b], i) => `<button data-board="${i}" class="${cfg.board === i ? "picked" : ""}"><div class="sample" style="--a:${a};--b:${b}"></div>${l}</button>`).join("")}</div><h3>Chess pieces</h3><div class="picker">${board.sets.map((v, i) => `<button data-set="${i}" class="${cfg.set === i ? "picked" : ""}"><div class="pieces">${["wK", "bN", "wQ"].map((p) => `<img src="assets/pieces/${v}/${p}.svg">`).join("")}</div>${v}</button>`).join("")}</div>
 <div class="row equal">${select("coords", "Coordinates", ["Inside", "Outside", "Off"])}${select("highlight", "Last move", ["Amber", "Blue", "Off"])}</div>${slide("speed", "Piece animation · instant to slow", 0, 500, 10)}${toggle("bar", "Evaluation bar")}`,
      () =>
        toggle("sound", "Board sounds") +
        slide("volume", "Move, capture, castle and check volume") +
        (s.mode
          ? ""
          : `<div class="picker three">${people.map((p, i) => `<button data-person="${i}" class="${i === cfg.person ? "picked" : ""}">${portrait(i, "Great")}${p}</button>`).join("")}</div><label>Narrator<select id="voices"></select></label><div class="row equal">${slide("rate", "Rate", 0.5, 2)}${slide("pitch", "Pitch", 0.5, 1.6)}${slide("speechVolume", "Volume")}</div>${toggle("autoReview", "Read review notes")}${toggle("autoGame", "Announce moves during play")}<button id="testVoice">${glyph("sound")} Test voice</button>`),
      () =>
        `<button id="baseTime">${glyph("clock")} Default · ${timeLabel(cfg.tc)}</button>` +
        toggle("premoves", "Allow premoves") +
        toggle("queen", "Promote to queen automatically") +
        toggle("confirmMove", "Confirm moves in live games"),
      () =>
        path("book", "Polyglot opening book") +
        `<label>Book depth · plies<input type="number" min="0" data-key="bookDepth" value="${cfg.bookDepth}"></label>` +
        toggle("explorer", "Show opening explorer") +
        "<hr><h3>Syzygy · 3–5 pieces</h3>" +
        path("tables", "Tablebase folder") +
        `<small>Official Lichess WDL and DTZ · 290 files · MD5 verification</small><progress id="downloadBar" max="290" value="${s.downloaded || 0}"></progress><small id="progress">${esc(s.progress || "Ready to verify existing files")}</small><div class="row"><button id="download">Download / resume</button><button id="pauseTables">Pause</button><button id="cancel">Cancel</button><button id="apply">Apply to engines</button></div>` +
        toggle("autoApply", "Apply to compatible engines after verification"),
      () =>
        Object.entries({
          "Ctrl + N": "New game",
          "Ctrl + O": "Open PGN",
          "Ctrl + S": "Save PGN",
          "Ctrl + C / V": "Copy / paste position",
          "Ctrl + Z / Y": "Previous / next ply",
          "Ctrl + ,": "Settings",
          Space: "Toggle analysis",
          F: "Flip board",
          "←  →": "Step through moves",
          "↑  ↓": "First / last position",
          "Right drag": "Arrow · Shift green, Alt blue, Ctrl red",
        })
          .map(([k, v]) => `<div class="row spread"><kbd>${k}</kbd>${v}</div>`)
          .join(""),
    ][n]();
    modal(
      preview ? "Board & pieces" : "Settings",
      `<div class="settingsGrid"><div class="rail">${pages.map((t, i) => `<button data-page="${i}" class="${n === i ? "selected" : ""}">${glyph(["gear", "grid", "sound", "clock", "book", "keys"][i])}${t}</button>`).join("")}</div><section class="content stack"><h2>${pages[n]}</h2>${content}</section></div>`,
      preview ? "previewWindow" : "settingsWindow",
    );
    d.querySelectorAll("[data-key]").forEach((el) => {
      el.oninput = el.onchange = () => {
        let k = el.dataset.key;
        cfg[k] =
          el.type === "checkbox"
            ? el.checked
            : el.type === "text"
              ? el.value
              : +el.value;
        save();
        skin();
        if (k === "coords") board.draw();
        if (k === "explorer" && s.mode && !s.tab) A.render();
      };
    });
    d.querySelectorAll("[data-page]").forEach(
      (b) => (b.onclick = () => open(+b.dataset.page)),
    );
    for (const k of ["light", "accent", "board", "person", "set"])
      d.querySelectorAll("[data-" + k + "]").forEach(
        (b) =>
          (b.onclick = () => {
            cfg[k] =
              k === "accent"
                ? b.dataset[k]
                : k === "light"
                  ? !!+b.dataset[k]
                  : +b.dataset[k];
            save();
            skin();
            board.draw();
            open(n, preview);
          }),
      );
    d.querySelectorAll("[data-path]").forEach(
      (b) =>
        (b.onclick = async () => {
          const k = b.dataset.path,
            v = await pick(k === "book" ? "bin" : "", k !== "book");
          if (v) {
            cfg[k] = $("path" + k).value = v;
            save();
          }
        }),
    );
    if (n === 2 && !s.mode) {
      const refresh = () => {
        if (!$("voices")) return;
        const el = $("voices");
        el.replaceChildren(new Option("Automatic · " + people[cfg.person], ""));
        for (const v of A.voice.voices()) el.add(new Option(v.name, v.name));
        el.value = cfg.voice;
        el.onchange = () => {
          cfg.voice = el.value;
          save();
        };
      };
      refresh();
      if (window.speechSynthesis) speechSynthesis.onvoiceschanged = refresh;
      $("testVoice").onclick = () =>
        A.voice.speak("Look at the knight on c7. It forks the king and rook.");
    }
    if (n === 3)
      $("baseTime").onclick = () =>
        tc(
          cfg.tc,
          (v) => {
            cfg.tc = v;
            save();
          },
          true,
        );
    if (n === 4) {
      $("apply").onclick = apply;
      $("download").onclick = () => {
        if (cfg.tables) {
          $("progress").textContent = "Verifying files…";
          call("background", { key: "tables", config: cfg.tables });
        }
      };
      for (const id of ["pauseTables", "cancel"])
        $(id).onclick = () => {
          call("cancel", { key: "tables" });
          s.progress = $("progress").textContent =
            (id === "cancel" ? "Cancelled" : "Paused") +
            " · partial files retained";
        };
    }
  }
  return { open, skin, modal, tc, apply };
}
