import { configure } from "./setup.js";
import { utilities } from "./utilities.js";
import { menu, glyph } from "./controls.js";
import { manager } from "./manager.js";
import { exportTree } from "./tree.js";
export function desktop(A) {
  const {
    $,
    cfg,
    s,
    save,
    esc,
    call,
    load,
    write,
    copy,
    pick,
    show,
    render,
    profile,
    toast,
    replace,
    uci,
    play,
    settings,
  } = A;
  const base = {
    bar: true,
    graph: true,
    analysis: true,
    moves: true,
    tournament: false,
    console: false,
    plates: true,
    explorer: true,
    width: 465,
    height: 205,
    lines: 182,
    dock: 182,
  };
  const panels = {
    bar: "Eval bar",
    graph: "Eval graph",
    analysis: "Engine lines",
    moves: "Move list",
    tournament: "Tournament & SPRT",
    console: "UCI console",
    plates: "Game info & clocks",
    explorer: "Opening explorer",
  };
  const pgn = () => exportTree(call, s.line, s.full, s.branches);
  const check = () =>
    !s.live || !cfg.confirm || A.ask("End your current game?");
  const tools = utilities(A);
  const fresh = () => configure(A);
  const startMatch = (n = 2, sprt = false) => configure(A, true, n - 2, sprt);
  const single = () => s.running && !s.tour && A.match.selected();
  const loadGame = async (ext) => {
    if (!(await check())) return;
    const t = await load(ext);
    if (t) {
      await A.importGame(t);
      show(1, 0);
    }
  };
  const pauseMatch = () => {
    s.pausedMatch = !s.pausedMatch;
    call("match_control", { action: s.pausedMatch ? "pause" : "resume" });
    toast(s.pausedMatch ? "Pausing after current moves" : "Tournament resumed");
  };
  const reset = () => {
    A.windows.closeAll();
    Object.assign(cfg, base);
    save();
    show(1, 0);
  };
  const settingsAt = (n) => () => settings.open(n);
  const bind = (name, fn, key, icon) => [name, fn, key, icon];
  const menus = () => ({
    File: [
      bind("New game", fresh, "Ctrl+N", "plus"),
      ["Open PGN…", () => loadGame("pgn"), "Ctrl+O", "folder"],
      ["Save PGN…", async () => write(await pgn(), "pgn"), "Ctrl+S", "file"],
      ["Import FEN…", () => loadGame("fen")],
      ["Export FEN…", () => write(s.x.fen, "fen")],
      ["Export PGN…", async () => write(await pgn(), "pgn")],
      [],
      [
        "Recent games",
        () => {
          settings.modal(
            "Recent games",
            '<section class="content stack" id="recentList"></section>',
          );
          const list = $("recentList");
          if (!cfg.games.length) list.textContent = "No saved games yet";
          cfg.games.forEach((l) => {
            const b = document.createElement("button");
            b.textContent =
              l.headers.White + " – " + l.headers.Black + "  ·  " + l.result;
            b.onclick = async () => {
              if (!(await check())) return;
              $("popup").close();
              s.branches = cfg.branches = [];
              replace(structuredClone(l));
            };
            list.append(b);
          });
        },
        "",
        "clock",
      ],
      [
        "Quit",
        async () => {
          if (await check()) call("quit");
        },
        "Alt+F4",
        "close",
      ],
    ],
    Edit: [
      ["Copy FEN", () => $("copy").click(), "Ctrl+C", "copy"],
      ["Paste FEN / PGN", () => $("paste").click(), "Ctrl+V"],
      ["Copy PGN", async () => copy(await pgn()), "", "copy"],
      ["Board editor", () => show(1, 2), "", "grid"],
      ["Game info · PGN tags…", tools.tags, "Ctrl+I", "file"],
      [],
      [
        "Undo",
        () => (s.live ? play.undo() : A.go(s.ply - 1)),
        "Ctrl+Z",
        "reset",
      ],
      ["Redo", () => A.go(s.ply + 1), "Ctrl+Y"],
    ],
    Game: [
      ["New game…", fresh, "Ctrl+N", "play"],
      ["New match", () => startMatch(), "", "trophy"],
      ["Flip board", () => $("flip").click(), "F", "reset"],
      [
        "Adjudicate…",
        s.live || single()
          ? () => {
              settings.modal(
                "Adjudicate game",
                `<section class="content row equal">${["1-0", "1/2-1/2", "0-1"].map((v) => `<button data-result="${v}">${v}</button>`).join("")}</section>`,
              );
              document.querySelectorAll("[data-result]").forEach(
                (b) =>
                  (b.onclick = () => {
                    $("popup").close();
                    if (single())
                      A.match.adjudicate(
                        b.dataset.result,
                        "Manual adjudication",
                      );
                    else play.end(b.dataset.result);
                  }),
              );
            }
          : null,
      ],
      [
        "Offer draw",
        s.live
          ? play.draw
          : single()
            ? () => A.match.adjudicate("1/2-1/2", "Draw by agreement")
            : null,
      ],
      [
        "Resign",
        s.live
          ? play.resign
          : single()
            ? () =>
                A.match.adjudicate(single().side ? "1-0" : "0-1", "Resignation")
            : null,
      ],
      [
        s.paused || s.pausedMatch ? "Resume" : "Pause",
        s.live ? play.pause : single() ? pauseMatch : null,
        "",
        "pause",
      ],
      [
        "Move now",
        s.live
          ? () => call("send", { text: "stop" })
          : single()
            ? () => call("match_control", { action: "force" })
            : null,
      ],
    ],
    Engines: [
      [
        "Analyze position",
        () => {
          cfg.analysis = true;
          show(1, 0);
          if (!s.analyzing) uci.analyze();
        },
        "Space",
        "play",
      ],
      ["Stop search", s.analyzing ? uci.stop : null, "", "pause"],
      ["Kill analysis engines", s.live ? null : uci.kill, "", "close"],
      ["Manage engines…", () => manager(A), "Ctrl+E", "engine"],
      [
        "Quick switch",
        !s.live
          ? () =>
              menu(
                $("Engines"),
                cfg.profiles.map((p, i) => [
                  p.name,
                  () => {
                    cfg.index = i;
                    save();
                    uci.connect();
                    render();
                  },
                  "",
                  "engine",
                  i === cfg.index,
                ]),
                true,
              )
          : null,
      ],
      [
        "Load EvalFile…",
        !s.live && profile()
          ? async () => {
              const f = await pick("nnue");
              if (f) {
                profile().values.EvalFile = f;
                cfg.recent = [f, ...cfg.recent.filter((x) => x !== f)].slice(
                  0,
                  10,
                );
                save();
                uci.connect();
                render();
              }
            }
          : null,
        "",
        "folder",
      ],
      [
        "Reload engine",
        s.live
          ? null
          : () => {
              uci.connect();
              render();
            },
        "",
        "reset",
      ],
      [
        "Clear hash",
        s.live
          ? null
          : () => call("send", { text: "setoption name Clear Hash" }),
      ],
    ],
    Tournament: [
      ["New tournament…", () => startMatch(4), "", "trophy"],
      ["Gauntlet…", () => startMatch(3)],
      ["SPRT…", () => startMatch(2, true), "", "chart"],
      [],
      [
        s.pausedMatch ? "Resume tournament" : "Pause tournament",
        s.running ? pauseMatch : null,
        "",
        "pause",
      ],
      [
        "Move now · all boards",
        s.running ? () => call("match_control", { action: "force" }) : null,
      ],
      [
        "Stop tournament",
        s.running
          ? async () => {
              await A.match.stop();
              s.running = false;
              render();
            }
          : null,
        "",
        "close",
      ],
      ["Export tournament PGN…", s.standing ? A.match.exportGames : null],
      [
        "View standings",
        () => {
          cfg.tournament = true;
          save();
          show(1, 1);
        },
      ],
    ],
    View: [
      ["Analysis workspace", () => show(1, 0), "", "engine"],
      [
        "Evaluation history ↗",
        () => A.windows.pop("graph"),
        "Ctrl+G",
        "chart",
      ],
      ["Console ↗", () => A.windows.pop("console"), "", "command"],
      [
        "Move annotations",
        () => {
          cfg.inline = cfg.inline === false;
          save();
          render();
        },
        "",
        "lines",
        cfg.inline !== false,
      ],
      [],
      ...Object.entries(panels).map(([k, v]) => [
        v,
        () => toggle(k),
        "",
        "view",
        cfg[k],
      ]),
      [],
      [
        "Light mode",
        () => {
          cfg.light = !cfg.light;
          save();
          render();
        },
        "",
        "light",
        cfg.light,
      ],
      ["Board & pieces…", () => settings.open(1, true), "", "grid"],
      ["Reset default layout", reset, "", "reset"],
    ],
    Tools: [
      ["Settings…", settingsAt(0), "Ctrl+,", "gear"],
      ["Download Syzygy 3–5…", settingsAt(4)],
      ["Opening book manager…", tools.book, "", "book"],
      ["EPD test…", profile() ? tools.epd : null, "", "file"],
      [
        "Benchmark engine",
        profile()
          ? async () => {
              toast("Running depth 12…");
              const i = await call("benchmark", { profile: profile() });
              settings.modal(
                "Engine benchmark",
                `<div class="content">Starting position · depth 12<h2>${i.nps?.toLocaleString()} nodes/s</h2>${i.nodes?.toLocaleString()} nodes in ${i.time} ms</div>`,
              );
            }
          : null,
        "",
        "engine",
      ],
    ],
    Help: [
      ["Keyboard shortcuts", settingsAt(5), "", "keys"],
      [
        "About HawkBench",
        () =>
          settings.modal(
            "HawkBench",
            '<section class="content stack"><h3>UCI workbench · 0.1.0</h3>Ultra-Titan · GPL-3.0<br>Built with Tauri 2. Chess pieces and opening names from Lichess.</section>',
          ),
      ],
    ],
  });
  function toggle(k) {
    if (A.windows.opened(k)) return A.windows.dock(k);
    cfg[k] = !cfg[k];
    save();
    show(1, k === "tournament" && cfg[k] ? 1 : 0);
  }
  for (const k of Object.keys(menus())) {
    const b = document.createElement("button");
    b.textContent = b.id = k;
    b.onclick = () => menu(b, menus()[k]);
    $("desktop").append(b);
  }
  document.addEventListener(
    "keydown",
    (e) => {
      if (
        !s.mode ||
        document.querySelector(".fly, .prompt[open]") ||
        $("popup").open ||
        /INPUT|TEXTAREA/.test(e.target.tagName)
      )
        return;
      if (e.altKey && s.mode) {
        const k = Object.keys(menus()).find(
          (x) => x[0].toLowerCase() === e.key.toLowerCase(),
        );
        if (k) {
          e.preventDefault();
          $(k).click();
        }
      }
      if (!e.ctrlKey) return;
      const m = Object.values(menus())
        .flat()
        .find((x) => x[2] === "Ctrl+" + e.key.toUpperCase());
      if (m) {
        e.preventDefault();
        e.stopImmediatePropagation();
        m[1]?.();
      }
    },
    true,
  );
  function size() {
    const b = document.body.style;
    for (const [k, min, max] of [
      ["width", 365, innerWidth * 0.55],
      ["height", 185, innerHeight * 0.39],
      ["lines", 118, innerHeight * 0.5],
      ["dock", 150, innerHeight * 0.42],
    ])
      b.setProperty("--" + k, Math.max(min, Math.min(max, cfg[k])) + "px");
  }
  function split(el, k, sign = 1) {
    if (!el) return;
    el.tabIndex = 0;
    el.setAttribute("role", "separator");
    el.title = "Drag to resize";
    const horizontal = k === "width";
    const set = (v) => {
      cfg[k] = Math.max(
        horizontal ? 365 : k === "height" ? 185 : 115,
        Math.min(v, horizontal ? innerWidth * 0.55 : innerHeight * 0.45),
      );
      size();
    };
    el.onpointerdown = (e) => {
      const pane = {
        width: document.querySelector("aside"),
        height: $("panelgraph"),
        lines: $("panelanalysis"),
        dock: $("dock"),
      }[k];
      const start =
          pane?.[horizontal ? "offsetWidth" : "offsetHeight"] || cfg[k],
        axis = horizontal ? "clientX" : "clientY";
      el.setPointerCapture(e.pointerId);
      el.onpointermove = (v) => set(start + sign * (v[axis] - e[axis]));
      el.onlostpointercapture = () => {
        el.onpointermove = null;
        save();
      };
    };
    el.onkeydown = (e) => {
      if (e.key.startsWith("Arrow")) {
        e.stopPropagation();
        set(
          cfg[k] +
            sign * 10 * (["ArrowUp", "ArrowLeft"].includes(e.key) ? -1 : 1),
        );
        save();
      }
    };
  }
  split($("split"), "width", -1);
  split($("dockGrip"), "dock", -1);
  window.addEventListener("resize", size);
  function header(k, icon) {
    const pop = ["console", "graph"].includes(k)
      ? '<button class="icon push" title="Open in separate window" data-pop="' +
        k +
        '"><svg class="glyph" viewBox="0 0 24 24"><path d="M14 4H20V10M20 4L11 13M10 5H4V20H19V14"/></svg></button>'
      : "";
    return `<div class="panelHead">${glyph(icon)}${panels[k]}${pop}<button class="icon ${pop ? "" : "push"}" data-hide="${k}" title="Hide panel">${glyph("close")}</button></div>`;
  }
  function layout() {
    size();
    const work = s.mode && s.tab === 0;
    $("desktop").hidden = !s.mode;
    $("split").hidden = !s.mode;
    $("tabs").hidden = !!s.mode;
    document.body.classList.toggle("noPlates", !!s.mode && !cfg.plates);
    $("dock").hidden = !(s.mode && cfg.console && !A.windows.opened("console"));
    if ($("dock").hidden) $("dock").innerHTML = "";
    if (!$("dock").hidden && !$("terminal")) {
      $("dock").innerHTML =
        header("console", "command") + '<div id="terminal"></div>';
      uci.consolePanel($("terminal"));
    }
    $("dockGrip").hidden = $("dock").hidden;
    $("pane").classList.toggle("workspace", !!work);
    if (work) {
      for (const k of ["analysis", "moves", "graph", "explorer"])
        $("panel" + k).hidden = !cfg[k];
      $("panelgraph").hidden ||= A.windows.opened("graph");
      $("lineGrip").hidden = !(cfg.analysis && cfg.moves);
      $("graphGrip").hidden = $("panelgraph").hidden;
      split($("lineGrip"), "lines");
      split($("graphGrip"), "height", -1);
      if (cfg.tournament) $("quickMatch").hidden = false;
      document.querySelector("aside").hidden = ![
        "analysis",
        "moves",
        "graph",
        "explorer",
        "tournament",
      ].some((k) => cfg[k]);
      $("split").hidden = document.querySelector("aside").hidden;
    } else document.querySelector("aside").hidden = false;
    document
      .querySelectorAll("[data-pop]")
      .forEach((b) => (b.onclick = () => A.windows.pop(b.dataset.pop)));
    document
      .querySelectorAll("[data-hide]")
      .forEach((b) => (b.onclick = () => toggle(b.dataset.hide)));
  }
  return { header, layout, tags: tools.tags, manager: () => manager(A), base };
}
