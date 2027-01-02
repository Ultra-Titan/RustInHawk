import { configure } from "./setup.js";
export function match(A) {
  const {
    s,
    cfg,
    $,
    save,
    call,
    esc,
    toast,
    show,
    render,
    replace,
    listen,
    write,
  } = A;
  let home,
    following = true;
  const selected = () => s.games[s.spectate];
  function detach() {
    s.spectate = null;
    following = false;
  }
  async function watch(id) {
    const game = s.games[id];
    if (!game) return;
    if (s.live) return toast("Finish the current game before watching");
    if (s.spectate == null)
      home = { line: s.line, branches: s.branches, ply: s.ply };
    s.spectate = id;
    following = true;
    s.branches = [];
    await replace(game.line, false);
  }
  function follow() {
    following = s.ply === s.line.moves.length;
  }
  async function branch() {
    const line = structuredClone(A.visible());
    line.samples = line.samples?.slice(0, line.moves.length);
    line.result = "*";
    delete line.headers.Termination;
    delete line.headers.Result;
    detach();
    s.branches = cfg.branches = [];
    await replace(line);
    show(1, 0);
    A.uci.analyze();
  }
  async function leave() {
    detach();
    if (home) {
      const last = home;
      home = null;
      s.branches = last.branches;
      await replace(last.line, false);
      await A.go(last.ply);
    }
    show(1, 0);
  }
  async function start(config, tournament) {
    A.uci.stop();
    s.running = true;
    s.session = config.session;
    s.spec = config;
    s.standing = null;
    s.games = {};
    s.tour = tournament;
    s.pausedMatch = false;
    if (s.spectate != null) detach();
    s.autoWatch = true;
    if (tournament) cfg.tournament = true;
    save();
    try {
      await call("background", { key: "match", config });
    } catch (e) {
      s.running = false;
      throw e;
    }
    $("popup").close();
    show(1, tournament ? 1 : 0);
  }
  listen("game", async ({ payload: g }) => {
    if (g.session !== s.session) return;
    g.anchor = performance.now();
    g.line.fen ||= s.start;
    s.games[g.id] = g;
    if (g.done) {
      cfg.games.unshift(g.line);
      cfg.games.length = Math.min(cfg.games.length, 60);
      save();
    }
    if (s.autoWatch) {
      s.autoWatch = false;
      await watch(g.id);
    } else if (g.id === s.spectate && following && !s.edit) {
      if (!g.waiting && s.line.moves.length < g.line.moves.length)
        A.board.sound(g.line.moves.at(-1), g.line.result);
      await replace(g.line, false);
    } else update();
  });
  listen("standing", ({ payload: x }) => {
    if (x.session === s.session) {
      s.standing = x;
      update();
    }
  });
  function update() {
    const x = s.standing,
      v = x?.stats,
      p = s.spec?.profiles || [],
      f = (n) => (Number.isFinite(n) ? n.toFixed(2) : "–");
    if ($("standings"))
      $("standings").innerHTML = x
        ? `<div class="row spread"><h3>Standings</h3><small>${x.games} / ${x.total} games</small></div>${p.map((a, i) => `<div class="row spread"><span>${i + 1} · ${esc(a.name)}</span><b>${x.points[i] / 2} / ${x.played[i]}</b></div>`).join("")}${p.length === 2 ? `<div class="row spread"><strong>Elo ${v.counts.some(Boolean) ? f(v.elo) : "pending"}${Number.isFinite(v.error) ? " ± " + f(v.error) : ""}</strong><span>LOS ${v.los == null ? "more games needed" : f(v.los * 100) + "%"}</span></div><div class="row spread"><small>${v.counts.join(" / ")}</small><b>LLR ${f(v.llr)} ${v.decision}</b></div><progress max="${v.hi - v.lo}" value="${Math.max(0, v.llr - v.lo)}"></progress>` : ""}`
        : s.running
          ? "Waiting for the first result"
          : "No completed rounds";
    if ($("gameList")) {
      $("gameList").innerHTML = Object.values(s.games)
        .map(
          (g) =>
            `<button data-id="${g.id}" class="row spread ${s.spectate === g.id ? "picked" : ""}"><b>#${g.id + 1}</b><span>${esc(g.line.headers.White)} · ${esc(g.line.headers.Black)}</span><strong>${g.done ? g.line.result : "Ply " + g.line.moves.length}</strong></button>`,
        )
        .join("");
      $("gameList")
        .querySelectorAll("button")
        .forEach((b) => (b.onclick = () => watch(+b.dataset.id)));
    }
    if ($("statusGame")) $("statusGame").textContent = caption();
  }
  function caption() {
    const g = selected();
    if (!g) return "";
    return g.done
      ? g.line.result + " · " + g.line.headers.Termination
      : g.waiting
        ? "Paused"
        : !following
          ? "History · live at " + g.line.moves.length
          : (g.side ? "Black" : "White") +
            (g.human ? " to play" : " thinking…");
  }
  function strip() {
    if (!selected()) return "";
    return '<div class="liveStrip row"><b id="statusGame"></b><button id="watchLive">Latest</button><button id="fork">Branch & analyze</button><button id="detach">Leave</button></div>';
  }
  function bind() {
    if ($("fork")) {
      $("fork").onclick = branch;
      $("watchLive").onclick = () => watch(s.spectate);
      $("detach").onclick = leave;
    }
    update();
  }
  async function exportGames() {
    const pgn = s.standing?.file
      ? await call("match_pgn", { file: s.standing.file })
      : (
          await Promise.all(
            Object.values(s.games)
              .filter((g) => g.done)
              .map(async (g) => (await call("snapshot", { line: g.line })).pgn),
          )
        ).join("\n\n");
    if (!pgn) return toast("No completed games");
    await write(pgn, "pgn");
  }
  async function stop() {
    await call("cancel", { key: "match" });
    s.running = false;
    s.session = null;
    for (const g of Object.values(s.games))
      if (!g.done) {
        g.waiting = true;
        g.stopped = true;
      }
    render();
  }
  async function adjudicate(result, reason) {
    if (!selected() || s.tour) return;
    await stop();
    const g = selected();
    g.done = true;
    g.line.result = result;
    g.line.headers.Termination = reason;
    await watch(g.id);
    cfg.games.unshift(g.line);
    save();
    if (s.spec.autosave)
      await call("autosave", { folder: cfg.folder, text: s.full.pgn });
  }
  function panel() {
    $("pane").innerHTML =
      `<div class="row equal"><button id="workspace">Analysis</button><button id="tourSetup" class="primary">${s.running ? "Stop tournament" : "New tournament…"}</button></div>
 <div id="standings" class="stack card"></div>
 <div class="row spread"><h3>Games</h3><button id="saveGames">Export PGN…</button></div><div class="stack" id="gameList"></div>${strip()}<div class="moves fill" id="moves"></div>`;
    $("tourSetup").onclick = () => (s.running ? stop() : configure(A, true));
    $("workspace").onclick = () => show(1, 0);
    $("saveGames").onclick = exportGames;
    A.moveList();
    bind();
  }
  function human(u) {
    const g = selected();
    if (
      !g ||
      !g.human ||
      !following ||
      g.done ||
      g.waiting ||
      !s.x.legal.includes(u)
    )
      return;
    g.human = false;
    call("match_control", { action: "play:" + g.line.moves.length + ":" + u });
  }
  return {
    start,
    panel,
    watch,
    follow,
    branch,
    leave,
    strip,
    bind,
    exportGames,
    human,
    detach,
    selected,
    stop,
    adjudicate,
  };
}
