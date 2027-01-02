import { glyph } from "./controls.js";
import { timeLabel } from "./settings.js";
import { exportTree, importTree } from "./tree.js";

// Preserve the live session separately. Analysis owns its line, annotations
// and branch list, so editing a variation never changes the paused game.
const fields = [
  "line", "full", "x", "branches", "notes", "metrics", "secondary", "timesByPly",
  "ply", "displayedPly", "side", "human", "local", "live", "finished", "paused", "times",
  "history", "controls", "count", "turnBase", "elapsed", "strength", "flip", "premove",
];

export function workspace(A, { interrupt, settle, turn }) {
  const { $, s, cfg, board, call, profile, render, show, btn, opts, esc, toast, uci } = A;
  let game, previous = 0, editorFlip, previousAnalysis, resume = false;
  let liveEval = false, arrow = true, revision = 0, timer, starting = false;
  let controls, side = 0, strength = 3250, painting;

  function suspend() {
    if (!s.live) return;
    if (!s.paused) {
      if (!settle()) return;
      s.elapsed += s.anchor - s.moveStart;
    }
    game = Object.fromEntries(fields.map(k => [k, s[k]]));
    game.index = cfg.index;
    s.live = s.local = s.paused = false;
    s.times = null;
    s.premove = "";
    for (const k of ["line", "branches", "metrics", "notes", "timesByPly", "full", "x"])
      s[k] = structuredClone(s[k]);
  }

  function leave(mode, tab) {
    if (s.moving || starting) return false;
    if (!mode && s.tab === tab && !(game && tab === 0)) return false;
    if (s.tab === 2) s.flip = editorFlip;
    if (!mode && tab === 2) {
      previous = s.tab;
      previousAnalysis = liveEval;
      editorFlip = s.flip;
    }
    clearTimeout(timer);
    clearInterval(painting);
    revision++;
    liveEval = false;
    if (!mode && tab !== 0) suspend();
    if (!s.live) interrupt();
    if (!mode && tab === 0 && game) {
      const { index, ...saved } = game;
      game = null;
      Object.assign(s, saved);
      cfg.index = index;
      cfg.last = s.line;
      cfg.branches = s.branches;
      s.moveStart = s.anchor = performance.now();
      A.save();
      resume = true;
    }
    board.clear();
    return true;
  }

  function enter() {
    if (!s.tab && game && !s.live) {
      leave(0, 0);
      render();
    }
    if (resume) {
      resume = false;
      if (!s.local) uci.connect(true);
      turn();
    }
  }

  function returnButton() {
    if (game && s.tab !== 2) {
      $("pane").insertAdjacentHTML("afterbegin",
        btn("backToGame", glyph("play") + " Game paused · Return to play", "resumeGame"));
      $("backToGame").onclick = () => show(0, 0);
    }
  }

  function cancelEditor() {
    show(0, previous);
    if (previous === 3 && previousAnalysis) toggleAnalysis();
  }

  async function loadPosition(text) {
    const id = ++revision;
    const { line, branches } = await importTree(call, text);
    if (id !== revision || s.mode || s.moving) return;
    if (s.tab !== 3) show(0, 3);
    if (s.tab !== 3) return;
    s.branches = cfg.branches = branches;
    await A.replace(line);
  }

  function copyActions() {
    $("pane").insertAdjacentHTML("beforeend",
      `<div class="row equal compact copyTools">${btn("copyFen", "Copy FEN")}${btn("copyPgn", "Copy PGN")}${btn("turnBoard", "Flip board")}</div>`);
    $("copyFen").onclick = () => A.copy(s.x.fen);
    $("copyPgn").onclick = async () => A.copy(await exportTree(call, s.line, s.full, s.branches));
    $("turnBoard").onclick = () => $("flip").click();
  }

  function home() {
    $("pane").innerHTML = `<div class="intro"><small class="tag">Local chess</small>
      <h2>Play a game</h2><p>Choose an engine or share the board.</p></div>
      ${btn("start", glyph("plus") + " New Game", "primary")}
      <div class="row equal">${btn("explore", glyph("chart") + " Free analysis") + btn("compose", glyph("grid") + " Board editor")}</div>
      <h3>${esc(s.x.opening || "Current position")}</h3>
      <div class="moves fill" id="moves"></div>`;
    $("start").onclick = () => newGame();
    $("explore").onclick = () => show(0, 3);
    $("compose").onclick = () => show(0, 2);
    A.moveList();
    copyActions();
    if (cfg.games.length) {
      $("pane").insertAdjacentHTML("beforeend", `<label>Saved games<select id="archive">${opts(
        cfg.games.map(l => `${l.headers?.White || "White"} - ${l.headers?.Black || "Black"}   ${l.result}`), 0)}
        </select></label>${btn("open", "Open in review")}`);
      $("open").onclick = async () => {
        s.branches = cfg.branches = [];
        await A.replace(structuredClone(cfg.games[+$("archive").value]));
        show(0, 1);
      };
    }
  }

  function newGame(fen = "") {
    if (s.moving || starting || $("gameSetup")) return;
    const dialog = document.createElement("dialog");
    dialog.id = "gameSetup";
    dialog.className = "prompt";
    const initial = fen || s.edit?.fen() || s.x.fen;
    let chosen = structuredClone(controls || cfg.tc);
    let choice = profile() && !(game?.local ?? s.local) ? cfg.index : cfg.profiles.length;
    let seat = side, level = strength;
    dialog.innerHTML = `<div class="head row"><h2>New Game</h2>
      <button id="dismissGame" class="icon push" aria-label="Cancel">${glyph("close")}</button></div>
      <section class="stack content">
        <label>Opponent<select id="opponent">${opts([...cfg.profiles.map(p => p.name), "Pass & Play"], choice)}</select></label>
        <div class="stack compact" id="opponentOptions">
          <div class="row spread"><label for="strength">Strength</label><b id="rating"></b></div>
          <input id="strength" type="range" min="800" max="3250" step="50" value="${level}">
          <div class="seg side">${["White", "Random", "Black"].map((t,i) => btn("side"+i,t)).join("")}</div>
        </div>
        ${btn("addPlayer", glyph("plus") + " Add engine")}
        <label>Time control<button class="timeBtn" id="tc">${glyph("clock")}<b></b><span class="push">Customize</span>${glyph("right")}</button></label>
        <div class="quickGame">${["Untimed","1+0","3+2","5+0","10+0","15+10"].map((v,i)=>btn("quick"+i,v)).join("")}</div>
        <label>Starting position<select id="initial">${opts(["Standard", "Current board", "Custom FEN"], fen ? 2 : 0)}</select></label>
        <textarea id="customFen" aria-label="Starting FEN" rows="2">${esc(initial)}</textarea>
        <small class="bad" role="alert" id="setupError"></small>
        ${btn("beginGame",glyph("play") + (s.live || game ? " Replace game and play" : " Start game"),"primary")}
      </section>`;
    document.body.append(dialog);
    dialog.onclose = () => dialog.remove();
    $("dismissGame").onclick = () => dialog.close();
    $("opponent").onchange = () => {
      choice = +$("opponent").value;
      $("opponentOptions").hidden = !cfg.profiles[choice];
    };
    $("opponent").onchange();
    $("addPlayer").onclick = async () => {
      const path = await A.pick("exe");
      if (!path) return;
      try {
        const p = { path, values: {} };
        Object.assign(p, await call("probe", {profile:p}));
        if (!dialog.open) return;
        const i = cfg.profiles.push(p)-1;
        $("opponent").innerHTML = opts([...cfg.profiles.map(p=>p.name), "Pass & Play"], i);
        $("opponent").onchange();
        A.save();
      } catch (e) { if (dialog.open) $("setupError").textContent = String(e); }
    };
    $("strength").oninput = () => {
      level = +$("strength").value;
      $("rating").textContent = level > 3200 ? "Full strength" : "Target " + level;
    };
    $("strength").oninput();
    for (let i=0; i<3; i++) $("side"+i).onclick = () => {
      seat = i;
      for (let j=0; j<3; j++) $("side"+j).classList.toggle("on", i===j);
    };
    $("side"+seat).click();
    const setTime = pair => {
      chosen = pair;
      dialog.querySelector("#tc b").textContent = timeLabel(pair);
    };
    setTime(chosen);
    $("tc").onclick = () => A.settings.tc(chosen, setTime);
    [[0,0],[1,0],[3,2],[5,0],[10,0],[15,10]].forEach(([minutes,seconds],i) => {
      $("quick"+i).onclick = () => setTime(chosen.map(t => ({
        ...t, kind: minutes ? 0 : 5, base: (minutes || 5)*60000, inc: seconds*1000,
      })));
    });
    $("initial").onchange = () => $("customFen").hidden = $("initial").value !== "2";
    $("initial").onchange();
    $("beginGame").onclick = async () => {
      if (starting || s.moving) return;
      const position = [s.start, initial, $("customFen").value.trim()][+$("initial").value];
      const start = $("beginGame");
      starting = start.disabled = true;
      try {
        if (!position) throw Error("Enter a starting FEN.");
        if (position.trim().split(/\s+/).length !== 6) throw Error("Expected six FEN fields.");
        const x = await call("snapshot", { line:{fen:position,moves:[]} });
        if (!dialog.open) return;
        if (x.result !== "*") throw Error("This position is already terminal.");
        interrupt();
        game = null;
        liveEval = false;
        revision++;
        clearTimeout(timer);
        clearInterval(painting);
        s.live = s.paused = false;
        s.tab = 0;
        s.branches = cfg.branches = [];
        const opponent = cfg.profiles[choice];
        if (opponent) cfg.index = choice;
        const human = seat === 1 ? Math.floor(Math.random()*2) : seat/2;
        const headers = opponent
          ? {White:human ? opponent.name : "You", Black:human ? "You" : opponent.name}
          : {White:"White", Black:"Black"};
        controls = chosen;
        side = seat;
        strength = level;
        await A.replace({fen:x.fen,moves:[],headers});
        s.local = !opponent;
        s.side = +(x.fen.split(" ")[1] === "b");
        s.human = s.local ? s.side : human;
        s.flip = !s.local && !!human;
        s.controls = chosen;
        s.strength = level > 3200 ? "Full" : level;
        s.times = chosen.map(t => t.kind < 2 ? t.base : null);
        s.turnBase = s.times.slice();
        s.count = [0,0];
        s.history = [];
        s.elapsed = 0;
        s.live = true;
        s.moveStart = s.anchor = performance.now();
        dialog.close();
        render();
        if (opponent) await uci.connect(true);
        turn();
      } catch (e) {
        if (dialog.open) $("setupError").textContent = e.message || String(e);
        else toast(String(e));
      } finally {
        starting = start.disabled = false;
      }
    };
    dialog.showModal();
  }

  function analysis() {
    $("pane").innerHTML = `<div class="row spread"><h3>Free analysis</h3>
      ${btn("liveEval", liveEval ? "Stop engine" : "Live engine", liveEval ? "on" : "primary")}</div>
      <section class="reading stack compact">
        <div class="row spread"><b id="readingScore"></b><small id="readingStats"></small></div>
        <div id="readingPV"></div>
        <label class="setting">Best move arrow<input id="showArrow" type="checkbox" ${arrow ? "checked" : ""}></label>
      </section>
      <small>${esc(s.x.opening || "Play either side. Move from an earlier ply to branch.")}</small>
      <div id="moves" class="moves fill"></div>
      <div class="row equal">${btn("readFen","Load FEN")+btn("readPgn","Load PGN")+btn("resetLine","Startpos")}</div>`;
    A.moveList();
    copyActions();
    $("liveEval").onclick = toggleAnalysis;
    $("showArrow").onchange = e => { arrow = e.target.checked; paint(); };
    $("resetLine").onclick = () => loadPosition(s.start);
    for (const kind of ["Fen","Pgn"]) $("read"+kind).onclick = () => {
      A.settings.modal("Load "+kind.toUpperCase(), `<section class="stack content">
        <textarea aria-label="Paste position or moves" id="importText" rows="8"></textarea>
        <div class="row equal">${btn("importFile","Open file")+btn("pasteText","Paste")+btn("readText","Load","primary")}</div></section>`);
      const box = $("importText");
      $("importFile").onclick = async () => box.value = await A.load(kind.toLowerCase()) || box.value;
      $("pasteText").onclick = async () => box.value = await navigator.clipboard.readText();
      $("readText").onclick = async () => {
        await loadPosition(box.value);
        $("popup").close();
      };
    };
    paint();
  }

  function paint() {
    if (!$("readingPV") || s.mode || s.tab !== 3) return;
    const row = s.metrics[s.ply];
    $("readingScore").textContent = !row ? "—" : row.mate != null
      ? "Mate " + (Math.sign(row.score) * Math.abs(row.mate))
      : (row.score > 0 ? "+" : "") + row.score + " cp";
    $("readingStats").textContent = row
      ? `Depth ${row.depth ?? "—"} · ${(row.nps || 0).toLocaleString()} NPS`
      : !s.x.legal.length ? "No legal moves" : liveEval ? "Searching…" : "Engine off";
    $("readingPV").textContent = row?.pv?.join(" ") || profile()?.name || "Select an engine to analyze";
    s.arrow = arrow && liveEval ? row?.pv?.[0] || "" : "";
    board.arrows();
    board.evaluation(row?.score || 0);
  }

  function toggleAnalysis() {
    if (!profile()) return toast("Add an engine in New Game first");
    liveEval = !liveEval;
    clearInterval(painting);
    if (liveEval) {
      uci.connect(false);
      painting = setInterval(paint, 120);
    } else uci.stop();
    render();
    syncAnalysis();
  }

  function syncAnalysis() {
    clearTimeout(timer);
    if (!liveEval || s.mode || s.tab !== 3) return;
    const id = ++revision;
    if (s.analyzing) uci.stop();
    timer = setTimeout(() => {
      if (id !== revision || s.mode || s.tab !== 3 || !liveEval) return;
      if (!s.x.legal.length) {
        $("readingStats").textContent = "No legal moves";
        return;
      }
      uci.search(A.visible(), "go infinite", () => {
        if (id === revision) s.analyzing = false;
      });
      s.analyzing = true;
    }, 100);
  }

  return { home, newGame, leave, enter, returnButton, analysis, syncAnalysis,
    editorPosition: () => previous === 0 && game ? game.full.fen : s.x.fen,
    cancelEditor, loadPosition, copyActions };
}
