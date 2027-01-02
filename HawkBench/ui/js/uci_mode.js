import { editor } from "./editor.js";
import { glyph } from "./controls.js";
import { match } from "./match.js";
export function workbench(A) {
  const {
    $,
    s,
    cfg,
    btn,
    esc,
    opts,
    call,
    listen,
    save,
    toast,
    profile,
    pick,
    copy,
    render,
    move,
    chart,
    moveList,
    board,
  } = A;
  const game = (A.match = match(A));
  let otherId = 0,
    secondLines = {},
    otherPosition = "",
    connected960 = false;
  let dirty = false,
    id = 0,
    ready = false,
    pending = [],
    best = null,
    lines = {},
    analysisFen = "",
    scheduled = false,
    meta = "",
    filter = "",
    preview = 0;
  const send = (text) => call("send", { text });
  const here = () => s.mode && s.tab === 0;
  const profiles = () =>
    `<select id="profile">${opts(
      cfg.profiles.map((p) => p.name),
      cfg.index,
    )}</select>`;
  function wire() {
    if ($("profile")) {
      $("profile").disabled = s.live;
      $("profile").onchange = (e) => {
        cfg.index = +e.target.value;
        save();
        connect();
        render();
      };
    }
  }
  function status(t, on = false) {
    $("status").textContent = t.replace(/Loaded NNUE: .*[/\\\\]/i, "NNUE · ");
    $("status").classList.toggle("ready", on);
  }
  async function connect(play = false) {
    stopOther();
    if (!s.live) {
      s.metrics = [];
      s.secondary = [];
      s.arrow = "";
    }
    const p = profile();
    if (!p) {
      ready = false;
      return status("No engine");
    }
    dirty = false;
    ready = false;
    pending = [];
    best = null;
    lines = {};
    meta = s.netMessage = "";
    s.analyzing = false;
    status("Connecting…");
    connected960 = s.line.headers?.Variant === "Chess960";
    const values = {
      ...p.values,
      UCI_Chess960: String(connected960),
      UCI_ShowWDL: "true",
    };
    if (play) {
      const limited = s.strength !== "Full";
      values.UCI_LimitStrength = String(limited);
      if (limited) values.UCI_Elo = String(s.strength);
      values.Strength = String(
        limited ? Math.round((s.strength - 800) / 24) : 100,
      );
      values.MultiPV = "1";
    } else values.MultiPV = String(s.pv);
    await call("start_engine", { profile: { ...p, values }, id: ++id });
  }
  function stopOther() {
    s.otherArrow = "";
    secondLines = {};
    if (otherId) {
      otherId = 0;
      call("cancel", { key: "secondary" });
    }
  }
  function kill() {
    stop();
    id++;
    ready = false;
    dirty = true;
    call("cancel", { key: "engine" });
    status("Stopped");
    lines = {};
    s.metrics = [];
    s.secondary = [];
    render();
  }
  function second() {
    const p = cfg.profiles[s.other];
    if (!p) return;
    otherId = Date.now() * 100 + Math.floor(Math.random() * 100);
    otherPosition =
      "position fen " +
      (s.line.fen || s.start) +
      (s.ply ? " moves " + s.line.moves.slice(0, s.ply).join(" ") : "");
    call("start_engine", {
      profile: {
        ...p,
        values: {
          ...p.values,
          MultiPV: String(s.pv),
          UCI_Chess960: String(connected960),
          UCI_ShowWDL: "true",
        },
      },
      id: otherId,
      slot: "secondary",
    });
  }
  function stop() {
    stopOther();
    if (best) dirty = true;
    if (ready) send("stop");
    pending = [];
    s.analyzing = false;
    best = null;
    s.arrow = "";
    board.arrows();
    if ($("go")) $("go").textContent = "Go";
  }
  function search(line, go, done) {
    if (!profile()) return toast("Add a UCI engine first");
    if (
      best ||
      dirty ||
      connected960 !== (line.headers?.Variant === "Chess960")
    ) {
      connect(s.live);
    }
    analysisFen = (s.live ? s.full : s.x).fen;
    lines = {};
    best = done;
    const commands = [
      `position fen ${line.fen || s.start}${line.moves.length ? " moves " + line.moves.join(" ") : ""}`,
      go,
    ];
    if (!ready) pending = commands;
    else commands.forEach(send);
  }
  function analyze() {
    if (s.spectate != null) return game.branch();
    if (s.live || !profile())
      return toast("Finish play and select a profile first");
    if (s.analyzing) return stop();
    lines = {};
    if ($("go")) $("go").textContent = "Stop";
    search(A.visible(), "go infinite", () => {
      s.analyzing = false;
      if ($("go")) $("go").textContent = "Go";
    });
    s.analyzing = true;
    second();
  }
  function consoleLog() {
    const el = $("log");
    if (!el) return;
    el.innerHTML = s.logs
      .filter((x) => x.toLowerCase().includes(filter.toLowerCase()))
      .map(
        (x) =>
          `<span class="${x.startsWith(">>") ? "sent" : ""}">${esc(x)}</span>`,
      )
      .join("\n");
    el.scrollTop = el.scrollHeight;
  }
  async function awaitSecond(run) {
    for (const text of [otherPosition, "go infinite"]) {
      if (run !== otherId) return;
      await call("send", { slot: "secondary", text });
    }
  }
  listen("uci", ({ payload: v }) => {
    if (v.id === otherId && otherId) {
      const d = v.data;
      if (d.error) {
        toast(d.error);
        stopOther();
        return;
      }
      if (d.ready) {
        const run = otherId;
        awaitSecond(run);
        return;
      }
      if (d.sent || d.received) {
        s.logs.push((d.sent ? ">> " : "<< ") + "[B] " + (d.sent || d.received));
        if (s.logs.length > 1500) s.logs.splice(0, 200);
      }
      const i = d.info;
      if (i?.pv && s.analyzing) {
        const k = i.multipv || 1;
        secondLines[k] = i;
        if (k === 1) {
          s.otherArrow = i.pv[0];
          const white = s.x.fen.split(" ")[1] === "w";
          s.secondary ??= [];
          s.secondary[s.ply] = {
            ...i,
            score: (i.cp ?? (i.mate > 0 ? 30000 : -30000)) * (white ? 1 : -1),
            wdl: white ? i.wdl : i.wdl?.slice().reverse(),
          };
        }
        if (!scheduled) {
          scheduled = true;
          setTimeout(() => {
            scheduled = false;
            consoleLog();
            if (here()) paint();
          }, 80);
        }
      }
      return;
    }
    if (v.id !== id) return;
    const d = v.data,
      p = profile();
    if (d.error) {
      ready = false;
      status("Disconnected");
      toast(d.error);
      if (s.live) A.play.end("*");
      stop();
      return;
    }
    if (d.ready) {
      ready = true;
      if (!p) return;
      p.options = d.options;
      p.author = d.author;
      status(meta ? d.name + " · " + meta : d.name, true);
      save();
      pending.forEach(send);
      pending = [];

      return;
    }
    s.logs.push(d.sent ? ">> " + d.sent : "<< " + d.received);
    if (s.logs.length > 1500) s.logs.splice(0, 200);
    if (d.received?.startsWith("bestmove ")) {
      let cb = best;
      best = null;
      cb?.(d.received.split(" ")[1]);
    }
    const i = d.info;
    if (i?.string && /nnue|net|flag|evalfile/i.test(i.string)) {
      meta = s.netMessage = i.string;
      if ($("meta")) $("meta").textContent = meta;
      status(p.name + " · " + meta, true);
    }
    if (i?.pv && best && (s.analyzing || s.live)) {
      const k = i.multipv || 1;
      lines[k] = i;
      if (k === 1) {
        const white = (s.live ? s.full : s.x).fen.split(" ")[1] === "w";
        const score =
          (i.cp ?? (i.mate > 0 ? 30000 : -30000)) * (white ? 1 : -1);
        s.metrics[s.live ? s.line.moves.length : s.ply] = {
          ...i,
          score,
          wdl: white ? i.wdl : i.wdl?.slice().reverse(),
        };
        if (s.analyzing) s.arrow = i.pv[0];
      }
    }
    if (!scheduled) {
      scheduled = true;
      setTimeout(() => {
        scheduled = false;
        consoleLog();
        if (here()) paint();
        else A.windows.refresh();
      }, 90);
    }
  });
  function paint() {
    const current = s.x.fen === analysisFen ? lines : {};
    const i = current[1] || s.line.samples?.[s.ply - 1] || {};
    if (!$("telemetry")) return;
    $("telemetry").innerHTML = [
      ["Depth", (i.depth || 0) + " / " + (i.seldepth || 0)],
      ["NPS", i.nps],
      ["Nodes", i.nodes],
      ["Hash ‰", i.hashfull],
      ["TB", i.tbhits],
    ]
      .map(
        ([k, v]) =>
          `<div><small>${k}</small><br><b>${typeof v === "number" ? Intl.NumberFormat("en", { notation: "compact" }).format(v) : v || "–"}</b></div>`,
      )
      .join("");
    const pv = (set, key, name) =>
      `<div class="kibitzer ${key ? "compare" : ""}"><small>${esc(name)}</small>${Object.entries(
        set,
      )
        .map(
          ([k, i]) =>
            `<div class="pv"><b>${i.mate != null ? "M" + i.mate : (i.cp / 100).toFixed(2)}</b> ${i.pv
              .slice(0, 10)
              .map(
                (u, j) =>
                  `<button data-k="${key + k}" data-i="${j}">${esc(u)}</button>`,
              )
              .join("")}</div>`,
        )
        .join("")}</div>`;
    if (!$("lines").matches(":hover") || !current[1]) {
      const g = A.match.selected(),
        last = s.line.samples?.[s.ply - 1];
      $("lines").innerHTML =
        (current[1]
          ? pv(current, "", profile()?.name)
          : g && last
            ? `<small>Last search · depth ${last.depth || "–"} · ${last.time} ms</small><div class="mono">${esc(last.pv?.slice(0, 8).join(" "))}</div>`
            : "<small>Press Space to analyze this position</small>") +
        (secondLines[1]
          ? pv(
              secondLines,
              "b",
              cfg.profiles[s.other]?.name + " · depth " + secondLines[1].depth,
            )
          : "");
    }
    board.arrows();
    board.evaluation(s.metrics[s.ply]?.score ?? s.notes[s.ply - 1]?.score ?? 0);
    A.windows.refresh();
  }
  function byKey(k) {
    return k?.startsWith("b") ? secondLines[k.slice(1)] : lines[k];
  }
  function analysis() {
    const head = A.desk.header;
    $("pane").innerHTML = `
    <div id="workTools" class="row">${profiles()}<button title="Manage engines" class="icon" id="manage">${glyph("gear")}</button><select id="pv">${[1, 2, 3, 4, 5].map((k) => `<option value="${k}" ${k === s.pv ? "selected" : ""}>PV × ${k}</option>`).join("")}</select>${btn("go", s.analyzing ? "Stop" : "Go", "primary")}</div>
    <div class="row" id="comparison"><span>Compare</span><select id="other">${opts(["Off", ...cfg.profiles.map((p) => p.name)], (s.other ?? -1) + 1)}</select><button id="tags">PGN tags</button></div>${game.strip()}
    <section id="panelanalysis">${head("analysis", "engine")}<div class="row spread" id="telemetry"></div><div id="lines"></div></section>
    <div class="grip" id="lineGrip"></div>
    <section id="panelexplorer">${head("explorer", "book")}<div id="opening">${esc(s.x.opening || (s.x.choices?.length ? "Starting position" : "Outside opening library"))}</div><div id="choices"></div></section>
    <section id="panelmoves">${head("moves", "lines")}<div class="moves fill" id="moves"></div></section>
    <button hidden id="quickMatch">Tournament & SPRT</button>
    <div class="grip" id="graphGrip"></div>
    <section id="panelgraph">${head("graph", "chart")}<div id="history"></div></section>`;
    game.bind();
    $("tags").onclick = () => A.desk.tags();
    $("other").disabled = !!s.live;
    $("other").onchange = (e) => {
      s.other = +e.target.value - 1;
      s.secondary = [];
      stopOther();
      if (s.analyzing) second();
      render();
    };
    for (const [san, move, count] of s.x.choices || []) {
      const button = document.createElement("button");
      button.textContent = san;
      button.title = count + " named opening lines";
      button.disabled = !!s.live;
      button.onclick = () => A.move(move);
      $("choices").append(button);
    }
    $("manage").onclick = A.desk.manager;
    $("quickMatch").onclick = () => showMatch();
    function showMatch() {
      A.show(1, 1);
    }
    wire();
    moveList();
    paint();
    $("go").disabled = !!s.live;
    $("go").onclick = analyze;
    $("pv").disabled = !!s.live;
    $("pv").onchange = async (e) => {
      const resume = s.analyzing;
      s.pv = +e.target.value;
      await connect();
      if (resume) analyze();
    };
    const hide = () => {
      preview++;
      document.querySelector(".mini")?.remove();
    };
    $("lines").onmouseout = hide;
    $("lines").onmouseover = async (e) => {
      const { k, i } = e.target.dataset;
      if (!k || !byKey(k)) return;
      const n = ++preview,
        line = A.visible();
      line.moves.push(...byKey(k).pv.slice(0, +i + 1));
      const x = await call("snapshot", { line }).catch(() => null);
      if (!x || n !== preview || !e.target.isConnected) return;
      const mini = document.createElement("div");
      mini.className = "mini";
      mini.style.top = Math.min(innerHeight - 240, e.clientY) + "px";
      mini.style.left = $("pane").getBoundingClientRect().left - 240 + "px";
      mini.innerHTML = board.grid(board.parse(x.fen), true);
      document.body.append(mini);
    };
    $("lines").onclick = async (e) => {
      const { k, i } = e.target.dataset;
      if (!k || !byKey(k)) return;
      hide();
      const pv = byKey(k).pv.slice(0, +i + 1);
      stop();
      for (const u of pv) await move(u);
    };
  }
  function consolePanel(host) {
    host.innerHTML = `<div class="row"><input placeholder="Filter" id="filter" value="${esc(filter)}">${btn("clear", "Clear") + btn("copyLog", "Copy")}</div><pre class="fill" id="log"></pre><form class="row" id="form"><input class="fill" style="min-height:32px" id="command" placeholder="isready" autocomplete="off"><button>Send</button></form>`;
    $("filter").oninput = (e) => {
      filter = e.target.value;
      consoleLog();
    };
    $("clear").onclick = () => {
      s.logs = [];
      consoleLog();
    };
    $("copyLog").onclick = () => copy($("log").textContent);
    $("form").onsubmit = (e) => {
      e.preventDefault();
      if (!s.live) send($("command").value);
      $("command").value = "";
    };
    consoleLog();
  }
  return {
    connect,
    kill,
    stop,
    search,
    analyze,
    consolePanel,
    panel: () => {
      if (!s.tab) analysis();
      else {
        if (s.tab === 2) return editor(A);
        game.panel();
        $("pane").insertAdjacentHTML(
          "afterbegin",
          A.desk.header("tournament", "trophy"),
        );
      }
    },
  };
}
