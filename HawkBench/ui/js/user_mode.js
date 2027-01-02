import { workspace } from "./workspace.js";
import { editor } from "./editor.js";
import { portrait, people } from "./coach.js";

export function user(A) {
  const {
    $,
    s,
    cfg,
    btn,
    esc,
    call,
    listen,
    save,
    toast,
    profile,
    render,
    show,
    move,
    chart,
    moveList,
    board,
    uci,
  } = A;
  let token = 0, reviewId = 0;
  const room = workspace(A, {
    interrupt() {
      token++;
      if (s.reviewing) {
        reviewId++;
        s.reviewing = false;
        call("cancel", { key: "review" });
      }
      uci.stop();
    },
    settle, turn,
  });
  function settle() {
    if (!s.live) return false;
    if (s.paused) return false;
    const t = performance.now();
    if (s.times?.[s.side] != null) {
      s.times[s.side] -= t - s.anchor;
      s.anchor = t;
      if (s.times[s.side] <= 0) {
        s.times[s.side] = 0;
        const pieces = s.full.fen.split(" ")[0];
        const can = (s.side ? /[PRNBQ]/ : /[prnbq]/).test(pieces);
        end(can ? (s.side ? "1-0" : "0-1") : "1/2-1/2", "Time expired");
        return false;
      }
    }
    s.anchor = t;
    return true;
  }
  function complete() {
    s.history.push(s.turnBase);
    const t = s.controls[s.side];
    const count = ++s.count[s.side];
    if (t.kind < 2)
      s.times[s.side] +=
        t.inc +
        (t.kind === 1 && (t.repeat ? count % t.moves === 0 : count === t.moves)
          ? t.repeat
            ? t.base
            : t.second
          : 0);
    s.side = 1 - s.side;
    if (s.local) s.human = s.side;
    s.turnBase = s.times?.slice();
    s.elapsed = 0;
    s.moveStart = s.anchor = performance.now();
    if (s.full.result !== "*")
      end(
        s.full.result,
        s.full.reason || (s.full.check ? "Checkmate" : "Draw by rule"),
      );
  }
  function end(result, reason = "Adjudication") {
    if (result !== "*") {
      s.line.headers ??= {};
      s.line.headers.Termination = reason;
    }
    s.preview = null;
    s.paused = false;
    token++;
    s.live = false;
    s.finished = result !== "*";
    s.premove = "";
    s.line.result = result;
    s.full.result = result;
    uci.stop();
    if (s.finished) {
      cfg.last = s.line;
      if (cfg.autoSave) cfg.games.unshift(structuredClone(s.line));
      cfg.games.length = Math.min(100, cfg.games.length);
      const strength = s.strength;
      if (!s.local && strength <= 3200) {
        let r = cfg.history.at(-1)?.rating || 1500;
        let outcome =
          result === "1/2-1/2" ? 0.5 : +(result === (s.human ? "0-1" : "1-0"));
        cfg.history.push({
          date: Date.now(),
          rating: Math.round(
            r + 20 * (outcome - 1 / (1 + 10 ** ((strength - r) / 400))),
          ),
        });
      }
      save();
      toast("Game over · " + result);
      const game = s.line;
      call("snapshot", { line: game }).then((x) => {
        if (!s.live && s.line === game && game.result === result) {
          if (cfg.autoSave)
            call("autosave", { folder: cfg.folder, text: x.pgn });
          s.full = x;
          if (s.ply === s.line.moves.length) s.x = x;
          render();
          if (!s.mode && !s.tab && !$("popup").open) {
            const win = !s.local && (result === "1-0") === !s.human,
              title =
                result === "1/2-1/2" ? "Draw" : win ? "You won" : "Game over";
            A.settings.modal(
              title,
              `<section class="content stack"><div class="row">${portrait(cfg.person, win && title !== "Draw" ? "Win" : "Good")}<div><h2>${esc(reason)}</h2><small>${result} · ${s.line.moves.length} plies</small></div></div><div class="row equal"><button id="again">Rematch</button><button class="primary" id="reviewNow">Review game</button></div></section>`,
              "resultWindow",
            );
            $("again").onclick = () => {
              $("popup").close();
              room.newGame(s.line.fen);
            };
            $("reviewNow").onclick = () => {
              $("popup").close();
              show(0, 1);
              $("run").click();
            };
          }
        }
      });
    } else {
      s.times = null;
      render();
    }
  }
  async function turn() {
    if (!s.live || s.paused) return;
    const id = ++token;
    if (s.side === s.human) {
      const v = s.premove;
      s.premove = "";
      if (v && s.ply === s.line.moves.length && s.x.legal.includes(v))
        await move(v);
      else board.draw();
      return;
    }
    if (cfg.book && s.line.moves.length < cfg.bookDepth) {
      const u = await call("book_move", { line: s.line, path: cfg.book }).catch(
        (e) => {
          toast(e);
          return null;
        },
      );
      if (id !== token) return;
      if (u) return move(u, true);
    }
    const { go } = await call("budget", {
      controls: s.controls,
      left: s.times.map((v, i) =>
        Math.max(1, Math.floor(v ?? s.controls[i].base)),
      ),
      played: s.count[s.side],
      side: s.side,
    });
    if (id !== token) return;
    uci.search(s.line, go, async (u) => {
      if (id !== token) return;
      if (!s.full.legal.includes(u)) {
        toast("Engine returned an illegal move");
        end("*");
        return;
      }
      move(u, true);
    });
  }
  setInterval(() => {
    if (
      s.live &&
      !s.moving &&
      !s.paused &&
      s.times?.[s.side] != null &&
      performance.now() - s.anchor >= s.times[s.side]
    )
      settle();
    if (s.x) board.clocks();
  }, 80);
  function live() {
    $("pane").innerHTML =
      `<h3>${esc(s.x.opening || (s.finished ? s.full.result : "Game in progress"))}</h3><div class="moves fill" id="moves"></div><div class="row wrap compact playActions">${s.live ? btn("hint", "Hint") + btn("undo", "Takeback") + btn("draw", "Offer Draw") + btn("resign", "Resign", "bad") : btn("review", "Review game")}${btn("new", "New Game")}</div>`;
    moveList();
    $("new").onclick = () => room.newGame();
    room.copyActions();
    if (!s.live) {
      if (!s.local && (
        (s.full.result === "1-0" && s.human === 0) ||
        (s.full.result === "0-1" && s.human === 1)
      ))
        $("pane").insertAdjacentHTML(
          "afterbegin",
          `<div class="row">${portrait(cfg.person, "Win")}<h2>You won!</h2></div>`,
        );
      $("review").onclick = () => show(0, 1);
      return;
    }
    $("resign").onclick = resign;
    $("draw").onclick = draw;
    $("undo").disabled = !s.line.moves.length;
    $("undo").onclick = undo;
    if (s.controls[s.side].kind === 5 && s.side !== s.human) {
      $("pane").insertAdjacentHTML("beforeend", btn("force", "Move now"));
      $("force").onclick = () => call("send", { text: "stop" });
    }
    $("pane").insertAdjacentHTML(
      "beforeend",
      btn("pauseGame", s.paused ? "Resume" : "Pause"),
    );
    $("pauseGame").onclick = pause;
    hints();
  }
  function pause() {
    if (!s.live) return;
    if (!s.paused) {
      if (!settle()) return;
      s.elapsed += s.anchor - s.moveStart;
      token++;
      uci.stop();
      s.paused = true;
    } else {
      s.paused = false;
      s.moveStart = s.anchor = performance.now();
      turn();
    }
    render();
  }
  async function resign() {
    if (!cfg.confirm || (await A.ask("Resign this game?")))
      end(s.human ? "1-0" : "0-1", "Resignation");
  }
  async function draw() {
    if (s.local) {
      if (await A.ask("Do both players agree to a draw?")) end("1/2-1/2", "Draw by agreement");
      return;
    }
    if (
      s.line.moves.length >= 40 &&
      Math.abs(s.metrics[s.line.moves.length - 1]?.score ?? 999) < 25
    )
      end("1/2-1/2", "Draw by agreement");
    else toast("Draw declined");
  }
  async function undo() {
    if (!s.line.moves.length || s.moving) return;
    const id = ++token;
    uci.stop();
    // Validate the target before committing any changes to the live session.
    const plies = !s.local && s.side === s.human && s.line.moves.length > 1 ? 2 : 1;
    const line = { ...s.line, moves: s.line.moves.slice(0, -plies) };
    line.samples = s.line.samples?.slice(0, line.moves.length) || [];
    const full = await call("snapshot", { line });
    if (id !== token) return;
    for (let i = 0; i < plies; i++) {
      s.times = s.history.pop();
      s.side = 1 - s.side;
      s.count[s.side]--;
    }
    if (s.local) s.human = s.side;
    s.line = line;
    s.turnBase = s.times.slice();
    s.elapsed = 0;
    s.moveStart = s.anchor = performance.now();
    s.metrics.length = s.timesByPly.length = line.moves.length + 1;
    s.full = full;
    cfg.last = s.line;
    save();
    await A.go(Infinity);
    if (id !== token) return;
    if (!s.local) await uci.connect(true);
    if (id === token) turn();
  }
  function hints() {
    $("hint").disabled =
      s.paused || s.side !== s.human || s.ply !== s.line.moves.length;
    $("hint").onclick = () => {
      if (s.arrow) {
        s.arrow = "";
        return board.arrows();
      }
      const line = s.line;
      uci.search(line, "go movetime 250", (v) => {
        if (line !== s.line || !s.live || s.paused || s.ply !== line.moves.length) return;
        s.arrow = v;
        board.arrows();
        board.evaluation(s.metrics[s.ply]?.score || 0);
      });
    };
  }
  listen("review-progress", ({ payload }) => {
    if ($("run"))
      $("run").textContent = `Reviewing ${payload} / ${s.line.moves.length}`;
  });
  function review() {
    const n = s.notes[s.ply - 1];
    const counts = {};
    for (const r of s.notes) counts[r.class] = (counts[r.class] || 0) + 1;
    $("pane").innerHTML =
      `${btn("run", s.reviewing ? "Reviewing…" : "Run Game Review", "primary")}${
        s.notes.length
          ? `<div class="row equal">${["White", "Black"]
              .map((name, i) => {
                let a = s.notes.filter((m) => m.side === i),
                  p = Math.round(
                    a.reduce((v, m) => v + m.accuracy, 0) / (a.length || 1),
                  );
                return `<label>${name} · ${p}%<meter value="${p}" max="100"></meter></label>`;
              })
              .join(
                "",
              )}</div><canvas id="graph"></canvas><small>${Object.entries(
              counts,
            )
              .map(([k, v]) => k + " " + v)
              .join(" · ")}</small>`
          : ""
      }<div class="moves fill" id="moves"></div>${n ? `<div class="card stack compact"><div id="coach"></div>${btn("best", "Show best line")}</div>` : ""}`;
    moveList();
    if (n) A.voice.card(n);
    if (!s.notes.length)
      $("pane").insertAdjacentHTML(
        "afterbegin",
        `<div class="row intro">${portrait(cfg.person, "Great")}<div><small class="tag">Game review</small><h2>${people[cfg.person]}</h2><small>Find turning points and better moves.</small></div></div>`,
      );
    if (s.notes.length) chart(A, [null, ...s.notes], "Eval");
    $("run").disabled = s.reviewing || !s.line.moves.length || s.live;
    $("run").onclick = async () => {
      const run = ++reviewId, line = s.line;
      s.reviewing = true;
      $("run").disabled = true;
      try {
        const rows = await call("review", {
          profile: profile(),
          line,
          book: cfg.book,
        });
        if (run === reviewId && s.line === line) s.notes = rows;
      } catch (err) {
        if (run === reviewId) toast(String(err));
      } finally {
        if (run === reviewId) {
          s.reviewing = false;
          render();
        }
      }
    };
    if (n)
      $("best").onclick = async () => {
        if (s.preview) {
          s.preview = null;
          s.arrow = "";
          $("best").textContent = "Show best line";
          board.draw();
          return;
        }
        const line = A.visible();
        line.moves.pop();
        const before = await call("snapshot", { line });
        if (!$("best")) return;
        s.preview = before.fen;
        s.arrow = n.best;
        board.draw();
        $("best").textContent = "Hide best line";
      };
  }
  return {
    ...room,
    panel() {
      if (s.tab === 2) editor(A, room);
      else if (s.tab === 3) room.analysis();
      else if (s.tab === 1) review();
      else if (s.live || s.finished) live();
      else room.home();
      room.returnButton();
    },
    pause,
    draw,
    resign,
    undo,
    settle,
    complete,
    turn,
    end,
  };
}
