import { timeLabel } from "./settings.js";
import { glyph } from "./controls.js";
const modes = ["Match", "Gauntlet", "Round-Robin"];
export function configure(
  A,
  tournament = false,
  mode = 0,
  sprt = false,
  fromBoard = false,
) {
  const { s, cfg, $, esc, opts, profile, call, pick, toast, load, settings } =
    A;
  if (s.live) return toast("End the active game first.");
  if (s.running) return A.show(1, 1);
  const profiles = cfg.profiles;
  const human = { name: "Human", path: "", values: {} };
  const draft = {
    kind: mode,
    tc: structuredClone(cfg.tc),
    origin: fromBoard ? 1 : 0,
    variant: 0,
    w: 518,
    b: 0,
    fen: s.x.fen,
    book: cfg.book,
    book_depth: cfg.bookDepth,
    suite: "",
    random: false,
    resign: 700,
    streak: 4,
    draw_after: 40,
    draw: 10,
    draw_n: 8,
    ponder: false,
    autosave: true,
    syzygy: false,
    rounds: 2,
    concurrency: 1,
    repeat: tournament,
    sprt,
    paired: true,
    elo0: 0,
    elo1: 5,
    alpha: 0.05,
    beta: 0.05,
  };
  let slots = [
      cfg.index,
      profiles.length > 1 ? (cfg.index + 1) % profiles.length : cfg.index,
    ],
    overrides = [{}, {}],
    page = 0;
  if (!profiles.length) slots = [-1, -1];
  const pages = [
    tournament ? "Participants" : "Players",
    "Opening",
    "Rules",
    ...(tournament ? ["SPRT"] : []),
  ];
  const select = (k, l, items) =>
    `<label>${l}<select data-field="${k}">${opts(items, draft[k])}</select></label>`;
  const check = (k, l) =>
    `<label class="setting">${l}<input type="checkbox" data-field="${k}" ${draft[k] ? "checked" : ""}></label>`;
  const field = (k, l, step = 1, min = 0, max = 1000000) =>
    `<label>${l}<input type="number" min="${min}" max="${max}" step="${step}" data-field="${k}" value="${draft[k]}"></label>`;
  function players() {
    const names = [...profiles.map((p) => p.name), "Human"];
    return `${tournament ? select("kind", "Format", modes) : ""}
 <div class="row spread"><h3>${tournament ? "Engine order" : "Sides"}</h3><button id="swap">Swap sides</button></div>
 <div class="roster">${slots.map((p, i) => `<div class="row"><b>${tournament ? "#" + (i + 1) : i ? "Black" : "White"}</b><select id="seat${i}">${opts(tournament ? names.slice(0, -1) : names, p < 0 ? profiles.length : p)}</select><button data-tweak="${i}" ${p < 0 ? "disabled" : ""}>Configure${Object.keys(overrides[i]).length ? " •" : "…"}</button>${i > 1 ? `<button data-remove="${i}" class="icon">${glyph("close")}</button>` : ""}</div>`).join("")}</div>
 ${tournament && draft.kind ? '<button id="more">+ Add participant</button>' : ""}
 <label>Time control<button class="timeBtn" id="timer">${glyph("clock")} ${timeLabel(draft.tc)} <span class="push">Customize ›</span></button></label>
 ${tournament ? '<div class="row equal">' + field("rounds", "Rounds", 1, 1) + field("concurrency", "Concurrent games", 1, 1, 64) + "</div>" + check("repeat", "Repeat opening with colors reversed") : ""}
 ${check("autosave", "Auto-save annotated PGN")}`;
  }
  function opening() {
    return (
      select("variant", "Variant", [
        "Standard",
        "Chess960 · FRC",
        "Double Fischer Random · DFRC",
      ]) +
      (draft.variant
        ? `<div class="row equal">${field("w", "White index", 1, 0, 959)}${draft.variant === 2 ? field("b", "Black index", 1, 0, 959) : ""}<button id="shuffle">Randomize</button></div><small>Requires engines advertising UCI_Chess960. Castle by moving the king onto the rook.</small>`
        : select("origin", "Start from", [
            "Standard starting position",
            "Current board",
            "Custom FEN",
            "Opening suite",
            "Polyglot book",
          ]) +
          [
            "",
            "<code>" + esc(s.x.fen) + "</code>",
            `<label>Position<textarea rows="3" data-field="fen">${esc(draft.fen)}</textarea></label>`,
            `<button id="suite">${draft.suite ? "Replace suite" : "Open EPD or PGN…"}</button>${check("random", "Shuffle openings")}<small>${draft.random ? "Random order" : "Sequential order"} · repeated games share the same opening.</small>`,
            `<div class="row"><input data-field="book" class="grow" value="${esc(draft.book)}"><button id="chooseBook">Browse…</button></div>${field("book_depth", "Maximum book ply")}`,
          ][draft.origin])
    );
  }
  function rules() {
    return (
      check("ponder", "Ponder with compatible timed engines") +
      '<h3>Resign adjudication</h3><div class="row equal">' +
      field("resign", "Loss threshold · cp") +
      field("streak", "Consecutive moves") +
      '</div><h3>Draw adjudication</h3><div class="row equal">' +
      field("draw_after", "After move") +
      field("draw", "Within ± cp") +
      field("draw_n", "Full moves") +
      "</div><small>Set a move count to zero to disable its rule.</small>" +
      check("syzygy", "Adjudicate with Syzygy · up to 5 pieces") +
      "<small>" +
      esc(cfg.tables) +
      "</small>"
    );
  }
  function test() {
    return (
      check("sprt", "Sequential probability ratio test") +
      check("paired", "Pentanomial · requires repeat") +
      '<div class="row equal">' +
      field("elo0", "Elo 0", 0.1, -2000, 2000) +
      field("elo1", "Elo 1", 0.1, -2000, 2000) +
      '</div><div class="row equal">' +
      field("alpha", "α · false positive", 0.001, 0.001, 0.499) +
      field("beta", "β · false negative", 0.001, 0.001, 0.499) +
      "</div><small>SPRT requires exactly two participants. Turn off pentanomial to score individual games.</small>"
    );
  }
  async function tweak(i) {
    const p = structuredClone(profiles[slots[i]]),
      options = p.options || (await call("probe", { profile: p })).options;
    const values = { ...overrides[i] };
    const editable = options.filter(
      (o) =>
        !["OwnBook", "Ponder", "UCI_Chess960", "MultiPV"].includes(o.name) &&
        o.kind !== "button",
    );
    settings.modal(
      p.name ? esc(p.name) + " · Game options" : "Game options",
      `<section class="content stack"><small>Overrides apply only to this seat in this session.</small><div id="overrides"></div><button id="backPlayers" class="primary">Apply to this game</button></section>`,
    );
    for (const o of editable) {
      const label = document.createElement("label");
      label.textContent = o.name;
      const v = values[o.name] ?? p.values[o.name] ?? o.default ?? "";
      const el = document.createElement(
        o.kind === "combo" ? "select" : "input",
      );
      if (o.kind === "combo") o.var.forEach((x) => el.add(new Option(x, x)));
      if (o.kind === "spin") {
        el.type = "number";
        el.min = o.min;
        el.max = o.max;
      }
      if (o.kind === "check") {
        el.type = "checkbox";
        el.checked = v === "true";
        label.className = "setting";
      } else el.value = v;
      el.onchange = () =>
        (values[o.name] = o.kind === "check" ? String(el.checked) : el.value);
      label.append(el);
      $("overrides").append(label);
      if (/EvalFile|SyzygyPath|BookFile/i.test(o.name)) {
        const b = document.createElement("button");
        b.textContent = "Browse…";
        b.onclick = async () => {
          const f = await pick("", /Syzygy/i.test(o.name));
          if (f) {
            el.value = f;
            el.onchange();
          }
        };
        label.append(b);
      }
    }
    $("backPlayers").onclick = () => {
      if (
        [...$("overrides").querySelectorAll("input")].every((x) =>
          x.reportValidity(),
        )
      ) {
        overrides[i] = values;
        draw();
      }
    };
  }
  function draw() {
    settings.modal(
      tournament ? "New tournament" : "New game",
      `<div class="sessionBody"><div class="seg">${pages.map((p, i) => `<button class="${page === i ? "on" : ""}" data-page="${i}">${p}</button>`).join("")}</div>
 <section class="stack" id="sessionPage">${[players, opening, rules, test][page]()}</section>
 <div class="row spread"><small>${tournament ? modes[draft.kind] : "Single game"} · ${timeLabel(draft.tc)}</small><button id="begin" class="primary">${glyph("play")} Start ${tournament ? "tournament" : "game"}</button></div></div>`,
      "sessionWindow",
    );
    const all = (q, f) => $("popup").querySelectorAll(q).forEach(f);
    all("[data-field]", (el) => {
      const k = el.dataset.field;
      el.onchange = el.oninput = () => {
        draft[k] =
          el.type === "checkbox"
            ? el.checked
            : ["book", "fen"].includes(k)
              ? el.value
              : +el.value;
        if (["kind", "variant", "origin", "random"].includes(k)) {
          if (k === "kind" && !draft.kind) {
            slots.length = 2;
            overrides.length = 2;
          }
          draw();
        }
      };
    });
    all(
      "[data-page]",
      (b) =>
        (b.onclick = () => {
          if (valid()) {
            page = +b.dataset.page;
            draw();
          }
        }),
    );
    all("[data-tweak]", (b) => (b.onclick = () => tweak(+b.dataset.tweak)));
    all(
      "[data-remove]",
      (b) =>
        (b.onclick = () => {
          slots.splice(+b.dataset.remove, 1);
          overrides.splice(+b.dataset.remove, 1);
          draw();
        }),
    );
    slots.forEach((x, i) => {
      if ($("seat" + i))
        $("seat" + i).onchange = (e) => {
          slots[i] = +e.target.value === profiles.length ? -1 : +e.target.value;
          overrides[i] = {};
          draw();
        };
    });
    if ($("more"))
      $("more").onclick = () => {
        slots.push(slots.length % profiles.length);
        overrides.push({});
        draw();
      };
    if ($("swap"))
      $("swap").onclick = () => {
        for (const l of [slots, overrides]) [l[0], l[1]] = [l[1], l[0]];
        draw();
      };
    if ($("timer"))
      $("timer").onclick = () =>
        settings.tc(draft.tc, (v) => {
          draft.tc = v;
          draw();
        });
    if ($("shuffle"))
      $("shuffle").onclick = () => {
        draft.w = Math.floor(Math.random() * 960);
        draft.b = Math.floor(Math.random() * 960);
        draw();
      };
    if ($("suite"))
      $("suite").onclick = async () => {
        draft.suite = (await load("epd,pgn")) || draft.suite;
        draw();
      };
    if ($("chooseBook"))
      $("chooseBook").onclick = async () => {
        draft.book = (await pick("bin")) || draft.book;
        draw();
      };
    function valid() {
      return [...$("sessionPage").querySelectorAll("input[type=number]")].every(
        (x) => x.reportValidity(),
      );
    }
    $("begin").onclick = async () => {
      if (!valid()) return;
      const d = draft,
        selected = slots.map((p, i) => {
          const a = structuredClone(profiles[p] || human);
          Object.assign(a.values, overrides[i]);
          return a;
        });
      if (tournament && selected.some((x) => !x.path))
        return toast("Select an engine for each participant");
      if (
        d.sprt &&
        (slots.length !== 2 || (d.paired && !d.repeat) || d.elo0 >= d.elo1)
      )
        return toast(
          "SPRT needs two players, increasing Elo bounds and repeat for paired tests",
        );
      let initial = null;
      if (d.variant)
        initial = {
          fen: await call("random_start", {
            white: d.w,
            black: d.variant === 1 ? d.w : d.b,
          }),
          headers: { Variant: "Chess960" },
          moves: [],
        };
      else if (d.origin === 1)
        initial = {
          fen: s.x.fen,
          moves: [],
          headers: s.line.headers?.Variant
            ? { Variant: s.line.headers.Variant }
            : {},
        };
      else if (d.origin === 2) initial = { fen: d.fen, moves: [] };
      else if ((d.origin === 3 && !d.suite) || (d.origin === 4 && !d.book))
        return toast("Choose the opening file first");
      if (initial) await call("snapshot", { line: initial });
      const config = {
        ...d,
        session: Date.now(),
        profiles: selected,
        mode: tournament ? modes[d.kind] : "Single game",
        controls: d.tc,
        rounds: tournament ? d.rounds : 1,
        concurrency: tournament ? d.concurrency : 1,
        suite: !d.variant && d.origin === 3 ? d.suite : "",
        book: !d.variant && d.origin === 4 ? d.book : "",
        tables: d.syzygy ? cfg.tables : "",
        initial,
        test: {
          enabled: d.sprt,
          paired: d.paired,
          elo0: d.elo0,
          elo1: d.elo1,
          alpha: d.alpha,
          beta: d.beta,
        },
      };
      await A.match.start(config, tournament);
    };
  }
  draw();
}
