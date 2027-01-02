import { normalize } from "./history.js";
import { scoreText, detail } from "./charts.js";
export function makeBoard({ $, s, cfg, esc, move, profile }) {
  const sets = ["cburnett", "merida", "chessnut", "mono"],
    el = $("board");
  const color = (p) => (p === p.toUpperCase() ? "w" : "b");
  const img = (p) =>
    `<img draggable="false" alt="${p}" src="assets/pieces/${sets[cfg.set]}/${color(p)}${p.toUpperCase()}.svg">`;
  const sq = (i) => String.fromCharCode(97 + (i % 8)) + (8 - Math.floor(i / 8));
  function parse(f) {
    const map = {};
    let i = 0;
    for (const c of f.split(" ")[0].replaceAll("/", ""))
      if (+c) i += +c;
      else map[sq(i++)] = c;
    return map;
  }
  function compress(map) {
    return Array.from({ length: 8 }, (_, r) =>
      Array.from({ length: 8 }, (_, c) => map[sq(8 * r + c)] || "1")
        .join("")
        .replace(/1+/g, (m) => m.length),
    ).join("/");
  }
  let selection = "",
    map = {},
    drag = null,
    marks = new Map(),
    audio;
  function clear() {
    selection = "";
    marks.clear();
    $("promote").innerHTML = "";
  }
  const order = (i) => (s.flip ? 63 - i : i);
  function grid(map, mini = false) {
    let html = "";
    const last = s.edit || s.preview ? "" : s.line.moves[s.ply - 1] || "";
    for (let i = 0; i < 64; i++) {
      const q = sq(order(i)),
        p = map[q],
        dest = selection && s.x.legal.some((m) => m.startsWith(selection + q));
      const style = mini
        ? ""
        : `${last.includes(q) ? "last" : ""} ${selection === q ? "selected" : ""} ${s.premove?.includes(q) ? "premove" : ""} ${!s.edit && s.x.check === q ? "check" : ""} ${dest ? (p ? "capture" : "dot") : ""}`;
      html += `<div data-q="${q}" class="sq ${((i % 8) + (i >> 3)) % 2 ? "dark" : ""} ${style}">${p ? img(p) : ""}${!mini && i % 8 === 0 ? "<i>" + q[1] + "</i>" : ""}${!mini && i >= 56 ? '<i class="file">' + q[0] + "</i>" : ""}</div>`;
    }
    return html;
  }
  function center(q) {
    let i = order((8 - Number(q[1])) * 8 + q.charCodeAt(0) - 97);
    return [(i % 8) * 100 + 50, (i >> 3) * 100 + 50];
  }
  function arrows() {
    let out = "";
    function arrow(u, c, narrow = false) {
      if (!/^[a-h][1-8][a-h][1-8]/.test(u)) return;
      const [x, y] = center(u),
        [a, b] = center(u.slice(2));
      if (x === a && y === b) {
        out += `<rect x="${x - 50}" y="${y - 50}" width="100" height="100" opacity=".52" fill="${c}"/>`;
        return;
      }
      const knight = Math.abs((x - a) * (y - b)) === 20000;
      const h = knight && Math.abs(x - a) === 200 ? a : x,
        k = knight && Math.abs(y - b) === 200 ? b : y;
      const angle = Math.atan2(b - k, a - h);
      out += `<g fill="${c}" opacity=".86"><path d="M${x} ${y} L${h} ${k} L${a - 22 * Math.cos(angle)} ${b - 22 * Math.sin(angle)}" stroke="${c}" stroke-width="${narrow ? 7 : 15}" stroke-linejoin="round" stroke-linecap="round" fill="none"/><path transform="translate(${a} ${b}) rotate(${(angle * 180) / Math.PI}) scale(${narrow ? 0.68 : 1})" d="M0 0L-36 -24L-29 0L-36 24Z"/></g>`;
    }
    for (const [u, c] of marks) arrow(u, c);
    arrow(s.arrow || "", cfg.accent);
    if (s.mode && s.otherArrow)
      arrow(
        s.otherArrow,
        cfg.accent === "#68b4ef" ? "#ec7634" : "#329cf5",
        s.arrow === s.otherArrow,
      );
    $("marks").innerHTML = out;
  }
  function draw() {
    map = s.edit?.map || parse(s.preview || s.x.fen);
    document.body.classList.toggle("editing", !!s.edit);
    el.innerHTML = grid(map);
    if (s.animation) {
      const u = s.animation;
      s.animation = null;
      const dest = el.querySelector('[data-q="' + u.slice(2, 4) + '"] img');
      const [x, y] = center(u),
        [a, b] = center(u.slice(2));
      if (dest && cfg.speed)
        dest.animate(
          [
            {
              transform:
                "translate(" + (x - a) / 0.96 + "%," + (y - b) / 0.96 + "%)",
            },
            { transform: "none" },
          ],
          { duration: cfg.speed, easing: "ease-out" },
        );
    }
    arrows();
    const pieces = Object.values(map),
      score = (c) =>
        pieces.reduce(
          (a, p) =>
            a +
            (color(p) === c
              ? [1, 3, 3, 5, 9, 0]["pnbrqk".indexOf(p.toLowerCase())]
              : 0),
          0,
        );
    for (const [i, id] of ["bottom", "top"].entries()) {
      const side = i ^ Number(s.flip),
        white = !side,
        name =
          s.line.headers?.[white ? "White" : "Black"] ||
          (s.live
            ? side === s.human
              ? "You"
              : profile()?.name
            : white
              ? "White"
              : "Black");
      const diff = (score("w") - score("b")) * (white ? 1 : -1);
      let taken = "";
      for (const p of white ? "pnbrq" : "PNBRQ")
        taken += img(p).repeat(
          Math.max(
            0,
            [8, 2, 2, 2, 1]["pnbrq".indexOf(p.toLowerCase())] -
              pieces.filter((x) => x === p).length,
          ),
        );
      $(id).innerHTML =
        `<strong>${esc(name)}</strong><small>${esc(s.live && !s.local ? (side === s.human ? cfg.history.at(-1)?.rating : s.strength) : "")}</small><div class="taken">${taken}</div>${diff > 0 ? "+" + diff : ""}<div class="clock" id="clock${side}">–:––</div>`;
    }
    clocks();
    evaluation(s.metrics[s.ply]?.score ?? s.notes[s.ply - 1]?.score ?? 0);
  }
  function evaluation(cp) {
    const v = $("eval"),
      row =
        s.metrics[s.ply] ||
        normalize(s.line.samples?.[s.ply - 1]) ||
        s.notes[s.ply - 1],
      label = v.lastElementChild;
    cp = row?.score ?? cp;
    v.style.alignItems = s.flip ? "start" : "end";
    v.firstElementChild.style.height = 100 / (1 + Math.exp(-cp / 400)) + "%";
    label.textContent = scoreText(row || { score: cp }, true);
    label.style.fontSize = label.textContent.length > 4 ? "10px" : "12px";
    label.style.color = cp < 0 ? "#fff" : "#111";
    label.style.background = cp < 0 ? "#232830" : "#f5f5ef";
    const top = cp < 0 !== s.flip;
    label.style.top = top ? "0" : "auto";
    label.style.bottom = top ? "auto" : "0";
    v.dataset.tip = detail(row);
  }
  function clocks() {
    const g = s.games[s.spectate];
    const active = g
      ? g.side
      : s.live
        ? s.side
        : +(s.x.fen.split(" ")[1] === "b");
    for (let i = 0; i < 2; i++) {
      const e = $("clock" + i);
      if (!e) continue;
      e.classList.toggle(
        "active",
        active === i && (g ? !g.done && !g.waiting : s.x.result === "*"),
      );
      let t = (s.spectate != null ? s.games[s.spectate]?.left : s.times)?.[i];
      if (t != null && g && !g.done && !g.waiting && i === active)
        t -= performance.now() - g.anchor;
      if (t == null) {
        e.textContent = s.live ? "∞" : "–:––";
        continue;
      }
      const sec = Math.max(
        0,
        (t -
          (s.live && !s.paused && i === active
            ? performance.now() - s.anchor
            : 0)) /
          1000,
      );
      e.textContent =
        Math.floor(sec / 60) +
        ":" +
        String(Math.floor(sec % 60)).padStart(2, "0") +
        (sec < 10 ? "." + (Math.floor(sec * 10) % 10) : "");
    }
  }
  function target(e) {
    return document.elementFromPoint(e.clientX, e.clientY)?.closest("[data-q]")
      ?.dataset.q;
  }
  function attempt(a, b) {
    const u = a + b;
    selection = "";
    const apply = (v) => {
      if (s.live && s.side !== s.human) {
        if (cfg.premoves) s.premove = v;
        draw();
      } else if (s.x.legal.includes(v)) move(v);
      else draw();
    };
    if (map[a]?.toLowerCase() === "p" && "18".includes(b[1])) {
      if (cfg.queen) return apply(u + "q");
      const el = $("promote");
      el.innerHTML = [..."qrbn"]
        .map(
          (c) =>
            `<button data-c="${c}">${img(color(map[a]) === "w" ? c.toUpperCase() : c)}</button>`,
        )
        .join("");
      el.onclick = (e) => {
        let c = e.target.closest("button")?.dataset.c;
        el.innerHTML = "";
        if (c) apply(u + c);
      };
    } else apply(u);
  }
  function tray() {
    for (const b of $("palette").children) {
      b.onpointerdown = (e) => {
        if (!s.edit) return;
        b.setPointerCapture(e.pointerId);
        const p = b.id.slice(2);
        const ghost = document.createElement("div");
        ghost.id = "ghost";
        ghost.innerHTML = img(p);
        ghost.firstChild.style.width = el.offsetWidth / 8 + "px";
        document.body.append(ghost);
        b.onpointermove = (v) =>
          (ghost.style.transform =
            "translate3d(" +
            (v.clientX - el.offsetWidth / 16) +
            "px," +
            (v.clientY - el.offsetWidth / 16) +
            "px,0)");
        b.onpointermove(e);
        b.onlostpointercapture = () => {
          ghost.remove();
          b.onpointermove = null;
        };
        b.onpointerup = (v) => {
          const q = target(v);
          if (q && s.edit) {
            map[q] = p;
            s.edit.update();
            draw();
          }
        };
      };
    }
  }
  el.oncontextmenu = (e) => e.preventDefault();
  el.onpointerdown = (e) => {
    const a = target(e);
    if (!a || drag || s.preview) return;
    audio ??= new AudioContext();
    audio.resume();
    el.setPointerCapture(e.pointerId);
    const right = e.button === 2;
    if (right || !map[a]) s.premove = "";
    if (!right) {
      marks.clear();
      arrows();
    }
    drag = {
      a,
      x: e.clientX,
      y: e.clientY,
      right,
      c: e.ctrlKey
        ? "#E05252"
        : e.altKey
          ? "#4EA1F3"
          : e.shiftKey
            ? "#3FB97D"
            : "#F26522",
      old: selection,
    };
    if (
      !right &&
      !s.edit &&
      map[a] &&
      color(map[a]) === (s.live ? (s.human ? "b" : "w") : s.x.fen.split(" ")[1])
    ) {
      selection = a;
      draw();
      drag.can = true;
    }
  };
  el.onpointermove = (e) => {
    if (!drag) return;
    if (
      s.edit &&
      (drag.right || (s.edit.piece && !map[drag.a]) || drag.paint)
    ) {
      drag.paint = true;
      const q = target(e);
      if (q && drag.last !== q) {
        drag.last = q;
        if (drag.right || s.edit.piece === "-") delete map[q];
        else map[q] = s.edit.piece;
        s.edit.update();
        draw();
      }
      return;
    }
    if (drag.right) return;
    if (!drag.ghost && Math.hypot(e.clientX - drag.x, e.clientY - drag.y) > 4) {
      if (!(s.edit || drag.can)) return;
      const p = map[drag.a] || s.edit?.piece;
      if (!p || p === "-") return;
      const ghost = document.createElement("div");
      ghost.id = "ghost";
      ghost.innerHTML = img(p);
      ghost.firstChild.style.width = el.offsetWidth / 8 + "px";
      document.body.append(ghost);
      drag.ghost = ghost;
    }
    if (drag.ghost)
      drag.ghost.style.transform = `translate3d(${e.clientX - el.offsetWidth / 16}px,${e.clientY - el.offsetWidth / 16}px,0)`;
  };
  el.onpointercancel = () => {
    drag?.ghost?.remove();
    drag = null;
  };
  el.onpointerup = (e) => {
    if (!drag) return;
    const { a, right, c, old, can, ghost } = drag;
    el.onpointercancel();
    const b = target(e);
    if (!b) {
      if (s.edit && ghost) {
        delete map[a];
        s.edit.update();
      }
      s.premove = "";
      draw();
      return;
    }
    if (s.edit) {
      const p = s.edit.piece;
      if (ghost && map[a] && a !== b) {
        map[b] = map[a];
        delete map[a];
      } else if (right || p === "-") delete map[b];
      else if (p) map[b] = p;
      else if (map[a] && a !== b) {
        map[b] = map[a];
        delete map[a];
      }
      s.edit.update();
      draw();
      return;
    }
    if (right) {
      if (marks.get(a + b) === c) marks.delete(a + b);
      else marks.set(a + b, c);
      draw();
      return;
    }
    if (can && a !== b) attempt(a, b);
    else if (old && old !== b && !can) attempt(old, b);
    else {
      selection = can && old !== a ? a : "";
      draw();
    }
  };
  document.addEventListener("pointerdown", (e) => {
    if (
      !el.contains(e.target) &&
      !$("promote").contains(e.target) &&
      !e.target.closest("#force") &&
      s.premove
    ) {
      s.premove = "";
      draw();
    }
  });
  function sound(san = "", result = "*") {
    if (!cfg.sound || !audio) return;
    const o = audio.createOscillator(),
      g = audio.createGain(),
      t = audio.currentTime;
    const freq =
      result !== "*"
        ? 680
        : san.includes("+")
          ? 520
          : san.includes("x")
            ? 230
            : san.startsWith("O")
              ? 300
              : 380;
    o.type = "triangle";
    o.frequency.value = freq;
    o.frequency.exponentialRampToValueAtTime(freq * 0.35, t + 0.07);
    g.gain.value = Math.max(0.0001, 0.3 * cfg.volume);
    g.gain.exponentialRampToValueAtTime(
      0.0001,
      t + (result === "*" ? 0.09 : 0.24),
    );
    o.connect(g).connect(audio.destination);
    o.start();
    o.stop(t + 0.25);
  }
  return {
    draw,
    parse,
    compress,
    img,
    arrows,
    sets,
    clear,
    grid,
    clocks,
    sound,
    tray,
    evaluation,
  };
}
