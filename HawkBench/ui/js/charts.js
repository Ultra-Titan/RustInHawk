const compact = (n) =>
  Intl.NumberFormat("en", {
    notation: "compact",
    maximumFractionDigits: 1,
  }).format(n);
export function scoreText(r, short = false) {
  if (!r || r.score == null) return "0.0";
  const n = r.score;
  if (r.terminal) return n === 0 ? "½" : n > 0 ? "1–0" : "0–1";
  if (short && Math.abs(n) < 5 && r.mate == null) return "0.0";
  if (r.mate != null || Math.abs(n) > 20000)
    return (
      (n < 0 ? "−" : "") +
      "M" +
      (r.mate != null
        ? Math.abs(r.mate)
        : Math.max(1, Math.round((30001 - Math.abs(n)) / 2)))
    );
  return (
    (n > 0 ? "+" : "") +
    (n / 100).toFixed(short ? (Math.abs(n) >= 1000 ? 0 : 1) : 2)
  );
}
export const detail = (r) =>
  r?.score != null
    ? `${scoreText(r)} · ${r.terminal ? "Final" : r.mate == null ? r.score + " cp" : "Mate"} · Depth ${r.depth ?? "–"}\nW / D / L   ${r.wdl ? r.wdl.map((n) => +(n / 10).toFixed(1) + "%").join(" / ") : "Unavailable"}\n${r.time != null ? r.time + " ms" : "–"}  ·  ${r.nps ? compact(r.nps) : "–"} NPS`
    : r?.time != null
      ? "Move time · " + r.time + " ms"
      : "Start analysis for a score";
let dragging = false;
export function chart(A, rows, kind) {
  const { $, s, go } = A,
    c = $("graph");
  if (!c) return;
  rows = Array.from(
    { length: Math.max(rows.length, s.timesByPly.length) },
    (_, i) =>
      s.timesByPly[i] == null ? rows[i] : { ...rows[i], time: s.timesByPly[i] },
  );
  if (!c.watch) {
    c.watch = new ResizeObserver(() => c.redraw?.());
    c.watch.observe(c);
  }
  c.redraw = () => draw(null);
  const start = s.line.fen.split(" "),
    offset = +(start[1] === "b"),
    num = (i) => (+start[5] || 1) + Math.floor((i - 1 + offset) / 2);
  function draw(hover) {
    const w = c.clientWidth,
      h = c.clientHeight,
      d = devicePixelRatio;
    if (w < 80 || h < 40) return;
    if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) {
      c.width = w * d;
      c.height = h * d;
    }
    const g = c.getContext("2d"),
      style = getComputedStyle(document.body),
      ink = (k) => style.getPropertyValue("--" + k);
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, w, h);
    const N = Math.max(1, s.line.moves.length, rows.length - 1),
      X = (i) => 46 + ((w - 64) * i) / N,
      Y = (v) => 12 + (h - 36) * (1 - v);
    const max = Math.max(1, ...rows.map((r) => r?.[kind.toLowerCase()] || 0)),
      evalMode = kind === "Eval",
      wdl = kind === "WDL";
    g.font = "11px Segoe UI";
    g.fillStyle = ink("sub");
    g.textAlign = "right";
    function line(x, y, a, b, col) {
      g.beginPath();
      g.moveTo(x, y);
      g.lineTo(a, b);
      g.strokeStyle = col;
      g.stroke();
    }
    for (const t of [0, 0.25, 0.5, 0.75, 1]) {
      let label = evalMode
        ? (t > 0.5 ? "+" : "") + (t * 12 - 6)
        : wdl
          ? t * 100 + "%"
          : kind === "Time"
            ? ((max * t) / 1000).toFixed(max < 2000 ? 2 : 1) + "s"
            : compact(t * max);
      g.fillText(label, 39, Y(t) + 4);
      line(X(0), Y(t), X(N), Y(t), t === 0.5 ? ink("mute") : ink("line"));
    }
    g.textAlign = "center";
    const step = Math.max(1, Math.ceil((N * 22) / (w - 64)));
    for (let i = 1; i <= N; i += 2 * step) g.fillText(num(i), X(i), h - 6);
    const points = rows.flatMap((r, i) => {
      if (!r) return [];
      const v = evalMode ? r.score : wdl ? r.wdl?.[0] : r[kind.toLowerCase()];
      if (v == null) return [];
      return [
        [
          X(i),
          Y(
            evalMode
              ? Math.min(1, Math.max(0, 0.5 + v / 1200))
              : wdl
                ? v / 1000
                : v / max,
          ),
          i,
        ],
      ];
    });
    if (!points.length) {
      g.fillStyle = ink("sub");
      g.fillText(
        wdl ? "No engine WDL samples" : "Awaiting analysis",
        w / 2,
        Y(0.5) - 9,
      );
    } else if (wdl) {
      points.forEach(([x, , i], j) => {
        let y = 0;
        rows[i].wdl.forEach((n, k) => {
          g.fillStyle = ["#e6ebee", "#85959d", "#273541"][k];
          g.fillRect(
            x - 2,
            Y(y / 1000),
            (points[j + 1]?.[0] ?? X(N)) - x + 4,
            (-n * (h - 36)) / 1000,
          );
          y += n;
        });
      });
    } else {
      const zero = Y(evalMode ? 0.5 : 0);
      const path = new Path2D();
      points.forEach(([x, y], i) =>
        i ? path.lineTo(x, y) : path.moveTo(x, y),
      );
      const area = new Path2D(path);
      area.lineTo(points.at(-1)[0], zero);
      area.lineTo(points[0][0], zero);
      area.closePath();
      for (const sign of [-1, 1]) {
        g.save();
        g.beginPath();
        g.rect(0, zero, w, sign * h);
        g.clip();
        g.fillStyle = sign === 1 ? "#e4615138" : "#33b58e40";
        g.fill(area);
        g.restore();
      }
      g.lineWidth = 1.8;
      g.strokeStyle = ink("chart");
      g.stroke(path);
      g.lineWidth = 1;
      for (const [x, y, i] of points) {
        const tag = s.notes[i - 1]?.class;
        g.fillStyle =
          { Blunder: "#e05252", Mistake: "#e5a93b", Brilliant: "#3fb97d" }[
            tag
          ] || ink("chart");
        g.beginPath();
        g.arc(x, y, tag ? 3 : 2, 0, Math.PI * 2);
        g.fill();
      }
    }
    line(X(s.ply), 7, X(s.ply), h - 20, ink("accent"));
    if (hover) {
      line(X(hover.i), 6, X(hover.i), h - 21, ink("sub"));
      line(46, hover.y, w - 18, hover.y, ink("sub"));
    }
  }
  function action(e, jump) {
    const i = Math.max(
      0,
      Math.min(
        s.line.moves.length,
        Math.round(
          ((e.offsetX - 46) * s.line.moves.length) / (c.clientWidth - 64),
        ),
      ),
    );
    draw({ i, y: e.offsetY });
    const tip = $("chartTip");
    tip.textContent =
      (i
        ? num(i) + ((i + offset) % 2 ? ". " : "… ") + s.full.san[i - 1]
        : "Start") +
      "\n" +
      detail(rows[i]);
    tip.style.left =
      Math.min(innerWidth - tip.offsetWidth - 10, e.clientX + 12) + "px";
    tip.style.top = Math.max(5, e.clientY - tip.offsetHeight - 12) + "px";
    if (jump && s.ply !== i) {
      tip.textContent = "";
      go(i);
    }
  }
  c.onpointermove = (e) => action(e, dragging && !!e.buttons);
  c.onpointerdown = (e) => {
    dragging = true;
    action(e, true);
  };
  c.onpointerleave = () => {
    draw();
    $("chartTip").textContent = "";
  };
  document.onpointerup = () => {
    dragging = false;
    $("chartTip").textContent = "";
  };
  draw();
}
