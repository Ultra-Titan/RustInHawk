import { scoreText } from "./charts.js";
export function normalize(r) {
  if (!r) return null;
  const sign = r.side === 1 ? -1 : 1;
  return {
    ...r,
    score:
      r.cp != null
        ? r.cp * sign
        : r.mate != null
          ? 30000 * Math.sign(r.mate) * sign
          : null,
    wdl: sign < 0 ? r.wdl?.slice().reverse() : r.wdl,
  };
}
export function data(A) {
  const { s, cfg } = A,
    game = A.match.selected(),
    names = s.line.headers || {};
  const sources = [];
  const samples = s.line.samples || [];
  if (samples.length)
    for (let i = 0; i < 2; i++)
      sources.push({
        label: (i ? "Black · " : "White · ") + (i ? names.Black : names.White),
        rows: [
          null,
          ...samples.map((r) => (r?.side === i ? normalize(r) : null)),
        ],
      });
  if (!samples.length || s.analyzing || s.metrics.some(Boolean)) {
    sources.push({ label: A.profile()?.name || "Analysis", rows: s.metrics });
    if (s.secondary?.some(Boolean))
      sources.push({
        label: cfg.profiles[s.other]?.name || "Second",
        rows: s.secondary,
      });
  }
  return {
    sources,
    fen: s.line.fen,
    san: s.full.san,
    ply: s.ply,
    clocks: s.full.clocks,
    times: s.timesByPly,
    light: cfg.light,
    accent: cfg.accent,
    resign: game ? s.spec.resign : 0,
    draw: game ? s.spec.draw : 0,
  };
}
export function historyView(host, jump) {
  let state,
    kind = "Eval",
    zoom = 1,
    left = 0,
    grab,
    hover,
    rules = false,
    frame;
  const kinds = ["Eval", "Depth", "Time", "NPS", "WDL"],
    compact = (n) =>
      Intl.NumberFormat("en", {
        notation: "compact",
        maximumFractionDigits: 1,
      }).format(n);
  host.innerHTML = `<div class="historyTools"><div class="seg">${kinds.map((k) => `<button data-kind="${k}">${k}</button>`).join("")}</div><button title="50-move clock and adjudication limits" data-act="rules">50</button><button data-act="out" title="Zoom out">−</button><button data-act="in" title="Zoom in">+</button><button data-act="reset" title="Fit game">Fit</button></div><div class="legend"></div><canvas class="curve" tabindex="0" aria-label="Evaluation history. Arrow keys step moves. Wheel zooms, Shift-drag pans."></canvas>`;
  const canvas = host.querySelector("canvas"),
    legend = host.querySelector(".legend"),
    tip = document.getElementById("chartTip");
  const clamp = (v, l, h) => Math.max(l, Math.min(v, h));
  const dims = () => {
    const n = Math.max(1, state.san.length),
      span = Math.min(n, Math.max(4, n / zoom)),
      w = canvas.clientWidth,
      h = canvas.clientHeight;
    left = clamp(left, 0, n - span);
    return {
      n,
      span,
      w,
      h,
      x: (i) => 48 + ((i - left) * (w - 65)) / span,
      at: (x) =>
        clamp(
          Math.round(left + ((x - 48) * span) / (w - 65)),
          0,
          state.san.length,
        ),
    };
  };
  function draw() {
    if (!state || !canvas.isConnected) return;
    const { n, span, w, h, x, at } = dims();
    if (w < 100 || h < 48) return;
    const d = devicePixelRatio,
      style = getComputedStyle(document.body),
      color = (k) => style.getPropertyValue("--" + k);
    if (
      canvas.width !== Math.round(w * d) ||
      canvas.height !== Math.round(h * d)
    ) {
      canvas.width = Math.round(w * d);
      canvas.height = Math.round(h * d);
    }
    const g = canvas.getContext("2d");
    g.setTransform(d, 0, 0, d, 0, 0);
    g.clearRect(0, 0, w, h);
    const colors = state.light
      ? ["#007761", "#1965bd", "#ab5014", "#b52b47"]
      : ["#62d6ae", "#74baff", "#ffc36b", "#ff849d"];
    const sources = state.sources,
      fields = state.fen.split(" "),
      black = +(fields[1] === "b");
    const num = (i) => (+fields[5] || 1) + Math.floor((i - 1 + black) / 2);
    const key = kind.toLowerCase(),
      ev = kind === "Eval",
      wdl = kind === "WDL",
      depth = kind === "Depth";
    const value = (r, i, k) =>
      k === "eval"
        ? r?.score
        : k === "time"
          ? (state.times?.[i] ?? r?.time)
          : r?.[k];
    let max = ev ? Math.max(600, rules ? state.resign : 0) : wdl ? 100 : 1;
    for (const { rows } of sources)
      for (let i = 0; i <= n; i++)
        if (!ev && !wdl)
          max = Math.max(
            max,
            value(rows[i], i, key) || 0,
            depth ? rows[i]?.seldepth || 0 : 0,
          );
    if (!ev && !wdl) max = 4 * Math.ceil(max / 4);
    const lo = ev ? -max : 0,
      y = (v) => 11 + ((h - 34) * (max - clamp(v, lo, max))) / (max - lo);
    const line = (a, b, c, e, ink, width = 1) => {
      g.beginPath();
      g.moveTo(a, b);
      g.lineTo(c, e);
      g.strokeStyle = ink;
      g.lineWidth = width;
      g.stroke();
    };
    g.font = (w > 670 ? "12" : "11") + "px Segoe UI";
    g.textAlign = "right";
    g.fillStyle = color("sub");
    for (let i = 0; i <= 4; i += h < 98 ? 2 : 1) {
      const v = lo + ((max - lo) * i) / 4;
      const label = ev
        ? (v > 0 ? "+" : "") + v / 100
        : wdl
          ? v + "%"
          : key === "time"
            ? max < 1000
              ? v + "ms"
              : +(v / 1000).toFixed(2) + "s"
            : compact(v);
      g.fillText(label, 42, y(v) + 4);
      line(
        48,
        y(v),
        w - 17,
        y(v),
        ev && i === 2 ? color("mute") : color("line"),
      );
    }
    const step = 2 * Math.max(1, Math.ceil((span * 26) / (w - 65)));
    g.textAlign = "center";
    for (let i = 1; i <= n; i += step) {
      if (x(i) < 48 || x(i) > w - 16) continue;
      g.fillText(num(i), x(i), h - 5);
      line(x(i), 11, x(i), h - 23, color("line"));
    }
    g.save();
    g.beginPath();
    g.rect(47, 5, w - 63, h - 22);
    g.clip();
    let samples = 0;
    function path(rows, k, col, dash = false) {
      const pts = [];
      for (let i = 0; i <= n; i++) {
        const r = rows[i];
        let v =
          k === "clock"
            ? state.clocks?.[i]
            : typeof k === "number"
              ? r?.wdl?.[k] / 10
              : value(r, i, k);
        if (!Number.isFinite(v)) continue;
        pts.push([
          x(i),
          k === "clock" ? 11 + (h - 34) * (1 - Math.min(v / 100, 1)) : y(v),
        ]);
      }
      if (!pts.length) return;
      if (k !== "clock") samples += pts.length;
      const p = new Path2D();
      pts.forEach(([a, b], i) => (i ? p.lineTo(a, b) : p.moveTo(a, b)));
      if (ev && k === "eval") {
        const area = new Path2D(p);
        area.lineTo(pts.at(-1)[0], y(0));
        area.lineTo(pts[0][0], y(0));
        area.closePath();
        g.fillStyle = col + "22";
        g.fill(area);
      }
      g.strokeStyle = g.fillStyle = col;
      g.lineWidth = dash ? 1.2 : 1.9;
      g.setLineDash(dash ? [4, 3] : []);
      g.stroke(p);
      g.setLineDash([]);
      if (!dash && pts.length / span < 5)
        for (const [a, b] of pts) {
          g.beginPath();
          g.arc(a, b, 2.7, 0, Math.PI * 2);
          g.fill();
        }
    }
    sources.forEach(({ rows }, j) => {
      if (wdl) {
        ["#319d77", "#8997a5", "#db645a"].forEach((v, k) =>
          path(rows, k, v, j % 2 === 1),
        );
      } else {
        path(rows, key, colors[j]);
        if (depth) path(rows, "seldepth", colors[j], true);
      }
    });
    if (rules) {
      path([], "clock", color("sub"), true);
      if (ev)
        for (const t of [state.resign, state.draw])
          if (t > 0)
            for (const sign of [-1, 1]) {
              g.setLineDash([3, 5]);
              line(
                48,
                y(sign * t),
                w - 17,
                y(sign * t),
                t === state.resign ? "#db645a" : "#8997a5",
              );
              g.setLineDash([]);
            }
    }
    if (!samples) {
      g.fillStyle = color("sub");
      g.fillText(
        wdl ? "No WDL reported" : "Waiting for " + kind.toLowerCase() + " data",
        w / 2 + 15,
        h * 0.33,
      );
    }
    line(x(state.ply), 6, x(state.ply), h - 20, state.accent, 1.5);
    if (hover) {
      const i = at(hover.x);
      line(x(i), 6, x(i), h - 22, color("sub"));
      line(48, hover.y, w - 17, hover.y, color("mute"));
      let text = i
        ? num(i) + ((i + black) % 2 ? ". " : "… ") + state.san[i - 1]
        : "Starting position";
      if (state.clocks?.length)
        text += "   ·   Halfmoves " + state.clocks[i] + "/100";
      for (const { label, rows } of sources) {
        let j = i,
          r = rows[j];
        if (!r && i > 0) r = rows[--j];
        if (!r) continue;
        text +=
          "\n" +
          label +
          (j !== i ? " (previous ply)" : "") +
          "   " +
          (r.book ? "Book" : r.score != null ? scoreText(r) : "–") +
          "\nDepth " +
          (r.depth ?? "–") +
          " / " +
          (r.seldepth ?? "–") +
          "   ·   " +
          (state.times[j] ?? r.time ?? "–") +
          " ms   ·   " +
          (r.nodes?.toLocaleString() ?? "–") +
          " nodes   ·   " +
          (r.nps ? compact(r.nps) : "–") +
          " NPS";
        if (r.wdl)
          text += "\nW / D / L   " + r.wdl.map((x) => x / 10 + "%").join(" / ");
        if (r.pv) text += "\n" + r.pv.slice(0, 10).join(" ");
      }
      tip.textContent = text;
      tip.style.left =
        clamp(hover.cx + 10, 6, innerWidth - tip.offsetWidth - 8) + "px";
      tip.style.top =
        clamp(
          hover.cy - tip.offsetHeight - 12,
          6,
          innerHeight - tip.offsetHeight - 8,
        ) + "px";
    }
    g.restore();
    legend.replaceChildren();
    function chip(label, col) {
      const el = document.createElement("span");
      el.style.setProperty("--series", col);
      el.textContent = label;
      legend.append(el);
    }
    sources.forEach(({ label, rows }, i) =>
      chip(
        wdl
          ? label +
              (rows.some((r) => r?.wdl)
                ? i % 2
                  ? " · dashed"
                  : " · solid"
                : " · unavailable")
          : label,
        colors[i],
      ),
    );
    if (depth) chip("Seldepth · dashed", color("sub"));
    if (wdl) chip("W / D / L · green / gray / red", color("sub"));
    if (rules) chip("Halfmoves · 0–100", color("sub"));
    if (zoom > 1) chip("Shift + drag to pan", color("sub"));
    host
      .querySelectorAll("[data-kind]")
      .forEach((b) => b.classList.toggle("on", b.dataset.kind === kind));
    host.querySelector("[data-act=rules]").classList.toggle("on", rules);
  }
  function repaint() {
    cancelAnimationFrame(frame);
    frame = requestAnimationFrame(draw);
  }
  function scale(factor, x = canvas.clientWidth / 2) {
    const before = dims(),
      i = before.at(x);
    zoom = clamp(zoom * factor, 1, Math.max(1, before.n / 4));
    left += (before.span - dims().span) * clamp((i - left) / before.span, 0, 1);
    draw();
  }
  host.onclick = (e) => {
    const { kind: k, act } = e.target.dataset;
    if (k) kind = k;
    if (act === "in" || act === "out") scale(act === "in" ? 1.6 : 0.625);
    if (act === "reset") {
      left = 0;
      zoom = 1;
    }
    if (act === "rules") rules = !rules;
    draw();
  };
  canvas.onwheel = (e) => {
    e.preventDefault();
    if (e.shiftKey) {
      left += (Math.sign(e.deltaY) * dims().span) / 8;
      draw();
    } else scale(e.deltaY < 0 ? 1.2 : 1 / 1.2, e.offsetX);
  };
  const clear = () => {
    hover = null;
    tip.textContent = "";
    draw();
  };
  window.addEventListener("blur", clear);
  const move = (e) => {
    if (grab?.pan) {
      left =
        grab.left -
        ((e.clientX - grab.x) * dims().span) / (canvas.clientWidth - 65);
      draw();
      return;
    }
    hover = { x: e.offsetX, y: e.offsetY, cx: e.clientX, cy: e.clientY };
    const i = dims().at(e.offsetX);
    if (grab && grab.i !== i) {
      grab.i = i;
      jump(i);
    }
    repaint();
  };
  canvas.onpointerdown = (e) => {
    canvas.setPointerCapture(e.pointerId);
    grab = { left, x: e.clientX, pan: e.shiftKey || e.button === 1 };
    move(e);
  };
  canvas.onpointermove = move;
  canvas.onpointerleave = clear;
  canvas.onlostpointercapture = () => {
    grab = null;
    clear();
  };
  canvas.onkeydown = (e) => {
    if (["ArrowLeft", "ArrowRight"].includes(e.key)) {
      e.stopPropagation();
      jump(
        clamp(
          state.ply + (e.key === "ArrowLeft" ? -1 : 1),
          0,
          state.san.length,
        ),
      );
    }
  };
  const observer = new ResizeObserver(repaint);
  observer.observe(canvas);
  return {
    update(next) {
      state = next;
      repaint();
    },
    destroy() {
      window.removeEventListener("blur", clear);
      observer.disconnect();
      tip.textContent = "";
      cancelAnimationFrame(frame);
    },
  };
}
