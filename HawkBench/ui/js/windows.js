import { data, historyView } from "./history.js";
const {
  event: { listen, emitTo },
  webviewWindow: { WebviewWindow },
} = window.__TAURI__;
export function windows(A) {
  const { s, cfg, $, render } = A,
    active = new Set();
  let view,
    holder,
    serial = 0;
  const opened = (k) => active.has(k);
  function refresh() {
    if (!s.mode) return;
    if ($("history") && !opened("graph")) {
      if (!holder) holder = $("history");
      else if (holder !== $("history")) $("history").replaceWith(holder);
      view ??= historyView(holder, A.go);
      view.update(data(A));
    }
    for (const k of active) {
      const packet = { light: cfg.light, accent: cfg.accent, serial: ++serial };
      if (k === "graph") packet.graph = data(A);
      else packet.logs = s.logs.slice(-500);
      emitTo(k, "desk-state", packet).catch(() => {});
    }
  }
  async function dock(k) {
    const w = await WebviewWindow.getByLabel(k);
    if (w) await w.close();
    active.delete(k);
    if (s.mode) render();
  }
  async function pop(k) {
    if (!s.mode) return;
    if (active.has(k)) {
      const existing = await WebviewWindow.getByLabel(k);
      if (existing) return existing.setFocus();
      return;
    }
    active.add(k);
    try {
      const current = await WebviewWindow.getByLabel(k);
      if (current) {
        await current.setFocus();
        refresh();
        return;
      }
      const w = new WebviewWindow(k, {
        url: "window.html",
        title:
          "HawkBench · " +
          (k === "graph" ? "Evaluation History" : "UCI Console"),
        width: 910,
        height: 460,
        minWidth: 450,
        minHeight: 245,
        resizable: true,
      });
      w.once("tauri://error", (e) => {
        active.delete(k);
        A.toast(String(e.payload));
        render();
      });
      w.once("tauri://destroyed", () => {
        active.delete(k);
        if (s.mode) render();
      });
      w.once("tauri://created", () => {
        if (!s.mode) dock(k);
        else render();
      });
    } catch (e) {
      active.delete(k);
      throw e;
    }
  }
  listen("desk-request", ({ payload: p }) => {
    if (!s.mode || !active.has(p.label)) return;
    if (p.dock) return dock(p.label);
    if (Number.isInteger(p.ply)) A.go(p.ply);
    if (p.clear) s.logs.length = 0;
    if (p.command && !s.live) A.call("send", { text: p.command });
    refresh();
  });
  return {
    pop,
    dock,
    opened,
    refresh,
    closeAll() {
      for (const k of active) dock(k);
    },
  };
}
