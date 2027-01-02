import { historyView } from "./history.js";
const {
  event: { listen, emitTo },
  webviewWindow: { getCurrentWebviewWindow },
} = window.__TAURI__;
const label = getCurrentWebviewWindow().label;
const $ = (k) => document.getElementById(k),
  send = (p) => emitTo("main", "desk-request", { ...p, label });
$("dockBack").onclick = () => send({ dock: true });
const graph = label === "graph";
$("caption").textContent = graph ? "Evaluation history" : "UCI console";
let view,
  logs = [],
  last = 0;
function paint() {
  const el = $("stream");
  el.textContent = logs
    .filter((x) => x.toLowerCase().includes($("filter").value.toLowerCase()))
    .join("\n");
  el.scrollTop = el.scrollHeight;
}
if (graph) view = historyView($("history"), (ply) => send({ ply }));
else {
  $("history").innerHTML =
    '<div class="row"><input id="filter" placeholder="Filter" class="grow"><button id="clear">Clear</button><button id="copy">Copy</button></div><pre id="stream" class="fill"></pre><form id="input" class="row"><input id="command" class="grow" placeholder="UCI command"><button>Send</button></form>';
  $("filter").oninput = paint;
  $("clear").onclick = () => send({ clear: true });
  $("copy").onclick = () =>
    navigator.clipboard.writeText($("stream").textContent);
  $("input").onsubmit = (e) => {
    e.preventDefault();
    send({ command: $("command").value });
    $("command").value = "";
  };
}
await listen("desk-state", ({ payload: p }) => {
  if (p.serial <= last) return;
  last = p.serial;
  document.body.dataset.theme = p.light ? 2 : 0;
  document.body.style.setProperty("--accent", p.accent);
  if (graph) view.update(p.graph);
  else {
    logs = p.logs;
    paint();
  }
});
await send({ ready: true });
