import { exportTree } from "./tree.js";
import { configure } from "./setup.js";
export function editor(A, room) {
  const { s, $, btn, board, esc, call, show, replace, copy, load, write, uci } =
    A;
  if (s.live) {
    $("pane").innerHTML = "Finish the current game before editing.";
    return;
  }
  const boxLine = s.line;
  const source = room?.editorPosition() || s.x.fen;
  const [_, turn, rights, ep, half, full] = source.split(" ");
  s.edit = {
    map: board.parse(source),
    piece: "",
    fen: () =>
      [
        board.compress(s.edit.map),
        $("turn").value,
        [..."KQkq"].filter((c) => $("r" + c).checked).join("") || "-",
        $("ep").value || "-",
        $("half").value,
        $("full").value,
      ].join(" "),
  };
  $("pane").className = "compact";
  $("pane").innerHTML =
    `<div id="palette">${[..."KQRBNPkqrbnp"].map((p) => btn("pc" + p, board.img(p))).join("")}</div><div class="row equal">${btn("pointer", "Move") + btn("erase", "Erase") + btn("resetBoard", "Start") + btn("empty", "Clear") + btn("invert", "Flip")}</div><div class="row"><select id="turn"><option value="w">White</option><option value="b">Black</option></select>${[..."KQkq"].map((c) => `<label class="row"><input id="r${c}" type="checkbox" ${rights.includes(c) ? "checked" : ""}>${c}</label>`).join("")}<input id="ep" title="En passant" size="2" value="${ep}"></div>${["fen", "pgn"].map((k) => `<label>${k.toUpperCase()}<textarea id="${k}" rows="${k === "fen" ? 2 : 4}">${esc(s.x[k])}</textarea></label><div class="row equal">${["Copy", "Paste", "Load", "Save", "Import"].map((x) => btn(k + x, x)).join("")}</div>`).join("")}<div class="row equal">${btn("applyPlay", "Play from here", "primary") + btn("analyze", "Analyze here")}</div>`;
  exportTree(call, s.line, s.full, s.branches).then((pgn) => {
    if ($("pgn") && s.line === boxLine) $("pgn").value = pgn;
  });
  if (s.mode) {
    $("pane").insertAdjacentHTML(
      "afterbegin",
      '<div class="row spread"><h3>Position editor</h3><button id="backDesk">Back to analysis</button></div>',
    );
    $("backDesk").onclick = () => show(1, 0);
  } else {
    $("fen").value = source;
    $("analyze").textContent = "Analyze position";
    $("pane").insertAdjacentHTML("afterbegin", btn("returnEditor", "Cancel and return"));
    $("returnEditor").onclick = room.cancelEditor;
  }
  $("turn").value = turn;
  $("fen")
    .closest("label")
    .insertAdjacentHTML(
      "beforebegin",
      `<div class="row equal"><label>Halfmove<input type="number" min="0" max="65535" id="half" value="${half}"></label><label>Fullmove<input type="number" min="1" max="65535" id="full" value="${full}"></label></div><small id="valid"></small>`,
    );
  const currentEdit = s.edit;
  function syncRights() {
    if (!room) return;
    const { map } = currentEdit;
    for (const [flag, king, rook] of [
      ["K","e1","h1"], ["Q","e1","a1"], ["k","e8","h8"], ["q","e8","a8"],
    ]) {
      const box = $("r"+flag);
      const white = king === "e1";
      box.disabled = map[king] !== (white ? "K" : "k") || map[rook] !== (white ? "R" : "r");
      if (box.disabled) box.checked = false;
    }
  }
  function display(fen) {
    const [, side, flags, target, h, n] = fen.split(" ");
    currentEdit.map = board.parse(fen);
    // The select enhancer observes option mutations.
    $("turn").replaceChildren(...Array.from($("turn").options));
    $("turn").value = side;
    for (const c of "KQkq") $("r"+c).checked = flags.includes(c);
    $("ep").value = target;
    $("half").value = h;
    $("full").value = n;
    syncRights();
    $("fen").value = currentEdit.fen();
    board.draw();
  }
  const validate = async (fromText = false) => {
    const fen = $("fen").value;
    let text = "Legal position",
      ok = true;
    try {
      if (room) {
        $("applyPlay").disabled = $("analyze").disabled = true;
        if (fen.trim().split(/\s+/).length !== 6) throw Error("Expected six FEN fields");
      }
      const x = await call("snapshot", { line: { fen, moves: [] } });
      if (s.edit !== currentEdit || $("fen").value !== fen) return;
      if (room && fromText) display(x.fen);
    } catch (e) {
      if (s.edit !== currentEdit || $("fen").value !== fen) return;
      text = String(e);
      ok = false;
    }
    $("valid").textContent = ok ? "Valid FEN" : text;
    $("valid").className = ok ? "good" : "bad";
    $("applyPlay").disabled = $("analyze").disabled = !ok;
  };
  $("fen").oninput = () => validate(true);
  syncRights();
  validate();
  board.tray();
  $("ep").setAttribute("aria-label", "En passant target");
  $("turn").setAttribute("aria-label", "Side to move");
  $("ep").placeholder = "EP";
  $("ep").title = "En passant target";

  const update = (s.edit.update = () => {
    syncRights();
    $("fen").value = s.edit.fen();
    validate();
  });
  for (const k of ["turn", "half", "full", "ep", "rK", "rQ", "rk", "rq"])
    $(k).onchange = update;
  if (room) {
    for (const k of ["ep", "half", "full"]) $(k).oninput = update;
    $("valid").setAttribute("role", "status");
  }
  for (const p of [..."KQRBNPkqrbnp", "-", ""]) {
    const id = p === "-" ? "erase" : p ? "pc" + p : "pointer";
    $(id).onclick = () => {
      s.edit.piece = p;
      document
        .querySelectorAll("#palette button,#pointer,#erase")
        .forEach((x) => x.classList.toggle("on", x.id === id));
    };
  }
  $("empty").onclick = () => {
    s.edit.map = {};
    for (const c of "KQkq") $("r" + c).checked = false;
    $("ep").value = "-";
    $("half").value = 0;
    $("full").value = 1;
    update();
    board.draw();
  };
  $("resetBoard").onclick = () => {
    if (!room) return replace({ fen: s.start, moves: [] });
    display(s.start);
    validate();
  };
  $("invert").onclick = () => $("flip").click();
  for (const k of ["fen", "pgn"]) {
    $(k + "Copy").onclick = () => copy($(k).value);
    $(k + "Paste").onclick = async () => {
      $(k).value = await navigator.clipboard.readText();
      if (k === "fen") validate(true);
    };
    $(k + "Load").onclick = async () => {
      $(k).value = (await load(k)) || $(k).value;
      if (k === "fen") validate(true);
    };
    $(k + "Save").onclick = () => write($(k).value, k);
    $(k + "Import").onclick = async () => {
      if (room) {
        if (k === "pgn") return room.loadPosition($("pgn").value);
        return validate(true);
      }
      await A.importGame($(k).value);
      if (k === "pgn") show(s.mode, s.mode ? 0 : 1);
    };
  }
  if (room) {
    // Keep primary actions in the normal flow above the optional import tools.
    $("valid").after($("applyPlay").parentElement);
    $("applyPlay").onclick = () => room.newGame($("fen").value);
    $("analyze").onclick = () => room.loadPosition($("fen").value);
    return;
  }
  $("applyPlay").onclick = async () => {
    await $("fenImport").onclick();
    show(1, 0);
    configure(A, false, 0, false, true);
  };
  $("analyze").onclick = async () => {
    await $("fenImport").onclick();
    show(1, 0);
    uci.analyze();
  };
}
