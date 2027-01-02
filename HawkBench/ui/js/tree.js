// Variations share their parent's prefix up to (but excluding) the move they replace.
// Delegate SAN validation and canonicalization to the same Rust parser as the main line.
export async function importTree(call, text) {
  const line = await call("parse", { text });
  const headers = text
    .split(/\r?\n/)
    .filter((x) => x.trimStart().startsWith("["))
    .join("\n");
  const body = text
    .replace(/^\s*\[.*?\]\s*$/gm, "")
    .replace(/\{[^}]*\}|;[^\n]*/g, " ")
    .replace(/\d+\.{1,3}|\$\d+/g, " ");
  const stack = [],
    branches = [];
  let tokens = [];
  for (const t of body.match(/[()]|[^()\s]+/g) || []) {
    if (t === "(") {
      stack.push(tokens);
      tokens = tokens.slice(0, -1);
    } else if (t === ")") {
      if (!stack.length) throw Error("Unexpected end of variation");
      const v = await call("parse", {
        text: headers + "\n\n" + tokens.join(" ") + " *",
      });
      v.result = "*";
      branches.push(v);
      tokens = stack.pop();
    } else if (!/^(?:\*|0-1|1-0|1\/2-1\/2|[!?.]+)$/.test(t)) tokens.push(t);
  }
  if (stack.length) throw Error("Unclosed variation");
  return { line, branches };
}
export async function exportTree(call, line, full, branches) {
  if (!branches.length) return full.pgn;
  const root = new Map();
  function insert(san) {
    let node = root;
    for (const token of san) {
      if (!node.has(token)) node.set(token, new Map());
      node = node.get(token);
    }
  }
  insert(full.san);
  for (const v of branches)
    if (v.fen === line.fen) insert((await call("snapshot", { line: v })).san);
  function write(node, i, first = true) {
    const [main, ...alts] = [...node.keys()];
    if (!main) return "";
    const prefix =
      i % 2
        ? first
          ? Math.floor(i / 2) + "... "
          : ""
        : Math.floor(i / 2) + ". ";
    return (
      prefix +
      main +
      alts
        .map((a) => " (" + write(new Map([[a, node.get(a)]]), i) + ")")
        .join("") +
      " " +
      write(node.get(main), i + 1, false)
    );
  }
  const fields = line.fen.split(" "),
    ply = 2 * (Number(fields[5]) || 1) + Number(fields[1] === "b");
  const tags = full.pgn
    .split("\n")
    .filter((x) => x.startsWith("["))
    .join("\n");
  return tags + "\n\n" + write(root, ply) + full.result;
}
