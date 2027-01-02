export function utilities(A) {
  const { $, s, cfg, settings, esc, call, pick, save, profile, toast, load } =
    A;
  function tags() {
    const l = s.line,
      h = l.headers || {};
    const fields = {
      Event: "HawkBench",
      White: "White",
      Black: "Black",
      ...h,
      Result: s.full.result,
      Termination: h.Termination || "",
      TimeControl: h.TimeControl || "-",
      ECO: h.ECO || s.full.opening?.slice(0, 3) || "",
      PlyCount: l.moves.length,
    };
    const frozen = s.live || s.spectate != null;
    settings.modal(
      "Game info · PGN tags",
      `<section class="content stack"><div class="tagGrid">${Object.entries(
        fields,
      )
        .filter(([k]) => /^[a-z0-9_]+$/i.test(k))
        .map(
          ([k, v]) =>
            `<label>${esc(k)}<input data-tag="${esc(k)}" value="${esc(v)}" ${frozen || ["PlyCount", "Variant", "SetUp", "FEN"].includes(k) ? "readonly" : ""}></label>`,
        )
        .join(
          "",
        )}</div><button class="primary" id="storeTags">${frozen ? "Done" : "Save tags"}</button></section>`,
    );
    $("storeTags").onclick = async () => {
      if (!frozen) {
        const res = document.querySelector("[data-tag=Result]").value;
        if (!["1-0", "0-1", "1/2-1/2", "*"].includes(res))
          return toast("Use 1-0, 0-1, 1/2-1/2 or *");
        l.headers ??= {};
        document
          .querySelectorAll("[data-tag]")
          .forEach((el) => (l.headers[el.dataset.tag] = el.value));
        l.result = res;
        cfg.last = l;
        save();
        s.full = await call("snapshot", { line: l });
        await A.refresh();
      }
      $("popup").close();
    };
  }
  function book() {
    settings.modal(
      "Polyglot book",
      `<div class="content stack"><small>${esc(s.x.fen)}</small><div class="row"><input class="grow" id="bin" value="${esc(cfg.book)}" placeholder="Select a Polyglot .bin"><button id="browseBin">Browse…</button><button id="readBin">Inspect</button></div><div id="bookRows" class="stack"></div><button id="applyBin" class="primary">Use as default book</button></div>`,
    );
    $("browseBin").onclick = async () => {
      let path = await pick("bin");
      if (path) {
        $("bin").value = path;
        inspect();
      }
    };
    async function inspect() {
      const { rows, count } = await call("book_candidates", {
        path: $("bin").value,
        line: A.visible(),
      });
      const sum = rows.reduce((n, m) => n + m.weight, 0);
      if (!$("bookRows")) return;
      $("bookRows").innerHTML =
        `<h3>${rows.length} choices · ${count.toLocaleString()} entries</h3>` +
        rows
          .map(
            (r) =>
              `<button class="row spread" data-move="${r.uci}"><strong>${esc(r.san)}</strong><span>Weight ${r.weight} · ${Math.round((r.weight * 100) / (sum || 1))}%</span></button>`,
          )
          .join("");
      $("bookRows")
        .querySelectorAll("button")
        .forEach((b) => {
          b.disabled = s.spectate != null || s.live;
          b.onclick = () => {
            $("popup").close();
            A.move(b.dataset.move);
          };
        });
    }
    $("readBin").onclick = inspect;
    $("applyBin").onclick = () => {
      cfg.book = $("bin").value;
      save();
      $("popup").close();
    };
    if (cfg.book) inspect();
  }
  function epd() {
    settings.modal(
      "EPD test",
      `<div class="content stack"><h3>${esc(profile().name)}</h3><textarea rows="5" id="epdInput" placeholder="One position per line, optional bm operations"></textarea><div class="row"><button id="openEpd">Load EPD…</button><label>Milliseconds per position<input type="number" min="10" max="60000" value="250" id="ms"></label><button class="primary push" id="testEpd">Run suite</button></div><div class="stack" id="results"></div></div>`,
    );
    $("openEpd").onclick = async () =>
      ($("epdInput").value = (await load("epd")) || "");
    $("testEpd").onclick = async (e) => {
      const b = e.target;
      b.disabled = true;
      const out = $("results");
      out.textContent = "Testing…";
      try {
        const rows = await call("epd_test", {
          profile: profile(),
          text: $("epdInput").value,
          limit: +$("ms").value,
        });
        out.innerHTML =
          rows
            .map(
              (r, i) =>
                `<div>#${i + 1} · ${esc(r.move)} · ${r.pass == null ? "No reference" : r.pass ? "Pass" : "Expected " + esc(r.expected)} · Depth ${r.info.depth || "–"}</div>`,
            )
            .join("") || "Enter a position";
      } finally {
        b.disabled = false;
      }
    };
  }
  return { epd, tags, book };
}
