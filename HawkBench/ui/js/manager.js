import { glyph } from "./controls.js";
export function manager(A) {
  const { $, cfg, s, profile, esc, save, call, pick, toast } = A;
  if (s.live) return toast("Finish the game before changing engines");
  if (s.analyzing) A.uci.stop();
  function draw() {
    const original = profile(),
      p = structuredClone(original);
    A.settings.modal(
      "Engine manager",
      `<div class="settingsGrid"><div class="rail"><button class="primary" id="add">${glyph("plus")} Add engine</button><small class="tag">Profiles</small>${cfg.profiles.map((x, i) => `<button class="profile ${x === original ? "selected" : ""}" data-profile="${i}"><b>${esc(x.name)}</b><small>${x === original ? ($("status").classList.contains("ready") ? "Connected" : "Selected") : "Idle"} · ${x.values.EvalFile ? "NNUE · " + esc(x.values.EvalFile.split(/[\\/]/).pop()) : "UCI"}</small></button>`).join("")}</div><section class="content stack" id="editorBody"></section></div>`,
      "manager",
    );
    const add = async () => {
      const path = await pick("exe");
      if (!path) return;
      const base = {
        path,
        values: {},
        args: [],
        cwd: "",
        protocol: "UCI",
        name: path.split(/[\\/]/).pop(),
      };
      try {
        Object.assign(base, await call("probe", { profile: base }));
      } catch (e) {
        toast("Probe failed. Check arguments and directory: " + e);
      }
      cfg.index = cfg.profiles.push(base) - 1;
      change();
    };
    $("add").onclick = add;
    function change() {
      save();

      A.uci.connect();
      draw();
      A.render();
    }
    document.querySelectorAll("[data-profile]").forEach(
      (b) =>
        (b.onclick = () => {
          cfg.index = +b.dataset.profile;
          change();
        }),
    );
    if (!p) {
      $("editorBody").textContent = "Add a UCI executable to get started.";
      return;
    }
    const field = (key, title, dir) =>
      `<label>${title}<div class="row"><input class="grow" id="edit${key}" value="${esc(key === "args" ? (p.args || []).join("\n") : p[key])}">${dir ? `<button id="browse${key}">Browse…</button>` : ""}</div></label>`;
    $("editorBody").innerHTML =
      `<div class="row"><h3>${esc(p.author || "UCI profile")}</h3><button id="clone" class="push">Duplicate</button><button id="delete" class="bad">Delete</button></div>
 <div class="columns two">${field("name", "Profile name")}<label>Protocol<select><option>UCI</option></select></label></div>
 ${field("path", "Executable path", true)}${field("cwd", "Working directory", true)}
 <label>CLI arguments · one per line<textarea rows="2" id="editargs">${esc((p.args || []).join("\n"))}</textarea></label>
 <div id="meta" class="mono"></div><hr><div class="row"><h3>Engine options</h3><input type="search" id="filterOptions" placeholder="Search options" class="grow"><button id="resetAll">Reset all</button></div><div id="optionRows"></div>
 <div class="dialogActions"><button id="probe">Probe</button><button class="primary" id="applyProfile">Save & restart</button></div>`;
    for (const k of ["name", "path", "cwd", "args"])
      $("edit" + k).onchange = (e) => {
        p[k] =
          k === "args"
            ? e.target.value.split("\n").filter(Boolean)
            : e.target.value.trim();
      };
    for (const k of ["path", "cwd"])
      $("browse" + k).onclick = async () => {
        let v = await pick(k === "path" ? "exe" : "", k === "cwd");
        if (v) {
          $("edit" + k).value = p[k] = v;
        }
      };
    $("clone").onclick = () => {
      const q = structuredClone(p);
      q.name += " copy";
      cfg.index = cfg.profiles.push(q) - 1;
      change();
    };
    $("delete").onclick = async () => {
      if (cfg.confirm && !(await A.ask("Delete this engine profile?"))) return;
      cfg.profiles.splice(cfg.index, 1);
      cfg.index = 0;
      call("cancel", { key: "engine" });
      change();
    };
    $("probe").onclick = async () => {
      let { author, options } = await call("probe", { profile: p });
      Object.assign(p, { author, options });
      Object.assign(original, { author, options });

      rows();
    };
    $("applyProfile").onclick = () => {
      if (!p.path || !p.name) return toast("Enter a name and executable path");
      if (
        ![...$("editorBody").querySelectorAll("input")].every((x) =>
          x.reportValidity(),
        )
      )
        return;
      Object.assign(original, p);
      save();

      A.uci.connect();
      $("popup").close();
      A.render();
    };
    $("resetAll").onclick = () => {
      p.values = {};

      rows();
    };
    function rows() {
      const list = $("optionRows");
      list.replaceChildren();
      for (const o of p.options || []) {
        const k = o.name,
          v = p.values[k] ?? o.default ?? "",
          row = document.createElement("div");
        row.className = "optionRow";
        row.dataset.name = k;
        const file = /EvalFile|BookPath|SyzygyPath|BookFile/i.test(k);
        row.innerHTML = `<b>${esc(k)}</b><div class="row">${o.kind === "combo" ? "<select>" + o.var.map((z) => "<option>" + esc(z) + "</option>").join("") + "</select>" : o.kind === "button" ? "<button>Run</button>" : o.kind === "check" ? '<input type="checkbox">' : o.kind === "spin" ? `<input type="number" min="${+o.min}" max="${+o.max}">` : '<input class="grow">'}${file ? `<button class="browse" title="Browse">${glyph("folder")}</button>` : ""}</div><button title="Reset option" class="reset icon">${glyph("reset")}</button>`;
        const el = row.querySelector("input,select,button");
        el.setAttribute("aria-label", k);
        if (o.kind === "check") el.checked = k !== "OwnBook" && v === "true";
        else el.value = v;
        if (k === "OwnBook") {
          el.disabled = true;
          row.title = "The GUI manages opening books";
        }
        if (o.kind === "button")
          el.onclick = () => call("send", { text: "setoption name " + k });
        el.onchange = () => {
          if (!el.checkValidity()) return el.reportValidity();
          p.values[k] = o.kind === "check" ? String(el.checked) : el.value;
        };
        row.querySelector(".reset").onclick = () => {
          delete p.values[k];

          rows();
        };
        if (file) {
          const use = (f) => {
            if (!f) return;
            el.value = f;
            el.onchange();
            cfg.recent = [...new Set([f, ...cfg.recent])].slice(0, 10);

            rows();
          };
          row.querySelector(".browse").onclick = async () =>
            use(
              await pick(
                /EvalFile/i.test(k) ? "nnue" : /Book/i.test(k) ? "bin" : "",
                /Syzygy/i.test(k),
              ),
            );
          if (cfg.recent.length) {
            const recent = document.createElement("select");
            recent.add(new Option("Recent paths…", ""));
            cfg.recent.forEach((f) => recent.add(new Option(f, f)));
            recent.onchange = () => use(recent.value);
            row.append(recent);
          }
        }
        list.append(row);
      }
      $("filterOptions").oninput();
      const path = p.values.EvalFile;
      $("meta").textContent =
        s.netMessage || "Using the engine’s default evaluation";
      if (path)
        call("net_info", { path }).then((x) => {
          if (
            x &&
            $("meta") &&
            original === profile() &&
            p.values.EvalFile === path
          )
            $("meta").textContent =
              `${x.name}  ·  ${(x.size / 1048576).toFixed(2)} MiB  ${x.flags ? "·  flags=" + x.flags : ""}`;
        });
    }
    $("filterOptions").oninput = () => {
      for (const r of $("optionRows").children)
        r.hidden = !r.dataset.name
          .toLowerCase()
          .includes($("filterOptions").value.toLowerCase());
    };
    rows();
  }
  draw();
}
