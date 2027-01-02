const shapes = {
  close: "M6 6l12 12M6 18L18 6",
  down: "M6 9l6 6 6-6",
  right: "M9 6l6 6-6 6",
  check: "M4 13l5 5L20 6",
  plus: "M5 12h14M12 5v14",
  clock: "M21 12a9 9 0 1 1-18 0 9 9 0 1 1 18 0M12 6v6l4 2",
  file: "M5 3h10l4 4v14H5ZM14 3v6h5M8 13h8m-8 4h5",
  folder: "M3 6V4h7l2 3h9v13H3ZM3 10h18",
  copy: "M8 8h12v13H8ZM4 16V3h12",
  play: "M6 4v16l13-8Z",
  pause: "M8 5v14M16 5v14",
  engine:
    "M5 5h14v14H5ZM9 9h6v6H9ZM9 2v3m6-3v3M2 9h3m-3 6h3m4 4v3m6-3v3m4-13h3m-3 6h3",
  trophy:
    "M7 3h10v6a5 5 0 0 1-10 0ZM7 5H3q0 6 5 6m9-6h4q0 6-5 6m-4 3v6m-5 1h10",
  chart: "M3 3v17h18M6 15l4-5 4 2 6-8",
  view: "M2 12Q12 -3 22 12Q12 27 2 12ZM15 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
  sound: "M3 9h4l5-5v16l-5-5H3ZM16 8q4 4 0 8m3-11q6 7 0 14",
  mute: "M3 9h4l5-5v16l-5-5H3ZM16 9l6 6m0-6-6 6",
  grid: "M3 3h7v7H3ZM14 3h7v7h-7ZM3 14h7v7H3ZM14 14h7v7h-7Z",
  lines: "M4 5h16M4 12h16M4 19h16",
  reset: "M4 10a8 8 0 1 1 1 7M4 4v6h6",
  star: "M12 2l3 7 7 1-5 5 1 7-6-3-6 3 1-7-5-5 7-1Z",
  command: "M4 6l6 6-6 6m9 0h7",
  book: "M12 6Q7 3 2 5v14q5-2 10 1 5-3 10-1V5Q17 3 12 6v14",
  gear: "M3 7h5m4 0h9M3 17h10m4 0h4M8 4h4v6H8ZM13 14h4v6h-4Z",
  keys: "M2 5h20v14H2ZM5 9h1m3 0h1m3 0h1m3 0h1M7 15h10",
  light:
    "M16 12a4 4 0 1 1-8 0 4 4 0 1 1 8 0M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1",
  dark: "M21 14A9 9 0 0 1 10 3a9 9 0 1 0 11 11Z",
};
export const glyph = (k) =>
  `<svg class="glyph" aria-hidden="true" viewBox="0 0 24 24"><path d="${shapes[k] || shapes.file}"/></svg>`;
export const closeMenu = () => document.querySelector(".fly")?.remove();
export function menu(anchor, items, search = false) {
  closeMenu();
  const el = document.createElement("div");
  el.className = "fly";
  el.setAttribute("role", "menu");
  const parent = anchor.closest("dialog") || document.body;
  parent.append(el);
  const dismiss = () => {
    el.remove();
    anchor.focus({ preventScroll: true });
  };
  if (search) {
    const input = document.createElement("input");
    input.placeholder = "Filter choices…";
    input.oninput = () => {
      for (const b of el.querySelectorAll("button"))
        b.hidden = !b.textContent
          .toLowerCase()
          .includes(input.value.toLowerCase());
    };
    el.append(input);
  }
  for (const [label, fn, key, icon, checked] of items) {
    if (!label) {
      el.append(document.createElement("hr"));
      continue;
    }
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("role", "menuitem");
    b.disabled = !fn;
    b.innerHTML =
      glyph(checked ? "check" : icon || "right") + "<span></span><kbd></kbd>";
    b.querySelector("span").textContent = label;
    b.lastChild.textContent = key || "";
    b.classList.toggle("chosen", !!checked);
    b.onclick = () => {
      dismiss();
      fn();
    };
    el.append(b);
  }
  const r = anchor.getBoundingClientRect();
  el.style.minWidth = Math.min(innerWidth - 30, Math.max(196, r.width)) + "px";
  el.style.left =
    Math.max(6, Math.min(innerWidth - el.offsetWidth - 8, r.left)) + "px";
  const up =
    innerHeight - r.bottom < el.offsetHeight + 16 &&
    r.top > innerHeight - r.bottom;
  el.style.maxHeight =
    Math.min(
      anchor.closest("#desktop") ? innerHeight : 410,
      up ? r.top - 14 : innerHeight - r.bottom - 14,
    ) + "px";
  el.style.top = (up ? r.top - el.offsetHeight - 5 : r.bottom + 5) + "px";
  el.onkeydown = (e) => {
    e.stopPropagation();
    const list = [
      ...el.querySelectorAll("button:not(:disabled):not([hidden])"),
    ];
    if (e.key === "Escape" || e.key === "Tab") {
      e.preventDefault();
      dismiss();
    }
    if (
      e.key.startsWith("Arrow") ||
      (e.key === "Enter" && e.target.tagName === "INPUT")
    ) {
      e.preventDefault();
      if (e.key === "Enter") list[0]?.click();
      else
        list[
          (list.indexOf(document.activeElement) +
            (e.key === "ArrowUp" ? -1 : 1) +
            list.length) %
            list.length
        ]?.focus();
    }
  };
  (
    el.querySelector("input,.chosen") ||
    el.querySelector("button:not(:disabled)")
  )?.focus();
}
export function controls() {
  document.addEventListener(
    "pointerdown",
    (e) => {
      if (!e.target.closest(".fly")) closeMenu();
    },
    true,
  );
  document.addEventListener("close", closeMenu, true);
  function sync() {
    for (const sel of document.querySelectorAll("select")) {
      let b = sel.nextElementSibling;
      if (!b?.classList.contains("choice")) {
        b = document.createElement("button");
        b.type = "button";
        b.className = "choice";
        sel.after(b);
        b.setAttribute("aria-haspopup", "menu");
        const title =
          sel.getAttribute("aria-label") ||
          sel.closest("label")?.firstChild?.textContent ||
          sel.id;
        if (title) b.setAttribute("aria-label", title);
        b.onclick = (e) => {
          e.preventDefault();
          menu(
            b,
            [...sel.options].map((o) => [
              o.text,
              () => {
                sel.selectedIndex = o.index;
                sel.dispatchEvent(new Event("change", { bubbles: true }));
                sync();
              },
              "",
              "",
              o.selected,
            ]),
            sel.length > 7,
          );
        };
        b.onkeydown = (e) => {
          if (["ArrowUp", "ArrowDown"].includes(e.key)) {
            e.preventDefault();
            e.stopPropagation();
            b.click();
          }
        };
      }
      if (b.disabled !== sel.disabled) b.disabled = sel.disabled;
      const name = sel.selectedOptions[0]?.text || "None";
      if (b.firstChild?.textContent !== name) {
        b.innerHTML = "<span></span>" + glyph("down");
        b.firstChild.textContent = name;
      }
    }
    document.querySelectorAll("input[type=range]").forEach(slider);
    for (const el of document.querySelectorAll(
      "input[type=number]:not(.step input)",
    )) {
      const wrap = document.createElement("div");
      wrap.className = "step";
      el.before(wrap);
      wrap.append(el);
      for (const sign of [-1, 1]) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = sign > 0 ? "+" : "−";
        b.setAttribute("aria-label", sign > 0 ? "Increase" : "Decrease");
        b.onclick = (e) => {
          e.preventDefault();
          if (el.step === "any")
            el.value = Math.max(+el.min || 0, +el.value + sign);
          else if (sign > 0) el.stepUp();
          else el.stepDown();
          el.dispatchEvent(new Event("input", { bubbles: true }));
          el.dispatchEvent(new Event("change", { bubbles: true }));
        };
        if (sign < 0) wrap.prepend(b);
        else wrap.append(b);
      }
    }
  }
  function slider(e) {
    e.style.setProperty(
      "--fill",
      ((e.value - e.min) / ((+e.max || 100) - e.min)) * 100 + "%",
    );
  }
  document.addEventListener("input", (e) => {
    if (e.target.type === "range") slider(e.target);
  });
  new MutationObserver((records) => {
    if (
      records.some(
        (r) =>
          r.target.matches?.("select") ||
          [...r.addedNodes].some(
            (n) =>
              n.nodeType === 1 &&
              (n.matches("select,input,option") ||
                n.querySelector("select,input")),
          ),
      )
    )
      sync();
  }).observe(document.body, {
    childList: true,
    subtree: true,
    attributes: true,
    attributeFilter: ["disabled"],
  });
  const tip = document.createElement("div");
  tip.className = "tip";
  document.body.append(tip);
  document.addEventListener("pointerover", (e) => {
    const b = e.target.closest("[title],[data-tip]");
    if (!b || e.buttons || b.classList.contains("grip") || b.id === "split")
      return;
    if (b.title) {
      b.dataset.tip = b.title;
      b.removeAttribute("title");
    }
    if (!b.dataset.tip) return;
    tip.textContent = b.dataset.tip;
    const r = b.getBoundingClientRect();
    tip.style.left =
      Math.max(5, Math.min(innerWidth - tip.offsetWidth - 8, r.left)) + "px";
    tip.style.top =
      (r.bottom + tip.offsetHeight + 8 > innerHeight
        ? r.top - tip.offsetHeight - 5
        : r.bottom + 5) + "px";
  });
  const hideTip = () => (tip.textContent = "");
  for (const event of ["pointerout", "pointerdown", "keydown", "scroll"])
    document.addEventListener(event, hideTip, true);
  window.addEventListener("blur", hideTip);
  sync();
}
