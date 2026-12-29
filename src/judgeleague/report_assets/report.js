"use strict";
(() => {
  const cases = JSON.parse(document.getElementById("data").textContent).cases;
  const $ = (id) => document.getElementById(id);
  const PAGE = 100;
  const WORDS = { worse: "▼ worse", better: "▲ better", failed: "✕ failed",
    invalid: "? invalid", error: "! error" };
  const state = { filter: "all", query: "", sort: "", page: 0, open: new Set() };
  let hay = null;

  // Text only ever enters the page through textContent and text nodes.
  function el(tag, props, ...children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(props || {})) node[key] = value;
    node.append(...children.filter((c) => c !== null && c !== undefined && c !== ""));
    return node;
  }
  const num = (v) => (v === null || v === undefined ? "not measured" : String(Math.round(v * 1000) / 1000));

  function block(title, text) {
    return el("div", {}, el("h4", { textContent: title }),
      el("pre", { tabIndex: 0, textContent: text === "" ? "(empty)" : text }));
  }
  function media([name, kind, src]) {
    const player = kind === "image" ? el("img", { src, alt: name, loading: "lazy" })
      : el("audio", { src, controls: true, preload: "none" });
    return el("li", { className: "media" }, player, el("span", { className: "muted", textContent: name }));
  }
  function list(title, items) {
    if (!items || !items.length) return null;
    return el("div", {}, el("h4", { textContent: title }),
      el("ul", {}, ...items.map((t) => (Array.isArray(t) ? media(t) : el("li", { textContent: t })))));
  }
  function texts(title, items) {
    if (!items) return null;
    if (!items.length) return block(title, "(none)");
    return el("div", {}, ...items.map((t, i) => block(items.length > 1 ? `${title} ${i + 1} of ${items.length}` : title, t)));
  }

  function scores(rows) {
    if (!rows.length) return el("p", { textContent: "No scores." });
    const reasons = rows.some((r) => r[3]);
    const raws = rows.some((r) => r.length > 4 && r[4] !== null);
    const head = ["Metric", "Judging", "Score", reasons && "Reason", raws && "Raw"].filter(Boolean);
    const body = rows.map(([metric, repeat, value, reason, raw, unit]) => {
      const cells = [String(repeat), value === null ? "invalid" : num(value)];
      if (reasons) cells.push(reason);
      if (raws) cells.push(raw === null ? "" : `${num(raw)} ${unit}`);
      return el("tr", {}, el("th", { scope: "row", textContent: metric }),
        ...cells.map((c) => el("td", { textContent: c })));
    });
    return el("div", { className: "scroll" }, el("table", {},
      el("thead", {}, el("tr", {}, ...head.map((h) => el("th", { scope: "col", textContent: h })))),
      el("tbody", {}, ...body)));
  }

  function repeat(run) {
    const facts = [`latency ${run.lat === null ? "not measured" : num(run.lat) + " ms"}`,
      `cost ${run.cost === null ? "not measured" : run.cost.toFixed(5) + " USD"}`];
    const steps = run.steps && el("div", {}, el("h4", { textContent: `Steps (${run.steps.length})` }),
      el("ol", {}, ...run.steps.map((s) => el("li", {},
        el("span", { textContent: s.head + (s.t === null ? "" : ` at ${num(s.t)} ms`) }),
        s.body ? el("pre", { tabIndex: 0, textContent: s.body }) : null,
        list("Files", s.att)))));
    return el("div", { className: "repeat" },
      el("h4", { textContent: `Repeat ${run.n}` }),
      el("p", { className: "muted", textContent: facts.join(" · ") }),
      run.err !== undefined ? block("Error", run.err) : null,
      run.out !== undefined ? block("Output", run.out) : null,
      list("Files", run.att), texts("Retrieved context", run.ctx), steps,
      run.meta ? block("Sample metadata", run.meta) : null, scores(run.sc));
  }

  function detail(c) {
    const box = el("div", { className: "detail" });
    for (const [role, text, files] of c.in || [])
      box.append(block(role ? `Input, ${role}` : "Input", text), list("Files", files) || "");
    if (c.exp && c.exp.length) box.append(texts(c.exp.length > 1 ? "Expected, any of" : "Expected", c.exp));
    const extra = [list("Case files", c.att), texts("Context", c.ctx),
      c.tools ? block("Expected tool calls", c.tools) : null,
      c.grp ? el("p", { textContent: `Group: ${c.grp}` }) : null,
      c.meta ? block("Metadata", c.meta) : null];
    box.append(...extra.filter(Boolean));
    const column = (title, runs) => el("div", {}, el("h3", { textContent: title }),
      ...(runs.length ? runs.map(repeat) : [el("p", { textContent: "Not in this run." })]));
    const columns = el("div", { className: "columns" });
    if (c.base) columns.append(column("Baseline (before)", c.base));
    columns.append(column(c.base ? "This run (after)" : "This run", c.runs));
    box.append(columns);
    return box;
  }

  function row(index) {
    const c = cases[index];
    const marks = c.f.map((f) => el("span", { className: f === "better" ? "better" : "worse", textContent: WORDS[f] }));
    const change = c.d ? el("span", { textContent: `change ${c.d > 0 ? "+" : ""}${c.d.toFixed(2)}` }) : null;
    const button = el("button", { type: "button", className: "row" },
      el("span", { className: "start", textContent: c.p || c.id }),
      c.p ? el("span", { className: "muted", textContent: c.id }) : null, ...marks, change);
    const item = el("li", { id: `case-${index}` }, button);
    const show = (open) => {
      button.setAttribute("aria-expanded", String(open));
      if (open) item.append(detail(c));
      else if (item.lastChild !== button) item.lastChild.remove();
    };
    button.addEventListener("click", () => {
      const open = !state.open.has(index);
      state.open[open ? "add" : "delete"](index);
      show(open);
    });
    show(state.open.has(index));
    return item;
  }

  function searchText(c) {
    const parts = [c.id, c.p, ...(c.exp || []), ...(c.in || []).map((m) => m[1])];
    for (const run of c.runs.concat(c.base || []))
      parts.push(run.out, run.err, ...run.sc.map((s) => `${s[0]} ${s[3] || ""}`));
    return parts.filter(Boolean).join("\n").toLowerCase();
  }

  function selected() {
    let found = cases.map((_, i) => i);
    if (state.filter !== "all") found = found.filter((i) => cases[i].f.includes(state.filter));
    if (state.query) {
      hay = hay || cases.map(searchText);
      found = found.filter((i) => hay[i].includes(state.query));
    }
    if (state.sort === "change") {
      const size = (i) => Math.abs(cases[i].d || 0);
      const worse = (i) => (cases[i].f.includes("worse") ? 1 : 0);
      found.sort((a, b) => worse(b) - worse(a) || size(b) - size(a));
    }
    return found;
  }

  function draw() {
    const found = selected();
    const pages = Math.max(1, Math.ceil(found.length / PAGE));
    state.page = Math.min(state.page, pages - 1);
    $("cases").replaceChildren(...found.slice(state.page * PAGE, (state.page + 1) * PAGE).map(row));
    $("status").textContent = `${found.length} of ${cases.length} cases`;
    $("page").textContent = `Page ${state.page + 1} of ${pages}`;
    $("prev").disabled = state.page === 0;
    $("next").disabled = state.page >= pages - 1;
    for (const button of document.querySelectorAll(".filters button"))
      button.setAttribute("aria-pressed", String(button.value === state.filter));
  }

  function reset() { state.page = 0; draw(); }

  for (const name of ["all", "worse", "better", "failed", "invalid", "error"]) {
    const count = name === "all" ? cases.length : cases.filter((c) => c.f.includes(name)).length;
    const button = el("button", { type: "button", value: name, textContent: `${name} (${count})` });
    button.addEventListener("click", () => { state.filter = name; reset(); });
    document.querySelector(".filters").append(button);
  }
  const compared = cases.some((c) => c.d !== null);
  if (compared) $("sort").append(el("option", { value: "change", textContent: "largest change" }));
  $("sort").append(el("option", { value: "", textContent: "dataset order" }));
  state.sort = compared ? "change" : "";
  $("sort").addEventListener("change", (e) => { state.sort = e.target.value; reset(); });
  $("search").addEventListener("input", (e) => { state.query = e.target.value.trim().toLowerCase(); reset(); });
  $("prev").addEventListener("click", () => { state.page -= 1; draw(); });
  $("next").addEventListener("click", () => { state.page += 1; draw(); });

  // The worse and better lists above open their case in the list below.
  for (const span of document.querySelectorAll(".open[data-case]")) {
    const button = el("button", { type: "button", className: "open", textContent: span.textContent });
    const index = Number(span.dataset.case);
    button.addEventListener("click", () => {
      Object.assign(state, { filter: "all", query: "" });
      $("search").value = "";
      state.open.add(index);
      state.page = Math.floor(selected().indexOf(index) / PAGE);
      draw();
      const target = $(`case-${index}`);
      target.scrollIntoView();
      target.firstChild.focus();
    });
    span.replaceWith(button);
  }
  $("cases-app").hidden = false;
  draw();
})();
