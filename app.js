/* Progressive Layered SVG: project page logic (no dependencies). */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const CASES = (window.CASES || []).map(c => ({ ...c, input: `cases/${c.id}/input.png` }));
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SVGNS = "http://www.w3.org/2000/svg";
  const KIND = { circle: "circle", ellipse: "ellipse", rect: "rectangle", rounded_rect: "rounded rectangle",
    polygon: "polygon", path: "curve", patch: "gradient patch" };

  // ---------- helpers ----------
  let uid = 0;
  function prefixIds(text, p) {                     // several inline SVGs share one document: keep their ids apart
    return text.replace(/\bid="([^"]+)"/g, (m, a) => `id="${p}${a}"`)
      .replace(/url\(#([^)]+)\)/g, (m, a) => `url(#${p}${a})`)
      .replace(/href="#([^"]+)"/g, (m, a) => `href="#${p}${a}"`);
  }
  function parseSVG(text, prefix) {
    const doc = new DOMParser().parseFromString(prefixIds(text, prefix || `s${uid++}-`), "image/svg+xml");
    const el = doc.documentElement;
    if (el.nodeName !== "svg") throw new Error("Not an SVG");
    el.removeAttribute("width"); el.removeAttribute("height");
    el.setAttribute("preserveAspectRatio", "xMidYMid meet");
    return document.importNode(el, true);
  }
  const drawables = svg => {                        // layers: top-level shapes/groups; placement wrappers are opened
    const out = [], walk = node => [...node.children].forEach(n => {
      if (["defs", "style", "title", "metadata", "desc"].includes(n.nodeName) || n.classList.contains("pts")) return;
      if (n.nodeName === "g" && /artwork(_placed)?$/.test(n.getAttribute("id") || "")) walk(n); else out.push(n);
    });
    walk(svg); return out;
  };
  const KINDNAME = { mono: "One-colour icon", lineart: "Line art", layered: "Colour artwork" };
  const shapesIn = el => el.matches("path,polygon,polyline,circle,ellipse,rect,line") ? [el] : $$("path,polygon,polyline,circle,ellipse,rect,line", el);
  function fillOf(el, svg) {
    const s = shapesIn(el)[0]; if (!s) return "transparent";
    let f = s.getAttribute("fill") || getComputedStyle(s).fill || "#000";
    const m = /url\(#([^)]+)\)/.exec(f);
    if (m) { const stop = svg.querySelector(`[id="${m[1]}"] stop`); f = stop ? stop.getAttribute("stop-color") : "#999"; }
    return f;
  }
  function describe(el) {
    if (el.getAttribute("data-role") === "stage" && [...el.children].every(k => k.nodeName === "rect")) return { name: "Background", kind: "canvas" };
    const kinds = shapesIn(el).map(s => s.getAttribute("data-shape") || s.nodeName);
    const count = {}; kinds.forEach(k => count[k] = (count[k] || 0) + 1);
    const kind = Object.entries(count).map(([k, n]) => n > 1 ? `${n} ${KIND[k] || k}s` : (KIND[k] || k)).join(", ");
    const obj = el.getAttribute("data-object");
    const name = obj ? obj.replace(/_/g, " ").replace(/^./, c => c.toUpperCase()) : (kinds.length === 1 ? (KIND[kinds[0]] || kinds[0]).replace(/^./, c => c.toUpperCase()) : "Group");
    return { name, kind };
  }
  const fmt = (x, d = 3) => x == null ? "n/a" : Number(x).toFixed(d);

  // ---------- hero: the image taken apart ----------
  function hero() {
    const c = CASES.find(x => x.id === "medium_occ_0000") || CASES[0]; if (!c) return;
    const stack = $("#hero-stack"), base = parseSVG(c.ours_svg, "hero-");
    const n = drawables(base).length;
    drawables(base).forEach((_, i) => {
      const s = parseSVG(c.ours_svg, `h${i}-`), kids = drawables(s);
      kids.forEach((k, j) => { if (j !== i) k.remove(); });
      const sheet = document.createElement("div"); sheet.className = "sheet"; sheet.style.setProperty("--i", i);
      sheet.appendChild(s); stack.appendChild(sheet);
    });
    stack.style.setProperty("--gap", `${Math.max(14, Math.min(46, 230 / n))}px`);
    $("#hero-caption").textContent = `${c.title}, taken apart into ${n} layers. Covered shapes are complete on their own sheet.`;
    const btn = $("#hero-toggle");
    const set = on => { stack.classList.toggle("exploded", on); btn.textContent = on ? "Flatten" : "Take apart"; btn.setAttribute("aria-pressed", String(!on)); };
    btn.addEventListener("click", () => set(!stack.classList.contains("exploded")));
    if (reduceMotion) set(true); else { set(false); setTimeout(() => set(true), 700); }
  }

  // ---------- workspace ----------
  const ab = $("#artboard"), wrap = $("#ab-svg"), img = $("#ab-input");
  const st = { c: null, mode: "ours", xray: false, points: false, svg: null, timer: [] };

  function thumbs(level = "all") {
    const ul = $("#thumbs"); ul.innerHTML = "";
    const inLevel = c => level === "all" || c.level === level || (level === "bench" && ["simple", "medium", "high"].includes(c.level));
    CASES.filter(inLevel).forEach(c => {
      const li = document.createElement("li"), b = document.createElement("button");
      b.type = "button"; b.dataset.id = c.id;
      b.innerHTML = `<img src="${c.input}" alt="" loading="lazy" width="44" height="44"><span>${c.title}<span class="lvl">${{ simple: "Benchmark, simple", medium: "Benchmark, medium", high: "Benchmark, complex", upload: "Your image", mono: "One colour", emoji: "Emoji" }[c.level]}</span></span>`;
      if (st.c && st.c.id === c.id) b.setAttribute("aria-current", "true");
      b.addEventListener("click", () => select(c.id));
      li.appendChild(b); ul.appendChild(li);
    });
  }

  function select(id) {
    const c = CASES.find(x => x.id === id); if (!c) return;
    st.c = c;
    $$("#thumbs button").forEach(b => b.dataset.id === id ? b.setAttribute("aria-current", "true") : b.removeAttribute("aria-current"));
    img.src = c.input; img.alt = `Input image: ${c.title}`;
    $('[data-mode="vtracer"]').disabled = !c.vtracer_svg;
    if (st.mode === "vtracer" && !c.vtracer_svg) st.mode = "ours";
    render(); stats();
  }

  function currentText() { return st.mode === "vtracer" ? st.c.vtracer_svg : st.c.ours_svg; }

  function render() {
    stopBuild();
    const text = currentText();
    wrap.innerHTML = "";
    st.svg = parseSVG(text);
    wrap.appendChild(st.svg);
    wrap.classList.toggle("flat", st.mode === "vtracer");
    wrap.classList.toggle("xray", st.xray);
    ab.dataset.mode = st.mode;
    $("#wipe").hidden = $("#wipe-handle").hidden = st.mode !== "wipe";
    $$(".seg button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.mode === st.mode)));
    const nShapes = $$("path,polygon,circle,ellipse,rect", st.svg).length;
    if (st.points) drawPoints();
    layers();
    $("#board-note").textContent = st.mode === "input" ? "The input image."
      : `${st.mode === "vtracer" ? "VTracer" : "Our"} SVG: ${nShapes} shapes, ${(new Blob([text]).size / 1024).toFixed(1)} kB.` + (st.points ? ` ${st.nPts} anchor points.` : "");
    $("#source-sum").textContent = `SVG source (${st.mode === "vtracer" ? "VTracer" : "ours"}, ${(new Blob([text]).size / 1024).toFixed(1)} kB)`;
    $("#source-code").textContent = text;
    const dl = $("#dl-svg"); if (dl.href.startsWith("blob:")) URL.revokeObjectURL(dl.href);
    dl.href = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
    dl.download = `${st.c.id}_${st.mode === "vtracer" ? "vtracer" : "layers"}.svg`;
  }

  function stats() {
    const c = st.c, dl = $("#stats");
    if (!c.ours || c.ours.ssim == null) {                 // uploads and emoji: what the converter found
      const m = c.meta || {};
      const rows = [["Detected", KINDNAME[m.kind] || "?"], ["Layers", m.layers], ["Shapes", m.shapes], ["Colours", m.colours],
        ["Time", m.sec != null ? `${m.sec} s` : null]].filter(r => r[1] != null);
      dl.innerHTML = rows.map(([k, v]) => `<dt>${k}</dt><dd>${v}</dd><dd></dd>`).join("");
      dl.style.gridTemplateColumns = "auto 1fr 0"; return;
    }
    dl.style.gridTemplateColumns = "";
    const row = (label, a, b, higher = true, d = 3) => {
      const win = a != null && b != null && (higher ? a > b : a < b);
      return `<dt>${label}</dt><dd class="${win ? "win" : ""}">${typeof a === "number" && d ? fmt(a, d) : a ?? "n/a"}</dd><dd>${typeof b === "number" && d ? fmt(b, d) : b ?? "n/a"}</dd>`;
    };
    dl.innerHTML = `<dt class="head"></dt><dd class="head">Ours</dd><dd class="head">VTracer</dd>`
      + row("Pixel match (SSIM)", c.ours.ssim, c.vtracer.ssim)
      + row("Hidden-shape IoU", c.ours.hidden_iou, c.vtracer.hidden_iou)
      + row("Coordinates in the file", c.ours.coords, c.vtracer.coords, false, 0);
  }

  function layers() {
    const ol = $("#layer-list"); ol.innerHTML = "";
    if (st.mode === "input") { ol.innerHTML = `<li><span></span><span></span><span class="lname">Switch to an SVG view to see its layers.</span></li>`; return; }
    const els = drawables(st.svg), seen = {}, total = {};
    els.forEach(el => { const n = describe(el).name; total[n] = (total[n] || 0) + 1; });
    els.slice().reverse().forEach(el => {
      const d = describe(el), li = document.createElement("li");
      if (total[d.name] > 1) { seen[d.name] = (seen[d.name] || 0) + 1; d.name = `${d.name} ${total[d.name] - seen[d.name] + 1}`; }
      li.innerHTML = `<button type="button" class="eye" aria-pressed="true" aria-label="Hide ${d.name}"><svg viewBox="0 0 16 16"><path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><circle cx="8" cy="8" r="2"/></svg></button>
        <span class="swatch" style="background:${fillOf(el, st.svg)}"></span><span class="lname">${d.name}<span class="lkind">${d.kind}</span></span>`;
      const eye = $(".eye", li);
      eye.addEventListener("click", () => {
        const on = eye.getAttribute("aria-pressed") !== "true";
        eye.setAttribute("aria-pressed", String(on)); eye.setAttribute("aria-label", `${on ? "Hide" : "Show"} ${d.name}`);
        el.style.display = on ? "" : "none"; li.classList.toggle("off", !on);
        eye.innerHTML = on ? `<svg viewBox="0 0 16 16"><path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><circle cx="8" cy="8" r="2"/></svg>`
          : `<svg viewBox="0 0 16 16"><path d="M2 2l12 12M1 8s2.5-5 7-5c1.4 0 2.6.5 3.6 1.1M15 8s-2.5 5-7 5c-1.4 0-2.6-.5-3.6-1.1"/></svg>`;
      });
      li.addEventListener("mouseenter", () => el.classList.add("hl"));
      li.addEventListener("mouseleave", () => el.classList.remove("hl"));
      ol.appendChild(li);
    });
  }

  // ---------- anchor points: show that shapes are parameters, not pixels ----------
  function pathAnchors(d) {
    const out = [], tok = d.match(/[a-zA-Z]|-?\d*\.?\d+(?:e[-+]?\d+)?/g) || [];
    let i = 0, cmd = "", x = 0, y = 0, sx = 0, sy = 0;
    const num = () => parseFloat(tok[i++]);
    while (i < tok.length) {
      if (/[a-zA-Z]/.test(tok[i])) cmd = tok[i++];
      const rel = cmd === cmd.toLowerCase(), C = cmd.toUpperCase();
      if (C === "Z") { x = sx; y = sy; continue; }
      if (C === "M" || C === "L" || C === "T") { let nx = num(), ny = num(); if (rel) { nx += x; ny += y; } x = nx; y = ny; if (C === "M") { sx = x; sy = y; cmd = rel ? "l" : "L"; } out.push({ x, y }); }
      else if (C === "H") { x = rel ? x + num() : num(); out.push({ x, y }); }
      else if (C === "V") { y = rel ? y + num() : num(); out.push({ x, y }); }
      else if (C === "C" || C === "S" || C === "Q") {
        const n = C === "C" ? 3 : 2, p = [];
        for (let k = 0; k < n; k++) { let px = num(), py = num(); if (rel) { px += x; py += y; } p.push({ x: px, y: py }); }
        const a = p[p.length - 1];
        p.slice(0, -1).forEach((h, k) => out.push({ x: h.x, y: h.y, handle: true, to: k === 0 && C === "C" ? { x, y } : a }));
        x = a.x; y = a.y; out.push({ x, y });
      } else if (C === "A") { for (let k = 0; k < 5; k++) num(); let nx = num(), ny = num(); if (rel) { nx += x; ny += y; } x = nx; y = ny; out.push({ x, y }); }
      else i++;
      if (out.length > 4000) break;
    }
    return out;
  }
  function anchorsOf(s) {
    const n = a => parseFloat(s.getAttribute(a) || 0);
    switch (s.nodeName) {
      case "circle": { const cx = n("cx"), cy = n("cy"), r = n("r"); return [{ x: cx, y: cy, center: true }, { x: cx + r, y: cy }, { x: cx, y: cy - r }, { x: cx - r, y: cy }, { x: cx, y: cy + r }]; }
      case "ellipse": { const cx = n("cx"), cy = n("cy"), rx = n("rx"), ry = n("ry"); return [{ x: cx, y: cy, center: true }, { x: cx + rx, y: cy }, { x: cx, y: cy - ry }, { x: cx - rx, y: cy }, { x: cx, y: cy + ry }]; }
      case "rect": { const x = n("x"), y = n("y"), w = n("width"), h = n("height"); return [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }]; }
      case "polygon": case "polyline": { const v = (s.getAttribute("points") || "").trim().split(/[\s,]+/).map(Number); const o = []; for (let k = 0; k + 1 < v.length; k += 2) o.push({ x: v[k], y: v[k + 1] }); return o; }
      case "path": return pathAnchors(s.getAttribute("d") || "");
    }
    return [];
  }
  function drawPoints() {
    const vb = st.svg.viewBox.baseVal, sc = (vb && vb.width ? vb.width : 256) / 256;
    const g = document.createElementNS(SVGNS, "g"); g.setAttribute("class", "pts"); st.nPts = 0;
    const mk = (tag, attrs) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };
    $$("path,polygon,polyline,circle,ellipse,rect", st.svg).forEach(s => {
      if (s.closest('[data-role="stage"]') || s.closest(".pts") || s.closest('[style*="display: none"]')) return;
      const sub = mk("g", {}); const tf = s.getAttribute("transform"); if (tf) sub.setAttribute("transform", tf);
      const r = 2.1 * sc;
      anchorsOf(s).forEach(p => {
        if (!isFinite(p.x) || !isFinite(p.y)) return;
        if (p.handle) { sub.appendChild(mk("line", { x1: p.to.x, y1: p.to.y, x2: p.x, y2: p.y })); sub.appendChild(mk("circle", { cx: p.x, cy: p.y, r: r * 0.6, class: "handle" })); }
        else if (p.center) { sub.appendChild(mk("circle", { cx: p.x, cy: p.y, r: r, class: "anchor" })); st.nPts++; }
        else { sub.appendChild(mk("rect", { x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r, class: "anchor" })); st.nPts++; }
      });
      g.appendChild(sub);
    });
    st.svg.appendChild(g);
  }

  // ---------- replay the build, back to front ----------
  function stopBuild() { st.timer.forEach(clearTimeout); st.timer = []; $("#t-build").textContent = "Replay build"; }
  function build() {
    if (st.mode === "input" || st.mode === "wipe") { st.mode = "ours"; render(); }
    if (st.timer.length) { stopBuild(); render(); return; }
    const els = drawables(st.svg); if (!els.length) return;
    $("#t-build").textContent = "Stop";
    els.forEach(e => e.style.opacity = 0);
    const step = reduceMotion ? 350 : Math.max(380, Math.min(900, 5200 / els.length));
    els.forEach((el, i) => st.timer.push(setTimeout(() => {
      const d = describe(el);
      $("#board-note").textContent = `Layer ${i + 1} of ${els.length}: ${d.name.toLowerCase()} (${d.kind})`;
      el.style.opacity = 1;
      if (!reduceMotion) shapesIn(el).forEach(s => {
        let len = 0; try { len = s.getTotalLength(); } catch (e) { /* not measurable */ }
        if (!len) return;
        s.animate([{ strokeDasharray: len, strokeDashoffset: len, stroke: "var(--select)", strokeWidth: 2, fillOpacity: 0 },
          { strokeDasharray: len, strokeDashoffset: 0, stroke: "var(--select)", strokeWidth: 2, fillOpacity: 0, offset: 0.6 },
          { strokeDasharray: len, strokeDashoffset: 0, stroke: "var(--select)", strokeWidth: 0, fillOpacity: 1 }],
          { duration: step * 0.95, easing: "ease-out" });
      });
      if (i === els.length - 1) st.timer.push(setTimeout(() => { st.timer = []; $("#t-build").textContent = "Replay build"; }, step));
    }, 250 + i * step)));
  }

  // ---------- wiring ----------
  function wire() {
    $$(".filters button").forEach(b => b.addEventListener("click", () => {
      $$(".filters button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); thumbs(b.dataset.level);
    }));
    $$(".seg button").forEach(b => b.addEventListener("click", () => { st.mode = b.dataset.mode; render(); }));
    $("#t-xray").addEventListener("click", e => { st.xray = !st.xray; e.currentTarget.setAttribute("aria-pressed", String(st.xray)); wrap.classList.toggle("xray", st.xray); });
    $("#t-points").addEventListener("click", e => { st.points = !st.points; e.currentTarget.setAttribute("aria-pressed", String(st.points)); render(); });
    $("#t-build").addEventListener("click", build);
    $("#wipe").addEventListener("input", e => ab.style.setProperty("--wipe", `${e.target.value}%`));
    const copy = (btn, text) => navigator.clipboard.writeText(text).then(() => { const t = btn.textContent; btn.textContent = "Copied"; setTimeout(() => btn.textContent = t, 1400); },
      () => { btn.textContent = "Copy failed: select the text instead"; });
    $("#copy-svg").addEventListener("click", e => copy(e.currentTarget, currentText()));
    $("#copy-bib").addEventListener("click", e => copy(e.currentTarget, $("#bib").textContent));
  }

  // ---------- demo (needs website/serve.py) ----------
  async function demo() {
    const drop = $("#drop"), input = $("#file"), status = $("#demo-status");
    let online = false;
    try { online = location.protocol.startsWith("http") && (await fetch("api/health", { cache: "no-store" })).ok; } catch (e) { online = false; }
    if (!online) { drop.classList.add("disabled"); input.disabled = true; $("#offline").hidden = false;
      $(".drop-title", drop).textContent = "Upload needs the local converter"; $(".drop-sub", drop).textContent = "See below how to start it."; $("#modes").disabled = true; return; }
    async function go(file) {
      if (!file || !file.type.startsWith("image/")) { status.textContent = "That file is not an image. Choose a PNG, JPG or WebP."; return; }
      if (file.size > 10 * 1024 * 1024) { status.textContent = "That image is over 10 MB. Choose a smaller one."; return; }
      const mode = (document.querySelector('input[name="mode"]:checked') || {}).value || "auto";
      status.textContent = `Converting ${file.name}. One-colour icons take seconds, detailed colour artwork up to a minute or two.`;
      drop.classList.add("disabled"); input.disabled = true;
      try {
        const r = await fetch(`api/vectorize?mode=${encodeURIComponent(mode)}`, { method: "POST", body: file });
        const j = await r.json();
        if (!r.ok) throw new Error(j.error || "The server could not convert this image.");
        const id = `upload_${Date.now()}`;
        CASES.unshift({ id, title: file.name.replace(/\.[^.]+$/, "").slice(0, 28), level: "upload", gt_shapes: null,
          input: URL.createObjectURL(file), ours_svg: j.svg, vtracer_svg: null,
          meta: { kind: j.kind, layers: j.layers, shapes: j.shapes, colours: j.colours, sec: j.sec } });
        $$(".filters button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.level === "all")));
        thumbs(); select(id);
        status.textContent = `${KINDNAME[j.kind] || "Converted"}: ${j.layers} layer${j.layers === 1 ? "" : "s"}, ${j.shapes} shape${j.shapes === 1 ? "" : "s"}, ${j.sec} s. Open in the viewer below.`;
        $("#gallery").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
      } catch (e) { status.textContent = e.message; }
      finally { drop.classList.remove("disabled"); input.disabled = false; input.value = ""; }
    }
    input.addEventListener("change", () => go(input.files[0]));
    ["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", e => go(e.dataTransfer.files[0]));
  }

  // ---------- code tabs + copy buttons ----------
  function codeTabs() {
    const tabs = $$('.tabs [role="tab"]');
    const show = t => tabs.forEach(x => { const on = x === t; x.setAttribute("aria-selected", String(on)); x.tabIndex = on ? 0 : -1; $("#" + x.getAttribute("aria-controls")).hidden = !on; });
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => show(t));
      t.addEventListener("keydown", e => { const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (d) { const n = tabs[(i + d + tabs.length) % tabs.length]; show(n); n.focus(); } });
    });
    $$(".panel pre").forEach(pre => {
      const b = document.createElement("button"); b.type = "button"; b.className = "btn small copy"; b.textContent = "Copy";
      b.addEventListener("click", () => navigator.clipboard.writeText(pre.textContent).then(() => { b.textContent = "Copied"; setTimeout(() => b.textContent = "Copy", 1400); }, () => { b.textContent = "Select and copy"; }));
      pre.parentNode.insertBefore(b, pre);
    });
  }

  hero(); thumbs(); wire(); codeTabs();
  if (CASES.length) select((CASES.find(c => c.id === "emoji_1f3c4-1f3fd") || CASES.find(c => c.id === "high_occ_0123") || CASES[0]).id);
  demo();
})();
