/* unflatten.svg: product page logic (no dependencies). */
(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s);
  const $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const CASES = (window.CASES || []).map(c => ({ ...c, input: `cases/${c.id}/input.png` }));
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SVGNS = "http://www.w3.org/2000/svg";
  const KIND = { circle: "circle", ellipse: "ellipse", rect: "rectangle", rounded_rect: "rounded rectangle", polygon: "polygon", path: "curve", patch: "patch" };
  const KINDNAME = { mono: "One-colour icon", lineart: "Line art", layered: "Colour art" };
  const LEVELNAME = { emoji: "Emoji", mono: "One colour", icon: "Icon", upload: "Your image" };
  const wait = ms => new Promise(r => setTimeout(r, ms));

  // ---------- svg helpers ----------
  let uid = 0;
  function prefixIds(text, p) {                     // several inline SVGs share one document: keep their ids apart
    return text.replace(/\bid="([^"]+)"/g, (m, a) => `id="${p}${a}"`)
      .replace(/url\(#([^)]+)\)/g, (m, a) => `url(#${p}${a})`)
      .replace(/href="#([^"]+)"/g, (m, a) => `href="#${p}${a}"`);
  }
  function parseSVG(text, prefix) {
    const el = new DOMParser().parseFromString(prefixIds(text, prefix || `s${uid++}-`), "image/svg+xml").documentElement;
    if (el.nodeName !== "svg") throw new Error("Not an SVG");
    el.removeAttribute("width"); el.removeAttribute("height");
    el.setAttribute("preserveAspectRatio", "xMidYMid meet");
    return document.importNode(el, true);
  }
  const isBg = el => el.getAttribute("data-role") === "stage" && [...el.children].every(k => k.nodeName === "rect");
  const drawables = svg => {                        // layers: top-level shapes/groups; placement wrappers are opened
    const out = [], walk = node => [...node.children].forEach(n => {
      if (["defs", "style", "title", "metadata", "desc"].includes(n.nodeName) || n.classList.contains("pts")) return;
      if (n.nodeName === "g" && /artwork(_placed)?$/.test(n.getAttribute("id") || "")) walk(n); else out.push(n);
    });
    walk(svg); return out;
  };
  const shapesIn = el => el.matches("path,polygon,polyline,circle,ellipse,rect,use,text") ? [el] : $$("path,polygon,polyline,circle,ellipse,rect,use,text", el).filter(s => !s.closest("defs"));
  function fillOf(el, svg) {
    const s = shapesIn(el)[0]; if (!s) return "transparent";
    let f = s.getAttribute("fill") || "#000";
    const m = /url\(#([^)]+)\)/.exec(f);
    if (m) { const stop = svg.querySelector(`[id="${m[1]}"] stop`); f = stop ? stop.getAttribute("stop-color") : "#999"; }
    return f;
  }
  function describe(el) {
    if (isBg(el)) return { name: "Background", kind: "page" };
    const kinds = shapesIn(el).map(s => s.getAttribute("data-shape") || s.nodeName);
    const count = {}; kinds.forEach(k => count[k] = (count[k] || 0) + 1);
    const kind = Object.entries(count).map(([k, n]) => n > 1 ? `${n} ${KIND[k] || k}s` : (KIND[k] || k)).join(", ");
    const obj = el.getAttribute("data-object");
    const name = obj ? obj.replace(/_/g, " ").replace(/^./, c => c.toUpperCase()) : (kinds.length === 1 ? (KIND[kinds[0]] || kinds[0]).replace(/^./, c => c.toUpperCase()) : "Group");
    return { name, kind };
  }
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
  const mk = (tag, attrs) => { const e = document.createElementNS(SVGNS, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };

  // ---------- hero: raster -> trace -> fill -> layers ----------
  async function hero() {
    const ids = ["emoji_1f600", "emoji_1f3ae", "emoji_1f3c4-1f3fd", "mono_1f6b2", "emoji_1f6a3-200d-2642-fe0f"];
    const seq = ids.map(id => CASES.find(c => c.id === id)).filter(Boolean);
    if (!seq.length) return;
    const stack = $("#stack"), pix = $("#pix"), pixS = $("#pix-small"), anchors = $("#anchors"), phase = $$("#phase li");
    const list = $("#live-layers"), code = $("#live-code"), status = $("#live-status");
    const bar = $("#progress-bar");
    const setPhase = p => { phase.forEach(li => li.classList.toggle("on", +li.dataset.p === p)); if (bar) bar.style.width = `${(p + 1) * 25}%`; };
    const loadImg = src => new Promise(res => { const im = new Image(); im.onload = () => res(im); im.onerror = () => res(null); im.src = src; });
    const esc = s => String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const short = (v, n) => (v.length > n ? v.slice(0, n) + "…" : v);
    function codeLine(s) {
      const t = s.nodeName, a = k => s.getAttribute(k);
      const keys = { circle: ["cx", "cy", "r"], ellipse: ["cx", "cy", "rx", "ry"], rect: ["x", "y", "width", "height"], polygon: ["points"], path: ["d"] }[t] || [];
      const attrs = keys.filter(a).map(k => `${k}=<span class="v">"${esc(short(a(k), k === "d" || k === "points" ? 14 : 6))}"</span>`);
      if (a("fill")) attrs.push(`fill=<span class="v">"${esc(short(a("fill"), 9))}"</span>`);
      return `<span class="k">&lt;${t}</span> ${attrs.join(" ")}/&gt;`;
    }
    function pushCode(html) {
      const line = document.createElement("span"); line.innerHTML = html; code.appendChild(line);
      while (code.children.length > 14) code.firstChild.remove();
    }
    const layerItem = (el, base) => {
      const d = describe(el), f = fillOf(el, base);
      const main = d.kind.replace(/^./, ch => ch.toUpperCase());
      return `<li><span class="sw" style="background:${f}"></span><span>${esc(main)}<small>${esc(String(f).toLowerCase())}</small></span></li>`;
    };

    async function show(c, still) {
      stack.innerHTML = ""; anchors.innerHTML = ""; list.innerHTML = ""; code.innerHTML = "";
      stack.classList.remove("exploded"); stack.style.opacity = 1;
      $("#win-title").textContent = `${c.title.toLowerCase().replace(/\s+/g, "-")}.png → layers.svg`;
      $("#win-badge").textContent = KINDNAME[c.kind] || "Colour art";
      const base = parseSVG(c.ours_svg, "hb-");
      const vb = base.getAttribute("viewBox"); anchors.setAttribute("viewBox", vb); anchors.setAttribute("preserveAspectRatio", "xMidYMid meet");
      const layersEls = drawables(base), n = layersEls.length;
      layersEls.forEach((_, i) => {
        const s = parseSVG(c.ours_svg, `h${uid++}-`), kids = drawables(s);
        kids.forEach((k, j) => { if (j !== i) k.remove(); });
        const sheet = document.createElement("div"); sheet.className = "sheet"; sheet.style.setProperty("--i", i); sheet.appendChild(s); stack.appendChild(sheet);
      });
      stack.style.setProperty("--gap", `${Math.max(12, Math.min(34, 210 / n))}px`);
      const sheets = $$(".sheet", stack);
      const shapesOf = sh => $$("path, circle, ellipse, rect, polygon, use, text", sh).filter(s => !s.closest('[data-role="stage"]') && !s.closest("defs"));
      const shapes = sheets.flatMap(shapesOf);
      const im = await loadImg(c.input);
      [pix, pixS].forEach(cv => { const x = cv.getContext("2d"); x.clearRect(0, 0, 24, 24); if (im) x.drawImage(im, 0, 0, 24, 24); });
      const meta = c.meta || {}, total = meta.layers ?? layersEls.filter(e => !isBg(e)).length, nsh = meta.shapes ?? shapes.length;
      const finalStatus = `${KINDNAME[c.kind] || "Colour art"}: ${total} layer${total === 1 ? "" : "s"}, ${nsh} shape${nsh === 1 ? "" : "s"}`;
      if (still) {
        pix.style.opacity = 0; stack.classList.add("exploded"); setPhase(3); status.textContent = finalStatus;
        layersEls.slice().reverse().forEach(el => { if (!isBg(el)) list.insertAdjacentHTML("beforeend", layerItem(el, base)); });
        shapes.slice(0, 14).forEach(s => pushCode(codeLine(s)));
        return;
      }
      // 0 raster
      setPhase(0); status.textContent = "Reading pixels"; pix.style.opacity = 1; stack.style.visibility = "hidden";
      await wait(1100);
      // 1 trace: outlines draw layer by layer, anchors pop, the layer list and the SVG source fill in
      setPhase(1); stack.style.visibility = "visible";
      shapes.forEach(s => { s.style.transition = "none"; s.classList.add("trace"); });
      const per = Math.max(120, Math.min(420, 2100 / n));
      sheets.forEach((sh, i) => {
        const el = layersEls[i];
        setTimeout(() => {
          shapesOf(sh).forEach(s => {
            let len = 0; try { len = s.getTotalLength(); } catch (e) { len = 0; }
            if (len) s.animate([{ strokeDasharray: len, strokeDashoffset: len }, { strokeDasharray: len, strokeDashoffset: 0 }], { duration: 900, easing: "cubic-bezier(.5,0,.2,1)", fill: "both" });
            pushCode(codeLine(s));
          });
          if (!isBg(el)) {
            list.insertAdjacentHTML("afterbegin", layerItem(el, base));
            while (list.children.length > 11) list.lastChild.remove();
          }
          status.textContent = `Tracing layer ${i + 1} of ${n}`;
        }, i * per);
      });
      const W = parseFloat(vb.split(/\s+/)[2]) || 512, r = W / 150;
      const pts = shapes.flatMap(s => anchorsOf(s).filter(p => !p.handle).map(p => ({ ...p, tf: s.getAttribute("transform") })));
      const step = Math.max(1, Math.ceil(pts.length / 160));
      pts.filter((_, k) => k % step === 0).forEach((p, k) => {
        if (!isFinite(p.x) || !isFinite(p.y)) return;
        const g = mk("g", p.tf ? { transform: p.tf } : {});
        const rc = mk("rect", { x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r, class: "pop" });
        rc.style.animationDelay = `${300 + Math.min(k * 10, 1600)}ms`; g.appendChild(rc); anchors.appendChild(g);
      });
      pix.style.opacity = .3;
      await wait(n * per + 1000);
      // 2 fill
      setPhase(2); status.textContent = "Filling shapes";
      shapes.forEach(s => { s.style.transition = "fill-opacity .7s ease, stroke-width .7s ease"; s.classList.remove("trace"); s.getAnimations().forEach(a => a.cancel()); });
      anchors.style.transition = "opacity .5s"; anchors.style.opacity = 0; pix.style.opacity = 0;
      await wait(1000);
      // 3 layers fan out, then settle
      setPhase(3); status.textContent = finalStatus; anchors.innerHTML = ""; anchors.style.opacity = 1;
      stack.classList.add("exploded");
      await wait(3000);
      stack.classList.remove("exploded");
      await wait(1300);
      stack.style.transition = "transform 1.2s cubic-bezier(.2,.8,.2,1), opacity .5s"; stack.style.opacity = 0;
      await wait(500); stack.style.transition = "";
    }
    if (reduceMotion) { await show(seq[2] || seq[0], true); return; }
    for (let k = 0; ; k = (k + 1) % seq.length) {
      if (document.hidden) { await wait(800); k--; continue; }
      await show(seq[k], false);
    }
  }

  // ---------- examples viewer ----------
  const ab = $("#artboard"), wrap = $("#ab-svg"), img = $("#ab-input");
  const st = { c: null, mode: "ours", xray: false, points: false, svg: null, timer: [] };

  function thumbs(level = "all") {
    const ul = $("#thumbs"); ul.innerHTML = "";
    CASES.filter(c => level === "all" || c.level === level).forEach(c => {
      const li = document.createElement("li"), b = document.createElement("button");
      b.type = "button"; b.dataset.id = c.id; b.title = `${c.title} (${LEVELNAME[c.level] || ""})`;
      b.setAttribute("aria-label", `${c.title}, ${LEVELNAME[c.level] || ""}`);
      b.innerHTML = `<img src="${c.input}" alt="" loading="lazy" width="58" height="58">`;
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
    render();
  }

  function render() {
    stopBuild();
    const text = st.c.ours_svg;
    wrap.innerHTML = "";
    st.svg = parseSVG(text);
    wrap.appendChild(st.svg);
    wrap.classList.toggle("xray", st.xray);
    ab.dataset.mode = st.mode;
    $("#wipe").hidden = $("#wipe-handle").hidden = st.mode !== "wipe";
    $$(".seg button").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.mode === st.mode)));
    if (st.points) drawPoints();
    layers();
    $("#board-note").textContent = st.points ? `${st.nPts} anchor points` : "";
    const dl = $("#dl-svg"); if (dl.href.startsWith("blob:")) URL.revokeObjectURL(dl.href);
    dl.href = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
    dl.download = `${st.c.id}.svg`;
  }

  const EYE_ON = `<svg viewBox="0 0 16 16"><path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><circle cx="8" cy="8" r="2"/></svg>`;
  const EYE_OFF = `<svg viewBox="0 0 16 16"><path d="M2 2l12 12M1 8s2.5-5 7-5c1.4 0 2.6.5 3.6 1.1M15 8s-2.5 5-7 5c-1.4 0-2.6-.5-3.6-1.1"/></svg>`;
  function layers() {
    const ol = $("#layer-list"); ol.innerHTML = "";
    const els = drawables(st.svg), seen = {}, total = {};
    els.forEach(el => { const n = describe(el).name; total[n] = (total[n] || 0) + 1; });
    els.slice().reverse().forEach(el => {
      const d = describe(el), li = document.createElement("li");
      if (total[d.name] > 1) { seen[d.name] = (seen[d.name] || 0) + 1; d.name = `${d.name} ${total[d.name] - seen[d.name] + 1}`; }
      li.innerHTML = `<button type="button" class="eye" aria-pressed="true" aria-label="Hide ${d.name}">${EYE_ON}</button>
        <span class="swatch" style="background:${fillOf(el, st.svg)}"></span><span class="lname">${d.name}<span class="lkind">${d.kind}</span></span>`;
      const eye = $(".eye", li);
      eye.addEventListener("click", () => {
        const on = eye.getAttribute("aria-pressed") !== "true";
        eye.setAttribute("aria-pressed", String(on)); eye.setAttribute("aria-label", `${on ? "Hide" : "Show"} ${d.name}`);
        el.style.display = on ? "" : "none"; li.classList.toggle("off", !on); eye.innerHTML = on ? EYE_ON : EYE_OFF;
      });
      li.addEventListener("mouseenter", () => el.classList.add("hl"));
      li.addEventListener("mouseleave", () => el.classList.remove("hl"));
      ol.appendChild(li);
    });
  }

  function drawPoints() {
    const vb = st.svg.viewBox.baseVal, r = 2.1 * (vb && vb.width ? vb.width : 256) / 256;
    const g = mk("g", { class: "pts" }); st.nPts = 0;
    $$("path,polygon,polyline,circle,ellipse,rect", st.svg).forEach(s => {
      if (s.closest('[data-role="stage"]') || s.closest(".pts") || s.closest("defs")) return;
      const sub = mk("g", s.getAttribute("transform") ? { transform: s.getAttribute("transform") } : {});
      anchorsOf(s).forEach(p => {
        if (!isFinite(p.x) || !isFinite(p.y)) return;
        if (p.handle) { sub.appendChild(mk("line", { x1: p.to.x, y1: p.to.y, x2: p.x, y2: p.y })); sub.appendChild(mk("circle", { cx: p.x, cy: p.y, r: r * .6, class: "handle" })); }
        else if (p.center) { sub.appendChild(mk("circle", { cx: p.x, cy: p.y, r, class: "anchor" })); st.nPts++; }
        else { sub.appendChild(mk("rect", { x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r, class: "anchor" })); st.nPts++; }
      });
      g.appendChild(sub);
    });
    st.svg.appendChild(g);
  }

  function stopBuild() { st.timer.forEach(clearTimeout); st.timer = []; $("#t-build").textContent = "Replay"; }
  function build() {
    if (st.mode !== "ours") { st.mode = "ours"; render(); }
    if (st.timer.length) { stopBuild(); render(); return; }
    const els = drawables(st.svg); if (!els.length) return;
    $("#t-build").textContent = "Stop";
    els.forEach(e => e.style.opacity = 0);
    const step = reduceMotion ? 300 : Math.max(360, Math.min(850, 5000 / els.length));
    els.forEach((el, i) => st.timer.push(setTimeout(() => {
      const d = describe(el);
      $("#board-note").textContent = `Layer ${i + 1} of ${els.length}: ${d.name.toLowerCase()}`;
      el.style.opacity = 1;
      if (!reduceMotion) shapesIn(el).forEach(s => {
        let len = 0; try { len = s.getTotalLength(); } catch (e) { len = 0; }
        if (!len) return;
        s.animate([{ strokeDasharray: len, strokeDashoffset: len, stroke: "var(--accent)", strokeWidth: 2, fillOpacity: 0 },
          { strokeDasharray: len, strokeDashoffset: 0, stroke: "var(--accent)", strokeWidth: 2, fillOpacity: 0, offset: .6 },
          { strokeDasharray: len, strokeDashoffset: 0, stroke: "var(--accent)", strokeWidth: 0, fillOpacity: 1 }], { duration: step * .95, easing: "ease-out" });
      });
      if (i === els.length - 1) st.timer.push(setTimeout(() => { st.timer = []; $("#t-build").textContent = "Replay"; }, step));
    }, 200 + i * step)));
  }

  function copy(btn, text) {
    navigator.clipboard.writeText(text).then(() => { const t = btn.textContent; btn.textContent = "Copied"; setTimeout(() => btn.textContent = t, 1400); },
      () => { btn.textContent = "Select and copy"; });
  }

  function wire() {
    $$(".filters button").forEach(b => b.addEventListener("click", () => {
      $$(".filters button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); thumbs(b.dataset.level);
    }));
    $$(".seg button").forEach(b => b.addEventListener("click", () => { st.mode = b.dataset.mode; render(); }));
    $("#t-build").addEventListener("click", build);
    $("#wipe").addEventListener("input", e => ab.style.setProperty("--wipe", `${e.target.value}%`));
    $("#copy-svg").addEventListener("click", e => copy(e.currentTarget, st.c.ours_svg));
    // code tabs
    const tabs = $$('.tabs [role="tab"]');
    const show = t => tabs.forEach(x => { const on = x === t; x.setAttribute("aria-selected", String(on)); x.tabIndex = on ? 0 : -1; $("#" + x.getAttribute("aria-controls")).hidden = !on; });
    tabs.forEach((t, i) => {
      t.addEventListener("click", () => show(t));
      t.addEventListener("keydown", e => { const d = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0; if (d) { const n = tabs[(i + d + tabs.length) % tabs.length]; show(n); n.focus(); } });
    });
    $$(".panel pre").forEach(pre => {
      const b = document.createElement("button"); b.type = "button"; b.className = "btn btn-dark btn-sm copy"; b.textContent = "Copy";
      b.addEventListener("click", () => copy(b, pre.textContent)); pre.parentNode.insertBefore(b, pre);
    });
    // header line on scroll + gentle reveal of sections
    const nav = $(".nav"); const onScroll = () => nav.classList.toggle("scrolled", scrollY > 8); onScroll(); addEventListener("scroll", onScroll, { passive: true });
    if ("IntersectionObserver" in window && !reduceMotion) {
      const io = new IntersectionObserver(es => es.forEach(e => { if (e.isIntersecting) { e.target.classList.add("in"); io.unobserve(e.target); } }), { threshold: .12 });
      $$(".works, .sec, .card").forEach(el => { el.classList.add("reveal"); io.observe(el); });
    }
  }

  // ---------- converter (needs website/serve.py) ----------
  // API_BASE comes from config.js: empty = same server as the page, else a hosted converter.
  const API_BASE = String(window.UNFLATTEN_API || "").replace(/\/+$/, "");
  const api = p => API_BASE ? `${API_BASE}/api/${p}` : `api/${p}`;
  async function demo() {
    const drop = $("#drop"), input = $("#file");
    const IDLE_TITLE = "Drop an image or choose one", IDLE_SUB = "PNG, JPG or WebP. Big photos are scaled down first.";
    // everything about an upload is shown inside the drop box: idle, busy (progress + the SVG so far), done, error
    function setState(state, title, sub, hint = "") {
      drop.dataset.state = state;
      $("#drop-title").textContent = title; $("#drop-sub").textContent = sub; $("#drop-hint").textContent = hint;
      if (state !== "busy") { $("#drop-bar").style.width = "0"; }
    }
    const status = { set textContent(t) { $("#drop-sub").textContent = t; } };
    let online = false;
    try { online = (API_BASE || location.protocol.startsWith("http")) && (await fetch(api("health"), { cache: "no-store" })).ok; } catch (e) { online = false; }
    if (!online) {
      drop.classList.add("disabled"); input.disabled = true; $("#offline").hidden = false; $("#modes").classList.add("off");
      $("#drop-title").textContent = "Runs on your machine"; $("#drop-sub").textContent = "Start the local converter to upload.";
      return;
    }
    // big photos are scaled down in the browser first: the converter works at about 1000 px anyway, and hosted
    // servers refuse uploads over 4.5 MB before the converter even sees them
    async function shrink(file, side = 1600) {
      if (file.size <= 1.5 * 1024 * 1024) return file;
      try {
        const bmp = await createImageBitmap(file);
        const s = Math.min(1, side / Math.max(bmp.width, bmp.height));
        const c = document.createElement("canvas"); c.width = Math.round(bmp.width * s); c.height = Math.round(bmp.height * s);
        c.getContext("2d").drawImage(bmp, 0, 0, c.width, c.height);
        // formats that can be transparent stay PNG (a JPEG would lose the transparency, and with it white icons)
        const type = file.type === "image/jpeg" || file.type === "image/bmp" ? "image/jpeg" : "image/png";
        let blob = await new Promise(res => c.toBlob(res, type, 0.92));
        if (blob && blob.size > 4 * 1024 * 1024) blob = await new Promise(res => c.toBlob(res, "image/jpeg", 0.9));
        return blob && blob.size < file.size ? blob : file;
      } catch (e) { return file; }
    }
    // the converter answers line by line: {"status", "t", "svg"?} while it works, then {"result"} or {"error"}
    async function readStream(r, name, t0) {
      const live = $("#drop-live"), img = $("img", live), bar = $("#drop-bar");
      bar.style.width = "4%";
      let last = "Starting", url = null;
      const show = () => { status.textContent = `${last} · ${Math.round((Date.now() - t0) / 1000)} s`; };
      const tick = setInterval(show, 1000);
      const ct = r.headers.get("Content-Type") || "";
      try {
        if (!ct.includes("ndjson") || !r.body) return await r.json();        // an older server: one JSON answer
        const reader = r.body.getReader(), dec = new TextDecoder(); let buf = "";
        for (;;) {
          let chunk;
          try { chunk = await reader.read(); }
          catch (e) { throw new Error(`The connection dropped after ${Math.round((Date.now() - t0) / 1000)} s, at: ${last}. Check your connection and try again.`); }
          const { value, done } = chunk;
          if (done) break;
          buf += dec.decode(value, { stream: true });
          let i;
          while ((i = buf.indexOf("\n")) >= 0) {
            const lineText = buf.slice(0, i).trim(); buf = buf.slice(i + 1);
            if (!lineText) continue;
            const m = JSON.parse(lineText);
            if (m.error) throw new Error(m.error);
            if (m.result) return m.result;
            if (m.status) {
              last = m.status; show();
              const k = /layer (\d+) of (\d+)/.exec(m.status);
              if (k) bar.style.width = `${Math.max(8, Math.round(100 * k[1] / k[2]))}%`;
              else if (/shape (\d+) of (\d+)/.test(m.status)) bar.style.width = "30%";
              else if (/grouping/.test(m.status)) bar.style.width = "15%";
            }
            if (m.svg) {
              if (url) URL.revokeObjectURL(url);
              url = URL.createObjectURL(new Blob([m.svg], { type: "image/svg+xml" })); img.src = url;
            }
          }
        }
        throw new Error("The connection closed before the SVG was finished. Try again, or try a smaller image.");
      } finally {
        clearInterval(tick); if (url) URL.revokeObjectURL(url);
      }
    }
    async function go(file) {
      const again = "Drop another image here or click to choose one.";
      if (!file || !file.type.startsWith("image/")) { setState("error", "That file is not an image", "Choose a PNG, JPG or WebP.", again); return; }
      if (file.size > 25 * 1024 * 1024) { setState("error", "That image is too big", "It is over 25 MB. Choose a smaller one.", again); return; }
      const mode = (document.querySelector('input[name="mode"]:checked') || {}).value || "auto";
      const t0 = Date.now(), live = $("#drop-live"), preview = URL.createObjectURL(file);
      $("img", live).src = preview; live.hidden = false;            // the upload itself until the first SVG arrives
      setState("busy", `Converting ${file.name}`, "Uploading", "Icons take a few seconds, detailed images and photos up to four minutes.");
      drop.classList.add("busy"); input.disabled = true;
      let ok = false;
      try {
        const body = await shrink(file);
        let r;
        try { r = await fetch(api(`vectorize?mode=${encodeURIComponent(mode)}&stream=1`), { method: "POST", body, headers: { "Content-Type": body.type || "application/octet-stream" } }); }
        catch (e) { throw new Error("The converter did not answer in time. Try a simpler or smaller image, or try again in a minute."); }
        if (!r.ok) {
          const e = await r.json().catch(() => ({}));   // hosts such as Vercel refuse big uploads with plain text
          throw new Error(e.error || (body.size > 4.5 * 1024 * 1024 ? "That image is too big for this server. Choose one under 4.5 MB." : r.status >= 500 ? "The converter took too long on this image. Try a simpler or smaller one." : "The converter could not read this image."));
        }
        const j = await readStream(r, file.name, t0);
        const id = `upload_${Date.now()}`;
        CASES.unshift({ id, title: file.name.replace(/\.[^.]+$/, "").slice(0, 28), level: "upload", kind: j.kind, input: URL.createObjectURL(file), ours_svg: j.svg,
          meta: { kind: j.kind, layers: j.layers, shapes: j.shapes, colours: j.colours, sec: j.sec } });
        $$(".filters button").forEach(x => x.setAttribute("aria-pressed", String(x.dataset.level === "all")));
        thumbs(); select(id);
        ok = true;
        setState("done", `${KINDNAME[j.kind] || "Done"}: ${j.layers} layer${j.layers === 1 ? "" : "s"}, ${j.shapes} shape${j.shapes === 1 ? "" : "s"} in ${j.sec} s`,
          `${file.name} is ready below.`, again);
        $("#examples").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
      } catch (e) { setState("error", `Could not convert ${file.name}`, e.message, again); }
      finally {
        drop.classList.remove("busy"); input.disabled = false; input.value = "";
        live.hidden = true; $("img", live).removeAttribute("src"); if (!ok) URL.revokeObjectURL(preview);
      }
    }
    input.addEventListener("change", () => go(input.files[0]));
    ["dragenter", "dragover"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach(t => drop.addEventListener(t, e => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", e => go(e.dataTransfer.files[0]));
  }

  thumbs(); wire();
  if (CASES.length) select((CASES.find(c => c.id === "emoji_1f3c4-1f3fd") || CASES[0]).id);
  demo(); hero();
})();
