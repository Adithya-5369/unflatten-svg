// unflatten.svg studio: open an image, convert it, inspect and edit the layered SVG, export it.
// Plain JS, no build step. Uses jobs-client.js (conversion, recovery) and svg-tools.js (sanitize, export).
(function () {
  "use strict";
  const $ = (sel, root = document) => root.querySelector(sel);
  const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));
  const T = window.SvgTools, NS = T.SVG_NS;
  const app = $("#app"), canvas = $("#canvas");
  const stageA = $("#stage-a"), stageB = $("#stage-b");
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const API_BASE = String(window.UNFLATTEN_API || "").replace(/\/+$/, "");
  const client = window.UnflattenJobs.create({ base: API_BASE });
  const RASTER = /^image\/(png|jpeg|webp|gif|bmp)$/;
  const MAX_UPLOAD = 25 * 1024 * 1024;
  const PAINTED = "path,rect,circle,ellipse,polygon,polyline,line,text,use,image";
  const SKIP = new Set(["defs", "title", "desc", "metadata", "style", "lineargradient", "radialgradient", "clippath", "mask", "pattern", "filter", "symbol"]);

  // ---------------------------------------------------------------- state
  const S = {
    name: "", input: null, originalInput: null, inputUrl: null, W: 0, H: 0, // input image (Blob) and its size
    svg: null, original: null, result: null,       // live SVG element, converter output (text), report
    selected: null, solo: null, view: "svg", bg: "checker", tool: "select",
    zoom: 1, panX: 0, panY: 0, cut: 50, overlay: 50,
    undo: [], redo: [], committed: null, crop: null, converting: false,
  };

  // ---------------------------------------------------------------- small UI helpers
  let toastTimer = 0;
  function toast(text) {
    const el = $("#toast");
    el.textContent = text;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.hidden = true; }, 2600);
  }
  function chip(state, text) {
    const el = $("#status-chip");
    el.dataset.state = state;
    el.textContent = text;
    el.title = text;
  }
  const fmtBytes = n => n < 1024 ? `${n} B` : n < 1048576 ? `${(n / 1024).toFixed(1)} KB` : `${(n / 1048576).toFixed(2)} MB`;
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
  const tagOf = el => el.nodeName.toLowerCase();

  // ---------------------------------------------------------------- persistence (IndexedDB, separate from jobs-client)
  const DB = { name: "unflatten-studio", store: "ws" };
  function idb(mode, fn) {
    return new Promise(resolve => {
      if (!window.indexedDB) return resolve(null);
      const open = indexedDB.open(DB.name, 1);
      open.onupgradeneeded = () => open.result.createObjectStore(DB.store);
      open.onerror = () => resolve(null);
      open.onsuccess = () => {
        try {
          const tx = open.result.transaction(DB.store, mode), req = fn(tx.objectStore(DB.store));
          tx.oncomplete = () => resolve(req && req.result);
          tx.onerror = () => resolve(null);
        } catch (e) { resolve(null); }
      };
    });
  }
  let saveTimer = 0;
  function saveSoon() {
    clearTimeout(saveTimer);
    saveTimer = setTimeout(() => {
      idb("readwrite", s => s.put({
        name: S.name, input: S.input, originalInput: S.originalInput, svg: S.committed, original: S.original,
        result: S.result, view: S.view, bg: S.bg, mode: currentMode(), savedAt: Date.now(),
      }, "current"));
    }, 400);
  }

  // ---------------------------------------------------------------- opening things
  function showIntakeError(text) {
    const el = $("#intake-error");
    el.textContent = text;
    el.hidden = !text;
    if (text) chip("error", "Could not open");
  }

  async function openFile(file) {
    showIntakeError("");
    if (!file) return;
    const isSvg = file.type === "image/svg+xml" || /\.svg$/i.test(file.name);
    if (isSvg) {
      try {
        loadSvgText(await file.text(), { name: file.name, fresh: true });
        clearInput();
        S.result = null;
        showReport();
        setEmpty(false); setView("svg"); fit(); saveSoon();
        toast("SVG opened for editing");
      }
      catch (e) { showIntakeError(e.message || "This SVG could not be read."); }
      return;
    }
    if (!RASTER.test(file.type)) { showIntakeError(`${file.name || "This file"} is not an image the converter reads. Use PNG, JPG, WebP, GIF, BMP or SVG.`); return; }
    if (file.size > MAX_UPLOAD) { showIntakeError(`${file.name} is ${fmtBytes(file.size)}. The limit is 25 MB.`); return; }
    try { await setInput(file, file.name || "pasted image"); }
    catch (e) { showIntakeError("This image could not be decoded. It may be damaged or in an unsupported format."); return; }
    removeSvg();
    S.original = null; S.result = null; S.undo = []; S.redo = [];
    showReport();
    updateHistoryButtons();
    saveSoon();
    setEmpty(false);
    setView("original");
    fit();
    chip("idle", "Ready to convert");
    if (matchMedia("(max-width: 900px)").matches) app.classList.add("panel-open");
  }

  async function setInput(blob, name, keepOriginal = false) {
    const url = URL.createObjectURL(blob);
    const img = new Image();
    await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = reject; img.src = url; });
    if (S.inputUrl) URL.revokeObjectURL(S.inputUrl);
    S.input = blob; S.inputUrl = url; S.W = img.naturalWidth; S.H = img.naturalHeight; S.name = name;
    if (!keepOriginal) S.originalInput = blob;
    for (const stage of [stageA, stageB]) {
      let el = $(".orig", stage);
      if (!el) { el = document.createElement("img"); el.className = "orig"; el.alt = "Original image"; el.draggable = false; stage.prepend(el); }
      el.src = url;
    }
    sizeStages();
    $("#file-label").textContent = name;
    $("#file-label").title = name;
    const type = (blob.type || "image").replace("image/", "").toUpperCase();
    $("#input-meta").textContent = `${S.W} × ${S.H} · ${type} · ${fmtBytes(blob.size)}`;
    $("#convert-btn").disabled = false;
    $("#crop-apply").disabled = true;
    updateStatus();
  }

  function clearInput() {
    if (S.inputUrl) URL.revokeObjectURL(S.inputUrl);
    S.input = S.originalInput = S.inputUrl = null;
    $$(".orig").forEach(el => el.remove());
    $("#input-meta").textContent = "SVG file (no source image)";
    $("#convert-btn").disabled = true;
  }

  function sizeStages() {
    const box = S.svg ? T.size(S.svg) : null;
    const w = S.input ? S.W : box ? box.w : 512, h = S.input ? S.H : box ? box.h : 512;
    S.stageW = w; S.stageH = h;
    for (const stage of [stageA, stageB]) { stage.style.width = `${w}px`; stage.style.height = `${h}px`; }
  }

  // Puts an SVG (text) on the canvas. fresh = a new document (resets history and the "original").
  function loadSvgText(text, { name, fresh, keepSelection } = {}) {
    const root = T.sanitize(text);
    const path = keepSelection && S.selected ? pathOf(S.selected) : null;
    removeSvg();
    const svg = document.importNode(T.scopeIds(root), true);
    svg.classList.add("vec");
    svg.setAttribute("preserveAspectRatio", "none");
    svg.removeAttribute("width"); svg.removeAttribute("height");
    stageB.insertBefore(svg, $(".marks", stageB));
    S.svg = svg;
    if (!$(".marks", stageB)) {
      const marks = document.createElementNS(NS, "svg");
      marks.setAttribute("class", "marks");
      marks.setAttribute("preserveAspectRatio", "none");
      stageB.appendChild(marks);
    }
    $(".marks", stageB).setAttribute("viewBox", svg.getAttribute("viewBox"));
    if (fresh) {
      S.original = text; S.undo = []; S.redo = []; S.solo = null;
      if (name) { S.name = name; $("#file-label").textContent = name; }
    }
    S.committed = T.serialize(svg);
    sizeStages();
    buildLayers();
    select(path ? fromPath(path) : null);
    $("#export-btn").disabled = false;
    updateHistoryButtons();
    updateStatus();
    saveSoon();
  }

  function removeSvg() {
    if (S.svg) S.svg.remove();
    S.svg = null;
    S.selected = null;
    S.committed = null;
    $("#layers").innerHTML = "";
    $("#layers-empty").hidden = false;
    $("#layer-count").textContent = "";
    $("#inspect-card").hidden = true;
    $("#export-btn").disabled = true;
    drawMarks();
  }

  function setEmpty(empty) { app.dataset.empty = String(empty); }

  async function openExample(example) {
    showIntakeError("");
    try {
      const response = await fetch(`cases/${example.id}/input.png`);
      if (!response.ok) throw new Error();
      await setInput(await response.blob(), `${example.title}.png`);
    } catch (e) { showIntakeError("This example could not be loaded."); return; }
    if (!example.ours_svg && example.svg_url) {
      try {
        const response = await fetch(example.svg_url);
        if (!response.ok) throw new Error();
        example.ours_svg = await response.text();
      } catch (e) { showIntakeError("This example could not be loaded."); return; }
    }
    loadSvgText(example.ours_svg, { name: `${example.title}.png`, fresh: true });
    S.result = example.meta || null;
    showReport();
    setEmpty(false);
    setView("svg");
    fit();
    chip("done", "Example loaded (precomputed)");
    // an example whose input image comes from another project's page names that page (the SVG is ours)
    if (example.credit) {
      chip("done", "Example: input from another project");
      $("#status-chip").title = `${example.credit}. The SVG is unflatten.svg's own conversion.`;
      $("#file-label").title = example.credit;
    }
  }

  // ---------------------------------------------------------------- view, zoom, pan
  function setView(view) {
    if (!S.input && view !== "svg") view = "svg";
    if (!S.svg && view !== "original") view = S.input ? "original" : "svg";
    S.view = view;
    app.dataset.view = view;
    $$(".seg button").forEach(b => {
      b.setAttribute("aria-checked", String(b.dataset.view === view));
      b.disabled = (!S.input && b.dataset.view !== "svg") || (!S.svg && b.dataset.view !== "original");
    });
    requestAnimationFrame(() => { applyTransform(); });
    saveSoon();
  }

  function paneRect() { return $("#pane-b").getBoundingClientRect(); }
  function applyTransform() {
    const t = `translate(${S.panX}px, ${S.panY}px) scale(${S.zoom})`;
    stageA.style.transform = stageB.style.transform = t;
    $("#sb-zoom").textContent = `${Math.round(S.zoom * 100)}%`;
    if (S.view === "slider") placeSlider();
  }
  function fit() {
    requestAnimationFrame(() => {
      const r = paneRect();
      if (!r.width || !S.stageW) return;
      S.zoom = Math.max(0.02, Math.min((r.width - 48) / S.stageW, (r.height - 48) / S.stageH, 8));
      S.panX = (r.width - S.stageW * S.zoom) / 2;
      S.panY = (r.height - S.stageH * S.zoom) / 2;
      applyTransform();
    });
  }
  function zoomAt(factor, clientX, clientY) {
    const r = paneRect();
    const px = clientX == null ? r.width / 2 : clientX - r.left, py = clientY == null ? r.height / 2 : clientY - r.top;
    const zoom = Math.max(0.02, Math.min(64, S.zoom * factor));
    S.panX = px - (px - S.panX) * zoom / S.zoom;
    S.panY = py - (py - S.panY) * zoom / S.zoom;
    S.zoom = zoom;
    applyTransform();
  }
  function actualSize() {
    const r = paneRect();
    S.zoom = 1;
    S.panX = (r.width - S.stageW) / 2;
    S.panY = (r.height - S.stageH) / 2;
    applyTransform();
  }
  // Pane-local coordinates of a pointer, mapped into image pixels.
  function toImage(e) {
    const pane = e.target.closest && e.target.closest(".pane") || $("#pane-b");
    const r = pane.getBoundingClientRect();
    return { x: (e.clientX - r.left - S.panX) / S.zoom, y: (e.clientY - r.top - S.panY) / S.zoom };
  }
  // Image pixels to SVG user units (the viewBox may use another scale than the image).
  function toSvgUnits(p) {
    const box = T.size(S.svg);
    return { x: box.x + p.x * box.w / S.stageW, y: box.y + p.y * box.h / S.stageH };
  }

  function placeSlider() {
    const handle = $("#slider-handle"), r = paneRect(), cr = canvas.getBoundingClientRect();
    const x = S.panX + S.stageW * S.zoom * S.cut / 100;
    handle.style.left = `${r.left - cr.left + x}px`;
    stageB.style.setProperty("--cut", `${S.cut}%`);
    handle.setAttribute("aria-valuenow", String(Math.round(S.cut)));
  }

  // ---------------------------------------------------------------- layer tree
  const rowOf = new WeakMap();
  const isLayer = el => el.namespaceURI === NS && !SKIP.has(tagOf(el)) && !el.closest("[data-studio]");
  const layerChildren = el => Array.from(el.children).filter(isLayer);
  // Plain colour words for generic layers ("Blue shape", "Dark grey object").
  function colourWord(value) {
    const hex = toHex(value);
    if (!value || value === "none") return "";
    if (String(value).startsWith("url")) return "Gradient";
    const r = parseInt(hex.slice(1, 3), 16) / 255, g = parseInt(hex.slice(3, 5), 16) / 255, b = parseInt(hex.slice(5, 7), 16) / 255;
    const max = Math.max(r, g, b), min = Math.min(r, g, b), l = (max + min) / 2, c = max - min;
    if (c < 0.08) return l > 0.92 ? "White" : l > 0.7 ? "Light grey" : l > 0.35 ? "Grey" : l > 0.12 ? "Dark grey" : "Black";
    let h = max === r ? ((g - b) / c) % 6 : max === g ? (b - r) / c + 2 : (r - g) / c + 4;
    h = (h * 60 + 360) % 360;
    const names = [[15, "Red"], [40, "Orange"], [65, "Yellow"], [160, "Green"], [195, "Teal"], [250, "Blue"], [290, "Purple"], [335, "Pink"], [360, "Red"]];
    let name = names.find(([top]) => h < top)[1];
    if (name === "Orange" && l < 0.35) name = "Brown";
    if (name === "Blue" && l < 0.3) name = "Navy";
    const prefix = l > 0.78 ? "Light " : l < 0.25 && name !== "Navy" && name !== "Brown" ? "Dark " : "";
    return prefix ? prefix + name.toLowerCase() : name;
  }
  const GENERIC = /^(object|objects|group|shape|patch|path|polygon|rect|circle|ellipse|rounded_rect|g)$/i;
  function nameOf(el) {
    const d = el.dataset || {};
    if (d.name) return d.name;
    if (d.label) return d.label.replace(/_/g, " ");
    if (d.role === "stage" || d.role === "background") return "Background";
    if (d.object && !GENERIC.test(d.object)) return d.object.replace(/_/g, " ");
    const id = (el.id || "").replace(/^ufs-/, "");
    if (id && !/^(shape|g|path|grp|ring|obj|object|layer|canvas)_?\d*$/i.test(id)) return id.replace(/[_-]+/g, " ");
    const fill = colourOf(el, "fill");
    const word = tagOf(el) === "g" ? (d.object === "details" ? "details" : "object") : (d.shape && !/^(path|patch)$/.test(d.shape) ? d.shape.replace(/_/g, " ") : "shape");
    const colour = colourWord(fill);
    return colour ? `${colour} ${word}` : word[0].toUpperCase() + word.slice(1);
  }
  function kindOf(el) {
    if (tagOf(el) === "g") return `${layerChildren(el).length} inside`;
    return (el.dataset && el.dataset.shape) || tagOf(el);
  }
  const EYE = '<svg viewBox="0 0 24 24"><path d="M2 12s3.6-7 10-7 10 7 10 7-3.6 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/></svg>';
  const EYE_OFF = '<svg viewBox="0 0 24 24"><path d="M3 3l18 18M10.6 5.1A10 10 0 0112 5c6.4 0 10 7 10 7a17 17 0 01-3.2 4M6.6 6.6A17 17 0 002 12s3.6 7 10 7a9.6 9.6 0 005.4-1.6"/></svg>';
  const SOLO = '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="8"/><circle cx="12" cy="12" r="3" fill="currentColor"/></svg>';
  const CARET = '<svg viewBox="0 0 24 24"><path d="M9 6l6 6-6 6"/></svg>';

  let thumbObserver = null;
  function buildLayers() {
    const list = $("#layers");
    list.innerHTML = "";
    if (thumbObserver) thumbObserver.disconnect();
    thumbObserver = "IntersectionObserver" in window ? new IntersectionObserver(entries => {
      entries.forEach(entry => { if (entry.isIntersecting) { drawThumb(entry.target); thumbObserver.unobserve(entry.target); } });
    }, { root: list }) : null;
    if (!S.svg) return;
    const top = layerChildren(S.svg);
    top.slice().reverse().forEach(el => list.appendChild(makeItem(el, 0)));  // front-most first, like other editors
    $("#layers-empty").hidden = top.length > 0;
    const shapes = S.svg.querySelectorAll(PAINTED).length;
    $("#layer-count").textContent = `${top.length} layer${top.length === 1 ? "" : "s"} · ${shapes} shape${shapes === 1 ? "" : "s"}`;
  }

  function makeItem(el, depth) {
    const li = document.createElement("li");
    li.setAttribute("role", "none");
    const row = document.createElement("div");
    row.className = "lrow";
    row.setAttribute("role", "treeitem");
    row.setAttribute("aria-selected", "false");
    row.tabIndex = -1;
    row.draggable = true;
    row.style.paddingLeft = `${6 + depth * 14}px`;
    const kids = layerChildren(el);
    const amodal = el.matches("[data-amodal]") || el.querySelector("[data-amodal]");
    row.innerHTML = `${kids.length ? `<button class="caret" tabindex="-1" aria-label="Expand">${CARET}</button>` : '<span class="caret"></span>'}
      <span class="thumb"></span>
      <span class="name">${esc(nameOf(el))}</span>
      ${amodal && $("#opt-hidden").checked ? '<span class="badge" title="Contains parts the converter completed behind other shapes">hidden part</span>' : ""}
      <span class="kind">${esc(kindOf(el))}</span>
      <button class="solo" tabindex="-1" title="Show only this layer" aria-pressed="${S.solo === el}">${SOLO}</button>
      <button class="eye" tabindex="-1" title="Hide or show (real SVG change)">${el.getAttribute("display") === "none" ? EYE_OFF : EYE}</button>`;
    row.classList.toggle("off", el.getAttribute("display") === "none");
    if (kids.length) row.setAttribute("aria-expanded", "false");
    rowOf.set(el, row);
    row._el = el;
    li.appendChild(row);
    if (kids.length) {
      const ul = document.createElement("ul");
      ul.setAttribute("role", "group");
      ul.hidden = true;
      li.appendChild(ul);
      row._fill = () => { if (!ul.childElementCount) kids.slice().reverse().forEach(k => ul.appendChild(makeItem(k, depth + 1))); };
    }
    if (thumbObserver) thumbObserver.observe(row); else drawThumb(row);
    return li;
  }

  function drawThumb(row) {
    const el = row._el, box = boxOf(el);
    const holder = $(".thumb", row);
    if (!box || !holder) return;
    const pad = Math.max(box.w, box.h) * 0.08 + 0.5;
    const mini = document.createElementNS(NS, "svg");
    mini.setAttribute("viewBox", `${box.x - pad} ${box.y - pad} ${box.w + 2 * pad} ${box.h + 2 * pad}`);
    let node = el.cloneNode(true);
    node.removeAttribute("display");
    [node, ...node.querySelectorAll("[id]")].forEach(n => n.removeAttribute("id"));
    for (let p = el.parentElement; p && p !== S.svg; p = p.parentElement) {
      if (!p.getAttribute("transform")) continue;
      const g = document.createElementNS(NS, "g");
      g.setAttribute("transform", p.getAttribute("transform"));
      g.appendChild(node);
      node = g;
    }
    mini.appendChild(node);
    holder.replaceChildren(mini);
  }

  function expand(row, open = true) {
    if (!row || !row._fill) return;
    if (open) row._fill();
    row.setAttribute("aria-expanded", String(open));
    row.nextElementSibling.hidden = !open;
  }

  // reveal a nested element's row (expanding its parents)
  function revealRow(el) {
    const chain = [];
    for (let p = el; p && p !== S.svg; p = p.parentElement) chain.unshift(p);
    for (const node of chain.slice(0, -1)) expand(rowOf.get(node), true);
    return rowOf.get(el);
  }

  // ---------------------------------------------------------------- geometry of elements (in SVG user units)
  function boxOf(el) {
    if (!S.svg || !el.isConnected) return null;
    const hidden = el.getAttribute("display") === "none";
    if (hidden) el.removeAttribute("display");
    const r = el.getBoundingClientRect(), sr = S.svg.getBoundingClientRect(), vb = T.size(S.svg);
    if (hidden) el.setAttribute("display", "none");
    if (!sr.width || (!r.width && !r.height)) {
      try { const b = el.getBBox(); return { x: b.x, y: b.y, w: b.width, h: b.height }; } catch (e) { return null; }
    }
    const kx = vb.w / sr.width, ky = vb.h / sr.height;
    return { x: vb.x + (r.left - sr.left) * kx, y: vb.y + (r.top - sr.top) * ky, w: r.width * kx, h: r.height * ky };
  }

  function drawMarks(hover) {
    const marks = $(".marks", stageB);
    if (!marks) return;
    marks.replaceChildren();
    const rect = (b, cls) => {
      const r = document.createElementNS(NS, "rect");
      r.setAttribute("x", b.x); r.setAttribute("y", b.y); r.setAttribute("width", Math.max(b.w, 0.1)); r.setAttribute("height", Math.max(b.h, 0.1));
      r.setAttribute("class", cls);
      marks.appendChild(r);
    };
    if (hover && hover !== S.selected) { const b = boxOf(hover); if (b) rect(b, "hov"); }
    if (S.selected && S.selected.isConnected) { const b = boxOf(S.selected); if (b) rect(b, "sel"); }
    if (S.crop) {
      const vb = T.size(S.svg || { getAttribute: () => `0 0 ${S.W} ${S.H}` });
      const k = vb.w / S.stageW;
      rect({ x: vb.x + S.crop.x * k, y: vb.y + S.crop.y * k, w: S.crop.w * k, h: S.crop.h * k }, "crop");
    }
  }

  // ---------------------------------------------------------------- selection and isolation
  function select(el) {
    if (!el && document.activeElement && document.activeElement.closest("#inspect-card")) document.activeElement.blur();
    if (S.selected) { const old = rowOf.get(S.selected); if (old) old.setAttribute("aria-selected", "false"); }
    S.selected = el && el.isConnected ? el : null;
    if (S.selected) {
      const row = revealRow(S.selected);
      if (row) { row.setAttribute("aria-selected", "true"); row.scrollIntoView({ block: "nearest" }); }
    }
    $("#inspect-card").hidden = !S.selected;
    if (S.selected) fillInspector();
    drawMarks();
    updateStatus();
  }

  function setSolo(el) {
    S.solo = S.solo === el ? null : el;
    $$(".vec .dim").forEach(n => n.classList.remove("dim"));
    app.classList.toggle("isolating", Boolean(S.solo));
    if (S.solo) {
      for (let node = S.solo; node && node !== S.svg; node = node.parentElement) {
        Array.from(node.parentElement.children).forEach(sib => { if (sib !== node && isLayer(sib)) sib.classList.add("dim"); });
      }
    }
    $$(".lrow .solo").forEach(b => b.setAttribute("aria-pressed", String(b.closest(".lrow")._el === S.solo)));
  }

  // path of child indexes from the root, to find "the same element" again after undo
  function pathOf(el) { const path = []; for (let n = el; n && n !== S.svg; n = n.parentElement) path.unshift(Array.prototype.indexOf.call(n.parentElement.children, n)); return path; }
  function fromPath(path) { let n = S.svg; for (const i of path) { n = n && n.children[i]; } return n && n !== S.svg && isLayer(n) ? n : null; }

  // ---------------------------------------------------------------- history (snapshots of the whole SVG)
  function commit(label) {
    if (!S.svg) return;
    const now = T.serialize(S.svg);
    if (now === S.committed) return;
    S.undo.push(S.committed);
    if (S.undo.length > 80) S.undo.shift();
    S.redo = [];
    S.committed = now;
    updateHistoryButtons();
    updateStatus();
    saveSoon();
    if (label) chip("idle", label);
  }
  function restore(text) {
    const path = S.selected ? pathOf(S.selected) : null;
    const solo = S.solo;
    S.solo = null;
    app.classList.remove("isolating");
    loadSvgText(text);
    S.committed = text;
    if (path) select(fromPath(path));
    if (solo) toast("Isolation was turned off");
  }
  function undo() { if (!S.undo.length) return; S.redo.push(S.committed); restore(S.undo.pop()); updateHistoryButtons(); toast("Undone"); }
  function redo() { if (!S.redo.length) return; S.undo.push(S.committed); restore(S.redo.pop()); updateHistoryButtons(); toast("Redone"); }
  function updateHistoryButtons() {
    $("#undo-btn").disabled = !S.undo.length;
    $("#redo-btn").disabled = !S.redo.length;
  }

  // ---------------------------------------------------------------- editing
  function paintTargets(el) { return tagOf(el) === "g" ? $$(PAINTED, el) : [el]; }
  function colourOf(el, attr) {
    for (const t of paintTargets(el)) {
      const v = t.getAttribute(attr) || (t.style && t.style[attr]);
      if (v) return v;
    }
    return attr === "fill" ? "#000000" : "none";
  }
  const toHex = v => {
    if (!v || v === "none" || v.startsWith("url")) return "#000000";
    const ctx = toHex.ctx || (toHex.ctx = document.createElement("canvas").getContext("2d"));
    ctx.fillStyle = "#000"; ctx.fillStyle = v;
    return ctx.fillStyle.startsWith("#") ? ctx.fillStyle : "#000000";
  };

  function setColour(attr, value) {
    if (!S.selected) return;
    for (const t of paintTargets(S.selected)) {
      t.setAttribute(attr, value);
      if (t.style) t.style.removeProperty(attr);
      if (attr === "stroke" && value !== "none" && !t.getAttribute("stroke-width")) t.setAttribute("stroke-width", "2");
    }
  }

  // Move / scale / rotate are kept as numbers on the element (data-st-*) and written as one transform
  // around the element's centre, after whatever transform the converter gave it (data-st-base).
  function stParams(el) {
    const d = el.dataset;
    return { x: +d.stX || 0, y: +d.stY || 0, s: d.stS ? +d.stS : 100, r: +d.stR || 0 };
  }
  function setTransform(el, p) {
    const d = el.dataset;
    if (d.stBase === undefined) {
      d.stBase = el.getAttribute("transform") || "";
      const b = boxOf(el);
      d.stCx = b ? (b.x + b.w / 2).toFixed(2) : 0;
      d.stCy = b ? (b.y + b.h / 2).toFixed(2) : 0;
      // the centre is in root units; inside transformed parents that is close enough for the editor
    }
    Object.assign(d, { stX: p.x, stY: p.y, stS: p.s, stR: p.r });
    const cx = +d.stCx, cy = +d.stCy, s = p.s / 100;
    const own = (p.x || p.y || p.r || s !== 1) ? `translate(${p.x} ${p.y}) translate(${cx} ${cy}) rotate(${p.r}) scale(${s}) translate(${-cx} ${-cy})` : "";
    const full = `${own} ${d.stBase}`.trim();
    if (full) el.setAttribute("transform", full); else el.removeAttribute("transform");
    if (!own) ["stX", "stY", "stS", "stR", "stCx", "stCy", "stBase"].forEach(k => delete d[k]);
  }

  function fillInspector() {
    const el = S.selected;
    $("#inspect-title").textContent = nameOf(el);
    const fill = colourOf(el, "fill"), stroke = colourOf(el, "stroke");
    const shown = v => v.startsWith("url") ? "gradient" : v;
    $("#p-fill").value = toHex(fill); $("#p-fill-t").value = shown(fill);
    $("#p-stroke").value = toHex(stroke); $("#p-stroke-t").value = shown(stroke);
    const sw = paintTargets(el)[0];
    $("#p-sw").value = sw ? (sw.getAttribute("stroke-width") || 0) : 0;
    $("#p-op").value = Math.round(100 * parseFloat(el.getAttribute("opacity") ?? "1"));
    const p = stParams(el);
    $("#p-x").value = p.x; $("#p-y").value = p.y; $("#p-s").value = p.s; $("#p-r").value = p.r;
    const notes = [];
    if (fill.startsWith("url")) notes.push("Filled with a gradient; picking a colour replaces it.");
    if (tagOf(el) === "g") notes.push(`Colour changes apply to all ${paintTargets(el).length} shapes in this group.`);
    if (el.matches("[data-amodal]")) notes.push("Part of this shape was hidden in the image; the converter completed it.");
    $("#p-note").textContent = notes.join(" ");
    $("#code-view").textContent = prettyMarkup(el);
  }
  const markupOf = el => new XMLSerializer().serializeToString(el).replace(/ xmlns="[^"]+"/g, "").replace(/(id="|url\(#|href="#)ufs-/g, "$1");
  function prettyMarkup(el) {
    const text = markupOf(el);
    return text.length > 20000 ? `${text.slice(0, 20000)}\n… (${fmtBytes(text.length)} in total; export to see all)` : text;
  }

  function duplicate() {
    if (!S.selected) return;
    const copy = S.selected.cloneNode(true);
    [copy, ...copy.querySelectorAll("[id]")].forEach(n => { if (n.id) n.id = `${n.id}_copy`; });
    if (copy.dataset) copy.dataset.name = `${nameOf(S.selected)} copy`;
    S.selected.after(copy);
    const p = stParams(S.selected);
    setTransform(copy, { ...p, x: p.x + 10, y: p.y + 10 });
    buildLayers();
    select(copy);
    commit("Duplicated");
  }
  function remove() {
    if (!S.selected) return;
    const next = S.selected.previousElementSibling || S.selected.parentElement;
    const name = nameOf(S.selected);
    if (S.solo && (S.solo === S.selected || S.selected.contains(S.solo))) setSolo(S.solo);
    S.selected.remove();
    buildLayers();
    select(next && next !== S.svg && isLayer(next) ? next : null);
    commit(`Deleted ${name}`);
  }
  // front/back in the drawing order (the list shows the front-most layer first)
  function moveLayer(dir) {
    const el = S.selected;
    if (!el) return;
    if (dir > 0) { let n = el.nextElementSibling; while (n && !isLayer(n)) n = n.nextElementSibling; if (n) n.after(el); else return; }
    else { let n = el.previousElementSibling; while (n && !isLayer(n)) n = n.previousElementSibling; if (n) n.before(el); else return; }
    buildLayers();
    select(el);
    commit(dir > 0 ? "Brought forward" : "Sent backward");
  }
  function toggleHidden(el) {
    if (el.getAttribute("display") === "none") el.removeAttribute("display"); else el.setAttribute("display", "none");
    const row = rowOf.get(el);
    if (row) { row.classList.toggle("off", el.getAttribute("display") === "none"); $(".eye", row).innerHTML = el.getAttribute("display") === "none" ? EYE_OFF : EYE; }
    drawMarks();
    commit(el.getAttribute("display") === "none" ? `Hid ${nameOf(el)}` : `Showed ${nameOf(el)}`);
  }
  function rename(row) {
    const el = row._el, nameEl = $(".name", row);
    const input = document.createElement("input");
    input.value = nameOf(el);
    nameEl.replaceChildren(input);
    input.focus(); input.select();
    let done = false;
    const finish = ok => {
      if (done) return;
      done = true;
      const value = input.value.trim().slice(0, 80);
      if (ok && value && value !== nameOf(el)) { el.dataset.name = value; commit(`Renamed to ${value}`); }
      nameEl.textContent = nameOf(el);
      if (S.selected === el) $("#inspect-title").textContent = nameOf(el);
    };
    input.addEventListener("keydown", e => { e.stopPropagation(); if (e.key === "Enter") finish(true); if (e.key === "Escape") finish(false); });
    input.addEventListener("blur", () => finish(true));
  }

  // ---------------------------------------------------------------- conversion
  function currentMode() {
    if ($("#opt-photo").checked) return "photo";
    return ($('input[name="mode"]:checked') || {}).value || "auto";
  }
  function setBusy(busy) {
    S.converting = busy;
    $("#convert-btn").hidden = busy;
    $("#cancel-btn").hidden = !busy;
    $("#progress").hidden = !busy;
    $("#open-btn").disabled = busy;
    $$('input[name="mode"], #opt-detail, #opt-photo').forEach(i => { i.disabled = busy; });
  }

  let tickTimer = 0;
  function progressHandler() {
    let elapsed = 0, base = Date.now(), lastPreview = null, previewUrl = null;
    const bar = $("#bar"), list = $("#log-list");
    list.innerHTML = "";
    $("#stage-text").textContent = "Uploading";
    bar.classList.add("indeterminate");
    bar.firstElementChild.style.width = "";
    clearInterval(tickTimer);
    tickTimer = setInterval(() => { $("#elapsed").textContent = `${Math.round(elapsed + (Date.now() - base) / 1000)} s`; }, 1000);
    const TEXT = { uploading: "Uploading the image", queued: "Waiting in the queue", reconnecting: "Reconnecting", offline: "Offline: waiting for the network", resubmitting: "Sending the image again" };
    const update = u => {
      let text = TEXT[u.phase] || u.stage || "Working";
      if (u.phase === "processing") text = u.stage || "Working";
      else if (u.note && u.phase !== "uploading") text = u.note;
      if (u.phase === "queued" && u.position > 0) text = `Waiting in the queue (${u.position} ahead)`;
      $("#stage-text").textContent = text;
      chip(u.phase === "offline" || u.phase === "reconnecting" ? "warn" : "busy", text);
      if (typeof u.elapsed === "number" && u.phase === "processing") { elapsed = u.elapsed; base = Date.now(); }
      const layers = /layer (\d+) of (\d+)/.exec(u.stage || "");
      bar.classList.toggle("indeterminate", !layers);
      bar.firstElementChild.style.width = layers ? `${Math.round(100 * layers[1] / layers[2])}%` : "";
      if (u.log) list.innerHTML = u.log.map(l => `<li>${esc(l.status)} <span>${l.t}s</span></li>`).join("");
      if (u.preview && u.preview !== lastPreview) {  // partial SVG: shown as a picture, not loaded for editing
        lastPreview = u.preview;
        if (previewUrl) URL.revokeObjectURL(previewUrl);
        previewUrl = URL.createObjectURL(new Blob([u.preview], { type: "image/svg+xml" }));
        let img = $(".preview", stageB);
        if (!img) { img = document.createElement("img"); img.className = "preview layer-img"; img.alt = "The SVG so far"; stageB.appendChild(img); }
        img.src = previewUrl;
        if (S.view === "original") setView("svg");
      }
    };
    update.done = () => {
      clearInterval(tickTimer);
      const img = $(".preview", stageB);
      if (img) img.remove();
      if (previewUrl) URL.revokeObjectURL(previewUrl);
    };
    return update;
  }

  async function runConversion(start) {
    $("#error-line").hidden = true;
    $("#retry-btn").hidden = true;
    setBusy(true);
    const update = progressHandler();
    try {
      const result = await start(update);
      if (!result) { chip("idle", "Ready"); return; }
      update.done();
      S.result = { kind: result.kind, layers: result.layers, shapes: result.shapes, colours: result.colours, sec: result.sec, detected: result.detected, quality: result.quality };
      loadSvgText(result.svg, { fresh: true });
      showReport();
      setView("svg");
      chip("done", `Done in ${result.sec} s`);
      toast(`${result.layers} layers, ${result.shapes} shapes`);
    } catch (e) {
      if (e instanceof window.UnflattenJobs.Cancelled) { chip("idle", "Cancelled"); toast("Conversion cancelled"); }
      else {
        chip("error", "Conversion failed");
        $("#error-line").textContent = e.message || "The conversion failed.";
        $("#error-line").hidden = false;
        $("#retry-btn").hidden = !S.input;
      }
    } finally {
      update.done();
      setBusy(false);
      $("#cancel-btn").textContent = "Cancel";
    }
  }

  async function convert() {
    if (!S.input || S.converting) return;
    const info = await client.health();
    if (!info) { chip("error", "Converter offline"); $("#error-line").textContent = "The converter is not reachable right now. Check your connection, or run website/serve.py locally."; $("#error-line").hidden = false; return; }
    const blob = await shrink(S.input);
    if (info.max_bytes && blob.size > info.max_bytes) { $("#error-line").textContent = `This image is ${fmtBytes(blob.size)} after scaling; the server accepts up to ${fmtBytes(info.max_bytes)}.`; $("#error-line").hidden = false; return; }
    const detail = $("#opt-detail").checked ? "high" : "normal";
    await runConversion(update => client.convert({ blob, name: S.name, mode: currentMode(), detail }, update));
  }

  // Big photos are scaled to 1600 px on the long side before upload (the converter works near 1000 px).
  async function shrink(blob, side = 1600) {
    if (blob.size <= 1.5 * 1024 * 1024) return blob;
    try {
      const bitmap = await createImageBitmap(blob);
      const scale = Math.min(1, side / Math.max(bitmap.width, bitmap.height));
      const c = document.createElement("canvas");
      c.width = Math.round(bitmap.width * scale); c.height = Math.round(bitmap.height * scale);
      c.getContext("2d").drawImage(bitmap, 0, 0, c.width, c.height);
      const type = blob.type === "image/jpeg" || blob.type === "image/bmp" ? "image/jpeg" : "image/png";
      let out = await new Promise(r => c.toBlob(r, type, 0.92));
      if (out && out.size > 4 * 1024 * 1024) out = await new Promise(r => c.toBlob(r, "image/jpeg", 0.9));
      return out && out.size < blob.size ? out : blob;
    } catch (e) { return blob; }
  }

  function showReport() {
    const r = S.result, dl = $("#report");
    if (!r) { dl.hidden = true; return; }
    const KIND = { mono: "One colour", layered: "Colour art", lineart: "Line art", photo: "Photo", poster: "Poster" };
    const rows = [["Read as", KIND[r.kind] || r.kind], ["Layers", r.layers], ["Shapes", r.shapes], ["Colours", r.colours], ["Time", r.sec != null ? `${r.sec} s` : null], ["Quality", r.quality === "time-limited" ? "time-limited" : null]];
    dl.innerHTML = rows.filter(([, v]) => v !== undefined && v !== null).map(([k, v]) => `<div><dt>${k}</dt><dd>${esc(v)}</dd></div>`).join("");
    dl.hidden = false;
  }

  // ---------------------------------------------------------------- crop (before converting)
  async function applyCrop() {
    if (!S.crop || !S.input) return;
    const { x, y, w, h } = S.crop;
    $("#crop-apply").disabled = true;
    $("#crop-apply").textContent = "Cropping…";
    const bitmap = await createImageBitmap(S.input);
    $("#crop-apply").textContent = "Crop";
    const c = document.createElement("canvas");
    c.width = Math.round(w); c.height = Math.round(h);
    c.getContext("2d").drawImage(bitmap, Math.round(x), Math.round(y), c.width, c.height, 0, 0, c.width, c.height);
    const blob = await new Promise(r => c.toBlob(r, "image/png"));
    S.crop = null;
    removeSvg();
    await setInput(blob, S.name.replace(/(\.[^.]+)?$/, "-crop.png"), true);
    setView("original");
    fit();
    setTool("select");
    toast(`Cropped to ${c.width} × ${c.height}. Convert to build the SVG.`);
  }

  // ---------------------------------------------------------------- export
  async function exportAs(kind) {
    closeMenus();
    if (!S.svg) return;
    const base = (S.name || "unflatten").replace(/\.[^.]+$/, "") || "unflatten";
    const text = T.serialize(S.svg);
    try {
      if (kind === "svg") T.download(new Blob([text], { type: "image/svg+xml" }), `${base}.svg`);
      else if (kind === "svg-min") {
        const small = T.optimize(S.svg);
        T.download(new Blob([small], { type: "image/svg+xml" }), `${base}.min.svg`);
        toast(`Optimized: ${fmtBytes(text.length)} → ${fmtBytes(small.length)}`);
      } else if (kind === "layer") {
        if (!S.selected) { toast("Select a layer first"); return; }
        T.download(new Blob([T.single(S.svg, S.selected)], { type: "image/svg+xml" }), `${base}-${nameOf(S.selected).replace(/[^\w-]+/g, "_")}.svg`);
      } else if (kind === "layers-zip") {
        const used = new Map();
        const files = layerChildren(S.svg).map((el, i) => {
          let n = `${String(i + 1).padStart(2, "0")}-${nameOf(el).replace(/[^\w-]+/g, "_")}`;
          used.set(n, (used.get(n) || 0) + 1);
          if (used.get(n) > 1) n += `-${used.get(n)}`;
          return { name: `${n}.svg`, text: T.single(S.svg, el) };
        });
        files.push({ name: `${base}.svg`, text });
        T.download(T.zip(files), `${base}-layers.zip`);
      } else if (kind === "png") {
        const box = T.size(S.svg), w = S.input ? S.W : box.w, h = S.input ? S.H : box.h;
        const sized = text.replace(/<svg\b/, `<svg width="${w}" height="${h}"`).replace(/preserveAspectRatio="none"/, "");
        const png = await T.toPng(sized, w, h, 2);
        T.download(png, `${base}.png`);
      } else if (kind === "json") {
        const layer = el => {
          const b = boxOf(el);
          const out = { name: nameOf(el), tag: tagOf(el), id: (el.id || "").replace(/^ufs-/, "") || null, shape: el.dataset.shape || null,
            hidden: el.getAttribute("display") === "none", completedHiddenPart: el.hasAttribute("data-amodal"),
            box: b && { x: +b.x.toFixed(1), y: +b.y.toFixed(1), w: +b.w.toFixed(1), h: +b.h.toFixed(1) } };
          const kids = layerChildren(el);
          if (kids.length) out.children = kids.map(layer);
          return out;
        };
        const data = { file: S.name, viewBox: S.svg.getAttribute("viewBox"), source: S.input ? { width: S.W, height: S.H } : null,
          conversion: S.result, edited: S.committed !== S.original, layers: layerChildren(S.svg).map(layer) };
        T.download(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), `${base}.json`);
      } else if (kind === "copy") {
        await navigator.clipboard.writeText(text);
        toast("SVG code copied");
      }
    } catch (e) { toast(e.message || "Export failed"); }
  }

  // ---------------------------------------------------------------- menus
  function closeMenus() {
    $$(".menu").forEach(m => { m.hidden = true; });
    $$("[aria-haspopup]").forEach(b => b.setAttribute("aria-expanded", "false"));
  }
  function toggleMenu(button, menu) {
    const open = menu.hidden;
    closeMenus();
    menu.hidden = !open;
    button.setAttribute("aria-expanded", String(open));
    if (open) { const first = $("button:not(:disabled), input", menu); if (first) first.focus(); }
  }

  // ---------------------------------------------------------------- status bar
  function updateStatus() {
    $("#sb-size").textContent = S.stageW ? `${S.stageW} × ${S.stageH}${S.input ? " px" : ""}` : "–";
    if (S.svg) {
      $("#sb-elements").textContent = `${S.svg.querySelectorAll(PAINTED).length} shapes`;
      $("#sb-bytes").textContent = fmtBytes((S.committed || "").length);
    } else { $("#sb-elements").textContent = "–"; $("#sb-bytes").textContent = "–"; }
    $("#sb-sel").textContent = S.selected ? `Selected: ${nameOf(S.selected)} (${kindOf(S.selected)})` : "";
  }
  function updateNet() {
    const el = $("#sb-net");
    el.hidden = navigator.onLine !== false;
    el.textContent = "Offline";
  }

  // ---------------------------------------------------------------- tools and canvas pointer handling
  function setTool(tool) {
    if (tool === "crop" && !S.input) { toast("Crop works on an image before converting"); return; }
    S.tool = tool;
    app.dataset.tool = tool;
    $$(".tool[data-tool]").forEach(b => b.setAttribute("aria-pressed", String(b.dataset.tool === tool)));
    $("#crop-bar").hidden = tool !== "crop";
    if (tool === "crop") { setView("original"); S.crop = null; $("#crop-apply").disabled = true; }
    else S.crop = null;
    drawMarks();
  }

  // which element a click on the picture selects: the top-level layer first, then one level deeper
  // on each further click inside an already selected group (Alt-click goes straight to the shape)
  function pickTarget(target, deep) {
    if (!S.svg || !S.svg.contains(target) || target === S.svg) return null;
    const chain = [];
    for (let n = target; n && n !== S.svg; n = n.parentElement) if (isLayer(n)) chain.unshift(n);
    if (!chain.length) return null;
    if (deep) return chain[chain.length - 1];
    const at = S.selected ? chain.indexOf(S.selected) : -1;
    if (at >= 0 && at < chain.length - 1) return chain[at + 1];
    if (at === chain.length - 1) return S.selected;
    return chain[0];
  }

  const pointers = new Map();
  let drag = null, spaceDown = false;
  canvas.addEventListener("pointerdown", e => {
    if (app.dataset.empty === "true" || e.target.closest(".crop-bar, .slider-handle")) return;
    canvas.focus({ preventScroll: true });
    pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    canvas.setPointerCapture(e.pointerId);
    if (pointers.size === 2) {  // pinch
      const [a, b] = Array.from(pointers.values());
      drag = { kind: "pinch", dist: Math.hypot(a.x - b.x, a.y - b.y), zoom: S.zoom };
      return;
    }
    const panning = S.tool === "pan" || spaceDown || e.button === 1;
    if (panning) { drag = { kind: "pan", x: e.clientX, y: e.clientY, px: S.panX, py: S.panY }; canvas.classList.add("dragging"); return; }
    if (S.tool === "crop" && S.input) {
      const p = toImage(e);
      drag = { kind: "crop", x0: Math.max(0, Math.min(S.W, p.x)), y0: Math.max(0, Math.min(S.H, p.y)) };
      return;
    }
    if (S.tool === "select" && S.svg) {
      const el = pickTarget(e.target, e.altKey);
      if (el !== S.selected) select(el);
      if (el) {
        const p = stParams(el);
        drag = { kind: "move", el, start: toSvgUnits(toImage(e)), p, moved: false };
      }
    }
  });
  canvas.addEventListener("pointermove", e => {
    if (pointers.has(e.pointerId)) pointers.set(e.pointerId, { x: e.clientX, y: e.clientY });
    if (app.dataset.empty !== "true") {
      const p = toImage(e);
      $("#sb-cursor").textContent = p.x >= 0 && p.y >= 0 && p.x <= S.stageW && p.y <= S.stageH ? `x ${Math.round(p.x)}  y ${Math.round(p.y)}` : "–";
    }
    if (!drag) {
      if (S.tool === "select" && S.svg && e.pointerType === "mouse") drawMarks(pickTarget(e.target, e.altKey));
      return;
    }
    if (drag.kind === "pinch" && pointers.size === 2) {
      const [a, b] = Array.from(pointers.values());
      const factor = (drag.zoom * Math.hypot(a.x - b.x, a.y - b.y) / drag.dist) / S.zoom;
      zoomAt(factor, (a.x + b.x) / 2, (a.y + b.y) / 2);
    } else if (drag.kind === "pan") {
      S.panX = drag.px + e.clientX - drag.x;
      S.panY = drag.py + e.clientY - drag.y;
      applyTransform();
    } else if (drag.kind === "crop") {
      const p = toImage(e);
      const x1 = Math.max(0, Math.min(S.W, p.x)), y1 = Math.max(0, Math.min(S.H, p.y));
      S.crop = { x: Math.min(drag.x0, x1), y: Math.min(drag.y0, y1), w: Math.abs(x1 - drag.x0), h: Math.abs(y1 - drag.y0) };
      $("#crop-apply").disabled = S.crop.w < 4 || S.crop.h < 4;
      drawMarks();
    } else if (drag.kind === "move") {
      const now = toSvgUnits(toImage(e));
      const dx = now.x - drag.start.x, dy = now.y - drag.start.y;
      if (!drag.moved && Math.hypot(dx, dy) * S.zoom < 3) return;
      drag.moved = true;
      setTransform(drag.el, { ...drag.p, x: Math.round(drag.p.x + dx), y: Math.round(drag.p.y + dy) });
      drawMarks();
    }
  });
  const endPointer = e => {
    pointers.delete(e.pointerId);
    canvas.classList.remove("dragging");
    if (drag && drag.kind === "move" && drag.moved) { fillInspector(); commit(`Moved ${nameOf(drag.el)}`); }
    if (drag && drag.kind === "crop" && S.crop && (S.crop.w < 4 || S.crop.h < 4)) { S.crop = null; drawMarks(); }
    drag = pointers.size ? drag : null;
  };
  canvas.addEventListener("pointerup", endPointer);
  canvas.addEventListener("pointercancel", endPointer);
  canvas.addEventListener("pointerleave", () => { if (!drag) drawMarks(); $("#sb-cursor").textContent = "–"; });
  canvas.addEventListener("dblclick", e => {
    if (S.tool !== "select" || !S.svg) return;
    const el = pickTarget(e.target, true);
    if (el) select(el);
  });
  canvas.addEventListener("wheel", e => {
    if (app.dataset.empty === "true") return;
    e.preventDefault();
    const lineMode = e.deltaMode === 1;
    const mouseWheel = lineMode || (Math.abs(e.deltaY) >= 50 && e.deltaX === 0);  // trackpads send small deltas (pan); wheels send big steps (zoom)
    if (e.ctrlKey || e.metaKey || mouseWheel) {
      const dy = lineMode ? e.deltaY * 33 : e.deltaY;
      zoomAt(Math.exp(-dy * (e.ctrlKey && !mouseWheel ? 0.01 : 0.0015)), e.clientX, e.clientY);
    } else {
      S.panX -= e.deltaX; S.panY -= e.deltaY;
      applyTransform();
    }
  }, { passive: false });

  // slider handle
  (function () {
    const handle = $("#slider-handle");
    let on = false;
    const move = e => {
      const r = paneRect();
      S.cut = Math.max(0, Math.min(100, (e.clientX - r.left - S.panX) / (S.stageW * S.zoom) * 100));
      placeSlider();
    };
    handle.addEventListener("pointerdown", e => { on = true; handle.setPointerCapture(e.pointerId); e.stopPropagation(); });
    handle.addEventListener("pointermove", e => { if (on) move(e); });
    handle.addEventListener("pointerup", () => { on = false; });
    handle.addEventListener("keydown", e => {
      if (e.key === "ArrowLeft" || e.key === "ArrowRight") { e.preventDefault(); e.stopPropagation(); S.cut = Math.max(0, Math.min(100, S.cut + (e.key === "ArrowLeft" ? -5 : 5))); placeSlider(); }
    });
  })();

  // ---------------------------------------------------------------- layer list events
  const list = $("#layers");
  list.addEventListener("click", e => {
    const row = e.target.closest(".lrow");
    if (!row) return;
    const el = row._el;
    if (e.target.closest(".caret")) { expand(row, row.getAttribute("aria-expanded") !== "true"); return; }
    if (e.target.closest(".eye")) { toggleHidden(el); return; }
    if (e.target.closest(".solo")) { setSolo(el); return; }
    select(el);
  });
  list.addEventListener("dblclick", e => { const row = e.target.closest(".lrow"); if (row && e.target.closest(".name")) rename(row); });
  list.addEventListener("mouseover", e => { const row = e.target.closest(".lrow"); if (row) drawMarks(row._el); });
  list.addEventListener("mouseleave", () => drawMarks());
  list.addEventListener("keydown", e => {
    const row = e.target.closest(".lrow");
    if (!row) return;
    const rows = $$(".lrow", list).filter(r => r.offsetParent !== null);
    const i = rows.indexOf(row);
    if (e.key === "ArrowDown" && rows[i + 1]) { e.preventDefault(); rows[i + 1].focus(); select(rows[i + 1]._el); }
    else if (e.key === "ArrowUp" && rows[i - 1]) { e.preventDefault(); rows[i - 1].focus(); select(rows[i - 1]._el); }
    else if (e.key === "ArrowRight") { e.preventDefault(); expand(row, true); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); expand(row, false); }
    else if (e.key === "F2" || e.key === "Enter") { e.preventDefault(); rename(row); }
    else return;
    e.stopPropagation();
  });
  // drag to reorder inside the same group
  let dragRow = null;
  list.addEventListener("dragstart", e => { dragRow = e.target.closest(".lrow"); if (dragRow) e.dataTransfer.effectAllowed = "move"; });
  list.addEventListener("dragover", e => {
    const row = e.target.closest(".lrow");
    $$(".drop-before, .drop-after", list).forEach(r => r.classList.remove("drop-before", "drop-after"));
    if (!dragRow || !row || row === dragRow || row._el.parentElement !== dragRow._el.parentElement) return;
    e.preventDefault();
    const r = row.getBoundingClientRect();
    row.classList.add(e.clientY < r.top + r.height / 2 ? "drop-before" : "drop-after");
  });
  list.addEventListener("drop", e => {
    const row = e.target.closest(".lrow");
    if (!dragRow || !row || row === dragRow) return;
    e.preventDefault();
    const before = row.classList.contains("drop-before");
    // the list is front-most first: "before" in the list means after in the drawing order
    if (before) row._el.after(dragRow._el); else row._el.before(dragRow._el);
    const el = dragRow._el;
    dragRow = null;
    buildLayers();
    select(el);
    commit("Reordered layers");
  });
  list.addEventListener("dragend", () => { dragRow = null; $$(".drop-before, .drop-after", list).forEach(r => r.classList.remove("drop-before", "drop-after")); });

  // ---------------------------------------------------------------- inspector events
  const live = (id, fn) => {
    const el = $(id);
    el.addEventListener("input", () => { if (S.selected) { fn(el.value); drawMarks(); } });
    el.addEventListener("change", () => { if (S.selected) { fn(el.value); fillInspector(); commit("Edited"); } });
  };
  live("#p-fill", v => setColour("fill", v));
  live("#p-stroke", v => setColour("stroke", v));
  ["#p-fill-t", "#p-stroke-t"].forEach(id => $(id).addEventListener("change", () => {
    if (!S.selected) return;
    const v = $(id).value.trim();
    const ok = v === "none" || CSS.supports("color", v);
    if (!ok) { toast("Not a colour: use #rrggbb, a colour name or none"); fillInspector(); return; }
    setColour(id === "#p-fill-t" ? "fill" : "stroke", v);
    fillInspector();
    commit("Edited colour");
  }));
  live("#p-sw", v => paintTargets(S.selected).forEach(t => { if (+v > 0) { t.setAttribute("stroke-width", v); if (!t.getAttribute("stroke") || t.getAttribute("stroke") === "none") t.setAttribute("stroke", $("#p-stroke").value); } else t.removeAttribute("stroke-width"); }));
  live("#p-op", v => { if (+v >= 100) S.selected.removeAttribute("opacity"); else S.selected.setAttribute("opacity", (v / 100).toFixed(2)); });
  const tf = () => setTransform(S.selected, { x: +$("#p-x").value || 0, y: +$("#p-y").value || 0, s: Math.max(1, +$("#p-s").value || 100), r: +$("#p-r").value || 0 });
  ["#p-x", "#p-y", "#p-s", "#p-r"].forEach(id => live(id, tf));
  $("#reset-transform").addEventListener("click", () => { if (!S.selected) return; setTransform(S.selected, { x: 0, y: 0, s: 100, r: 0 }); fillInspector(); drawMarks(); commit("Reset transform"); });
  $("#revert-btn").addEventListener("click", () => {
    if (!S.original || S.committed === T.serialize(T.sanitize(S.original))) { toast("Nothing to revert"); return; }
    S.undo.push(S.committed);
    restore(T.serialize(T.sanitize(S.original)));
    S.committed = T.serialize(S.svg);
    updateHistoryButtons();
    toast("Back to the converter's output (Undo brings your edits back)");
  });
  $("#dup-btn").addEventListener("click", duplicate);
  $("#del-btn").addEventListener("click", remove);
  $$(".tabs button").forEach(b => b.addEventListener("click", () => {
    $$(".tabs button").forEach(x => x.setAttribute("aria-selected", String(x === b)));
    $$(".tab").forEach(t => { t.hidden = t.dataset.tab !== b.dataset.tab; });
  }));
  $("#copy-code").addEventListener("click", async () => { try { await navigator.clipboard.writeText(markupOf(S.selected)); toast("Markup copied"); } catch (e) { toast("Copy failed"); } });

  // ---------------------------------------------------------------- top bar, rail, view bar
  const fileInput = $("#file-input");
  $("#open-btn").addEventListener("click", () => fileInput.click());
  $("#browse-btn").addEventListener("click", () => fileInput.click());
  fileInput.addEventListener("change", () => { openFile(fileInput.files[0]); fileInput.value = ""; });
  $("#undo-btn").addEventListener("click", undo);
  $("#redo-btn").addEventListener("click", redo);
  $("#export-btn").addEventListener("click", () => toggleMenu($("#export-btn"), $("#export-menu")));
  $("#settings-btn").addEventListener("click", () => toggleMenu($("#settings-btn"), $("#settings-menu")));
  $$("#export-menu [data-export]").forEach(b => b.addEventListener("click", () => exportAs(b.dataset.export)));
  document.addEventListener("pointerdown", e => { if (!e.target.closest(".menu-wrap")) closeMenus(); });
  $$(".tool[data-tool]").forEach(b => b.addEventListener("click", () => setTool(b.dataset.tool)));
  $("#zoom-in").addEventListener("click", () => zoomAt(1.25));
  $("#zoom-out").addEventListener("click", () => zoomAt(0.8));
  $("#zoom-fit").addEventListener("click", fit);
  $("#zoom-100").addEventListener("click", actualSize);
  const BGS = ["checker", "white", "dark"];
  $("#bg-btn").addEventListener("click", () => { S.bg = BGS[(BGS.indexOf(S.bg) + 1) % BGS.length]; app.dataset.bg = S.bg; toast(`Background: ${S.bg === "checker" ? "checkerboard" : S.bg}`); saveSoon(); });
  $("#full-btn").addEventListener("click", () => { if (document.fullscreenElement) document.exitFullscreen(); else app.requestFullscreen && app.requestFullscreen().catch(() => {}); });
  document.addEventListener("fullscreenchange", fit);
  $("#panel-btn").addEventListener("click", () => app.classList.toggle("panel-open"));
  $("#side-close").addEventListener("click", () => app.classList.remove("panel-open"));
  $$(".seg button").forEach(b => b.addEventListener("click", () => { setView(b.dataset.view); if (b.dataset.view === "split" || S.view === "split") fit(); }));
  $("#overlay-range").addEventListener("input", e => { stageB.style.setProperty("--overlay", e.target.value / 100); });
  $("#show-hidden").addEventListener("change", e => {
    app.classList.toggle("show-hidden", e.target.checked);
    if (e.target.checked && S.svg && !S.svg.querySelector("[data-amodal]")) toast("This SVG has no completed hidden parts");
  });
  $("#opt-hidden").addEventListener("change", buildLayers);
  $("#expand-all").addEventListener("click", () => { $$(".lrow[aria-expanded]", list).forEach(r => expand(r, true)); $$(".lrow[aria-expanded]", list).forEach(r => expand(r, true)); });
  $("#show-all").addEventListener("click", () => {
    if (!S.svg) return;
    const hidden = $$('[display="none"]', S.svg);
    if (!hidden.length) { toast("Every layer is visible"); return; }
    hidden.forEach(el => el.removeAttribute("display"));
    buildLayers();
    commit(`Showed ${hidden.length} hidden layer${hidden.length === 1 ? "" : "s"}`);
  });
  const modeHelp = () => { const r = $('input[name="mode"]:checked'); $("#mode-help").textContent = r ? $("small", r.parentElement).textContent : ""; };
  $$('input[name="mode"]').forEach(r => r.addEventListener("change", modeHelp));
  $("#convert-btn").addEventListener("click", convert);
  $("#retry-btn").addEventListener("click", convert);
  $("#cancel-btn").addEventListener("click", () => { $("#cancel-btn").textContent = "Cancelling"; client.cancel(); });
  $("#crop-apply").addEventListener("click", applyCrop);
  $("#crop-reset").addEventListener("click", async () => {
    if (S.originalInput && S.input !== S.originalInput) { removeSvg(); await setInput(S.originalInput, S.name.replace(/-crop\.png$/, ".png")); fit(); toast("Back to the whole image"); }
    S.crop = null; drawMarks(); setTool("select");
  });
  $("#opt-notify").addEventListener("change", async e => {
    if (!e.target.checked) return;
    const permission = await client.requestNotifications();
    if (permission !== "granted") { e.target.checked = false; toast("Notifications are blocked in this browser"); }
  });
  if ("Notification" in window && Notification.permission === "granted") $("#opt-notify").checked = true;
  $("#clear-workspace").addEventListener("click", async () => {
    if (!confirm("Clear the image, the SVG and all edits from this browser?")) return;
    closeMenus();
    if (S.converting) await client.cancel();
    await client.forget();
    await idb("readwrite", s => s.delete("current"));
    location.href = location.pathname;
  });

  // ---------------------------------------------------------------- keyboard
  document.addEventListener("keydown", e => {
    const typing = e.target.closest("input, textarea, [contenteditable]");
    const mod = e.ctrlKey || e.metaKey;
    if (e.key === " " && !typing) { spaceDown = true; canvas.classList.add("panning"); if (e.target === document.body || e.target === canvas) e.preventDefault(); }
    if (typing) { if (e.key === "Escape") e.target.blur(); return; }
    const key = e.key.toLowerCase();
    if (mod && key === "z") { e.preventDefault(); e.shiftKey ? redo() : undo(); }
    else if (mod && key === "y") { e.preventDefault(); redo(); }
    else if (mod && key === "d") { e.preventDefault(); duplicate(); }
    else if (mod && key === "1") { e.preventDefault(); actualSize(); }
    else if (mod && key === "0") { e.preventDefault(); fit(); }
    else if (mod && (e.key === "]" || e.key === "[")) { e.preventDefault(); moveLayer(e.key === "]" ? 1 : -1); }
    else if (mod && key === "o") { e.preventDefault(); fileInput.click(); }
    else if (mod) return;
    else if (e.key === "Escape") { closeMenus(); if (S.tool === "crop") setTool("select"); else select(null); app.classList.remove("panel-open"); }
    else if (e.key === "Delete" || e.key === "Backspace") { if (S.selected) { e.preventDefault(); remove(); } }
    else if (e.shiftKey && (e.key === "!" || e.code === "Digit1")) fit();
    else if (key === "v") setTool("select");
    else if (key === "h") setTool("pan");
    else if (key === "c") setTool("crop");
    else if (key === "b") $("#bg-btn").click();
    else if (key === "f") $("#full-btn").click();
    else if (key === "o") fileInput.click();
    else if (e.key === "+" || e.key === "=") zoomAt(1.25);
    else if (e.key === "-" || e.key === "_") zoomAt(0.8);
    else if (e.key.startsWith("Arrow") && S.selected) {
      e.preventDefault();
      const step = e.shiftKey ? 10 : 1, p = stParams(S.selected);
      const dx = e.key === "ArrowLeft" ? -step : e.key === "ArrowRight" ? step : 0, dy = e.key === "ArrowUp" ? -step : e.key === "ArrowDown" ? step : 0;
      setTransform(S.selected, { ...p, x: p.x + dx, y: p.y + dy });
      fillInspector(); drawMarks();
      clearTimeout(S.nudgeTimer);
      S.nudgeTimer = setTimeout(() => commit("Nudged"), 400);
    }
  });
  document.addEventListener("keyup", e => { if (e.key === " ") { spaceDown = false; canvas.classList.remove("panning"); } });

  // ---------------------------------------------------------------- drop and paste anywhere
  let dragDepth = 0;
  document.addEventListener("dragenter", e => { if (e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files")) { dragDepth++; $("#drop-veil").hidden = false; $("#intake-drop").classList.add("over"); } });
  document.addEventListener("dragleave", () => { dragDepth = Math.max(0, dragDepth - 1); if (!dragDepth) { $("#drop-veil").hidden = true; $("#intake-drop").classList.remove("over"); } });
  document.addEventListener("dragover", e => { if (e.dataTransfer && Array.from(e.dataTransfer.types).includes("Files")) e.preventDefault(); });
  document.addEventListener("drop", e => {
    if (!e.dataTransfer || !e.dataTransfer.files.length) return;
    e.preventDefault();
    dragDepth = 0;
    $("#drop-veil").hidden = true;
    $("#intake-drop").classList.remove("over");
    if (S.converting) { toast("Wait for the current conversion or cancel it first"); return; }
    openFile(e.dataTransfer.files[0]);
  });
  document.addEventListener("paste", e => {
    if (e.target.closest("input, textarea")) return;
    const items = Array.from((e.clipboardData || {}).items || []);
    const fileItem = items.find(i => i.kind === "file" && (RASTER.test(i.type) || i.type === "image/svg+xml"));
    if (fileItem) { e.preventDefault(); if (S.converting) { toast("Wait for the current conversion or cancel it first"); return; } const f = fileItem.getAsFile(); openFile(new File([f], f.name && f.name !== "image.png" ? f.name : "pasted image.png", { type: f.type })); return; }
    const text = e.clipboardData && e.clipboardData.getData("text/plain");
    if (text && /^\s*<svg[\s>]/i.test(text)) { e.preventDefault(); openFile(new File([text], "pasted.svg", { type: "image/svg+xml" })); }
  });

  window.addEventListener("resize", () => { if (S.stageW) fit(); });
  window.addEventListener("online", updateNet);
  window.addEventListener("offline", updateNet);
  window.addEventListener("beforeunload", () => { clearTimeout(saveTimer); });

  // ---------------------------------------------------------------- start
  function renderExamples() {
    const picks = ["sunrise", "lighthouse", "rocket", "coffee", "camera", "house", "sour_candy", "butterfly"].map(id => (window.CASES || []).find(c => c.id === id)).filter(Boolean);
    $("#ex-row").innerHTML = picks.map(c => `<button class="ex" data-id="${esc(c.id)}"><img src="cases/${esc(c.id)}/input.png" alt="" loading="lazy"><span>${esc(c.title)}</span></button>`).join("");
    $$("#ex-row .ex").forEach(b => b.addEventListener("click", () => openExample(window.CASES.find(c => c.id === b.dataset.id))));
  }

  async function start() {
    renderExamples();
    setView("svg");
    updateNet();
    const params = new URLSearchParams(location.search);
    const info = await client.health();
    $("#server-note").textContent = !info ? "Converter: not reachable. Opening SVG files and examples still works."
      : info.jobs ? "Converter: durable jobs (you can reload or close this tab while it works)."
        : "Converter: streaming. Keep this tab open while it works; after a reload the conversion starts again from your image.";
    if (!info) chip("warn", "Converter offline");

    if (params.get("example")) {
      const ex = (window.CASES || []).find(c => c.id === params.get("example"));
      if (ex) { await openExample(ex); history.replaceState(null, "", location.pathname); return; }
    }
    // a conversion still running from before a reload
    const pending = await client.saved();
    const saved = await idb("readonly", s => s.get("current"));
    if (saved && (saved.input || saved.svg)) {
      if (saved.input) { try { await setInput(saved.input, saved.name || "image"); S.originalInput = saved.originalInput || saved.input; } catch (e) { /* stale blob */ } }
      if (saved.svg) {
        loadSvgText(saved.svg, { name: saved.name });
        S.original = saved.original || saved.svg;
        S.result = saved.result;
        showReport();
      }
      if (saved.bg) { S.bg = saved.bg; app.dataset.bg = saved.bg; }
      const radio = $(`input[name="mode"][value="${saved.mode}"]`);
      if (radio) { radio.checked = true; modeHelp(); }
      if (saved.mode === "photo") $("#opt-photo").checked = true;
      setEmpty(false);
      setView(saved.view || (S.svg ? "svg" : "original"));
      fit();
      chip("idle", saved.svg ? "Workspace restored" : "Ready to convert");
    }
    if (pending && (pending.jobId || pending.pending) && !pending.result) {
      if (!S.input || pending.name !== S.name) { await setInput(pending.blob, pending.name); removeSvg(); setEmpty(false); setView("original"); fit(); }
      runConversion(update => client.resume(update));
    }
  }
  start();
})();
