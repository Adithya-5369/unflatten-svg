/* unflatten.svg: product page logic (no dependencies).
   Three parts share the helpers at the top:
   - the hero window, which loops through a few examples: pixels, traced outlines, filled shapes, layers fanned out;
   - the examples viewer: thumbnails, the SVG / input / compare artboard, the layer list and the Replay build;
   - the converter: the upload box, which posts to /api/vectorize and shows the SVG as it is built.
   The examples come from cases.js (window.CASES), written by website/build_cases.py. */
(() => {
  "use strict";
  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
  const CASES = (window.CASES || []).map(example => ({ ...example, input: `cases/${example.id}/input.png` }));
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const SVGNS = "http://www.w3.org/2000/svg";
  // Readable names for the data-shape values (or element names) the converter writes.
  const SHAPE_NAME = { circle: "circle", ellipse: "ellipse", rect: "rectangle", rounded_rect: "rounded rectangle", polygon: "polygon", path: "curve", patch: "patch" };
  const KIND_NAME = { mono: "One-colour icon", lineart: "Line art", layered: "Colour art" };
  const LEVEL_NAME = { emoji: "Emoji", mono: "One colour", icon: "Icon", upload: "Your image" };
  const wait = ms => new Promise(resolve => setTimeout(resolve, ms));
  const capitalize = text => text.replace(/^./, ch => ch.toUpperCase());

  // ---------- SVG helpers ----------
  let uid = 0;  // keeps the id prefixes of parsed SVGs unique

  // Several inline SVGs share one document: prefix their ids, and the references to them, to keep them apart.
  function prefixIds(text, prefix) {
    return text.replace(/\bid="([^"]+)"/g, (match, id) => `id="${prefix}${id}"`)
      .replace(/url\(#([^)]+)\)/g, (match, id) => `url(#${prefix}${id})`)
      .replace(/href="#([^"]+)"/g, (match, id) => `href="#${prefix}${id}"`);
  }

  // Parse SVG text into an element of this document, sized by CSS instead of its own width and height.
  function parseSVG(text, prefix) {
    const svg = new DOMParser().parseFromString(prefixIds(text, prefix || `s${uid++}-`), "image/svg+xml").documentElement;
    if (svg.nodeName !== "svg") throw new Error("Not an SVG");
    svg.removeAttribute("width");
    svg.removeAttribute("height");
    svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
    return document.importNode(svg, true);
  }

  // The background layer is a stage group made only of rectangles.
  const isBackground = el => el.getAttribute("data-role") === "stage" && [...el.children].every(child => child.nodeName === "rect");

  // The layers of an SVG: its top-level shapes and groups. The artwork / artwork_placed wrapper groups are
  // opened; non-drawing elements and the anchor-point overlay (.pts) are skipped.
  function drawables(svg) {
    const layers = [];
    const walk = node => [...node.children].forEach(child => {
      if (["defs", "style", "title", "metadata", "desc"].includes(child.nodeName) || child.classList.contains("pts")) return;
      if (child.nodeName === "g" && /artwork(_placed)?$/.test(child.getAttribute("id") || "")) walk(child);
      else layers.push(child);
    });
    walk(svg);
    return layers;
  }

  // The drawing elements of a layer (the layer itself when it is one), ignoring anything inside <defs>.
  const SHAPE_SELECTOR = "path,polygon,polyline,circle,ellipse,rect,use,text";
  const shapesIn = el => el.matches(SHAPE_SELECTOR) ? [el] : $$(SHAPE_SELECTOR, el).filter(shape => !shape.closest("defs"));

  // The colour shown for a layer: the fill of its first shape, or the first stop of the gradient it uses.
  function fillOf(el, svg) {
    const shape = shapesIn(el)[0];
    if (!shape) return "transparent";
    let fill = shape.getAttribute("fill") || "#000";
    const gradientRef = /url\(#([^)]+)\)/.exec(fill);
    if (gradientRef) {
      const stop = svg.querySelector(`[id="${gradientRef[1]}"] stop`);
      fill = stop ? stop.getAttribute("stop-color") : "#999";
    }
    return fill;
  }

  // A layer's display name (its data-object, its single shape kind, or "Group") and a summary of its shapes.
  function describe(el) {
    if (isBackground(el)) return { name: "Background", kind: "page" };
    const kinds = shapesIn(el).map(shape => shape.getAttribute("data-shape") || shape.nodeName);
    const count = {};
    kinds.forEach(k => count[k] = (count[k] || 0) + 1);
    const kind = Object.entries(count).map(([k, n]) => n > 1 ? `${n} ${SHAPE_NAME[k] || k}s` : (SHAPE_NAME[k] || k)).join(", ");
    const object = el.getAttribute("data-object");
    const name = object
      ? capitalize(object.replace(/_/g, " "))
      : (kinds.length === 1 ? capitalize(SHAPE_NAME[kinds[0]] || kinds[0]) : "Group");
    return { name, kind };
  }

  // Anchor points of a path's "d" attribute. Control points come back as { x, y, handle: true, to }, where
  // `to` is the anchor the handle is drawn from. Stops after about 4000 points.
  function pathAnchors(d) {
    const points = [];
    const tokens = d.match(/[a-zA-Z]|-?\d*\.?\d+(?:e[-+]?\d+)?/g) || [];
    let i = 0, command = "", x = 0, y = 0, startX = 0, startY = 0;
    const nextNumber = () => parseFloat(tokens[i++]);
    while (i < tokens.length) {
      if (/[a-zA-Z]/.test(tokens[i])) command = tokens[i++];
      const relative = command === command.toLowerCase(), type = command.toUpperCase();
      if (type === "Z") { x = startX; y = startY; continue; }
      if (type === "M" || type === "L" || type === "T") {
        let nx = nextNumber(), ny = nextNumber();
        if (relative) { nx += x; ny += y; }
        x = nx; y = ny;
        // further coordinate pairs after a moveto are implicit linetos
        if (type === "M") { startX = x; startY = y; command = relative ? "l" : "L"; }
        points.push({ x, y });
      } else if (type === "H") {
        x = relative ? x + nextNumber() : nextNumber();
        points.push({ x, y });
      } else if (type === "V") {
        y = relative ? y + nextNumber() : nextNumber();
        points.push({ x, y });
      } else if (type === "C" || type === "S" || type === "Q") {
        const count = type === "C" ? 3 : 2, controls = [];
        for (let k = 0; k < count; k++) {
          let px = nextNumber(), py = nextNumber();
          if (relative) { px += x; py += y; }
          controls.push({ x: px, y: py });
        }
        const end = controls[controls.length - 1];
        // a cubic's first handle hangs off the current point; every other handle hangs off the end point
        controls.slice(0, -1).forEach((h, k) => points.push({ x: h.x, y: h.y, handle: true, to: k === 0 && type === "C" ? { x, y } : end }));
        x = end.x; y = end.y;
        points.push({ x, y });
      } else if (type === "A") {
        for (let k = 0; k < 5; k++) nextNumber();  // radii, rotation and the two flags
        let nx = nextNumber(), ny = nextNumber();
        if (relative) { nx += x; ny += y; }
        x = nx; y = ny;
        points.push({ x, y });
      } else i++;
      if (points.length > 4000) break;
    }
    return points;
  }

  // Anchor points of one shape element in its own coordinates (the caller applies its transform).
  function anchorsOf(shape) {
    const num = name => parseFloat(shape.getAttribute(name) || 0);
    switch (shape.nodeName) {
      case "circle": {
        const cx = num("cx"), cy = num("cy"), r = num("r");
        return [{ x: cx, y: cy, center: true }, { x: cx + r, y: cy }, { x: cx, y: cy - r }, { x: cx - r, y: cy }, { x: cx, y: cy + r }];
      }
      case "ellipse": {
        const cx = num("cx"), cy = num("cy"), rx = num("rx"), ry = num("ry");
        return [{ x: cx, y: cy, center: true }, { x: cx + rx, y: cy }, { x: cx, y: cy - ry }, { x: cx - rx, y: cy }, { x: cx, y: cy + ry }];
      }
      case "rect": {
        const x = num("x"), y = num("y"), w = num("width"), h = num("height");
        return [{ x, y }, { x: x + w, y }, { x: x + w, y: y + h }, { x, y: y + h }];
      }
      case "polygon": case "polyline": {
        const values = (shape.getAttribute("points") || "").trim().split(/[\s,]+/).map(Number);
        const points = [];
        for (let k = 0; k + 1 < values.length; k += 2) points.push({ x: values[k], y: values[k + 1] });
        return points;
      }
      case "path": return pathAnchors(shape.getAttribute("d") || "");
    }
    return [];
  }

  function svgElement(tag, attrs) {
    const el = document.createElementNS(SVGNS, tag);
    for (const name in attrs) el.setAttribute(name, attrs[name]);
    return el;
  }

  // ---------- hero: raster -> trace -> fill -> layers ----------
  async function playHero() {
    const ids = ["emoji_1f600", "emoji_1f3ae", "emoji_1f3c4-1f3fd", "mono_1f6b2", "emoji_1f6a3-200d-2642-fe0f"];
    const sequence = ids.map(id => CASES.find(example => example.id === id)).filter(Boolean);
    if (!sequence.length) return;
    const stack = $("#stack"), pix = $("#pix"), pixSmall = $("#pix-small"), anchors = $("#anchors"), phaseItems = $$("#phase li");
    const layerList = $("#live-layers"), code = $("#live-code"), status = $("#live-status");
    const bar = $("#progress-bar");
    const setPhase = phase => {
      phaseItems.forEach(li => li.classList.toggle("on", +li.dataset.p === phase));
      if (bar) bar.style.width = `${(phase + 1) * 25}%`;
    };
    // resolves with null when the image fails, so the animation still runs
    const loadImage = src => new Promise(resolve => {
      const image = new Image();
      image.onload = () => resolve(image);
      image.onerror = () => resolve(null);
      image.src = src;
    });
    const escapeHtml = text => String(text).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const shorten = (value, max) => (value.length > max ? value.slice(0, max) + "…" : value);

    // One shortened, syntax-coloured line of SVG source for a shape.
    function codeLine(shape) {
      const tag = shape.nodeName, attr = name => shape.getAttribute(name);
      const keys = { circle: ["cx", "cy", "r"], ellipse: ["cx", "cy", "rx", "ry"], rect: ["x", "y", "width", "height"], polygon: ["points"], path: ["d"] }[tag] || [];
      const attrs = keys.filter(attr).map(k => `${k}=<span class="v">"${escapeHtml(shorten(attr(k), k === "d" || k === "points" ? 14 : 6))}"</span>`);
      if (attr("fill")) attrs.push(`fill=<span class="v">"${escapeHtml(shorten(attr("fill"), 9))}"</span>`);
      return `<span class="k">&lt;${tag}</span> ${attrs.join(" ")}/&gt;`;
    }
    // The source pane keeps only its last 14 lines.
    function pushCode(html) {
      const line = document.createElement("span");
      line.innerHTML = html;
      code.appendChild(line);
      while (code.children.length > 14) code.firstChild.remove();
    }
    const layerItem = (el, baseSvg) => {
      const description = describe(el), fill = fillOf(el, baseSvg);
      const label = capitalize(description.kind);
      return `<li><span class="sw" style="background:${fill}"></span><span>${escapeHtml(label)}<small>${escapeHtml(String(fill).toLowerCase())}</small></span></li>`;
    };

    // Play one example through the four phases, or show its final state at once when `still` is set.
    async function playExample(example, still) {
      stack.innerHTML = ""; anchors.innerHTML = ""; layerList.innerHTML = ""; code.innerHTML = "";
      stack.classList.remove("exploded");
      stack.style.opacity = 1;
      $("#win-title").textContent = `${example.title.toLowerCase().replace(/\s+/g, "-")}.png → layers.svg`;
      $("#win-badge").textContent = KIND_NAME[example.kind] || "Colour art";
      const baseSvg = parseSVG(example.ours_svg, "hb-");
      const viewBox = baseSvg.getAttribute("viewBox");
      anchors.setAttribute("viewBox", viewBox);
      anchors.setAttribute("preserveAspectRatio", "xMidYMid meet");
      const layerEls = drawables(baseSvg), layerCount = layerEls.length;
      // one sheet per layer: a full copy of the SVG with every other layer removed, so the stack can fan out in 3D
      layerEls.forEach((_, i) => {
        const copy = parseSVG(example.ours_svg, `h${uid++}-`);
        drawables(copy).forEach((layer, j) => { if (j !== i) layer.remove(); });
        const sheet = document.createElement("div");
        sheet.className = "sheet";
        sheet.style.setProperty("--i", i);
        sheet.appendChild(copy);
        stack.appendChild(sheet);
      });
      stack.style.setProperty("--gap", `${Math.max(12, Math.min(34, 210 / layerCount))}px`);
      const sheets = $$(".sheet", stack);
      const shapesOf = sheet => $$("path, circle, ellipse, rect, polygon, use, text", sheet).filter(shape => !shape.closest('[data-role="stage"]') && !shape.closest("defs"));
      const shapes = sheets.flatMap(shapesOf);
      const image = await loadImage(example.input);
      [pix, pixSmall].forEach(canvas => {
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, 24, 24);
        if (image) ctx.drawImage(image, 0, 0, 24, 24);
      });
      const meta = example.meta || {};
      const total = meta.layers ?? layerEls.filter(el => !isBackground(el)).length;
      const shapeCount = meta.shapes ?? shapes.length;
      const finalStatus = `${KIND_NAME[example.kind] || "Colour art"}: ${total} layer${total === 1 ? "" : "s"}, ${shapeCount} shape${shapeCount === 1 ? "" : "s"}`;
      if (still) {
        pix.style.opacity = 0;
        stack.classList.add("exploded");
        setPhase(3);
        status.textContent = finalStatus;
        layerEls.slice().reverse().forEach(el => { if (!isBackground(el)) layerList.insertAdjacentHTML("beforeend", layerItem(el, baseSvg)); });
        shapes.slice(0, 14).forEach(shape => pushCode(codeLine(shape)));
        return;
      }
      // phase 0: the raster
      setPhase(0);
      status.textContent = "Reading pixels";
      pix.style.opacity = 1;
      stack.style.visibility = "hidden";
      await wait(1100);
      // phase 1: outlines draw layer by layer, anchors pop, the layer list and the SVG source fill in
      setPhase(1);
      stack.style.visibility = "visible";
      shapes.forEach(shape => { shape.style.transition = "none"; shape.classList.add("trace"); });
      const perLayer = Math.max(120, Math.min(420, 2100 / layerCount));
      sheets.forEach((sheet, i) => {
        const el = layerEls[i];
        setTimeout(() => {
          shapesOf(sheet).forEach(shape => {
            let length = 0;
            try { length = shape.getTotalLength(); } catch (e) { length = 0; }
            if (length) shape.animate([{ strokeDasharray: length, strokeDashoffset: length }, { strokeDasharray: length, strokeDashoffset: 0 }], { duration: 900, easing: "cubic-bezier(.5,0,.2,1)", fill: "both" });
            pushCode(codeLine(shape));
          });
          if (!isBackground(el)) {
            layerList.insertAdjacentHTML("afterbegin", layerItem(el, baseSvg));
            while (layerList.children.length > 11) layerList.lastChild.remove();
          }
          status.textContent = `Tracing layer ${i + 1} of ${layerCount}`;
        }, i * perLayer);
      });
      // anchor squares: about 160 of them at most, sized relative to the viewBox width
      const width = parseFloat(viewBox.split(/\s+/)[2]) || 512, r = width / 150;
      const points = shapes.flatMap(shape => anchorsOf(shape).filter(p => !p.handle).map(p => ({ ...p, tf: shape.getAttribute("transform") })));
      const step = Math.max(1, Math.ceil(points.length / 160));
      points.filter((_, k) => k % step === 0).forEach((p, k) => {
        if (!isFinite(p.x) || !isFinite(p.y)) return;
        const group = svgElement("g", p.tf ? { transform: p.tf } : {});
        const square = svgElement("rect", { x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r, class: "pop" });
        square.style.animationDelay = `${300 + Math.min(k * 10, 1600)}ms`;
        group.appendChild(square);
        anchors.appendChild(group);
      });
      pix.style.opacity = .3;
      await wait(layerCount * perLayer + 1000);
      // phase 2: fill
      setPhase(2);
      status.textContent = "Filling shapes";
      shapes.forEach(shape => {
        shape.style.transition = "fill-opacity .7s ease, stroke-width .7s ease";
        shape.classList.remove("trace");
        shape.getAnimations().forEach(animation => animation.cancel());
      });
      anchors.style.transition = "opacity .5s";
      anchors.style.opacity = 0;
      pix.style.opacity = 0;
      await wait(1000);
      // phase 3: the layers fan out, then settle
      setPhase(3);
      status.textContent = finalStatus;
      anchors.innerHTML = "";
      anchors.style.opacity = 1;
      stack.classList.add("exploded");
      await wait(3000);
      stack.classList.remove("exploded");
      await wait(1300);
      stack.style.transition = "transform 1.2s cubic-bezier(.2,.8,.2,1), opacity .5s";
      stack.style.opacity = 0;
      await wait(500);
      stack.style.transition = "";
    }

    if (reduceMotion) { await playExample(sequence[2] || sequence[0], true); return; }
    for (let k = 0; ; k = (k + 1) % sequence.length) {
      // while the tab is hidden, wait and retry the same example
      if (document.hidden) { await wait(800); k--; continue; }
      await playExample(sequence[k], false);
    }
  }

  // ---------- examples viewer ----------
  const artboard = $("#artboard"), svgWrap = $("#ab-svg"), inputImage = $("#ab-input");
  // example: the case on the artboard; mode: "ours" | "input" | "wipe"; xray / points: optional overlays;
  // svg: the SVG element on the artboard; timers: pending Replay steps. anchorCount is set by drawPoints.
  const viewer = { example: null, mode: "ours", xray: false, points: false, svg: null, timers: [] };

  function renderThumbs(level = "all") {
    const ul = $("#thumbs");
    ul.innerHTML = "";
    CASES.filter(example => level === "all" || example.level === level).forEach(example => {
      const li = document.createElement("li"), button = document.createElement("button");
      button.type = "button";
      button.dataset.id = example.id;
      button.title = `${example.title} (${LEVEL_NAME[example.level] || ""})`;
      button.setAttribute("aria-label", `${example.title}, ${LEVEL_NAME[example.level] || ""}`);
      button.innerHTML = `<img src="${example.input}" alt="" loading="lazy" width="58" height="58">`;
      if (viewer.example && viewer.example.id === example.id) button.setAttribute("aria-current", "true");
      button.addEventListener("click", () => select(example.id));
      li.appendChild(button);
      ul.appendChild(li);
    });
  }

  function select(id) {
    const example = CASES.find(item => item.id === id);
    if (!example) return;
    viewer.example = example;
    $$("#thumbs button").forEach(button => button.dataset.id === id ? button.setAttribute("aria-current", "true") : button.removeAttribute("aria-current"));
    inputImage.src = example.input;
    inputImage.alt = `Input image: ${example.title}`;
    render();
  }

  // Redraw the artboard, the layer list and the download link for the current example and mode.
  function render() {
    stopBuild();
    const text = viewer.example.ours_svg;
    svgWrap.innerHTML = "";
    viewer.svg = parseSVG(text);
    svgWrap.appendChild(viewer.svg);
    svgWrap.classList.toggle("xray", viewer.xray);
    artboard.dataset.mode = viewer.mode;
    const hideWipe = viewer.mode !== "wipe";
    $("#wipe-handle").hidden = hideWipe;
    $("#wipe").hidden = hideWipe;
    $$(".seg button").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.mode === viewer.mode)));
    if (viewer.points) drawPoints();
    renderLayerList();
    $("#board-note").textContent = viewer.points ? `${viewer.anchorCount} anchor points` : "";
    const download = $("#dl-svg");
    if (download.href.startsWith("blob:")) URL.revokeObjectURL(download.href);
    download.href = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
    download.download = `${viewer.example.id}.svg`;
    $("#open-studio").href = viewer.example.level === "upload" ? "studio.html" : `studio.html?example=${encodeURIComponent(viewer.example.id)}`;
  }

  // An uploaded result goes to the studio through IndexedDB (the record the studio restores on load).
  async function openUploadInStudio(example) {
    try {
      const input = await (await fetch(example.input)).blob();
      await new Promise((resolve, reject) => {
        const open = indexedDB.open("unflatten-studio", 1);
        open.onupgradeneeded = () => open.result.createObjectStore("ws");
        open.onerror = () => reject(open.error);
        open.onsuccess = () => {
          const tx = open.result.transaction("ws", "readwrite");
          tx.objectStore("ws").put({ name: `${example.title}.png`, input, originalInput: input, svg: example.ours_svg, original: example.ours_svg,
            result: example.meta, view: "svg", bg: "checker", mode: "auto", savedAt: Date.now() }, "current");
          tx.oncomplete = resolve;
          tx.onerror = () => reject(tx.error);
        };
      });
    } catch (e) { /* the studio still opens, empty */ }
    location.href = "studio.html";
  }

  const EYE_ON = `<svg viewBox="0 0 16 16"><path d="M1 8s2.5-5 7-5 7 5 7 5-2.5 5-7 5-7-5-7-5z"/><circle cx="8" cy="8" r="2"/></svg>`;
  const EYE_OFF = `<svg viewBox="0 0 16 16"><path d="M2 2l12 12M1 8s2.5-5 7-5c1.4 0 2.6.5 3.6 1.1M15 8s-2.5 5-7 5c-1.4 0-2.6-.5-3.6-1.1"/></svg>`;

  // The layer list, front layer first. Repeated names are numbered from the back ("Leaf 1" is the backmost).
  function renderLayerList() {
    const ol = $("#layer-list");
    ol.innerHTML = "";
    const layerEls = drawables(viewer.svg), seen = {}, total = {};
    layerEls.forEach(el => { const name = describe(el).name; total[name] = (total[name] || 0) + 1; });
    layerEls.slice().reverse().forEach(el => {
      const description = describe(el), li = document.createElement("li");
      if (total[description.name] > 1) {
        seen[description.name] = (seen[description.name] || 0) + 1;
        description.name = `${description.name} ${total[description.name] - seen[description.name] + 1}`;
      }
      li.innerHTML = `<button type="button" class="eye" aria-pressed="true" aria-label="Hide ${description.name}">${EYE_ON}</button>
        <span class="swatch" style="background:${fillOf(el, viewer.svg)}"></span><span class="lname">${description.name}<span class="lkind">${description.kind}</span></span>`;
      const eye = $(".eye", li);
      eye.addEventListener("click", () => {
        const on = eye.getAttribute("aria-pressed") !== "true";
        eye.setAttribute("aria-pressed", String(on));
        eye.setAttribute("aria-label", `${on ? "Hide" : "Show"} ${description.name}`);
        el.style.display = on ? "" : "none";
        li.classList.toggle("off", !on);
        eye.innerHTML = on ? EYE_ON : EYE_OFF;
      });
      li.addEventListener("mouseenter", () => el.classList.add("hl"));
      li.addEventListener("mouseleave", () => el.classList.remove("hl"));
      ol.appendChild(li);
    });
  }

  // Overlay every anchor point (squares, circles for centres) and curve handle on the artboard SVG.
  function drawPoints() {
    const viewBox = viewer.svg.viewBox.baseVal, r = 2.1 * (viewBox && viewBox.width ? viewBox.width : 256) / 256;
    const overlay = svgElement("g", { class: "pts" });
    viewer.anchorCount = 0;
    $$("path,polygon,polyline,circle,ellipse,rect", viewer.svg).forEach(shape => {
      if (shape.closest('[data-role="stage"]') || shape.closest(".pts") || shape.closest("defs")) return;
      const group = svgElement("g", shape.getAttribute("transform") ? { transform: shape.getAttribute("transform") } : {});
      anchorsOf(shape).forEach(p => {
        if (!isFinite(p.x) || !isFinite(p.y)) return;
        if (p.handle) {
          group.appendChild(svgElement("line", { x1: p.to.x, y1: p.to.y, x2: p.x, y2: p.y }));
          group.appendChild(svgElement("circle", { cx: p.x, cy: p.y, r: r * .6, class: "handle" }));
        } else if (p.center) {
          group.appendChild(svgElement("circle", { cx: p.x, cy: p.y, r, class: "anchor" }));
          viewer.anchorCount++;
        } else {
          group.appendChild(svgElement("rect", { x: p.x - r, y: p.y - r, width: 2 * r, height: 2 * r, class: "anchor" }));
          viewer.anchorCount++;
        }
      });
      overlay.appendChild(group);
    });
    viewer.svg.appendChild(overlay);
  }

  function stopBuild() {
    viewer.timers.forEach(clearTimeout);
    viewer.timers = [];
    $("#t-build").textContent = "Replay";
  }

  // Replay: hide every layer, then bring them back one at a time, each outline drawn before it fills.
  // Clicking again while it runs stops it.
  function replayBuild() {
    if (viewer.mode !== "ours") { viewer.mode = "ours"; render(); }
    if (viewer.timers.length) { stopBuild(); render(); return; }
    const layerEls = drawables(viewer.svg);
    if (!layerEls.length) return;
    $("#t-build").textContent = "Stop";
    layerEls.forEach(el => el.style.opacity = 0);
    const step = reduceMotion ? 300 : Math.max(360, Math.min(850, 5000 / layerEls.length));
    layerEls.forEach((el, i) => viewer.timers.push(setTimeout(() => {
      const description = describe(el);
      $("#board-note").textContent = `Layer ${i + 1} of ${layerEls.length}: ${description.name.toLowerCase()}`;
      el.style.opacity = 1;
      if (!reduceMotion) shapesIn(el).forEach(shape => {
        let length = 0;
        try { length = shape.getTotalLength(); } catch (e) { length = 0; }
        if (!length) return;
        shape.animate([{ strokeDasharray: length, strokeDashoffset: length, stroke: "var(--accent)", strokeWidth: 2, fillOpacity: 0 },
          { strokeDasharray: length, strokeDashoffset: 0, stroke: "var(--accent)", strokeWidth: 2, fillOpacity: 0, offset: .6 },
          { strokeDasharray: length, strokeDashoffset: 0, stroke: "var(--accent)", strokeWidth: 0, fillOpacity: 1 }], { duration: step * .95, easing: "ease-out" });
      });
      if (i === layerEls.length - 1) viewer.timers.push(setTimeout(() => { viewer.timers = []; $("#t-build").textContent = "Replay"; }, step));
    }, 200 + i * step)));
  }

  function copyToClipboard(button, text) {
    navigator.clipboard.writeText(text).then(() => {
      const label = button.textContent;
      button.textContent = "Copied";
      setTimeout(() => button.textContent = label, 1400);
    }, () => { button.textContent = "Select and copy"; });
  }

  function wireControls() {
    $$(".filters button").forEach(button => button.addEventListener("click", () => {
      $$(".filters button").forEach(other => other.setAttribute("aria-pressed", String(other === button)));
      renderThumbs(button.dataset.level);
    }));
    $$(".seg button").forEach(button => button.addEventListener("click", () => { viewer.mode = button.dataset.mode; render(); }));
    $("#t-build").addEventListener("click", replayBuild);
    $("#wipe").addEventListener("input", e => artboard.style.setProperty("--wipe", `${e.target.value}%`));
    $("#copy-svg").addEventListener("click", e => copyToClipboard(e.currentTarget, viewer.example.ours_svg));
    $("#open-studio").addEventListener("click", e => {
      if (viewer.example.level !== "upload") return;
      e.preventDefault();
      openUploadInStudio(viewer.example);
    });
    // code tabs, with arrow-key navigation between them
    const tabs = $$('.tabs [role="tab"]');
    const showTab = tab => tabs.forEach(other => {
      const on = other === tab;
      other.setAttribute("aria-selected", String(on));
      other.tabIndex = on ? 0 : -1;
      $("#" + other.getAttribute("aria-controls")).hidden = !on;
    });
    tabs.forEach((tab, i) => {
      tab.addEventListener("click", () => showTab(tab));
      tab.addEventListener("keydown", e => {
        const direction = e.key === "ArrowRight" ? 1 : e.key === "ArrowLeft" ? -1 : 0;
        if (direction) {
          const next = tabs[(i + direction + tabs.length) % tabs.length];
          showTab(next);
          next.focus();
        }
      });
    });
    $$(".panel pre").forEach(pre => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "btn btn-dark btn-sm copy";
      button.textContent = "Copy";
      button.addEventListener("click", () => copyToClipboard(button, pre.textContent));
      pre.parentNode.insertBefore(button, pre);
    });
    // header line on scroll, and a gentle reveal of the sections
    const nav = $(".nav");
    const onScroll = () => nav.classList.toggle("scrolled", scrollY > 8);
    onScroll();
    addEventListener("scroll", onScroll, { passive: true });
    if ("IntersectionObserver" in window && !reduceMotion) {
      const revealObserver = new IntersectionObserver(entries => entries.forEach(entry => {
        if (entry.isIntersecting) { entry.target.classList.add("in"); revealObserver.unobserve(entry.target); }
      }), { threshold: .12 });
      $$(".works, .sec, .card").forEach(el => { el.classList.add("reveal"); revealObserver.observe(el); });
    }
  }

  // ---------- converter (needs website/serve.py or the hosted API) ----------
  // API_BASE comes from config.js: empty means the same server as the page, otherwise a hosted converter.
  const API_BASE = String(window.UNFLATTEN_API || "").replace(/\/+$/, "");
  const api = path => API_BASE ? `${API_BASE}/api/${path}` : `api/${path}`;

  async function setUpConverter() {
    const drop = $("#drop"), input = $("#file");
    // Everything about an upload is shown inside the drop box: idle, busy (progress and the SVG so far), done, error.
    function setState(state, title, sub, hint = "") {
      drop.dataset.state = state;
      $("#drop-title").textContent = title;
      $("#drop-sub").textContent = sub;
      $("#drop-hint").textContent = hint;
      if (state !== "busy") { $("#drop-bar").style.width = "0"; }
    }
    const setProgressText = text => { $("#drop-sub").textContent = text; };
    const client = window.UnflattenJobs.create({ base: API_BASE });
    const online = Boolean((API_BASE || location.protocol.startsWith("http")) && await client.health());
    if (!online) {
      drop.classList.add("disabled");
      input.disabled = true;
      $("#offline").hidden = false;
      $("#modes").classList.add("off");
      $("#drop-title").textContent = "Runs on your machine";
      $("#drop-sub").textContent = "Start the local converter to upload.";
      return;
    }

    // Big photos are scaled down in the browser first: the converter works at about 1000 px anyway, and hosted
    // servers refuse uploads over 4.5 MB before the converter even sees them.
    async function shrink(file, side = 1600) {
      if (file.size <= 1.5 * 1024 * 1024) return file;
      try {
        const bitmap = await createImageBitmap(file);
        const scale = Math.min(1, side / Math.max(bitmap.width, bitmap.height));
        const canvas = document.createElement("canvas");
        canvas.width = Math.round(bitmap.width * scale);
        canvas.height = Math.round(bitmap.height * scale);
        canvas.getContext("2d").drawImage(bitmap, 0, 0, canvas.width, canvas.height);
        // formats that can be transparent stay PNG (a JPEG would lose the transparency, and with it white icons)
        const type = file.type === "image/jpeg" || file.type === "image/bmp" ? "image/jpeg" : "image/png";
        let blob = await new Promise(resolve => canvas.toBlob(resolve, type, 0.92));
        if (blob && blob.size > 4 * 1024 * 1024) blob = await new Promise(resolve => canvas.toBlob(resolve, "image/jpeg", 0.9));
        return blob && blob.size < file.size ? blob : file;
      } catch (e) { return file; }
    }

    // Shows one update from the job client: the converter's real status line, elapsed time, the SVG so far.
    // The bar only fills when the converter reports "layer i of n"; otherwise it is an indeterminate stripe.
    function progressView() {
      const live = $("#drop-live"), liveImage = $("img", live), bar = $("#drop-bar"), track = bar.parentElement;
      let previewUrl = null, lastPreview = null, elapsed = 0, base = Date.now(), text = "Uploading";
      const show = () => setProgressText(`${text} · ${Math.round(elapsed + (Date.now() - base) / 1000)} s`);
      const ticker = setInterval(show, 1000);
      track.classList.add("indeterminate");
      const PHASE_TEXT = { uploading: "Uploading", queued: "Waiting in the queue", reconnecting: "Reconnecting", offline: "You are offline. Waiting for the connection", resubmitting: "Sending the image again" };
      return {
        update(u) {
          if (u.phase === "processing") {
            text = u.stage || "Working";
            if (typeof u.elapsed === "number") { elapsed = u.elapsed; base = Date.now(); }
          } else if (PHASE_TEXT[u.phase]) {
            text = u.note && u.phase !== "uploading" ? u.note : PHASE_TEXT[u.phase];
            if (u.phase === "queued" && u.position > 0) text = `Waiting in the queue (${u.position} ahead)`;
          }
          const layers = /layer (\d+) of (\d+)/.exec(u.stage || "");
          track.classList.toggle("indeterminate", !layers);
          bar.style.width = layers ? `${Math.round(100 * layers[1] / layers[2])}%` : "";
          if (u.preview && u.preview !== lastPreview) {
            lastPreview = u.preview;
            if (previewUrl) URL.revokeObjectURL(previewUrl);
            previewUrl = URL.createObjectURL(new Blob([u.preview], { type: "image/svg+xml" }));
            liveImage.src = previewUrl;
          }
          show();
        },
        done() { clearInterval(ticker); track.classList.remove("indeterminate"); if (previewUrl) URL.revokeObjectURL(previewUrl); },
      };
    }

    function addResult(name, inputUrl, result) {
      const id = `upload_${Date.now()}`;
      CASES.unshift({ id, title: name.replace(/\.[^.]+$/, "").slice(0, 28), level: "upload", kind: result.kind, input: inputUrl, ours_svg: result.svg,
        meta: { kind: result.kind, layers: result.layers, shapes: result.shapes, colours: result.colours, sec: result.sec } });
      $$(".filters button").forEach(button => button.setAttribute("aria-pressed", String(button.dataset.level === "all")));
      renderThumbs();
      select(id);
    }

    const again = "Drop another image here or click to choose one.";
    // Runs one conversion (new, or resumed after a reload) and shows it in the drop box.
    async function runConversion(name, blob, start) {
      const live = $("#drop-live"), preview = URL.createObjectURL(blob);
      $("img", live).src = preview;  // the upload itself, until the first partial SVG arrives
      live.hidden = false;
      const durable = Boolean((await client.health() || {}).jobs);
      setState("busy", `Converting ${name}`, "Uploading", "Icons take a few seconds, detailed images and photos up to four minutes." +
        (durable ? " You can leave or reload this page; the job keeps running." : " Keep this page open until it finishes. If it reloads, the conversion starts again from your image."));
      drop.classList.add("busy");
      input.disabled = true;
      const view = progressView(), cancelButton = $("#drop-cancel");
      cancelButton.hidden = false;
      cancelButton.onclick = e => { e.preventDefault(); e.stopPropagation(); cancelButton.textContent = "Cancelling"; client.cancel(); };
      let ok = false;
      try {
        const result = await start(update => view.update(update));
        if (!result) { setState("idle", "Drop an image or choose one", "PNG, JPG or WebP. Big photos are scaled down first."); return; }
        addResult(name, preview, result);
        ok = true;
        setState("done", `${KIND_NAME[result.kind] || "Done"}: ${result.layers} layer${result.layers === 1 ? "" : "s"}, ${result.shapes} shape${result.shapes === 1 ? "" : "s"} in ${result.sec} s`,
          `${name} is ready below.`, again);
        $("#examples").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
      } catch (e) {
        if (e instanceof window.UnflattenJobs.Cancelled) setState("idle", "Conversion cancelled", "Drop an image here or click to choose one.");
        else setState("error", `Could not convert ${name}`, e.message, again);
      } finally {
        view.done();
        cancelButton.hidden = true;
        cancelButton.textContent = "Cancel";
        drop.classList.remove("busy");
        input.disabled = false;
        input.value = "";
        live.hidden = true;
        $("img", live).removeAttribute("src");
        if (!ok) URL.revokeObjectURL(preview);
      }
    }

    async function convertFile(file) {
      if (!file || !file.type.startsWith("image/")) { setState("error", "That file is not an image", "Choose a PNG, JPG or WebP.", again); return; }
      if (file.size > 25 * 1024 * 1024) { setState("error", "That image is too big", "It is over 25 MB. Choose a smaller one.", again); return; }
      const mode = (document.querySelector('input[name="mode"]:checked') || {}).value || "auto";
      const body = await shrink(file);
      await runConversion(file.name, body, onUpdate => client.convert({ blob: body, name: file.name, mode }, onUpdate));
    }

    // A conversion that was still running when the page was closed or reloaded continues here.
    const saved = await client.saved();
    if (saved && (saved.jobId || saved.pending) && !saved.result) runConversion(saved.name, saved.blob, onUpdate => client.resume(onUpdate));

    input.addEventListener("change", () => convertFile(input.files[0]));
    ["dragenter", "dragover"].forEach(type => drop.addEventListener(type, e => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach(type => drop.addEventListener(type, e => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", e => convertFile(e.dataTransfer.files[0]));
  }

  renderThumbs();
  wireControls();
  if (CASES.length) select((CASES.find(example => example.id === "emoji_1f3c4-1f3fd") || CASES[0]).id);
  setUpConverter();
  playHero();
})();
