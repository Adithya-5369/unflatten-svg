// SVG helpers shared by the studio and the gallery: sanitizing untrusted SVG, optimizing for export,
// rasterizing to PNG and a small ZIP writer (stored, no compression) for per-layer downloads.
(function () {
  "use strict";
  const SVG_NS = "http://www.w3.org/2000/svg";

  // Elements and attributes an SVG may keep. Everything else (script, foreignObject, event handlers,
  // external references) is removed, so an opened file cannot run code or load anything.
  const ELEMENTS = new Set(["svg", "g", "defs", "path", "rect", "circle", "ellipse", "line", "polyline", "polygon",
    "text", "tspan", "lineargradient", "radialgradient", "stop", "clippath", "mask", "use", "symbol", "title", "desc",
    "pattern", "filter", "fegaussianblur", "feoffset", "feblend", "fecolormatrix", "fecomposite", "feflood", "femerge",
    "femergenode", "femorphology", "image", "metadata"]);
  const ATTR_OK = /^(id|class|d|x|y|x1|y1|x2|y2|cx|cy|r|rx|ry|fx|fy|width|height|points|viewbox|preserveaspectratio|transform|fill|fill-opacity|fill-rule|stroke|stroke-width|stroke-opacity|stroke-linecap|stroke-linejoin|stroke-miterlimit|stroke-dasharray|stroke-dashoffset|opacity|offset|stop-color|stop-opacity|gradientunits|gradienttransform|spreadmethod|clip-path|clippathunits|clip-rule|mask|maskunits|maskcontentunits|patternunits|patterncontentunits|patterntransform|font-family|font-size|font-weight|font-style|text-anchor|dominant-baseline|letter-spacing|dx|dy|display|visibility|style|xmlns|xmlns:xlink|version|filterunits|primitiveunits|stddeviation|in|in2|result|mode|values|type|operator|radius|flood-color|flood-opacity|href|xlink:href|data-[a-z0-9_-]+)$/;

  // Attribute values (presentation attributes and style) are read as CSS, so a regex on url( alone is not enough:
  // CSS escapes ("u\72l(") and comments hide it, and image-set() and similar load files without url(.
  // Any escape, comment or resource function makes the value unsafe; url() may only point inside the document.
  function unsafeValue(value) {
    if (/[\\]|\/\*|javascript:|expression\s*\(|@import|behavior\s*:|-moz-binding/i.test(value)) return true;
    if (/(?:^|[^a-z-])(?:-webkit-)?(?:image-set|image|cross-fade|src|element)\s*\(/i.test(value)) return true;
    for (const m of value.matchAll(/url\s*\(\s*(['"]?)\s*([^)'"]*)/gi)) if (!m[2].startsWith("#")) return true;
    return false;
  }

  function sanitize(text) {
    const doc = new DOMParser().parseFromString(text, "image/svg+xml");
    const root = doc.documentElement;
    if (!root || root.nodeName.toLowerCase() !== "svg" || doc.querySelector("parsererror")) throw new Error("This file is not a valid SVG.");
    const walk = el => {
      for (const child of Array.from(el.children)) {
        if (!ELEMENTS.has(child.nodeName.toLowerCase())) { child.remove(); continue; }
        walk(child);
      }
      for (const attr of Array.from(el.attributes)) {
        const name = attr.name.toLowerCase(), value = attr.value;
        if (!ATTR_OK.test(name)) { el.removeAttribute(attr.name); continue; }
        if ((name === "href" || name === "xlink:href")) {
          // internal references and embedded raster images only
          if (!(value.startsWith("#") || (el.nodeName.toLowerCase() === "image" && /^data:image\/(png|jpe?g|webp|gif);base64,/i.test(value)))) el.removeAttribute(attr.name);
        } else if (unsafeValue(value)) {
          el.removeAttribute(attr.name);
        }
      }
    };
    walk(root);
    if (!root.getAttribute("viewBox")) {
      const w = parseFloat(root.getAttribute("width")) || 512, h = parseFloat(root.getAttribute("height")) || 512;
      root.setAttribute("viewBox", `0 0 ${w} ${h}`);
    }
    return root;
  }

  // Ids inside an SVG shown on the page are prefixed, so they never clash with the page's own ids
  // (an SVG may well contain id="canvas"). serialize() takes the prefix off again.
  const PFX = "ufs-";
  function scopeIds(root) {
    const ids = new Set();
    root.querySelectorAll("[id]").forEach(el => { ids.add(el.id); el.id = PFX + el.id; });
    if (!ids.size) return root;
    root.querySelectorAll("*").forEach(el => {
      for (const attr of Array.from(el.attributes)) {
        if (attr.name === "id" || !attr.value.includes("#")) continue;
        const v = attr.value.replace(/url\(\s*(['"]?)#([^)'"]+)\1\s*\)/g, (m, q, id) => ids.has(id) ? `url(#${PFX}${id})` : m)
          .replace(/^#(.+)$/, (m, id) => /href$/.test(attr.name) && ids.has(id) ? `#${PFX}${id}` : m);
        if (v !== attr.value) el.setAttribute(attr.name, v);
      }
    });
    return root;
  }

  function size(svg) {
    const vb = (svg.getAttribute("viewBox") || "0 0 512 512").trim().split(/[\s,]+/).map(Number);
    return { x: vb[0] || 0, y: vb[1] || 0, w: vb[2] || 512, h: vb[3] || 512 };
  }

  function serialize(svg) {
    const copy = svg.cloneNode(true);
    copy.setAttribute("xmlns", SVG_NS);
    copy.querySelectorAll("[data-studio]").forEach(el => el.remove());  // studio overlays never leave the page
    [copy, ...copy.querySelectorAll("*")].forEach(el => {
      el.classList.remove("dim", "vec");
      if (el.getAttribute("class") === "") el.removeAttribute("class");
    });
    return new XMLSerializer().serializeToString(copy).replace(/(id="|url\(#|href="#)ufs-/g, "$1");
  }

  // Smaller file for use on the web: rounds numbers to 1 decimal, drops hidden elements, data-* attributes,
  // ids nothing refers to, empty groups and whitespace. The layered structure (groups, order) stays.
  function optimize(svg) {
    const copy = new DOMParser().parseFromString(serialize(svg), "image/svg+xml").documentElement;
    copy.querySelectorAll('[display="none"], [visibility="hidden"]').forEach(el => el.remove());
    const text = new XMLSerializer().serializeToString(copy);
    const used = new Set(Array.from(text.matchAll(/(?:url\(#|href="#)([^)"]+)/g), m => m[1]));
    copy.querySelectorAll("*").forEach(el => {
      for (const attr of Array.from(el.attributes)) {
        if (attr.name.startsWith("data-")) el.removeAttribute(attr.name);
        else if (attr.name === "id" && !used.has(attr.value)) el.removeAttribute("id");
        else if (/^(d|points|transform|x|y|width|height|cx|cy|r|rx|ry|x1|x2|y1|y2|stroke-width)$/.test(attr.name)) {
          el.setAttribute(attr.name, attr.value.replace(/-?\d+\.\d{2,}/g, n => String(Math.round(parseFloat(n) * 10) / 10)));
        }
      }
    });
    let removed = true;
    while (removed) {
      removed = false;
      copy.querySelectorAll("g").forEach(g => { if (!g.children.length) { g.remove(); removed = true; } });
    }
    return new XMLSerializer().serializeToString(copy).replace(/>\s+</g, "><");
  }

  // One element as its own SVG file: same canvas, the gradients it uses, the transforms of its parents.
  function single(svg, el) {
    const box = size(svg);
    const out = document.createElementNS(SVG_NS, "svg");
    out.setAttribute("xmlns", SVG_NS);
    out.setAttribute("viewBox", `${box.x} ${box.y} ${box.w} ${box.h}`);
    out.setAttribute("width", box.w);
    out.setAttribute("height", box.h);
    const defs = svg.querySelector("defs");
    if (defs) out.appendChild(defs.cloneNode(true));
    let node = el.cloneNode(true);
    node.removeAttribute("display");
    for (let parent = el.parentElement; parent && parent !== svg; parent = parent.parentElement) {
      const wrap = document.createElementNS(SVG_NS, "g");
      if (parent.getAttribute("transform")) wrap.setAttribute("transform", parent.getAttribute("transform"));
      if (parent.getAttribute("opacity")) wrap.setAttribute("opacity", parent.getAttribute("opacity"));
      wrap.appendChild(node);
      node = wrap;
    }
    out.appendChild(node);
    return serialize(out);
  }

  async function toPng(svgText, width, height, scale = 1, background = null) {
    const url = URL.createObjectURL(new Blob([svgText], { type: "image/svg+xml" }));
    try {
      const img = new Image();
      img.decoding = "async";
      await new Promise((resolve, reject) => { img.onload = resolve; img.onerror = () => reject(new Error("Could not draw this SVG.")); img.src = url; });
      const canvas = document.createElement("canvas");
      canvas.width = Math.max(1, Math.round(width * scale));
      canvas.height = Math.max(1, Math.round(height * scale));
      const ctx = canvas.getContext("2d");
      if (background) { ctx.fillStyle = background; ctx.fillRect(0, 0, canvas.width, canvas.height); }
      ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
      return await new Promise(resolve => canvas.toBlob(resolve, "image/png"));
    } finally { URL.revokeObjectURL(url); }
  }

  // ---- ZIP (stored entries) ----
  const CRC = (() => {
    const table = new Uint32Array(256);
    for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; table[n] = c >>> 0; }
    return bytes => { let c = 0xffffffff; for (let i = 0; i < bytes.length; i++) c = table[(c ^ bytes[i]) & 0xff] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
  })();

  function zip(files) {  // files: [{name, text}]
    const enc = new TextEncoder(), parts = [], central = [];
    let offset = 0;
    for (const file of files) {
      const name = enc.encode(file.name), data = enc.encode(file.text), crc = CRC(data);
      const local = new DataView(new ArrayBuffer(30));
      local.setUint32(0, 0x04034b50, true); local.setUint16(4, 20, true); local.setUint16(6, 0x0800, true);
      local.setUint32(14, crc, true); local.setUint32(18, data.length, true); local.setUint32(22, data.length, true);
      local.setUint16(26, name.length, true);
      parts.push(local, name, data);
      const entry = new DataView(new ArrayBuffer(46));
      entry.setUint32(0, 0x02014b50, true); entry.setUint16(4, 20, true); entry.setUint16(6, 20, true); entry.setUint16(8, 0x0800, true);
      entry.setUint32(16, crc, true); entry.setUint32(20, data.length, true); entry.setUint32(24, data.length, true);
      entry.setUint16(28, name.length, true); entry.setUint32(42, offset, true);
      central.push(entry, name);
      offset += 30 + name.length + data.length;
    }
    const centralSize = central.reduce((n, p) => n + p.byteLength, 0);
    const end = new DataView(new ArrayBuffer(22));
    end.setUint32(0, 0x06054b50, true); end.setUint16(8, files.length, true); end.setUint16(10, files.length, true);
    end.setUint32(12, centralSize, true); end.setUint32(16, offset, true);
    return new Blob([...parts, ...central, end], { type: "application/zip" });
  }

  function download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = name;
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  }

  window.SvgTools = { SVG_NS, sanitize, scopeIds, size, serialize, optimize, single, toPng, zip, download };
})();
