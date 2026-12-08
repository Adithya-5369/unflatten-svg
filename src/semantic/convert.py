"""
Image -> editable SVG, the product entry point (used by website/serve.py and the command line).

    python -m src.semantic.convert input.png output.svg [--mode auto|mono|lineart|layered] [--json stats.json]

What it does, in order:
  1. transparency is kept: a transparent page gives an SVG with no background shape;
  2. an object on a plain page is cropped first (the working resolution goes to the object), and put back afterwards;
  3. the image type is recognised and routed:
       mono     one colour on a plain page (glyph icons, silhouettes, logos in one ink) -> ONE path, one layer
       lineart  one ink, many separate strokes (seals, sketches, engravings)          -> outline groups (rings, text, parts)
       layered  flat colour artwork: icons, emoji, badges, illustrations              -> DesignerPro layers (amodal, grouped)
  4. the result reports what was found: kind, layers, shapes, colours, time.
"""
from __future__ import annotations
import io, re, threading, time, warnings
from typing import Dict, Optional

import numpy as np

TEST_SIDE, LINE_SIDE, WORK_SIDE = 256, 1024, 512
PAINT_SIDE = 1024                    # a cleaned picture is redrawn at least this large (smooth edges)
PREP_SIDE = 1600                     # dirty-input check works on at most this size (mean shift is slow on huge files)
FLAT_SIDE = 1024                     # flat artwork (few inks) works finer: small text keeps its holes
MONO_MAX_PIECES = 25                       # two-tone with fewer separate pieces: a glyph / silhouette, one layer
_lock = threading.Lock()
_gen = None


def _generator():
    global _gen
    if _gen is None:
        from .designer_pro import DesignerPro
        _gen = DesignerPro(halo=True)      # real-world rasters: merge blur / JPEG halo bands along edges
    return _gen


POSTER_SIDE = 320
_poster = None


def _poster_generator():
    """photos and very busy images: a smaller palette and larger minimum piece redraw them as a clean poster with a
    few hundred shapes, in under a minute instead of several (used by the hosted converter, which has a time limit)"""
    global _poster
    if _poster is None:
        from .designer_pro import DesignerPro
        _poster = DesignerPro(halo=True, kmax=12, min_piece=40)
    return _poster


# ------------------------------------------------------------------ input preparation
def content_box(im, tol=24, max_share=0.6):
    """an object on a plain page: the padded box around it and the page colour (else None, None)"""
    import cv2
    a = np.asarray(im).astype(np.int16)
    H, W = a.shape[:2]
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    bg = np.median(border, 0)
    if np.mean(np.abs(border - bg).max(1) < tol) < 0.9:
        return None, None
    fg = cv2.morphologyEx((np.abs(a - bg).max(2) > tol).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(fg)
    if len(xs) < 20:
        return None, None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = int(max(8, 0.06 * max(x1 - x0, y1 - y0)))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    if (x1 - x0) * (y1 - y0) > max_share * W * H:
        return None, None
    return (int(x0), int(y0), int(x1), int(y1)), bg


def _resize(im, side, max_up):
    from PIL import Image
    s = min(side / max(im.size), max_up)
    size = (max(8, round(im.width * s)), max(8, round(im.height * s)))
    return np.array(im.resize(size, Image.BICUBIC if s > 1 else Image.LANCZOS))


def prepare_colour(im, jpeg=False):
    """lossy files: edge-preserving denoise at native size (JPEG ringing); then long side -> WORK_SIDE (small images are
    enlarged so thin text and small shapes have room)"""
    import cv2
    from PIL import Image
    rgb = np.array(im)
    if jpeg:
        rgb = cv2.bilateralFilter(rgb, 7, 30, 5)
    return _resize(Image.fromarray(rgb), WORK_SIDE, 4.0)


# ------------------------------------------------------------------ recognition
def _two_tone(rgb):
    """(paper, ink) when the image is one ink on a plain page; the paper is the colour of the image border (a shape
    that fills most of the canvas is still the ink, not the page)"""
    from .lineart import detect_lineart
    t = detect_lineart(rgb, min_components=1)
    if t is None:
        return None
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(float)
    b = np.median(border, 0)
    paper, ink = t
    # a third tone (shades of the ink colour, a second grey) is not anti-aliasing: pixels far from both colours may
    # only sit on the thin edge between them, never fill areas of their own
    import cv2
    from skimage.color import rgb2lab
    lab = rgb2lab(rgb)
    to_lab = lambda c: rgb2lab(np.asarray(c, float).reshape(1, 1, 3) / 255.0)[0, 0]
    dp, di = np.linalg.norm(lab - to_lab(paper), axis=2), np.linalg.norm(lab - to_lab(ink), axis=2)
    far = np.minimum(dp, di) > 12
    inkm = (di < dp).astype(np.uint8)
    edge = cv2.morphologyEx(inkm, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge = cv2.dilate(edge, np.ones((3, 3), np.uint8)).astype(bool)
    if (far & ~edge).mean() > 0.01:
        return None
    if np.linalg.norm(ink - b) < np.linalg.norm(paper - b):
        paper, ink = ink, paper
    return paper, ink


def classify(rgb_small) -> Dict:
    """kind of image + a rough colour count (cheap: runs on a 256 px copy)"""
    import cv2
    tones = _two_tone(rgb_small)
    if tones is not None:
        from .lineart import _ink_cov
        ink = _ink_cov(rgb_small, tones[0], tones[1]) > 0.5
        n = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[0] - 1
        return {"kind": "mono" if n < MONO_MAX_PIECES else "lineart", "colours": 1, "pieces": int(n), "tones": tones}
    q = (rgb_small // 16).reshape(-1, 3).astype(np.int32)
    _, cnt = np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2], return_counts=True)
    cnt = np.sort(cnt)[::-1]
    ncol = int(np.searchsorted(np.cumsum(cnt) / cnt.sum(), 0.97) + 1)
    return {"kind": "layered", "colours": ncol, "style": "flat" if ncol <= 40 else "detailed"}


# ------------------------------------------------------------------ routes
def _hex(c):
    v = [int(round(float(x))) for x in c]
    if min(v) >= 248:                                 # pure white / black inks read a shade off from their edges
        v = [255, 255, 255]
    elif max(v) <= 7:
        v = [0, 0, 0]
    return "#%02x%02x%02x" % tuple(v)


def mono_svg(rgb, tones) -> str:
    """one ink on a plain page -> one path (or one primitive when the whole shape is a circle / rectangle / polygon)"""
    import cv2
    from .lineart import _ink_cov
    from .progressive import fitted_path_d
    H, W = rgb.shape[:2]
    paper, ink = tones
    cov = _ink_cov(rgb, paper, ink)
    mask = cov > 0.5
    tag = None
    if cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] == 2:
        try:
            from .shape_synth import fit_exact
            fx = fit_exact(mask, rgb=rgb, vis=mask, whole=True)
            if fx and "residual" not in fx:
                from .shape_synth import paint
                tag = paint(f'{fx["tag"]} id="shape" data-shape="{fx["kind"]}"', _hex(ink)) + "/>"
        except Exception:
            tag = None
    if tag is None:
        d = fitted_path_d(mask, cov, max(0.6, 0.0013 * max(H, W)))
        tag = f'<path id="shape" data-shape="path" d="{d}" fill-rule="evenodd" fill="{_hex(ink)}"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
            f'  <g id="background" data-role="stage"><rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(paper)}"/></g>\n'
            f'  {tag}\n</svg>')


# ------------------------------------------------------------------ output post-processing
def place_on_page(svg, box, bg, W, H):
    """the cropped object's SVG back on a page of the original size (one group, moved and scaled)"""
    from lxml import etree
    ns = "http://www.w3.org/2000/svg"
    root = etree.fromstring(svg.encode("utf-8"))
    vb = [float(v) for v in root.get("viewBox").split()]
    s = (box[2] - box[0]) / vb[2]
    page = etree.Element(f"{{{ns}}}svg", nsmap={None: ns})
    page.set("viewBox", f"0 0 {W} {H}"); page.set("width", str(W)); page.set("height", str(H))
    st = etree.SubElement(page, f"{{{ns}}}g", id="page"); st.set("data-role", "stage")
    r = etree.SubElement(st, f"{{{ns}}}rect", x="0", y="0", width=str(W), height=str(H)); r.set("fill", _hex(bg))
    g = etree.SubElement(page, f"{{{ns}}}g", id="artwork_placed")
    g.set("transform", f"translate({box[0]} {box[1]}) scale({s:.5f})")
    for ch in list(root):
        g.append(ch)
    return etree.tostring(page, encoding="unicode")


MATTES = ((255, 255, 255), (0, 0, 0), (255, 0, 255), (0, 255, 0), (0, 128, 255))


def _matte(rgba) -> tuple:
    """the colour a transparent picture is laid on before it is read: white, unless the artwork itself is white (a
    white icon on white would vanish) -- then the matte colour its outer rim uses least. The page is dropped again at
    the end (drop_page), so the SVG stays transparent."""
    import cv2
    a = np.asarray(rgba)
    clear = (a[..., 3] < 128).astype(np.uint8)
    # only the artwork's outer rim matters: white inside a coloured shape (teeth, eyes) stays visible on white
    rim = (cv2.dilate(clear, np.ones((5, 5), np.uint8)) > 0) & (a[..., 3] >= 128)
    ink = a[rim][:, :3].astype(np.int32)
    if len(ink) == 0:
        return MATTES[0]
    if len(ink) > 200000:
        ink = ink[:: len(ink) // 200000 + 1]
    near = [float((np.abs(ink - np.array(m)).sum(1) < 90).mean()) for m in MATTES]
    if near[0] < 0.1:
        return MATTES[0]
    # white is out: take the matte the whole artwork uses least (black on a white icon's visor or mouth would merge
    # with a black matte and be dropped with the page), then the rim as tie-break
    body = a[a[..., 3] >= 128][:, :3].astype(np.int32)
    if len(body) > 200000:
        body = body[:: len(body) // 200000 + 1]
    used = [float((np.abs(body - np.array(m)).sum(1) < 90).mean()) for m in MATTES]
    return MATTES[min(range(1, len(MATTES)), key=lambda i: (round(used[i], 3), near[i]))]


def drop_page(svg, matte=(255, 255, 255)) -> str:
    """transparent input: remove the background shapes (data-role="stage" groups that are only a rectangle). A
    non-white matte is a colour the artwork does not use, so any shape painted in it is page too (edge fringes)."""
    from lxml import etree
    root = etree.fromstring(svg.encode("utf-8"))
    if tuple(matte) != (255, 255, 255):
        full = "#%02x%02x%02x" % tuple(matte)
        names = {full, _hex(matte)}
        if all(full[i] == full[i + 1] for i in (1, 3, 5)):
            names.add("#" + full[1::2])                  # short form (#f0f)
        # they trim the shapes drawn before them (an amodal shape's overflow): in a transparent SVG that trim becomes a
        # cut, a <mask> on the earlier shapes of the same group
        ns = root.tag[:-3] if root.tag.endswith("svg") else ""
        vb = (root.get("viewBox") or "").split()
        k = 0
        for par in list(root.iter()):
            if not isinstance(par.tag, str):
                continue
            kids = [c for c in par if isinstance(c.tag, str)]
            cuts = [c for c in kids if not len(c) and (c.get("fill") or "").lower() in names]
            if not cuts:
                continue
            last = kids.index(cuts[-1])
            below = [c for c in kids[:last] if c not in cuts]
            for c in cuts:
                par.remove(c)
            if not below or len(vb) != 4:
                continue
            k += 1
            mid = f"page_cut_{k}"
            defs = root.find(ns + "defs")
            if defs is None:
                defs = etree.Element(ns + "defs")
                root.insert(0, defs)
            m = etree.SubElement(defs, ns + "mask", id=mid, maskUnits="userSpaceOnUse", x=vb[0], y=vb[1],
                                 width=vb[2], height=vb[3])
            etree.SubElement(m, ns + "rect", x=vb[0], y=vb[1], width=vb[2], height=vb[3], fill="#fff")
            for c in cuts:
                c.set("fill", "#000")
                c.attrib.pop("id", None)
                m.append(c)
            g = etree.Element(ns + "g", mask=f"url(#{mid})")
            g.set("data-role", "cut")
            par.insert(par.index(below[0]), g)
            for c in below:
                g.append(c)
    for e in list(root.iter()):
        if isinstance(e.tag, str) and e.get("data-role") == "stage":
            kids = [k for k in e if isinstance(k.tag, str)]
            if kids and all(k.tag.endswith("rect") for k in kids):
                e.getparent().remove(e)
    return etree.tostring(root, encoding="unicode")


def describe(svg) -> Dict:
    """what the SVG holds: layers (top-level groups / shapes, background excluded), shapes, colours, size"""
    from lxml import etree
    root = etree.fromstring(svg.encode("utf-8"))
    shapes = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.split("}")[-1] in ("path", "circle", "ellipse", "rect", "polygon", "use", "text")]
    shapes = [e for e in shapes if not any(a.get("data-role") == "stage" for a in e.iterancestors())]

    def layer_nodes(node):
        out = []
        for k in node:
            if not isinstance(k.tag, str) or k.tag.split("}")[-1] in ("defs", "style", "title", "desc") or k.get("data-role") == "stage":
                continue
            if k.get("id") in ("artwork_placed", "artwork") and k.tag.endswith("g"):
                out += layer_nodes(k)
            else:
                out.append(k)
        return out
    fills = {e.get("fill") for e in shapes if e.get("fill") and not e.get("fill").startswith("url")}
    return {"layers": len(layer_nodes(root)), "shapes": len(shapes), "colours": len(fills), "bytes": len(svg.encode())}


# ------------------------------------------------------------------ entry point
def _two_tone_text(rgb, tones, say):
    """text in a one-ink picture: (picture with the letters filled with the page, (style, group) or None, words)"""
    try:
        from .text import recognise, text_svg, erase_grow
        cols = np.array([tones[0], tones[1]], np.float32)
        d = ((rgb[..., None, :].astype(np.float32) - cols[None, None]) ** 2).sum(3)
        lbl = np.argmin(d, 2)
        lines = recognise(rgb, cols.astype(np.int32), lbl, 0)
        if not lines:
            return rgb, None, []
        import cv2
        gm = np.zeros(lbl.shape, bool)
        for L in lines:
            gm |= L["mask"]
        g = erase_grow(lines)
        gm = cv2.dilate(gm.astype(np.uint8), np.ones((2 * g + 1, 2 * g + 1), np.uint8)) > 0
        out = rgb.copy()
        out[gm] = np.asarray(tones[0], np.uint8)
        pal = ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in cols]
        found = [L["text"] for L in lines]
        say("Text: " + " / ".join(found))
        return out, text_svg(lines, pal), found
    except Exception:
        return rgb, None, []


def convert(data: bytes, mode: str = "auto", fast: bool = False, deadline: float = None, progress=None) -> Dict:
    """fast: photos and very busy images get the quicker poster redraw. deadline (a time.time() value): hosts with a
    time limit; once it passes, the remaining shapes are traced directly instead of fitted and checked.
    progress: optional callable(text, svg) that receives status lines and partial pictures while the image is built"""
    def say(text):
        if progress is not None:
            try:
                progress(text, None)
            except Exception:
                pass
    from PIL import Image
    from .lineart import LineArtLayering, detect_lineart
    im = Image.open(io.BytesIO(data))
    jpeg = (im.format or "").upper() in ("JPEG", "JPG", "WEBP")
    rgba = im.convert("RGBA")
    a = np.asarray(rgba)[..., 3]
    transparent = bool((np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]]) < 16).mean() > 0.9)
    matte = _matte(rgba) if transparent else (255, 255, 255)
    if matte == (255, 255, 255):
        im = Image.alpha_composite(Image.new("RGBA", im.size, matte), rgba).convert("RGB")
    else:
        # no blending with a vivid matte: its mix with the edge (pink, between white and magenta) would be read as a
        # third ink and fray the outline. Each pixel is either the artwork's own colour or the matte.
        q = np.asarray(rgba)
        im = Image.fromarray(np.where(q[..., 3:] >= 128, q[..., :3], np.array(matte, np.uint8)).astype(np.uint8))
    W0, H0 = im.size
    box, bg = content_box(im)
    if box is not None:
        im = im.crop(box)
    # a dirty upload (halos, JPEG blocks, grain, a blurry upscale; any file type) is redrawn with its real inks before
    # anything looks at it, so every later step sees clean flat colour
    pre_map, pre = None, {"flat": False, "clean": False}
    src_size = im.size                       # the upload's own size (a cleaned picture is redrawn larger)
    try:
        from .flatten import prepare_flat, paint
        look = im if max(im.size) <= PREP_SIDE else Image.fromarray(_resize(im, PREP_SIDE, 1.0))
        pre_map, pre = prepare_flat(np.array(look))
        if pre_map is not None and pre["clean"]:
            # redrawn large: each ink's edge is a smooth curve there (at a small size it would be a pixel staircase)
            k = max(1.0, min(4.0, PAINT_SIDE / max(im.size)))
            im, jpeg = Image.fromarray(paint(pre_map, (round(im.width * k), round(im.height * k)), aa=True)), False
    except Exception:
        pre_map, pre = None, {"flat": False, "clean": False}
    small = _resize(im, TEST_SIDE, 1.0)
    with _lock, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.time()
        say("Looking at the image")
        flat = {"flat": False}
        text_parts, text_found = None, []
        info = classify(small)
        kind = info["kind"] if mode == "auto" else mode
        if kind in ("mono", "lineart") and "tones" not in info:          # forced, but the image is not two-tone
            kind = "layered"
        say({"mono": "One colour image: tracing the shapes", "lineart": "Line art: tracing the strokes"}.get(kind, "Colour artwork: building layers back to front"))
        if kind in ("mono", "lineart"):
            rgb = _resize(im, LINE_SIDE, 3.0)
            tones = _two_tone(rgb) or info["tones"]
            # one ink on a page: its words too become live text, taken out of the picture before it is traced
            rgb, text_parts, text_found = _two_tone_text(rgb, tones, say)
            if kind == "mono":
                svg = mono_svg(rgb, tones)
            else:
                svg = LineArtLayering(namer=_generator().namer).generate(rgb, tones)["svg"]
        else:
            if fast and info.get("style") == "detailed":
                rgb = np.array(im)
                if jpeg:
                    import cv2
                    rgb = cv2.bilateralFilter(_resize(im, 4 * POSTER_SIDE, 1.0), 7, 30, 5)
                svg = _poster_generator().generate(_resize(Image.fromarray(rgb), POSTER_SIDE, 4.0))["svg"]
            else:
                rgb = prepare_colour(im, jpeg)
                # flat artwork (logos, icons): repaint with its few real inks first, halos and specks gone
                flat = {"flat": False}
                try:
                    from .flatten import paint
                    inkmap, flat = pre_map, dict(pre)
                    textmap = inkmap                        # the inks also show where the letters are
                    if inkmap is not None and not flat["clean"]:   # repaint only a dirty picture, never losing a real colour
                        inkmap, flat["flat"] = None, False
                    if inkmap is not None:
                        # few inks draw fast: work finer, so small text keeps its holes (never above the input's size)
                        side = max(WORK_SIDE, min(FLAT_SIDE, max(src_size)))
                        sc = min(side / max(im.size), 4.0)
                        size = (max(8, round(im.width * sc)), max(8, round(im.height * sc)))
                        if size[0] > rgb.shape[1]:
                            rgb = paint(inkmap, size, aa=True)
                        else:
                            rgb = paint(inkmap, (rgb.shape[1], rgb.shape[0]), aa=True)
                        say(f"Flat artwork: {flat['inks']} inks")
                    if textmap is not None:
                        # text: read it, take it out of the picture, write it back as live <text> in its font
                        try:
                            from .text import recognise, erase, erase_grow, text_svg
                            cols = textmap[1].astype(np.int32)
                            ref = paint(textmap, (rgb.shape[1], rgb.shape[0]))
                            lblw = np.argmin(((ref[..., None, :].astype(np.int32) - cols[None, None]) ** 2).sum(3), 2)
                            edge = np.concatenate([lblw[0], lblw[-1], lblw[:, 0], lblw[:, -1]])
                            lines = recognise(ref, cols, lblw, int(np.bincount(edge).argmax()))
                            if lines:
                                gm = np.zeros(lblw.shape, bool)
                                for L in lines:
                                    gm |= L["mask"]
                                rgb = erase(rgb, gm, erase_grow(lines))
                                pal = ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in cols]
                                text_parts = text_svg(lines, pal)
                                text_found = [L["text"] for L in lines]
                                say("Text: " + " / ".join(text_found))
                        except Exception:
                            text_parts = None
                except Exception:
                    flat = {"flat": False}
                gen = _generator()
                gen.deadline, gen.progress = deadline, progress
                try:
                    svg = gen.generate(rgb)["svg"]
                finally:
                    gen.deadline = gen.progress = None
        if text_parts:
            style, group = text_parts
            svg = svg.replace("</svg>", group + "</svg>")
            svg = re.sub(r"(<svg\b[^>]*>)", lambda m: m.group(1) + style, svg, count=1)
        # designer-ready code: repeated shapes drawn once and reused, shorter path data (the picture stays the same)
        motifs = {"motifs": 0, "copies": 0}
        # repeated objects (blossoms, flowers) rebuilt as shapes: one template, a <use> per copy, measured on the input
        repeats = {"repeats": 0, "copies": 0}
        if kind == "layered" and (deadline is None or time.time() < deadline):
            from .repeats import rebuild_repeats
            say("Drawing repeated objects")
            try:
                svg, repeats = rebuild_repeats(svg, np.array(im))
            except Exception:
                pass
        if kind != "mono" and (deadline is None or time.time() < deadline):
            from .tidy import reuse_motifs
            say("Finding repeated shapes")
            try:
                svg, motifs = reuse_motifs(svg)
            except Exception:
                pass
        from .tidy import compact_paths
        svg = compact_paths(svg)
        if box is not None:
            svg = place_on_page(svg, box, bg, W0, H0)
        else:                                          # display size = the input's size (coordinates may be finer)
            svg = re.sub(r'(<svg [^>]*?)\swidth="[^"]*"\s+height="[^"]*"', lambda m: f'{m.group(1)} width="{W0}" height="{H0}"', svg, count=1)
        if transparent:
            svg = drop_page(svg, matte)
        svg = re.sub(r"<svg\b", f'<svg data-generator="progressive-layered-svg" data-kind="{kind}"', svg, count=1)
        sec = time.time() - t0
    out = {"svg": svg, "kind": kind, "detected": info["kind"], "style": info.get("style"), "sec": round(sec, 2),
           "width": W0, "height": H0,
           "cropped": list(box) if box else None, "transparent": transparent, "motifs": motifs["motifs"], "copies": motifs["copies"],
           "repeats": repeats["repeats"], "repeat_copies": repeats["copies"],
           "inks": (flat.get("palette") if flat.get("flat") else None), "text": text_found,
           "cleaned": (pre.get("prep") if pre.get("clean") else None)}
    out.update(describe(svg))
    return out


def main():
    import argparse, json
    ap = argparse.ArgumentParser(description="Convert an image to an editable, layered SVG.")
    ap.add_argument("input"); ap.add_argument("output")
    ap.add_argument("--mode", default="auto", choices=["auto", "mono", "lineart", "layered"])
    ap.add_argument("--json", help="also write the stats (kind, layers, shapes, colours, seconds) to this file")
    a = ap.parse_args()
    r = convert(open(a.input, "rb").read(), a.mode)
    open(a.output, "w", encoding="utf-8").write(r.pop("svg"))
    print(json.dumps(r))
    if a.json:
        json.dump(r, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    import os, sys
    sys.path.insert(0, os.getcwd())
    main()
