"""
Convert a raster image into an editable, layered SVG. This is the product entry point.

    python -m src.semantic.convert input.png output.svg [--mode auto|mono|lineart|layered|photo|sketch] [--json f]

`convert(data, mode, fast, deadline, progress)` takes the raw bytes of an image file and returns a dict with the SVG
and a short report. The website (website/serve.py), the hosted API (api/) and the command line above all call it.

The conversion runs in these steps:

  1. Read and flatten transparency. An image with a transparent border is laid on a solid "matte" colour so the
     later steps see ordinary pixels. The matte is white unless the artwork itself is white along its rim; then it
     is a vivid colour the artwork does not use (`_matte`). The matte is removed again at the end (step 8), so a
     transparent input gives an SVG with no background shape.
  2. Crop. An object on a plain page is cut out with some padding (`content_box`), so the working resolution goes
     to the object rather than the empty page. It is put back on a page of the original size in step 8.
  3. Clean up dirty input. Halos, JPEG blocks, grain and blurry upscales are detected by `flatten.prepare_flat`. If
     the picture is dirty and repainting loses nothing real, it is redrawn with its few real inks, at least
     PAINT_SIDE pixels on the long side so the ink edges are smooth curves rather than pixel staircases.
  4. Classify the image on a small TEST_SIDE copy (`classify`):
       mono     one ink on a plain page with few separate pieces (glyph icons, silhouettes, one-colour logos)
       lineart  one ink with many separate strokes (seals, sketches, engravings)
       layered  colour artwork (icons, emoji, badges, illustrations, photos)
       photo    a photo or other detailed picture, when the photo models can run here (torch and transformers
                installed, UNFLATTEN_PHOTO not "0"); chosen automatically for detailed pictures unless `fast` is set
       sketch   a hand-made drawing on paper (pen, pencil, marker; scanned or photographed), recognised before step 3
                on the uncleaned picture by its paper, its thin strokes and its hand-made look (sketch.detect_sketch)
     The caller can force a kind with `mode`; mono and lineart fall back to layered if the image is not two-tone.
  5. Build the SVG for that kind:
       mono     text is read and taken out of the picture, then the ink becomes one path, or one primitive when the
                whole shape is a circle, rectangle or polygon (`mono_svg`).
       lineart  text is read and taken out, then the strokes are traced into outline groups (lineart.LineArtLayering).
       sketch   not traced: each area the ink closes off is redrawn as the simplest shape that explains it (circle,
                ellipse, rectangle, triangle, polygon, else a smooth path) with one flat colour and the ink as its
                stroke; loose ink becomes clean lines; touching areas form named objects (sketch.build_sketch).
       photo    objects are found, named and ordered by depth, their hidden parts completed, and each is drawn
                with a few smooth gradient shapes; textured objects become one motif repeated with <use> (photo).
       layered  with `fast` set, a detailed image (a photo, a very busy picture) is redrawn as a simple poster with
                a small palette. Otherwise flat artwork is repainted with its real inks, its text is read and
                erased, and designer_pro.DesignerPro builds the layers back to front as whole (amodal) shapes in
                named groups. `deadline` and `progress` are passed to it.
  6. Put recognised text back as live <text> elements in a matching font.
  7. Tidy the code. Repeated objects (blossoms, stars, dots) are rebuilt as one template and a <use> per copy
     (repeats.rebuild_repeats, layered only); repeated shapes are drawn once and reused (tidy.reuse_motifs, not for
     mono); path data and colours are written in short form (tidy.compact_paths). The repeat steps are skipped once
     the deadline has passed.
  8. Finish the page. A cropped object is placed back on a page of the input size (`place_on_page`); otherwise the
     SVG's display size is set to the input size. For a transparent input the background shapes are dropped
     (`drop_page`). The root element is tagged with data-generator and data-kind.

The returned dict holds "svg", "kind" (the route used), "detected" (the route `classify` chose), "style", "sec",
"width", "height", "cropped", "transparent", "motifs", "copies", "repeats", "repeat_copies", "inks", "text",
"cleaned", and the counts from `describe`: "layers", "shapes", "colours", "bytes".

Only one conversion runs at a time (a module lock), because the layer generator is shared and its deadline and
progress hooks are set per call.
"""

from __future__ import annotations

import contextlib
import io
import logging
import re
import threading
import time
import warnings
from collections.abc import Callable

import numpy as np

TEST_SIDE, LINE_SIDE, WORK_SIDE = 256, 1024, 512
PAINT_SIDE = 1024  # a cleaned picture is redrawn at least this large (smooth edges)
PREP_SIDE = 1600  # the dirty-input check works on at most this size (mean shift is slow on huge files)
FLAT_SIDE = 1024  # flat artwork (few inks) works finer: small text keeps its holes
# detail="high": the layer generator works on a larger copy (small parts and thin lines survive, slower).
HIGH_WORK_SIDE, HIGH_FLAT_SIDE = 1024, 1600
PHOTO_SIDE, HIGH_PHOTO_SIDE = 768, 1280  # the photo route works at this long side (detail="normal" / "high")
SKETCH_TEST_SIDE = 768  # the hand-made-sketch check looks at a copy this large (paper grain must survive)
MONO_MAX_PIECES = 25  # two-tone with fewer separate pieces: a glyph / silhouette, one layer
logger = logging.getLogger(__name__)
_lock = threading.Lock()
_gen = None


def _generator():
    """Return the shared layer generator for colour artwork, creating it on first use."""
    global _gen
    if _gen is None:
        from .designer_pro import DesignerPro

        _gen = DesignerPro(halo=True)  # real-world rasters: merge blur / JPEG halo bands along edges
    return _gen


POSTER_SIDE = 320
_poster = None


def _poster_generator():
    """Return the shared poster generator for photos and very busy images, creating it on first use.

    A smaller palette and a larger minimum piece size redraw such an image as a clean poster of a few hundred shapes,
    in under a minute instead of several. The hosted converter, which has a time limit, uses it.
    """
    global _poster
    if _poster is None:
        from .designer_pro import DesignerPro

        _poster = DesignerPro(halo=True, kmax=12, min_piece=40)
    return _poster


# ------------------------------------------------------------------ input preparation
def content_box(im, tol=24, max_share=0.6):
    """Find an object on a plain page.

    The page colour is the median of the image border; the border must be at least 90% that colour. Returns the
    padded box (x0, y0, x1, y1) around everything else and the page colour, or (None, None) when there is no plain
    page, almost nothing on it, or the box would cover more than `max_share` of the image.
    """
    import cv2

    pixels = np.asarray(im).astype(np.int16)
    H, W = pixels.shape[:2]
    border = np.concatenate([pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]])
    bg = np.median(border, 0)
    if np.mean(np.abs(border - bg).max(1) < tol) < 0.9:
        return None, None
    foreground = (np.abs(pixels - bg).max(2) > tol).astype(np.uint8)
    foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    ys, xs = np.nonzero(foreground)
    if len(xs) < 20:
        return None, None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    pad = int(max(8, 0.06 * max(x1 - x0, y1 - y0)))
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    if (x1 - x0) * (y1 - y0) > max_share * W * H:
        return None, None
    return (int(x0), int(y0), int(x1), int(y1)), bg


def _resize(im, side, max_up):
    """Resize a PIL image so its long side is `side`, enlarging by at most `max_up`; returns an array."""
    from PIL import Image

    scale = min(side / max(im.size), max_up)
    size = (max(8, round(im.width * scale)), max(8, round(im.height * scale)))
    return np.array(im.resize(size, Image.BICUBIC if scale > 1 else Image.LANCZOS))


def prepare_colour(im, jpeg=False, side=WORK_SIDE):
    """Prepare colour artwork for the layer generator.

    Lossy files get an edge-preserving denoise at their own size (against JPEG ringing). The long side is then scaled
    to `side` (WORK_SIDE by default); small images are enlarged so thin text and small shapes have room.
    """
    import cv2
    from PIL import Image

    rgb = np.array(im)
    if jpeg:
        rgb = cv2.bilateralFilter(rgb, 7, 30, 5)
    return _resize(Image.fromarray(rgb), side, 4.0)


# ------------------------------------------------------------------ recognition
def _two_tone(rgb):
    """Return (paper, ink) when the image is one ink on a plain page, else None.

    The paper is the tone closer to the colour of the image border, so a shape that fills most of the canvas is
    still the ink, not the page.
    """
    from .lineart import detect_lineart

    found = detect_lineart(rgb, min_components=1)
    if found is None:
        return None
    border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]]).astype(float)
    border_colour = np.median(border, 0)
    paper, ink = found
    # A third tone (shades of the ink colour, a second grey) is not anti-aliasing: pixels far from both colours may
    # only sit on the thin edge between them, never fill areas of their own.
    import cv2
    from skimage.color import rgb2lab

    lab = rgb2lab(rgb)

    def to_lab(colour):
        return rgb2lab(np.asarray(colour, float).reshape(1, 1, 3) / 255.0)[0, 0]

    dist_paper = np.linalg.norm(lab - to_lab(paper), axis=2)
    dist_ink = np.linalg.norm(lab - to_lab(ink), axis=2)
    far = np.minimum(dist_paper, dist_ink) > 12
    ink_mask = (dist_ink < dist_paper).astype(np.uint8)
    edge = cv2.morphologyEx(ink_mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edge = cv2.dilate(edge, np.ones((3, 3), np.uint8)).astype(bool)
    if (far & ~edge).mean() > 0.01:
        return None
    if np.linalg.norm(ink - border_colour) < np.linalg.norm(paper - border_colour):
        paper, ink = ink, paper
    return paper, ink


def classify(rgb_small) -> dict:
    """Recognise the kind of image and roughly count its colours.

    Cheap: it runs on a TEST_SIDE copy. Returns {"kind": "mono" | "lineart", "colours": 1, "pieces", "tones"} for
    one ink on a plain page, else {"kind": "layered", "colours", "style": "flat" | "detailed"}, where "colours" is
    the number of coarse colour bins that cover 97% of the pixels.
    """
    import cv2

    tones = _two_tone(rgb_small)
    if tones is not None:
        from .lineart import _ink_cov

        ink = _ink_cov(rgb_small, tones[0], tones[1]) > 0.5
        pieces = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[0] - 1
        kind = "mono" if pieces < MONO_MAX_PIECES else "lineart"
        return {"kind": kind, "colours": 1, "pieces": int(pieces), "tones": tones}
    bins = (rgb_small // 16).reshape(-1, 3).astype(np.int32)
    _, counts = np.unique(bins[:, 0] * 256 + bins[:, 1] * 16 + bins[:, 2], return_counts=True)
    counts = np.sort(counts)[::-1]
    n_colours = int(np.searchsorted(np.cumsum(counts) / counts.sum(), 0.97) + 1)
    return {"kind": "layered", "colours": n_colours, "style": "flat" if n_colours <= 40 else "detailed"}


# ------------------------------------------------------------------ routes
def _hex(c):
    """Format a colour as #rrggbb, snapping near-white and near-black to pure white and black."""
    v = [int(round(float(x))) for x in c]
    if min(v) >= 248:  # pure white / black inks read a shade off from their edges
        v = [255, 255, 255]
    elif max(v) <= 7:
        v = [0, 0, 0]
    return f"#{v[0]:02x}{v[1]:02x}{v[2]:02x}"


def mono_svg(rgb, tones) -> str:
    """Draw one ink on a plain page as a single path.

    When the ink is one connected piece that is exactly a circle, rectangle or polygon, that primitive is used
    instead of a path.
    """
    import cv2

    from .lineart import _ink_cov
    from .progressive import fitted_path_d

    H, W = rgb.shape[:2]
    paper, ink = tones
    coverage = _ink_cov(rgb, paper, ink)
    mask = coverage > 0.5
    tag = None
    if cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)[0] == 2:
        try:
            from .shape_synth import fit_exact

            fit = fit_exact(mask, rgb=rgb, vis=mask, whole=True)
            if fit and "residual" not in fit:
                from .shape_synth import paint

                tag = paint(f'{fit["tag"]} id="shape" data-shape="{fit["kind"]}"', _hex(ink)) + "/>"
        except Exception:
            tag = None
    if tag is None:
        d = fitted_path_d(mask, coverage, max(0.6, 0.0013 * max(H, W)))
        tag = f'<path id="shape" data-shape="path" d="{d}" fill-rule="evenodd" fill="{_hex(ink)}"/>'
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">\n'
        f'  <g id="background" data-role="stage">'
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(paper)}"/></g>\n'
        f"  {tag}\n</svg>"
    )


# ------------------------------------------------------------------ output post-processing
def place_on_page(svg, box, bg, W, H):
    """Put the SVG of a cropped object back on a W x H page of colour `bg`, as one moved and scaled group."""
    from lxml import etree

    ns = "http://www.w3.org/2000/svg"
    root = etree.fromstring(svg.encode("utf-8"))
    view_box = [float(v) for v in root.get("viewBox").split()]
    scale = (box[2] - box[0]) / view_box[2]
    page = etree.Element(f"{{{ns}}}svg", nsmap={None: ns})
    page.set("viewBox", f"0 0 {W} {H}")
    page.set("width", str(W))
    page.set("height", str(H))
    stage = etree.SubElement(page, f"{{{ns}}}g", id="page")
    stage.set("data-role", "stage")
    rect = etree.SubElement(stage, f"{{{ns}}}rect", x="0", y="0", width=str(W), height=str(H))
    rect.set("fill", _hex(bg))
    group = etree.SubElement(page, f"{{{ns}}}g", id="artwork_placed")
    group.set("transform", f"translate({box[0]} {box[1]}) scale({scale:.5f})")
    for child in list(root):
        group.append(child)
    return etree.tostring(page, encoding="unicode")


MATTES = ((255, 255, 255), (0, 0, 0), (255, 0, 255), (0, 255, 0), (0, 128, 255))


def is_transparent(alpha) -> bool:
    """Whether an alpha channel really cuts the picture out.

    True when the outer border is almost all clear (a cut-out on an empty page) or when clear pixels anywhere make
    up a real share of the picture (holes inside a frame, a cut-out that touches the border).
    """
    border = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    return bool((border < 16).mean() > 0.9 or (alpha < 16).mean() > 0.02)


SOFT_LEVELS = (0.25, 0.5, 0.75)  # opacity steps kept from a soft alpha channel (shadows, glows, glass)


def has_soft_alpha(alpha, min_share=0.03) -> bool:
    """Whether half-clear pixels (16 <= alpha < 240) are a real share of the artwork, not just edge smoothing."""
    solid = alpha >= 16
    return bool(solid.any() and (solid & (alpha < 240)).sum() >= min_share * solid.sum())


def apply_soft_alpha(svg, alpha) -> str:
    """Keep partial transparency (soft shadows, glows, glass) that the opaque shapes cannot express.

    The shapes are built from the artwork's own colours, fully opaque. The alpha channel is redrawn as a few
    grey-level shapes inside one <mask> on the whole drawing: each opacity step is a separate, editable path.
    Call it only when has_soft_alpha() is true.
    """
    import cv2
    from lxml import etree

    root = etree.fromstring(svg.encode("utf-8"))
    ns = root.tag[:-3] if root.tag.endswith("svg") else ""
    view_box = [float(v) for v in (root.get("viewBox") or "").split()]
    if len(view_box) != 4:
        return svg
    H, W = alpha.shape
    sx, sy = view_box[2] / W, view_box[3] / H
    smooth = cv2.GaussianBlur(alpha.astype(np.float32), (0, 0), 0.8)

    def outline(mask):
        contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        d = []
        for c in contours:
            if len(c) < 3 or cv2.contourArea(c) < 4:
                continue
            c = cv2.approxPolyDP(c, 0.7, True)[:, 0]
            pts = " ".join(f"{view_box[0] + x * sx:.1f},{view_box[1] + y * sy:.1f}" for x, y in c)
            d.append(f"M{pts}Z")
        return "".join(d)

    defs = root.find(ns + "defs")
    if defs is None:
        defs = etree.Element(ns + "defs")
        root.insert(0, defs)
    mask = etree.SubElement(
        defs,
        ns + "mask",
        id="soft_alpha",
        maskUnits="userSpaceOnUse",
        x=str(view_box[0]),
        y=str(view_box[1]),
        width=str(view_box[2]),
        height=str(view_box[3]),
    )
    # One band per opacity step (pixels nearest that step), white at the step's opacity: renderers that read a mask
    # by luminance (browsers) and by alpha (cairo) agree, and the bands do not overlap, so steps never add up.
    steps = [*SOFT_LEVELS, 1.0]
    cuts = [0.0] + [255 * (a + b) / 2 for a, b in zip([0.0, *SOFT_LEVELS], steps)][1:] + [256.0]
    cuts[0] = 255 * steps[0] / 2
    for k, level in enumerate(steps):
        band = (smooth >= cuts[k]) & (smooth < cuts[k + 1])
        band = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        d = outline(band)
        if d:
            path = etree.SubElement(mask, ns + "path", d=d, fill="#fff")
            path.set("fill-opacity", f"{level:g}")
            path.set("fill-rule", "evenodd")
    group = etree.Element(ns + "g", id="soft_alpha_group", mask="url(#soft_alpha)")
    group.set("data-role", "opacity")
    for child in [c for c in root if c is not defs]:
        group.append(child)
    root.append(group)
    return etree.tostring(root, encoding="unicode")


def _matte(rgba) -> tuple:
    """Choose the colour a transparent picture is laid on before it is read.

    White, unless the artwork itself is white along its outer rim (a white icon on white would vanish); then the
    matte the artwork uses least. The page is removed again at the end (drop_page), so the SVG stays transparent.
    """
    import cv2

    pixels = np.asarray(rgba)
    clear = (pixels[..., 3] < 128).astype(np.uint8)
    # Only the artwork's outer rim matters: white inside a coloured shape (teeth, eyes) stays visible on white.
    rim = (cv2.dilate(clear, np.ones((5, 5), np.uint8)) > 0) & (pixels[..., 3] >= 128)
    rim_colours = pixels[rim][:, :3].astype(np.int32)
    if len(rim_colours) == 0:
        return MATTES[0]
    if len(rim_colours) > 200000:
        rim_colours = rim_colours[:: len(rim_colours) // 200000 + 1]
    near = [float((np.abs(rim_colours - np.array(m)).sum(1) < 90).mean()) for m in MATTES]
    if near[0] < 0.1:
        return MATTES[0]
    # White is out. Take the matte the whole artwork uses least (black on a white icon's visor or mouth would merge
    # with a black matte and be dropped with the page), with the rim share as tie-break.
    body = pixels[pixels[..., 3] >= 128][:, :3].astype(np.int32)
    if len(body) > 200000:
        body = body[:: len(body) // 200000 + 1]
    used = [float((np.abs(body - np.array(m)).sum(1) < 90).mean()) for m in MATTES]
    return MATTES[min(range(1, len(MATTES)), key=lambda i: (round(used[i], 3), near[i]))]


def drop_page(svg, matte=(255, 255, 255)) -> str:
    """Remove the page from the SVG of a transparent input.

    Background groups (data-role="stage" groups that hold only rectangles) are deleted. A non-white matte is a colour
    the artwork does not use, so any shape painted in it is page too (edge fringes) and is removed as well.
    """
    from lxml import etree

    root = etree.fromstring(svg.encode("utf-8"))
    if tuple(matte) != (255, 255, 255):
        full = f"#{matte[0]:02x}{matte[1]:02x}{matte[2]:02x}"
        names = {full, _hex(matte)}
        if all(full[i] == full[i + 1] for i in (1, 3, 5)):
            names.add("#" + full[1::2])  # short form (#f0f)
        # Matte-coloured shapes trim the shapes drawn before them (an amodal shape's overflow). In a transparent SVG
        # that trim becomes a cut: a <mask> on the earlier shapes of the same group.
        ns = root.tag[:-3] if root.tag.endswith("svg") else ""
        view_box = (root.get("viewBox") or "").split()
        n_cuts = 0
        for parent in list(root.iter()):
            if not isinstance(parent.tag, str):
                continue
            kids = [c for c in parent if isinstance(c.tag, str)]
            cuts = [c for c in kids if not len(c) and (c.get("fill") or "").lower() in names]
            if not cuts:
                continue
            last = kids.index(cuts[-1])
            below = [c for c in kids[:last] if c not in cuts]
            for c in cuts:
                parent.remove(c)
            if not below or len(view_box) != 4:
                continue
            n_cuts += 1
            mask_id = f"page_cut_{n_cuts}"
            defs = root.find(ns + "defs")
            if defs is None:
                defs = etree.Element(ns + "defs")
                root.insert(0, defs)
            x, y, width, height = view_box
            mask = etree.SubElement(
                defs, ns + "mask", id=mask_id, maskUnits="userSpaceOnUse", x=x, y=y, width=width, height=height
            )
            etree.SubElement(mask, ns + "rect", x=x, y=y, width=width, height=height, fill="#fff")
            for c in cuts:
                c.set("fill", "#000")
                c.attrib.pop("id", None)
                mask.append(c)
            group = etree.Element(ns + "g", mask=f"url(#{mask_id})")
            group.set("data-role", "cut")
            parent.insert(parent.index(below[0]), group)
            for c in below:
                group.append(c)
    for e in list(root.iter()):
        if isinstance(e.tag, str) and e.get("data-role") == "stage":
            kids = [k for k in e if isinstance(k.tag, str)]
            if kids and all(k.tag.endswith("rect") for k in kids):
                e.getparent().remove(e)
    return etree.tostring(root, encoding="unicode")


def describe(svg) -> dict:
    """Count what the SVG holds.

    Returns {"layers", "shapes", "colours", "bytes"}: layers are the top-level groups and shapes (the background and
    the placement wrapper excluded), shapes are drawable elements outside the background, colours are distinct
    solid fills.
    """
    from lxml import etree

    root = etree.fromstring(svg.encode("utf-8"))
    shapes = [
        e
        for e in root.iter()
        if isinstance(e.tag, str)
        and e.tag.split("}")[-1] in ("path", "circle", "ellipse", "rect", "polygon", "use", "text")
    ]
    shapes = [e for e in shapes if not any(a.get("data-role") == "stage" for a in e.iterancestors())]

    def layer_nodes(node):
        out = []
        for child in node:
            if (
                not isinstance(child.tag, str)
                or child.tag.split("}")[-1] in ("defs", "style", "title", "desc")
                or child.get("data-role") == "stage"
            ):
                continue
            if child.get("id") in ("artwork_placed", "artwork") and child.tag.endswith("g"):
                out += layer_nodes(child)
            else:
                out.append(child)
        return out

    fills = {e.get("fill") for e in shapes if e.get("fill") and not e.get("fill").startswith("url")}
    return {"layers": len(layer_nodes(root)), "shapes": len(shapes), "colours": len(fills), "bytes": len(svg.encode())}


# ------------------------------------------------------------------ entry point
def _two_tone_text(rgb, tones, say, stages: dict | None = None):
    """Read the text in a one-ink picture.

    Returns (picture with the letters filled with the paper colour, (style, group) for the live text or None,
    list of words found). On any failure the picture comes back unchanged with no text.
    """
    try:
        from .text import erase_grow, recognise, text_svg

        colours = np.array([tones[0], tones[1]], np.float32)
        dist = ((rgb[..., None, :].astype(np.float32) - colours[None, None]) ** 2).sum(3)
        labels = np.argmin(dist, 2)
        lines = recognise(rgb, colours.astype(np.int32), labels, 0)
        if not lines:
            return rgb, None, []
        import cv2

        text_mask = np.zeros(labels.shape, bool)
        for line in lines:
            text_mask |= line["mask"]
        grow = erase_grow(lines)
        kernel = np.ones((2 * grow + 1, 2 * grow + 1), np.uint8)
        text_mask = cv2.dilate(text_mask.astype(np.uint8), kernel) > 0
        out = rgb.copy()
        out[text_mask] = np.asarray(tones[0], np.uint8)
        palette = ["#{:02x}{:02x}{:02x}".format(*(int(v) for v in c)) for c in colours]
        found = [line["text"] for line in lines]
        say("Text: " + " / ".join(found))
        return out, text_svg(lines, palette), found
    except Exception as err:
        if stages is not None:
            stages["text"] = _failed(err)
        return rgb, None, []


def photo_route_enabled() -> bool:
    """Whether photos go to the photo route: its models can run here and UNFLATTEN_PHOTO is not "0"."""
    import os

    if os.environ.get("UNFLATTEN_PHOTO", "1") == "0":
        return False
    from .photo import available

    return available()


def _detector():
    """The photo route's object finder for illustrations: (rgb) -> [(name, mask)]."""
    from .photo.models import named_masks

    return lambda rgb: named_masks(rgb, with_boxes=True)


class _Skip(Exception):
    """Raised to leave a stage out on purpose."""


def _failed(err: Exception) -> str:
    """Record a stage that raised: the conversion goes on without it, and the reason is logged and reported."""
    logger.warning("stage failed: %r", err, exc_info=err)
    return f"failed: {type(err).__name__}: {err}"


def convert(
    data: bytes,
    mode: str = "auto",
    fast: bool = False,
    deadline: float | None = None,
    progress: Callable | None = None,
    detail: str = "normal",
) -> dict:
    """Convert an image file to an editable, layered SVG (see the module docstring for the steps).

    Args:
        data: the bytes of an image file (PNG, JPEG, WebP, ...).
        mode: "auto" to recognise the kind of image, or "mono", "lineart", "layered", "photo" or "sketch" to force a
            route.
        fast: redraw photos and very busy images as a quicker, simpler poster.
        deadline: a time.time() value for hosts with a time limit. Once it passes, the remaining shapes are traced
            directly instead of fitted and checked, and the repeat-finding steps are skipped.
        progress: optional callable(text, svg) that receives status lines and partial pictures while the image is
            built. Errors raised by it are ignored.
        detail: "normal", or "high" to work on a larger copy of the image (keeps small parts, takes longer).

    Returns:
        A dict with the SVG under "svg" and a report of what was found (listed in the module docstring).
    """

    def say(text):
        if progress is not None:
            with contextlib.suppress(Exception):
                progress(text, None)

    from PIL import Image

    from .lineart import LineArtLayering

    im = Image.open(io.BytesIO(data))
    jpeg = (im.format or "").upper() in ("JPEG", "JPG", "WEBP")
    rgba = im.convert("RGBA")
    alpha = np.asarray(rgba)[..., 3]
    transparent = is_transparent(alpha)
    matte = _matte(rgba) if transparent else (255, 255, 255)
    soft = transparent and has_soft_alpha(alpha)
    if soft:
        # Soft shadows, glows, glass: drawn in their own (unblended) colour; apply_soft_alpha adds their opacity.
        pixels = np.asarray(rgba)
        im = Image.fromarray(
            np.where(pixels[..., 3:] >= 16, pixels[..., :3], np.array(matte, np.uint8)).astype(np.uint8)
        )
    elif matte == (255, 255, 255):
        im = Image.alpha_composite(Image.new("RGBA", im.size, matte), rgba).convert("RGB")
    else:
        # No blending with a vivid matte: its mix with the edge (pink, between white and magenta) would be read as a
        # third ink and fray the outline. Each pixel is either the artwork's own colour or the matte.
        pixels = np.asarray(rgba)
        opaque = pixels[..., 3:] >= 128
        im = Image.fromarray(np.where(opaque, pixels[..., :3], np.array(matte, np.uint8)).astype(np.uint8))
    W0, H0 = im.size
    box, bg = content_box(im)
    if box is not None:
        im = im.crop(box)
    # A dirty upload (halos, JPEG blocks, grain, a blurry upscale; any file type) is redrawn with its real inks
    # before anything looks at it, so every later step sees clean flat colour.
    pre_map, pre = None, {"flat": False, "clean": False}
    # What each optional stage did: "ok", "skipped: <why>" or "failed: <error>" (the SVG is still made without it).
    stages: dict[str, str] = {}
    src_size = im.size  # the upload's own size (a cleaned picture is redrawn larger)
    # A hand-made sketch is recognised on the picture as uploaded: the cleanup would take away its paper grain.
    sketch = None
    if mode in ("auto", "sketch"):
        try:
            from .sketch import detect_sketch

            sketch = detect_sketch(_resize(im, SKETCH_TEST_SIDE, 1.0), force=mode == "sketch")
        except Exception as err:
            stages["sketch"] = _failed(err)
    try:
        if sketch is not None:
            raise _Skip
        from .flatten import paint, prepare_flat

        look = im if max(im.size) <= PREP_SIDE else Image.fromarray(_resize(im, PREP_SIDE, 1.0))
        pre_map, pre = prepare_flat(np.array(look))
        if pre_map is not None and pre["clean"]:
            # Redrawn large: each ink's edge is a smooth curve there (at a small size it would be a pixel staircase).
            scale = max(1.0, min(4.0, PAINT_SIDE / max(im.size)))
            size = (round(im.width * scale), round(im.height * scale))
            im, jpeg = Image.fromarray(paint(pre_map, size, aa=True)), False
        stages["cleanup"] = "ok" if pre.get("clean") else "skipped: input already clean"
    except _Skip:
        stages["cleanup"] = "skipped: hand-made sketch"
    except Exception as err:
        pre_map, pre = None, {"flat": False, "clean": False}
        stages["cleanup"] = _failed(err)
    small = _resize(im, TEST_SIDE, 1.0)
    with _lock, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = time.time()
        quality = "full"
        say("Looking at the image")
        flat = {"flat": False}
        text_parts, text_found = None, []
        info = classify(small)
        kind = info["kind"] if mode == "auto" else mode
        if kind == "sketch" and sketch is None:  # forced, but there is no drawing on paper to redraw
            kind = info["kind"]
        if kind in ("mono", "lineart") and "tones" not in info:  # forced, but the image is not two-tone
            kind = "layered"
        sketch_report = None
        if sketch is not None:
            # A sketch is redrawn as the shapes it means, objects found and named where the photo models can run.
            say("Hand-made sketch: redrawing it as clean shapes")
            try:
                from .sketch import build_sketch

                det = names = None
                if deadline is None and photo_route_enabled():
                    from .photo.models import clip_probs

                    det, names = _detector(), clip_probs
                svg, sketch_report = build_sketch(np.array(im), say=say, detector=det, namer=names)
                kind = "sketch"
                stages["sketch"] = "ok"
            except Exception as err:
                stages["sketch"] = _failed(err)
                kind = info["kind"] if mode in ("auto", "sketch") else mode
                if kind == "sketch":
                    kind = "layered"
        say(
            {"mono": "One colour image: tracing the shapes", "lineart": "Line art: tracing the strokes"}.get(
                kind, "Colour artwork: building layers back to front"
            )
        )
        photo = None
        wants_photo = mode == "auto" and kind == "layered" and info.get("style") == "detailed" and not fast
        if kind == "photo" or (wants_photo and photo_route_enabled()):
            # Photos: named objects in depth order, hidden parts completed, smooth gradient shapes (photo package).
            try:
                from .photo import build_photo

                side = HIGH_PHOTO_SIDE if detail == "high" else PHOTO_SIDE
                svg, photo = build_photo(_resize(im, side, 2.0), say=say)
                kind = "photo"
                stages["photo"] = "ok"
            except Exception as err:
                stages["photo"] = _failed(err)
                kind = "layered"
        if photo is not None or kind == "sketch":
            pass
        elif kind in ("mono", "lineart"):
            rgb = _resize(im, LINE_SIDE, 3.0)
            tones = _two_tone(rgb) or info["tones"]
            # One ink on a page: its words too become live text, taken out of the picture before it is traced.
            rgb, text_parts, text_found = _two_tone_text(rgb, tones, say, stages)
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
                quality = "poster"
            else:
                high = detail == "high"
                rgb = prepare_colour(im, jpeg, HIGH_WORK_SIDE if high else WORK_SIDE)
                # Flat artwork (logos, icons): repaint it with its few real inks first, halos and specks gone.
                try:
                    from .flatten import paint

                    ink_map, flat = pre_map, dict(pre)
                    text_map = ink_map  # the inks also show where the letters are
                    # Repaint only a dirty picture, so a real colour is never lost.
                    if ink_map is not None and not flat["clean"]:
                        ink_map, flat["flat"] = None, False
                    if ink_map is not None:
                        # Few inks draw fast: work finer, so small text keeps its holes (never above the input size).
                        side = max(
                            HIGH_WORK_SIDE if high else WORK_SIDE,
                            min(HIGH_FLAT_SIDE if high else FLAT_SIDE, max(src_size)),
                        )
                        scale = min(side / max(im.size), 4.0)
                        size = (max(8, round(im.width * scale)), max(8, round(im.height * scale)))
                        if size[0] > rgb.shape[1]:
                            rgb = paint(ink_map, size, aa=True)
                        else:
                            rgb = paint(ink_map, (rgb.shape[1], rgb.shape[0]), aa=True)
                        say(f"Flat artwork: {flat['inks']} inks")
                    if text_map is not None:
                        # Text: read it, take it out of the picture, write it back as live <text> in its font.
                        try:
                            from .text import erase, erase_grow, recognise, text_svg

                            colours = text_map[1].astype(np.int32)
                            ref = paint(text_map, (rgb.shape[1], rgb.shape[0]))
                            dist = ((ref[..., None, :].astype(np.int32) - colours[None, None]) ** 2).sum(3)
                            labels = np.argmin(dist, 2)
                            edge = np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]])
                            lines = recognise(ref, colours, labels, int(np.bincount(edge).argmax()))
                            if lines:
                                text_mask = np.zeros(labels.shape, bool)
                                for line in lines:
                                    text_mask |= line["mask"]
                                rgb = erase(rgb, text_mask, erase_grow(lines))
                                palette = ["#{:02x}{:02x}{:02x}".format(*(int(v) for v in c)) for c in colours]
                                text_parts = text_svg(lines, palette)
                                text_found = [line["text"] for line in lines]
                                say("Text: " + " / ".join(text_found))
                        except Exception as err:
                            text_parts = None
                            stages["text"] = _failed(err)
                except Exception as err:
                    flat = {"flat": False}
                    stages["flat_inks"] = _failed(err)
                gen = _generator()
                gen.deadline, gen.progress = deadline, progress
                # where the photo models can run, objects in the artwork are found and named (a boat, a sun)
                gen.detector = _detector() if deadline is None and photo_route_enabled() else None
                try:
                    svg = gen.generate(rgb)["svg"]
                finally:
                    gen.deadline = gen.progress = gen.detector = None
                if deadline is not None and time.time() >= deadline:
                    quality = "time-limited"  # some shapes were traced directly instead of fitted
        if text_parts:
            style, group = text_parts
            svg = svg.replace("</svg>", group + "</svg>")
            svg = re.sub(r"(<svg\b[^>]*>)", lambda m: m.group(1) + style, svg, count=1)
        # Designer-ready code: repeated shapes drawn once and reused, shorter path data (the picture stays the same).
        motifs = {"motifs": 0, "copies": 0}
        # Repeated objects (blossoms, flowers) rebuilt as shapes: one template and a <use> per copy, measured on the
        # input picture.
        repeats = {"repeats": 0, "copies": 0}
        if kind == "layered" and (deadline is None or time.time() < deadline):
            from .repeats import rebuild_repeats

            say("Drawing repeated objects")
            try:
                svg, repeats = rebuild_repeats(svg, np.array(im))
                stages["repeats"] = "ok"
            except Exception as err:
                stages["repeats"] = _failed(err)
        else:
            stages["repeats"] = "skipped: " + ("not layered artwork" if kind != "layered" else "time limit reached")
        if kind != "mono" and (deadline is None or time.time() < deadline):
            from .tidy import reuse_motifs

            say("Finding repeated shapes")
            try:
                svg, motifs = reuse_motifs(svg)
                stages["motifs"] = "ok"
            except Exception as err:
                stages["motifs"] = _failed(err)
        else:
            stages["motifs"] = "skipped: " + ("one-colour image" if kind == "mono" else "time limit reached")
        from .tidy import compact_paths

        svg = compact_paths(svg)
        if box is not None:
            svg = place_on_page(svg, box, bg, W0, H0)
        else:  # display size = the input's size (coordinates may be finer)
            svg = re.sub(
                r'(<svg [^>]*?)\swidth="[^"]*"\s+height="[^"]*"',
                lambda m: f'{m.group(1)} width="{W0}" height="{H0}"',
                svg,
                count=1,
            )
        if transparent:
            svg = drop_page(svg, matte)
            if soft:
                try:
                    svg = apply_soft_alpha(svg, alpha)
                    stages["soft_alpha"] = "ok"
                except Exception as err:
                    stages["soft_alpha"] = _failed(err)
        svg = re.sub(r"<svg\b", f'<svg data-generator="progressive-layered-svg" data-kind="{kind}"', svg, count=1)
        seconds = time.time() - t0
    out = {
        "svg": svg,
        "kind": kind,
        "detected": info["kind"],
        "style": info.get("style"),
        "sec": round(seconds, 2),
        "width": W0,
        "height": H0,
        "cropped": list(box) if box else None,
        "transparent": transparent,
        "motifs": motifs["motifs"],
        "copies": motifs["copies"],
        "repeats": repeats["repeats"],
        "repeat_copies": repeats["copies"],
        "inks": (flat.get("palette") if flat.get("flat") else None),
        "text": text_found,
        "cleaned": (pre.get("prep") if pre.get("clean") else None),
        "quality": quality,
        "detail": detail,
        "stages": stages,
        "photo": photo,
        "sketch": sketch_report,
    }
    out.update(describe(svg))
    return out


def main():
    """Command line: convert one image file, write the SVG and print the stats as JSON."""
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Convert an image to an editable, layered SVG.")
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--mode", default="auto", choices=["auto", "mono", "lineart", "layered", "photo", "sketch"])
    ap.add_argument("--detail", default="normal", choices=["normal", "high"])
    ap.add_argument("--json", help="also write the stats (kind, layers, shapes, colours, seconds) to this file")
    args = ap.parse_args()
    with open(args.input, "rb") as f:
        result = convert(f.read(), args.mode, detail=args.detail)
    with open(args.output, "w", encoding="utf-8") as f:
        f.write(result.pop("svg"))
    print(json.dumps(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, os.getcwd())
    main()
