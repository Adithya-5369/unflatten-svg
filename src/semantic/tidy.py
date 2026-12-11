"""
Tidy the finished SVG code so it reads the way a designer would keep it.

Two passes work on the SVG text, so every converter route can use them:

  reuse_motifs   A shape that appears again and again (blossoms, petals, dots, stars, leaves, windows) is drawn once
                 in <defs> and placed with <use xlink:href transform="translate rotate scale">: edit one, and every
                 copy follows. A copy is replaced only when the template, moved onto it, covers the same pixels
                 (an IoU check), and the whole picture is rendered before and after: if it got visibly worse,
                 nothing is replaced.
  compact_paths  Shorter path data (implicit repeated commands, no redundant separators) and short colour codes.
                 The geometry is untouched.

The module also provides `colour_name`, a plain colour name for layer labels, and small SVG helpers (`_attr`,
`_canvas`, `_render`) that repeats.py shares.
"""

from __future__ import annotations

import io
import math
import re

import cv2
import numpy as np

_ELEM = re.compile(r"<(path|polygon)\b([^>]*?)/>")
_NUM = r"-?\d*\.?\d+(?:e[-+]?\d+)?"


def _attr(attrs: str, name: str) -> str | None:
    """Return the value of attribute `name` in an element's attribute text, or None."""
    m = re.search(r"\s" + name + r'="([^"]*)"', attrs)
    return m.group(1) if m else None


def _canvas(svg: str) -> tuple[float, float, float, float]:
    """Return the SVG's viewBox as (x, y, width, height)."""
    m = re.search(r'viewBox="([^"]+)"', svg)
    x, y, w, h = (float(v) for v in m.group(1).replace(",", " ").split())
    return x, y, w, h


def _render(svg: str, W: int, H: int) -> np.ndarray:
    """Render the SVG to a W x H RGB array on a white background."""
    import cairosvg
    from PIL import Image

    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=W, output_height=H, background_color="white")
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def _mask(tag: str, vb, W: int, H: int) -> np.ndarray:
    """Return the coverage (0..1) of one element on a W x H canvas showing viewBox `vb`."""
    import cairosvg
    from PIL import Image

    x, y, w, h = vb
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {w} {h}" width="{W}" height="{H}">{tag}</svg>'
    png = cairosvg.svg2png(bytestring=s.encode())
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] / 255.0


def _absolute_only(d: str) -> bool:
    """True when path data uses only absolute M, L, C, Q and Z commands (so it can be shifted number by number)."""
    return re.fullmatch(r"[\sMLCQZ\d.,eE+-]*", d) is not None and "M" in d


def _shift_d(d: str, dx: float, dy: float) -> str:
    """Move absolute path data (M L C Q Z) by (dx, dy), writing numbers with one decimal."""
    tokens = re.findall(r"[MLCQZ]|" + _NUM, d)
    out, n_coords = [], 0
    for t in tokens:
        if t in "MLCQZ":
            out.append(t)
            n_coords = 0
            continue
        v = float(t) + (dx if n_coords % 2 == 0 else dy)
        n_coords += 1
        out.append(f"{v:.1f}".rstrip("0").rstrip(".").replace("-0", "0") if abs(v) >= 0.05 else "0")
    return _join(out)


def _join(tokens: list[str]) -> str:
    """Join M/L/C/Q/Z commands and numbers, with a space only where two numbers would otherwise run together."""
    parts, prev = [], None
    for t in tokens:
        if t in "MLCQZ":
            parts.append(t)
        else:
            if prev is not None and prev not in "MLCQZ" and not t.startswith("-"):
                parts.append(" ")
            parts.append(t)
        prev = t
    return "".join(parts)


class _Shape:
    """One candidate shape for reuse: its source text, rendered coverage and moments.

    span: (start, end) of the element in the SVG text; attrs: its attribute text; tag: its path data or points;
    kind: "path" or "polygon"; m: coverage on the canvas; area: total coverage; c: centroid in canvas pixels;
    theta: main axis angle in degrees; elong: elongation (ratio of the axes); box: pixel bounding box.
    """

    __slots__ = ("span", "attrs", "tag", "kind", "fill", "m", "area", "c", "theta", "elong", "box")


def _describe(span, kind, attrs, vb, W, H) -> _Shape | None:
    """Render one path or polygon and measure it, or return None if it cannot be reused.

    Shapes with gradient fills, transforms, opacity, relative path commands, or a size outside 20 pixels to 5% of
    the canvas are skipped.
    """
    fill = _attr(attrs, "fill")
    if not fill or fill.startswith("url(") or "transform=" in attrs or "fill-opacity" in attrs or "opacity=" in attrs:
        return None
    geo = _attr(attrs, "d") if kind == "path" else _attr(attrs, "points")
    if not geo:
        return None
    if kind == "path" and not _absolute_only(geo):
        return None
    if kind == "path":
        fill_rule = _attr(attrs, "fill-rule")
        rule = f' fill-rule="{fill_rule}"' if fill_rule else ""
        tag = f'<path d="{geo}" fill="#000"{rule}/>'
    else:
        tag = f'<polygon points="{geo}" fill="#000"/>'
    m = _mask(tag, vb, W, H)
    area = float(m.sum())
    if area < 20 or area > 0.05 * W * H:
        return None
    ys, xs = np.nonzero(m > 0.02)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    patch = m[y0:y1, x0:x1]
    yy, xx = np.mgrid[y0:y1, x0:x1]
    cx, cy = float((patch * xx).sum() / area), float((patch * yy).sum() / area)
    mu20 = float((patch * (xx - cx) ** 2).sum() / area)
    mu02 = float((patch * (yy - cy) ** 2).sum() / area)
    mu11 = float((patch * (xx - cx) * (yy - cy)).sum() / area)
    lam = np.linalg.eigvalsh([[mu20, mu11], [mu11, mu02]])
    s = _Shape()
    s.span, s.attrs, s.kind, s.fill = span, attrs, kind, fill
    s.tag, s.m, s.area, s.box = geo, m, area, (x0, y0, x1, y1)
    s.c = (cx + 0.5, cy + 0.5)  # pixel centres -> canvas pixels
    s.theta = 0.5 * math.degrees(math.atan2(2 * mu11, mu20 - mu02))
    s.elong = float(math.sqrt(max(lam[1], 1e-9) / max(lam[0], 1e-9)))
    return s


def _warp_iou(a: _Shape, b: _Shape, rot: float, flip: bool, W: int, H: int, scale: float | None = None) -> float:
    """IoU of template a moved onto b.

    a is rotated by `rot` degrees about its centroid, optionally mirrored, scaled (by default by the square root of
    the area ratio) and moved onto b's centroid.
    """
    s = math.sqrt(b.area / a.area) if scale is None else scale
    t = math.radians(rot)
    c, si = math.cos(t) * s, math.sin(t) * s
    fx = -1.0 if flip else 1.0
    # Maps a's pixel coordinates to b's: p' = cb + R S F (p - ca).
    M = np.array([[c * fx, -si, 0.0], [si * fx, c, 0.0]])
    ca, cb = np.array(a.c) - 0.5, np.array(b.c) - 0.5
    M[:, 2] = cb - M[:, :2] @ ca
    x0, y0, x1, y1 = b.box
    pad = 3
    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad)
    M_crop = M.copy()
    M_crop[:, 2] -= [x0, y0]
    warped = cv2.warpAffine(a.m.astype(np.float32), M_crop, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)
    target = b.m[y0:y1, x0:x1]
    inter = np.minimum(warped, target).sum()
    union = np.maximum(warped, target).sum()
    return float(inter / max(union, 1e-9))


def _best_fit(a: _Shape, b: _Shape, W: int, H: int) -> tuple[float, float, bool]:
    """Find the best turn and mirror that put template a onto b; returns (iou, rotation in degrees, flip)."""
    if not (0.25 <= b.area / a.area <= 4.0):
        return 0.0, 0.0, False
    if abs(math.log(max(a.elong, 1.0) / max(b.elong, 1.0))) > 0.35:
        return 0.0, 0.0, False
    axis = a.elong > 1.3 and b.elong > 1.3
    best = (0.0, 0.0, False)
    for flip in (False, True):
        if axis:  # a clear main axis: two candidate angles each
            base = (b.theta + a.theta) if flip else (b.theta - a.theta)  # a mirror turns the axis angle to -theta
            rots = [base, base + 180.0]
        else:  # roundish: search the angle
            rots = [float(r) for r in range(0, 360, 15)]
        for r in rots:
            iou = _warp_iou(a, b, r, flip, W, H)
            if iou > best[0]:
                best = (iou, r, flip)
    if best[0] > 0.0 and not axis:  # refine the angle
        for d in (-7.5, -4, -2, 2, 4, 7.5):
            iou = _warp_iou(a, b, best[1] + d, best[2], W, H)
            if iou > best[0]:
                best = (iou, best[1] + d, best[2])
    return best


def _snap(a: _Shape, b: _Shape, iou: float, rot: float, flip: bool, W: int, H: int):
    """Round the placement to values a designer would type (rotate(90), scale 1, no mirror) if the fit stays as good.

    Returns (iou, rotation, flip, scale) of the first rounded placement within 0.01 IoU of the best one, else the
    original placement.
    """
    exact_scale = math.sqrt(b.area / a.area)
    scales = [1.0, exact_scale] if abs(exact_scale - 1) < 0.04 else [round(exact_scale, 2), exact_scale]
    angles = []
    for step in (90.0, 45.0, 15.0, 1.0):
        v = round(rot / step) * step
        if v not in angles:
            angles.append(v)
    for f in [False, True] if flip else [False]:
        for ang in angles + ([rot] if f == flip else []):
            for scale in scales:
                if f == flip and ang == rot and scale == exact_scale:
                    return iou, rot, flip, exact_scale
                v = _warp_iou(a, b, ang, f, W, H, scale)
                if v >= iou - 0.01:
                    return v, ang, f, scale
    return iou, rot, flip, exact_scale


def _f(v: float) -> str:
    """Format a coordinate with at most one decimal and no trailing zeros; tiny values become 0."""
    return f"{v:.1f}".rstrip("0").rstrip(".") if abs(v) >= 0.05 else "0"


def reuse_motifs(
    svg: str, iou_min: float = 0.88, min_copies: int = 3, max_shapes: int = 600, budget_de: float = 0.25
) -> tuple[str, dict]:
    """Replace repeated shapes by <use> copies of one template in <defs>.

    Shapes are clustered greedily, biggest first: a shape joins the first template it matches with IoU of at least
    `iou_min`. Clusters with at least `min_copies` members are rewritten. If the rendered picture changes by more
    than `budget_de` (mean Lab difference) overall, or more than 6 inside the replaced shapes, the pass is retried
    once with a stricter IoU of 0.94 and otherwise gives up.

    Returns (svg, {"motifs", "copies"}); the input SVG comes back unchanged when nothing is replaced.
    """
    stats = {"motifs": 0, "copies": 0}
    try:
        vb = _canvas(svg)
    except Exception:
        return svg, stats
    W = int(round(vb[2]))
    H = int(round(vb[3]))
    if W * H > 1400 * 1400 or W < 16 or H < 16:
        return svg, stats
    found = list(_ELEM.finditer(svg))
    if len(found) < min_copies or len(found) > max_shapes:
        return svg, stats
    shapes: list[_Shape] = []
    for m in found:
        before = svg[max(0, m.start() - 200) : m.start()]
        if '<g id="canvas"' in before and 'data-role="stage"' in before:
            continue
        s = _describe(m.span(), m.group(1), m.group(2), vb, W, H)
        if s is not None:
            shapes.append(s)
    if len(shapes) < min_copies:
        return svg, stats
    # Greedy clustering: biggest first; a shape joins the first template it matches.
    shapes.sort(key=lambda s: -s.area)
    clusters: list[tuple[_Shape, list[tuple[_Shape, float, bool, float]]]] = []
    for s in shapes:
        placed = False
        for template, members in clusters:
            iou, rot, flip = _best_fit(template, s, W, H)
            if iou >= iou_min:
                _, rot, flip, scale = _snap(template, s, iou, rot, flip, W, H)
                members.append((s, rot, flip, scale))
                placed = True
                break
        if not placed:
            clusters.append((s, [(s, 0.0, False, 1.0)]))
    clusters = [c for c in clusters if len(c[1]) >= min_copies]
    if not clusters:
        return svg, stats
    # Write each template in <defs>, centred on its centroid, and every copy as a <use>.
    replacements, defs = {}, []
    for n, (template, members) in enumerate(clusters, 1):
        motif_id = f"motif_{n}"
        cx, cy = template.c[0] + vb[0], template.c[1] + vb[1]
        if template.kind == "path":
            geo = _shift_d(template.tag, -cx, -cy)
            fill_rule = _attr(template.attrs, "fill-rule")
            defs.append(f'<path id="{motif_id}" d="{geo}"' + (f' fill-rule="{fill_rule}"' if fill_rule else "") + "/>")
        else:
            pts = [float(v) for v in re.findall(_NUM, template.tag)]
            geo = " ".join(_f(pts[j] - (cx if j % 2 == 0 else cy)) for j in range(len(pts)))
            defs.append(f'<polygon id="{motif_id}" points="{geo}"/>')
        for s, rot, flip, scale in members:
            tx, ty = s.c[0] + vb[0], s.c[1] + vb[1]
            transform = f"translate({_f(tx)} {_f(ty)})"
            r = ((rot + 180.0) % 360.0) - 180.0
            if abs(r) >= 0.5:
                transform += f" rotate({_f(r)})"
            if flip or abs(scale - 1) >= 0.01:
                scale_text = f"{scale:.3f}".rstrip("0").rstrip(".")
                transform += f" scale(-{scale_text} {scale_text})" if flip else f" scale({scale_text})"
            keep = "".join(f' {a}="{v}"' for a, v in re.findall(r'\s(id|data-[\w-]+)="([^"]*)"', s.attrs))
            replacements[s.span] = f'<use xlink:href="#{motif_id}" transform="{transform}"{keep} fill="{s.fill}"/>'
    out, last = [], 0
    for span in sorted(replacements):
        out.append(svg[last : span[0]])
        out.append(replacements[span])
        last = span[1]
    out.append(svg[last:])
    new = "".join(out)
    block = "".join(defs)
    if "<defs>" in new:
        new = new.replace("<defs>", "<defs>" + block, 1)
    else:
        new = re.sub(r"(<svg\b[^>]*>)", lambda m: m.group(1) + "\n  <defs>" + block + "</defs>", new, count=1)
    if "xmlns:xlink" not in new:  # xlink:href is read by every editor, old and new
        new = re.sub(r"<svg\b", '<svg xmlns:xlink="http://www.w3.org/1999/xlink"', new, count=1)
    # The picture must not get visibly worse.
    try:
        from skimage.color import rgb2lab

        a, b = _render(svg, W, H), _render(new, W, H)
        diff = np.linalg.norm(rgb2lab(a) - rgb2lab(b), axis=2)
        changed = np.zeros((H, W), bool)
        for s in (m[0] for _, mem in clusters for m in mem):
            x0, y0, x1, y1 = s.box
            changed[y0:y1, x0:x1] = True
        if diff[changed].mean() > 6.0 or diff.mean() > budget_de:
            if iou_min < 0.94:  # retry stricter once
                return reuse_motifs(
                    svg, iou_min=0.94, min_copies=min_copies, max_shapes=max_shapes, budget_de=budget_de
                )
            return svg, stats
    except Exception:
        return svg, stats
    stats = {"motifs": len(clusters), "copies": sum(len(m) for _, m in clusters)}
    return new, stats


# ------------------------------------------------------------------ compact code
def _compact_d(d: str) -> str:
    """Shorten path data: drop repeated commands and an explicit line-to right after a move-to."""
    tokens = re.findall(r"[A-Za-z]|" + _NUM, d)
    out, prev_cmd = [], None
    for t in tokens:
        if t.isalpha():
            if t == prev_cmd and t not in "MmZz":  # repeated command: implicit
                continue
            if t in "Ll" and prev_cmd in ("M", "m") and t == ("L" if prev_cmd == "M" else "l"):
                prev_cmd = t
                continue  # coordinates after M are line-tos already
            out.append(t)
            prev_cmd = t
        else:
            out.append(t)
    return _join_any(out)


def _join_any(tokens: list[str]) -> str:
    """Join any path commands and numbers, with a space only where two numbers would otherwise run together."""
    parts, prev = [], None
    for t in tokens:
        if t.isalpha():
            parts.append(t)
        else:
            if prev is not None and not prev.isalpha() and not t.startswith("-"):
                parts.append(" ")
            parts.append(t)
        prev = t
    return "".join(parts)


def _short_hex(m):
    """Regex callback: lower-case a #rrggbb colour and use the #rgb form when it is exact."""
    h = m.group(1).lower()
    return "#" + (h[0] + h[2] + h[4] if h[0] == h[1] and h[2] == h[3] and h[4] == h[5] else h)


def compact_paths(svg: str) -> str:
    """Write all path data and #rrggbb colours in the SVG in their shortest equivalent form."""
    svg = re.sub(r'(\sd=")([^"]+)(")', lambda m: m.group(1) + _compact_d(m.group(2)) + m.group(3), svg)
    svg = re.sub(r"#([0-9a-fA-F]{6})\b", _short_hex, svg)
    return svg


# ------------------------------------------------------------------ readable names
def colour_name(rgb) -> str:
    """Return a plain colour name a designer would use for a layer: red, dark blue, light grey, brown, ..."""
    import colorsys

    r, g, b = (float(v) / 255.0 for v in rgb[:3])
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    h *= 360.0
    if s < 0.15 or v < 0.12:  # no hue: black / greys / white
        if v < 0.18:
            return "black"
        if v < 0.45:
            return "dark grey"
        if v < 0.72:
            return "grey"
        if v < 0.93:
            return "light grey"
        return "white"
    if 10 <= h < 45 and v < 0.62:
        return "brown"
    names = [
        (15, "red"),
        (40, "orange"),
        (68, "yellow"),
        (160, "green"),
        (195, "teal"),
        (255, "blue"),
        (290, "purple"),
        (340, "pink"),
        (361, "red"),
    ]
    base = next(n for limit, n in names if h < limit)
    if base == "red" and s < 0.5 and v > 0.8:
        base = "pink"
    if v < 0.4:
        return "dark " + base
    if s < 0.4 and v > 0.85 and base != "pink":
        return "light " + base
    return base
