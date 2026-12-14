"""
Rebuild repeated objects as reusable shapes instead of painted blobs.

A picture full of small repeated things (blossoms, flowers, stars, dots) comes out of the colour regions as merged
blobs: the pixels are right, but there is no "blossom" a designer can pick up. `rebuild_repeats(svg, rgb)` finds the
repeated object in the input image itself and rebuilds it the way a designer would, one colour family at a time:

  1. Find:  centres of the small, similar-sized blobs of one colour (peaks of the distance to the colour's edge).
  2. Learn: the object's outline from the clean, isolated copies. The boundary radius is sampled on rays around the
            centre; its k-fold symmetry (5 petals -> k = 5) is read from the Fourier spectrum, and the average
            outline keeps only the symmetric harmonics, so the template is a perfect flower rather than a noisy
            average. A centre of a different shade becomes a dot (the heart). Copies too small to show their
            outline (petals under a pixel deep) but ragged rather than round are drawn as a 5-petal blossom of
            round Bezier lobes with a darker heart; truly round copies stay circles.
  3. Place: the template on every copy (position, size, turn) by analysis by synthesis. The placement that covers
            the most unexplained pixels of that colour and the fewest others wins; the pixels it covers then count
            as explained, so a cluster of touching blossoms splits into separate blossoms.
  4. Swap:  the blob paths that the copies explain are removed, and the copies go into one named group of
            <use xlink:href="#flower" transform="translate rotate scale" fill="..."/>: edit one, and all follow.

Each swap is checked by rendering the whole picture before and after; if the copies make it clearly worse, that
colour is left unchanged. The method is deterministic and needs no training.
"""

from __future__ import annotations

import math
import re

import cv2
import numpy as np

from .tidy import _attr, _canvas, _render, colour_name

NB = 72  # boundary samples around a centre


def _lab(rgb: np.ndarray) -> np.ndarray:
    """Convert RGB values (0..255, any shape ending in 3) to CIE Lab with L in 0..100."""
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]


def _hex2rgb(h: str) -> np.ndarray | None:
    """Parse #rgb or #rrggbb into a float RGB array, or None if it is not a hex colour."""
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        return None
    return np.array([int(h[i : i + 2], 16) for i in (0, 2, 4)], float)


def _fill_rgb(fill: str, svg: str) -> np.ndarray | None:
    """RGB of a fill value; a gradient reference gives the mean of its stop colours."""
    if fill is None:
        return None
    if fill.startswith("url(#"):
        gradient_id = fill[5:-1]
        m = re.search(
            r'<(?:linear|radial)Gradient[^>]*\sid="'
            + re.escape(gradient_id)
            + r'"[^>]*>(.*?)</(?:linear|radial)Gradient>',
            svg,
            re.S,
        )
        if not m:
            return None
        stops = [_hex2rgb(c) for c in re.findall(r'stop-color="([^"]+)"', m.group(1))]
        stops = [c for c in stops if c is not None]
        return np.mean(stops, 0) if stops else None
    return _hex2rgb(fill)


def _profile(alpha: np.ndarray, cx: float, cy: float, rmax: float) -> np.ndarray:
    """Boundary radius along NB rays from (cx, cy): the first step where coverage drops below 0.5 (else rmax)."""
    angles = np.linspace(0, 2 * np.pi, NB, endpoint=False)
    radii = np.arange(0, rmax, 0.25)
    xs = cx + np.cos(angles)[:, None] * radii[None]
    ys = cy + np.sin(angles)[:, None] * radii[None]
    samples = cv2.remap(
        alpha.astype(np.float32), xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderValue=0
    )
    out = np.empty(NB)
    for i in range(NB):
        below = np.nonzero(samples[i] < 0.5)[0]
        out[i] = radii[below[0]] if len(below) else rmax
    return out


def _outline(rho: np.ndarray, k: int) -> np.ndarray:
    """Keep harmonics 0, k, 2k and 3k of a boundary profile, giving a perfectly k-fold symmetric outline."""
    spectrum = np.fft.rfft(rho)
    keep = np.zeros_like(spectrum)
    keep[0] = spectrum[0]
    if k:
        for j in range(k, min(len(spectrum), 3 * k + 1), k):
            keep[j] = spectrum[j]
    return np.fft.irfft(keep, len(rho))


def _rot_profile(rho: np.ndarray, ang: float) -> np.ndarray:
    """Profile of the outline turned by `ang` radians."""
    angles = np.linspace(0, 2 * np.pi, NB, endpoint=False)
    return np.interp((angles - ang) % (2 * np.pi), np.r_[angles, 2 * np.pi], np.r_[rho, rho[0]])


def _poly(rho: np.ndarray, cx: float, cy: float, s: float, ang: float) -> np.ndarray:
    """Outline points (NB x 2) of profile `rho` at centre (cx, cy), scale `s` and turn `ang`."""
    angles = np.linspace(0, 2 * np.pi, NB, endpoint=False) + ang
    return np.stack([cx + s * rho * np.cos(angles), cy + s * rho * np.sin(angles)], 1)


def _raster(rho, s, ang, pad=2):
    """Template mask at scale `s` and turn `ang`, centred in a small patch; returns (mask, half-size)."""
    R = int(math.ceil(s * rho.max())) + pad
    img = np.zeros((2 * R + 1, 2 * R + 1), np.uint8)
    points = _poly(rho, R, R, s, ang) * 4  # quarter-pixel precision (shift=2)
    cv2.fillPoly(img, [np.round(points).astype(np.int32)], 1, cv2.LINE_8, shift=2)
    return img.astype(bool), R


def _flower(k: int, rv: float = 0.5, rt: float = 1.0, spread: float = 0.08):
    """Draw a k-petal flower the way a designer would: one round cubic lobe per petal, valley to valley.

    rv is the valley radius, rt the petal tip radius and `spread` how far the lobe's handles lean apart. Returns
    (list of cubic segments (P0, C1, C2, P3), boundary profile over NB angles).
    """
    per = 2 * np.pi / k
    segs = []
    for i in range(k):
        v0, v1 = (i - 0.5) * per, (i + 0.5) * per
        P0 = rv * np.array([math.cos(v0), math.sin(v0)])
        P3 = rv * np.array([math.cos(v1), math.sin(v1)])
        a1, a2 = v0 + spread * per, v1 - spread * per
        u1, u2 = np.array([math.cos(a1), math.sin(a1)]), np.array([math.cos(a2), math.sin(a2)])
        bisector = np.array([math.cos(i * per), math.sin(i * per)])
        # Handle length that puts the midpoint of the lobe at radius rt.
        lam = (8 * rt - 4 * rv * math.cos(per / 2)) / (3 * (u1 @ bisector + u2 @ bisector))
        segs.append((P0, lam * u1, lam * u2, P3))
    pts = []
    for P0, C1, C2, P3 in segs:
        for t in np.linspace(0, 1, 40, endpoint=False):
            pts.append((1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * C1 + 3 * (1 - t) * t**2 * C2 + t**3 * P3)
    pts = np.array(pts)
    ang = np.arctan2(pts[:, 1], pts[:, 0]) % (2 * np.pi)
    rad = np.hypot(pts[:, 0], pts[:, 1])
    order = np.argsort(ang)
    angles = np.linspace(0, 2 * np.pi, NB, endpoint=False)
    rho = np.interp(angles, ang[order], rad[order], period=2 * np.pi)
    return segs, rho


def _flower_d(segs, scale: float) -> str:
    """Path data for the cubic segments from _flower, scaled by `scale`."""

    def num(v):
        return f"{v:.2f}".rstrip("0").rstrip(".")

    def point(p):
        return f"{num(p[0] * scale)} {num(p[1] * scale)}"

    return "M" + point(segs[0][0]) + "".join(f"C{point(c1)} {point(c2)} {point(p3)}" for _, c1, c2, p3 in segs) + "Z"


def _bezier_d(pts: np.ndarray, nd: int = 1) -> str:
    """Path data for a closed Catmull-Rom curve through `pts`, as cubic Beziers with `nd` decimals."""
    n = len(pts)

    def num(v):
        text = f"{v:.{nd}f}"
        return text.rstrip("0").rstrip(".") if "." in text else text

    d = [f"M{num(pts[0][0])} {num(pts[0][1])}"]
    for i in range(n):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        c1 = p1 + (p2 - p0) / 6
        c2 = p2 - (p3 - p1) / 6
        d.append(f"C{num(c1[0])} {num(c1[1])} {num(c2[0])} {num(c2[1])} {num(p2[0])} {num(p2[1])}")
    return "".join(d) + "Z"


def _elements(svg: str):
    """Yield (start, end, tag, fill) of every self-closed, unstroked path/polygon/circle/ellipse/rect element."""
    for m in re.finditer(r"<(path|polygon|circle|ellipse|rect)\b([^>]*?)/>", svg):
        if " stroke-width=" in m.group(2):
            continue
        yield m.start(), m.end(), m.group(0), _attr(m.group(2), "fill")


def _elem_mask(tag: str, vb, W: int, H: int) -> np.ndarray:
    """Render one element alone, painted black, and return the W x H mask of the pixels it covers."""
    import io

    import cairosvg
    from PIL import Image

    t = re.sub(r'\sfill="[^"]*"', "", tag)
    t = re.sub(r'\s(opacity|fill-opacity)="[^"]*"', "", t)
    t = t.replace("/>", ' fill="#000"/>', 1)
    x, y, w, h = vb
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {w} {h}" width="{W}" height="{H}">{t}</svg>'
    png = cairosvg.svg2png(bytestring=s.encode())
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 127


def _drop_empty_groups(svg: str) -> str:
    """Remove empty <g> elements, repeatedly, until none is left."""
    while True:
        new = re.sub(r"<g\b[^>]*>\s*</g>", "", svg)
        if new == svg:
            return svg
        svg = new


def _same_family(a: np.ndarray, b: np.ndarray) -> bool:
    """True for close Lab colours, or shades of one strong hue (a red and its dark red are one paint, one family)."""
    if np.linalg.norm(a - b) < 22:
        return True
    chroma_a, chroma_b = np.hypot(a[1], a[2]), np.hypot(b[1], b[2])
    if chroma_a > 30 and chroma_b > 30:
        hue_diff = abs((math.degrees(math.atan2(a[2], a[1]) - math.atan2(b[2], b[1])) + 180) % 360 - 180)
        return hue_diff < 20 and abs(a[0] - b[0]) < 40
    return False


def _families(svg: str, bg_lab: np.ndarray) -> list[np.ndarray]:
    """Distinct fill colours (Lab) used in the SVG, merged into families; the background and near-white are left out."""
    colours = []
    for _, _, _tag, fill in _elements(svg):
        c = _fill_rgb(fill, svg)
        if c is not None:
            colours.append(c)
    if not colours:
        return []
    labs = _lab(np.array(colours)[None])[0]
    families: list[tuple[np.ndarray, int]] = []
    for c in labs:
        for i, (mean, count) in enumerate(families):
            if _same_family(c, mean):
                families[i] = ((mean * count + c) / (count + 1), count + 1)
                break
        else:
            families.append((c, 1))
    return [mean for mean, count in families if np.linalg.norm(mean - bg_lab) > 25 and mean[0] < 92]


def _find(mask: np.ndarray, side: int):
    """Find blob centres and radii in one colour mask.

    Centres are peaks of the distance transform. Only radii around the dominant radius (the mode of an
    area-weighted log histogram) are kept. Returns (centres as x, y; radii; mode radius), or None when fewer than
    12 blobs qualify.
    """
    from skimage.feature import peak_local_max

    dist = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 5)
    peaks = peak_local_max(dist, min_distance=2, threshold_abs=1.5, exclude_border=False)
    if len(peaks) < 12:
        return None
    r = dist[peaks[:, 0], peaks[:, 1]]
    small = r < 0.04 * side
    if small.sum() < 12:
        return None
    hist, edges = np.histogram(np.log(r[small]), bins=12, weights=r[small] ** 2)
    j = int(np.argmax(hist))
    mode = float(np.exp((edges[j] + edges[j + 1]) / 2))
    keep = small & (r > 0.55 * mode) & (r < 1.8 * mode)
    if keep.sum() < 12:
        return None
    return peaks[keep][:, ::-1].astype(float), r[keep], mode


def _learn(alpha, centres, radii, lab, mask):
    """Learn the template outline (in units of the inner radius) and its symmetry from the isolated copies.

    Returns a dict with "k" (symmetry, 0 for round), "rho" (outline profile), "n" (copies learned from), "heart"
    (heart radius, 0 for none), "assumed" (petal outline assumed rather than seen), "fit", "heart_lab" and
    "strength"; or None when there are too few clean copies or they are not one shape.
    """
    from scipy.spatial import cKDTree

    tree = cKDTree(centres)
    d, _ = tree.query(centres, k=2)
    isolated = d[:, 1] > 3.2 * radii
    if isolated.sum() < 4:
        isolated = d[:, 1] > 2.6 * radii
    if isolated.sum() < 4:
        return None
    profs = []
    for (x, y), r in zip(centres[isolated], radii[isolated]):
        # Refine the centre: the centroid of the coverage inside 2.5 r.
        x0, y0 = int(max(0, x - 3 * r)), int(max(0, y - 3 * r))
        win = alpha[y0 : int(y + 3 * r) + 1, x0 : int(x + 3 * r) + 1]
        yy, xx = np.mgrid[y0 : y0 + win.shape[0], x0 : x0 + win.shape[1]]
        w = win * (((xx - x) ** 2 + (yy - y) ** 2) < (2.5 * r) ** 2)
        if w.sum() < 1:
            continue
        cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
        rho = _profile(alpha, cx, cy, 3.5 * r) / r
        if rho.max() >= 3.4:  # touches something: not a clean copy
            continue
        profs.append((rho, cx, cy, r))
    if len(profs) < 4:
        return None
    spec = np.mean([np.abs(np.fft.rfft(p[0] - p[0].mean())) for p in profs], 0)
    # k-fold symmetry only when the data shows it: a clear peak in the outline spectrum, above its neighbours.
    # A small or blurry copy, with petals under a pixel deep, shows none and stays a round shape.
    norm = np.mean([p[0].mean() for p in profs]) * NB / 2
    k = max(range(3, 9), key=lambda j: spec[j] / max(spec[j - 1], spec[j + 1]))
    if spec[k] / norm < 0.08 or spec[k] < 1.5 * max(spec[k - 1], spec[k + 1]):
        k = 0
    aligned = []
    for rho, *_ in profs:
        if k:
            phase = np.angle(np.fft.rfft(rho)[k])
            rho = _rot_profile(rho, phase / k)  # first tip at angle 0
        aligned.append(rho)
    tmpl = _outline(np.median(aligned, 0), k)

    def fit(t0):
        """How well the clean copies match an outline: median area overlap, each at its best size."""
        scores = []
        for rho in aligned:
            t = t0 * np.sqrt((rho**2).mean() / (t0**2).mean())
            scores.append((np.minimum(rho, t) ** 2).sum() / (np.maximum(rho, t) ** 2).sum())
        return float(np.median(scores))

    q = fit(tmpl)
    if q < 0.66:  # the copies are not one shape
        return None
    assumed = False
    if k == 0 and q < 0.88:
        # Round-ish but ragged, many of them, too small to show their own outline: a designer draws a flower here.
        # Size, place, turn and colour still come from each copy; only the petal outline (5, the common blossom)
        # is assumed. Truly round copies (q >= 0.88: dots, bubbles, berries) stay circles.
        k, assumed = 5, True
        shape = _flower(k)[1]
        tmpl = shape * np.sqrt((tmpl**2).mean() / (shape**2).mean())
    # A darker (or lighter) heart: compare the colour near the centre with the colour of the body.
    inner, outer = [], []
    for _rho, cx, cy, r in profs:
        yy, xx = np.mgrid[int(cy - 3 * r) : int(cy + 3 * r) + 1, int(cx - 3 * r) : int(cx + 3 * r) + 1]
        yy = np.clip(yy, 0, mask.shape[0] - 1)
        xx = np.clip(xx, 0, mask.shape[1] - 1)
        dd = np.hypot(xx - cx, yy - cy) / r
        inner.append(lab[yy, xx][(dd < 0.45)].mean(0))
        body = (dd > 0.6) & (dd < 0.95 * tmpl.min()) | ((dd > 0.6) & (dd < 1.0) & mask[yy, xx])
        outer.append(lab[yy, xx][body].mean(0))
    li, lo = np.mean(inner, 0), np.mean(outer, 0)
    # A flower a designer draws gets its heart when the centre is a different shade at all.
    heart = (0.26 if assumed else 0.38) if (assumed or np.linalg.norm(li - lo) > 12) else 0
    if assumed and li[0] > lo[0] - 8:  # a drawn blossom always has its heart, and a heart reads darker
        li = li.copy()
        li[0] = min(li[0], lo[0]) - 9
    return {
        "k": k,
        "rho": tmpl,
        "n": len(profs),
        "heart": heart,
        "assumed": assumed,
        "fit": round(q, 3),
        "heart_lab": li,
        "strength": float(spec[k] / norm) if k else 0.0,
    }


def _place(mask, centres, radii, template, mode):
    """Put the template on every copy; returns a list of (cx, cy, scale, turn) in image pixels.

    Greedy: the best-explaining placement goes first, and the pixels it explains stop counting. Then the colour that
    is still unexplained is searched again (a pile of touching blossoms has one wide peak, not one per blossom),
    until no new copy fits.
    """
    from skimage.feature import peak_local_max

    rho, k = template["rho"], template["k"]
    period = 2 * np.pi / k if k else 2 * np.pi
    turns = np.linspace(0, period, 8, endpoint=False) if k else [0.0]
    H, W = mask.shape
    todo = mask.copy()
    n_labels, labels, cc_stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    for j in range(1, n_labels):  # big solid areas (a sun, a sky band) are not piles of copies
        if cc_stats[j, 4] > 0.01 * H * W:
            x, y, w, h = cc_stats[j, 0], cc_stats[j, 1], cc_stats[j, 2], cc_stats[j, 3]
            comp = (labels[y : y + h, x : x + w] == j).astype(np.uint8)
            contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(np.vstack(contours)))
            if hull > 0 and cc_stats[j, 4] / hull > 0.8:
                todo[labels == j] = False
    allowed = todo.copy()
    bank = {}
    res = []

    def mask_at(s, a):
        """Cached template raster at scale s and turn a."""
        key = (round(s * 4), round(a, 3))
        if key not in bank:
            bank[key] = _raster(rho, s, a)
        return bank[key]

    def separate(cx, cy, s):
        """A copy is a separate object: just outside its outline there is something else."""
        ring, ring_half = mask_at(s * 1.45, 0)
        core, core_half = mask_at(s * 1.12, 0)
        y0, x0 = cy - ring_half, cx - ring_half
        if y0 < 0 or x0 < 0 or y0 + ring.shape[0] > H or x0 + ring.shape[1] > W:
            return True
        inner = np.zeros_like(ring)
        o = ring_half - core_half
        inner[o : o + core.shape[0], o : o + core.shape[1]] = core
        band = ring & ~inner
        return not band.any() or mask[y0 : y0 + ring.shape[0], x0 : x0 + ring.shape[1]][band].mean() <= 0.97

    def attempt(x, y, r, step):
        """Try sizes, turns and small shifts around (x, y); place the best copy if it explains enough."""
        best = None
        for size_factor in (0.85, 1.0, 1.15, 1.3, 1.45):
            s = r * size_factor
            for a in turns:
                m, R = mask_at(s, a)
                for dy in (-step, 0, step):
                    for dx in (-step, 0, step):
                        cx, cy = int(round(x)) + dx, int(round(y)) + dy
                        y0, x0 = cy - R, cx - R
                        if y0 < 0 or x0 < 0 or y0 + m.shape[0] > H or x0 + m.shape[1] > W:
                            continue
                        gain = (todo[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]] & m).sum()
                        outside = (m & ~mask[y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]]).sum()
                        score = gain - 1.2 * outside
                        if best is None or score > best[0]:
                            best = (score, gain, outside, m.sum(), cx, cy, s, a, m, R)
        if best is None:
            return False
        score, gain, outside, area, cx, cy, s, a, m, R = best
        if gain < 0.45 * area or outside > 0.3 * area or not separate(cx, cy, s):
            return False
        todo[cy - R : cy - R + m.shape[0], cx - R : cx - R + m.shape[1]] &= ~m
        res.append((cx, cy, s, a))
        return True

    for i in np.argsort(-radii):
        x, y = centres[i]
        if todo[int(y), int(x)]:
            attempt(x, y, min(radii[i], 1.3 * mode), 1)
    for _ in range(4):  # what is left: touching copies inside one wide blob
        dist = cv2.distanceTransform(todo.astype(np.uint8), cv2.DIST_L2, 5)
        peaks = peak_local_max(
            dist, min_distance=max(2, int(mode * 0.8)), threshold_abs=0.55 * mode, exclude_border=False
        )
        added = sum(attempt(x, y, mode, 2) for y, x in peaks if allowed[y, x])
        if not added:
            break
    return res


def rebuild_repeats(svg: str, rgb: np.ndarray, budget_de: float = 2.0) -> tuple[str, dict]:
    """Replace repeated small objects in the SVG with <use> copies of one learned template.

    Args:
        svg: the SVG to improve.
        rgb: the input picture (any size; it is mapped onto the SVG's viewBox).
        budget_de: how much worse (mean Lab difference) the whole render may get; the area around the copies may
            get up to three times this.

    Returns:
        (svg, stats) with stats {"repeats", "copies"} and, when a colour was tried, a "checks" list.
    """
    stats = {"repeats": 0, "copies": 0}
    vb = _canvas(svg)
    H, W = rgb.shape[:2]
    side = min(H, W)
    sx = vb[2] / W
    lab = _lab(rgb)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg_lab = np.median(border, 0)
    fams = _families(svg, bg_lab)
    if not fams:
        return svg, stats
    dist = np.stack([np.linalg.norm(lab - f, axis=2) for f in fams], 0)
    groups = []
    out = svg
    for fi, f in enumerate(fams):
        d = dist[fi]
        # Soft membership of this colour, only where no other family is clearly closer.
        nearest_other = np.min(np.where(np.arange(len(fams))[:, None, None] == fi, 1e9, dist), 0)
        alpha = np.clip((45 - d) / 25, 0, 1) * (d < nearest_other + 15)
        colour_mask = alpha > 0.5
        if colour_mask.sum() < 200:
            continue
        found = _find(colour_mask, side)
        if found is None:
            continue
        centres, radii, mode = found
        template = _learn(alpha, centres, radii, lab, colour_mask)
        if template is None:
            continue
        place = _place(colour_mask, centres, radii, template, mode)
        if len(place) < 8:
            continue
        # One object repeated has roughly one size: petals, buds and odd bits stay as they were drawn.
        sizes = np.array([p[2] for p in place])
        med = np.median(sizes)
        place = [p for p in place if 0.6 * med <= p[2] <= 1.6 * med]
        if len(place) < 8:
            continue
        # Copy colours: the median colour under each copy, then at most 3 shades.
        cols = []
        for cx, cy, s, a in place:
            m, R = _raster(template["rho"], s, a)
            ys, xs = np.nonzero(m)
            ys, xs = ys + cy - R, xs + cx - R
            inside = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            ys, xs = ys[inside], xs[inside]
            sel = colour_mask[ys, xs]
            cols.append(np.median(rgb[ys[sel], xs[sel]].astype(float), 0) if sel.any() else rgb[cy, cx].astype(float))
        cols = np.array(cols, np.float32)
        n_shades = min(3, len(cols))
        _, shade_of, shades = cv2.kmeans(
            cols,
            n_shades,
            None,
            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5),
            3,
            cv2.KMEANS_PP_CENTERS,
        )
        hexes = ["#{:02x}{:02x}{:02x}".format(*(int(v) for v in c)) for c in np.clip(shades, 0, 255)]
        k = template["k"]
        name = {0: "dot", 5: "blossom", 6: "flower", 4: "flower", 3: "trefoil"}.get(k, "star" if k >= 7 else "flower")
        tid = f"{name}_{fi + 1}" if any(name in g for g in groups) else name
        groups.append(tid)
        # The template is drawn in viewBox units, centred at the origin, with a unit inner radius at scale 1.
        unit = 4.0  # template drawn at radius ~4 (readable numbers), copies scale it
        if template.get("assumed"):
            segs, flower_rho = _flower(k)
            body = f'<path d="{_flower_d(segs, unit * template["rho"].max() / flower_rho.max())}"/>'
        elif k:
            body = f'<path d="{_bezier_d(_poly(template["rho"], 0, 0, unit, 0), 2)}"/>'
        else:
            body = f'<circle r="{unit * template["rho"].mean():.2f}"/>'
        if template["heart"]:
            hl = template["heart_lab"]
            lab_u8 = np.uint8([[[hl[0] * 255 / 100, hl[1] + 128, hl[2] + 128]]])
            heart_rgb = [int(v) for v in cv2.cvtColor(lab_u8, cv2.COLOR_LAB2RGB)[0, 0]]
            heart_hex = "#{:02x}{:02x}{:02x}".format(*heart_rgb)
            body += f'<circle r="{template["heart"] * unit:.2f}" fill="{heart_hex}"/>'
        tdef = f'<g id="{tid}" data-role="motif" data-symmetry="{k}">{body}</g>'
        uses = []
        for (cx, cy, s, a), shade in zip(place, shade_of.ravel()):
            sc = s / unit * sx
            deg = math.degrees(a) % (360 / k) if k else 0
            tr = (
                f"translate({cx * sx:.1f} {cy * sx:.1f})" + (f" rotate({deg:.0f})" if deg else "") + f" scale({sc:.2f})"
            )
            tr = re.sub(r"\.0(?=[ )])", "", tr)
            uses.append(f'<use xlink:href="#{tid}" transform="{tr}" fill="{hexes[shade]}"/>')
        # Which existing paths do the copies explain?
        cover = np.zeros((H, W), np.uint8)
        for cx, cy, s, a in place:
            outline = np.round(_poly(template["rho"], cx, cy, s * 1.1, a) * 4).astype(np.int32)
            cv2.fillPoly(cover, [outline], 1, cv2.LINE_8, shift=2)
        cover = cover.astype(bool)
        drop = []
        for start, end, tag, fill in _elements(out):
            c = _fill_rgb(fill, out)
            if c is None or 'data-role="motif"' in tag:
                continue
            if np.linalg.norm(_lab(c[None, None])[0, 0] - f) > 30:
                continue
            elem = _elem_mask(tag, vb, W, H)
            elem_area = elem.sum()
            if elem_area == 0 or elem_area > 0.05 * H * W:
                continue
            if (elem & cover).sum() >= 0.6 * elem_area:
                drop.append((start, end))
        if not drop:
            continue
        cand = out
        last = drop[-1][1]
        label = f"{colour_name(cols.mean(0))} {tid}s"
        group = (
            f'\n<g id="{tid}s" data-role="object" data-object="{tid}s" data-label="{label}">' + "".join(uses) + "</g>"
        )
        cand = cand[:last] + group + cand[last:]
        for start, end in reversed(drop):
            cand = cand[:start] + cand[end:]
        cand = _drop_empty_groups(cand)
        if "<defs>" in cand:
            cand = cand.replace("<defs>", "<defs>" + tdef, 1)
        else:
            cand = re.sub(r"(<svg\b[^>]*>)", r"\1<defs>" + tdef.replace("\\", "\\\\") + "</defs>", cand, count=1)
        if "xmlns:xlink" not in cand:
            cand = cand.replace("<svg ", '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1)
        # Render check: the copies may cost a little (outline instead of paint), not a lot.
        before = _render(out, W, H).astype(np.float32)
        after = _render(cand, W, H).astype(np.float32)
        e0 = np.linalg.norm(_lab(before) - lab, axis=2)
        e1 = np.linalg.norm(_lab(after) - lab, axis=2)
        area = cover | (np.abs(after - before).sum(2) > 8)
        inc = float((e1 - e0)[area].mean()) if area.any() else 0.0
        stats.setdefault("checks", []).append(
            {
                "motif": tid,
                "k": k,
                "copies": len(place),
                "dropped": len(drop),
                "learned_from": template["n"],
                "local_dE_increase": round(inc, 2),
                "global_dE": [round(float(e0.mean()), 3), round(float(e1.mean()), 3)],
            }
        )
        if inc > budget_de * 3 or e1.mean() - e0.mean() > budget_de:
            continue
        out = cand
        stats["repeats"] += 1
        stats["copies"] += len(place)
    return out, stats
