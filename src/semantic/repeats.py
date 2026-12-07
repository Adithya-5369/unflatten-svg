"""
Repeated objects drawn as shapes, not paint.

A picture full of small repeated things (blossoms, flowers, stars, dots) comes out of colour regions as merged blobs:
the pixels are right, but there is no "blossom" a designer can pick up. This step finds the repeated object in the
image itself and rebuilds it the way a designer would:

  1. find   centres of the small, similar-sized blobs of one colour (peaks of the distance to the colour's edge);
  2. learn  the object's outline from the clean, isolated copies: the boundary radius around the centre, its k-fold
            symmetry (5 petals -> k = 5) from the Fourier spectrum, then the average outline with only the symmetric
            harmonics kept, so the template is a perfect flower, not a noisy average; a darker centre becomes a dot;
            copies too small to show their outline (petals under a pixel deep) but ragged, not round, are drawn as
            a 5-petal blossom of round Bezier lobes with a darker heart, the way a designer would; truly round copies
            stay circles;
  3. place  the template on every copy (position, size, turn) by analysis by synthesis: the placement that covers the
            most unexplained pixels of that colour and the fewest others wins; covered pixels are then explained, so a
            cluster of touching blossoms splits into separate blossoms;
  4. swap   the blob paths that the copies explain are removed; the copies go in one named group of
            <use xlink:href="#flower" transform="translate rotate scale" fill="..."/>, edit one, all follow.

Checked by rendering: the whole picture before and after; if the copies make it clearly worse, nothing changes.
Training-free, deterministic.
"""
from __future__ import annotations
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2

from .tidy import _attr, _canvas, _render, colour_name

NB = 72                                    # boundary samples around a centre


def _lab(rgb: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(rgb.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32) * [100 / 255, 1, 1] - [0, 128, 128]


def _hex2rgb(h: str) -> Optional[np.ndarray]:
    h = h.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if not re.fullmatch(r"[0-9a-fA-F]{6}", h):
        return None
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float)


def _fill_rgb(fill: str, svg: str) -> Optional[np.ndarray]:
    if fill is None:
        return None
    if fill.startswith("url(#"):
        gid = fill[5:-1]
        m = re.search(r'<(?:linear|radial)Gradient[^>]*\sid="' + re.escape(gid) + r'"[^>]*>(.*?)</(?:linear|radial)Gradient>', svg, re.S)
        if not m:
            return None
        cs = [_hex2rgb(c) for c in re.findall(r'stop-color="([^"]+)"', m.group(1))]
        cs = [c for c in cs if c is not None]
        return np.mean(cs, 0) if cs else None
    return _hex2rgb(fill)


def _profile(alpha: np.ndarray, cx: float, cy: float, rmax: float) -> np.ndarray:
    """boundary radius along NB rays from (cx, cy): the first step where coverage drops below 0.5"""
    ts = np.linspace(0, 2 * np.pi, NB, endpoint=False)
    rs = np.arange(0, rmax, 0.25)
    xs = cx + np.cos(ts)[:, None] * rs[None]
    ys = cy + np.sin(ts)[:, None] * rs[None]
    v = cv2.remap(alpha.astype(np.float32), xs.astype(np.float32), ys.astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
    out = np.empty(NB)
    for i in range(NB):
        below = np.nonzero(v[i] < 0.5)[0]
        out[i] = rs[below[0]] if len(below) else rmax
    return out


def _outline(rho: np.ndarray, k: int, n: int = 0) -> np.ndarray:
    """keep harmonics 0, k, 2k, 3k of a boundary profile: a perfectly k-fold symmetric outline"""
    F = np.fft.rfft(rho)
    keep = np.zeros_like(F)
    keep[0] = F[0]
    if k:
        for j in range(k, min(len(F), 3 * k + 1), k):
            keep[j] = F[j]
    return np.fft.irfft(keep, len(rho))


def _rot_profile(rho: np.ndarray, ang: float) -> np.ndarray:
    """profile of the outline turned by ang (radians)"""
    ts = np.linspace(0, 2 * np.pi, NB, endpoint=False)
    return np.interp((ts - ang) % (2 * np.pi), np.r_[ts, 2 * np.pi], np.r_[rho, rho[0]])


def _poly(rho: np.ndarray, cx: float, cy: float, s: float, ang: float) -> np.ndarray:
    ts = np.linspace(0, 2 * np.pi, NB, endpoint=False) + ang
    return np.stack([cx + s * rho * np.cos(ts), cy + s * rho * np.sin(ts)], 1)


def _raster(rho, s, ang, pad=2):
    """template mask at scale s and turn ang, centred in a small patch; returns (mask, half-size)"""
    R = int(math.ceil(s * rho.max())) + pad
    img = np.zeros((2 * R + 1, 2 * R + 1), np.uint8)
    p = _poly(rho, R, R, s, ang) * 4
    cv2.fillPoly(img, [np.round(p).astype(np.int32)], 1, cv2.LINE_8, shift=2)
    return img.astype(bool), R


def _flower(k: int, rv: float = 0.5, rt: float = 1.0, spread: float = 0.08):
    """a k-petal flower as a designer draws it: one round cubic lobe per petal, valley to valley.
    Returns (control polygon list of cubic segments, boundary profile over NB angles)."""
    per = 2 * np.pi / k
    segs = []
    for i in range(k):
        v0, v1 = (i - 0.5) * per, (i + 0.5) * per
        P0 = rv * np.array([math.cos(v0), math.sin(v0)])
        P3 = rv * np.array([math.cos(v1), math.sin(v1)])
        a1, a2 = v0 + spread * per, v1 - spread * per
        u1, u2 = np.array([math.cos(a1), math.sin(a1)]), np.array([math.cos(a2), math.sin(a2)])
        bis = np.array([math.cos(i * per), math.sin(i * per)])
        lam = (8 * rt - 4 * rv * math.cos(per / 2)) / (3 * (u1 @ bis + u2 @ bis))   # midpoint of the lobe at rt
        segs.append((P0, lam * u1, lam * u2, P3))
    pts = []
    for P0, C1, C2, P3 in segs:
        for t in np.linspace(0, 1, 40, endpoint=False):
            pts.append((1 - t) ** 3 * P0 + 3 * (1 - t) ** 2 * t * C1 + 3 * (1 - t) * t ** 2 * C2 + t ** 3 * P3)
    pts = np.array(pts)
    ang = np.arctan2(pts[:, 1], pts[:, 0]) % (2 * np.pi)
    rad = np.hypot(pts[:, 0], pts[:, 1])
    o = np.argsort(ang)
    ts = np.linspace(0, 2 * np.pi, NB, endpoint=False)
    rho = np.interp(ts, ang[o], rad[o], period=2 * np.pi)
    return segs, rho


def _flower_d(segs, scale: float) -> str:
    f = lambda v: ("%.2f" % v).rstrip("0").rstrip(".")
    P = lambda p: f"{f(p[0] * scale)} {f(p[1] * scale)}"
    return "M" + P(segs[0][0]) + "".join(f"C{P(c1)} {P(c2)} {P(p3)}" for _, c1, c2, p3 in segs) + "Z"


def _bezier_d(pts: np.ndarray, nd: int = 1) -> str:
    """closed Catmull-Rom curve through pts as cubic Beziers"""
    n = len(pts)
    f = lambda v: f"{v:.{nd}f}".rstrip("0").rstrip(".") if "." in f"{v:.{nd}f}" else f"{v:.{nd}f}"
    d = [f"M{f(pts[0][0])} {f(pts[0][1])}"]
    for i in range(n):
        p0, p1, p2, p3 = pts[i - 1], pts[i], pts[(i + 1) % n], pts[(i + 2) % n]
        c1 = p1 + (p2 - p0) / 6
        c2 = p2 - (p3 - p1) / 6
        d.append(f"C{f(c1[0])} {f(c1[1])} {f(c2[0])} {f(c2[1])} {f(p2[0])} {f(p2[1])}")
    return "".join(d) + "Z"


def _elements(svg: str):
    """(start, end, tag, fill) of every top-level drawable path/polygon/circle/ellipse/rect element"""
    for m in re.finditer(r'<(path|polygon|circle|ellipse|rect)\b([^>]*?)/>', svg):
        if " stroke-width=" in m.group(2):
            continue
        yield m.start(), m.end(), m.group(0), _attr(m.group(2), "fill")


def _elem_mask(tag: str, vb, W: int, H: int) -> np.ndarray:
    import cairosvg, io
    from PIL import Image
    t = re.sub(r'\sfill="[^"]*"', "", tag)
    t = re.sub(r'\s(opacity|fill-opacity)="[^"]*"', "", t)
    t = t.replace("/>", ' fill="#000"/>', 1)
    x, y, w, h = vb
    s = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x} {y} {w} {h}" width="{W}" height="{H}">{t}</svg>'
    png = cairosvg.svg2png(bytestring=s.encode())
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 127


def _drop_empty_groups(svg: str) -> str:
    while True:
        new = re.sub(r'<g\b[^>]*>\s*</g>', "", svg)
        if new == svg:
            return svg
        svg = new


def _same_family(a: np.ndarray, b: np.ndarray) -> bool:
    """close colours, or shades of one strong hue (a red and its dark red are one paint, one family)"""
    if np.linalg.norm(a - b) < 22:
        return True
    ca, cb = np.hypot(a[1], a[2]), np.hypot(b[1], b[2])
    if ca > 30 and cb > 30:
        dh = abs((math.degrees(math.atan2(a[2], a[1]) - math.atan2(b[2], b[1])) + 180) % 360 - 180)
        return dh < 20 and abs(a[0] - b[0]) < 40
    return False


def _families(svg: str, bg_lab: np.ndarray) -> List[np.ndarray]:
    """distinct fill colours (Lab) used in the picture, merged when close; the background colour is left out"""
    cols = []
    for _, _, tag, fill in _elements(svg):
        c = _fill_rgb(fill, svg)
        if c is not None:
            cols.append(c)
    if not cols:
        return []
    labs = _lab(np.array(cols)[None])[0]
    fam: List[Tuple[np.ndarray, int]] = []
    for c in labs:
        for i, (f, n) in enumerate(fam):
            if _same_family(c, f):
                fam[i] = ((f * n + c) / (n + 1), n + 1)
                break
        else:
            fam.append((c, 1))
    return [f for f, n in fam if np.linalg.norm(f - bg_lab) > 25 and f[0] < 92]


def _find(alpha: np.ndarray, M: np.ndarray, side: int):
    """blob centres and radii of one colour mask: distance-transform peaks, kept around the dominant radius"""
    from skimage.feature import peak_local_max
    dt = cv2.distanceTransform(M.astype(np.uint8), cv2.DIST_L2, 5)
    pk = peak_local_max(dt, min_distance=2, threshold_abs=1.5, exclude_border=False)
    if len(pk) < 12:
        return None
    r = dt[pk[:, 0], pk[:, 1]]
    ok = r < 0.04 * side
    if ok.sum() < 12:
        return None
    hist, edges = np.histogram(np.log(r[ok]), bins=12, weights=r[ok] ** 2)
    j = int(np.argmax(hist))
    mode = float(np.exp((edges[j] + edges[j + 1]) / 2))
    keep = ok & (r > 0.55 * mode) & (r < 1.8 * mode)
    if keep.sum() < 12:
        return None
    return pk[keep][:, ::-1].astype(float), r[keep], mode


def _learn(alpha, cen, rad, lab, M):
    """template outline (in units of the inner radius) and symmetry from the isolated copies"""
    from scipy.spatial import cKDTree
    tree = cKDTree(cen)
    d, _ = tree.query(cen, k=2)
    iso = d[:, 1] > 3.2 * rad
    if iso.sum() < 4:
        iso = d[:, 1] > 2.6 * rad
    if iso.sum() < 4:
        return None
    profs = []
    for (x, y), r in zip(cen[iso], rad[iso]):
        # refine the centre: centroid of the coverage inside 2.5 r
        x0, y0 = int(max(0, x - 3 * r)), int(max(0, y - 3 * r))
        win = alpha[y0:int(y + 3 * r) + 1, x0:int(x + 3 * r) + 1]
        yy, xx = np.mgrid[y0:y0 + win.shape[0], x0:x0 + win.shape[1]]
        w = win * (((xx - x) ** 2 + (yy - y) ** 2) < (2.5 * r) ** 2)
        if w.sum() < 1:
            continue
        cx, cy = (w * xx).sum() / w.sum(), (w * yy).sum() / w.sum()
        rho = _profile(alpha, cx, cy, 3.5 * r) / r
        if rho.max() >= 3.4:                       # touches something: not a clean copy
            continue
        profs.append((rho, cx, cy, r))
    if len(profs) < 4:
        return None
    spec = np.mean([np.abs(np.fft.rfft(p[0] - p[0].mean())) for p in profs], 0)
    # k-fold symmetry only when the data shows it: a clear peak in the outline spectrum, above its neighbours
    # (a small or blurry copy, petals under a pixel deep, shows none and stays a round shape)
    norm = np.mean([p[0].mean() for p in profs]) * NB / 2
    k = max(range(3, 9), key=lambda j: spec[j] / max(spec[j - 1], spec[j + 1]))
    if spec[k] / norm < 0.08 or spec[k] < 1.5 * max(spec[k - 1], spec[k + 1]):
        k = 0
    aligned = []
    for rho, *_ in profs:
        if k:
            ph = np.angle(np.fft.rfft(rho)[k])
            rho = _rot_profile(rho, ph / k)       # first tip at angle 0
        aligned.append(rho)
    tmpl = _outline(np.median(aligned, 0), k)

    def fit(t0):
        """how well the clean copies match an outline (area overlap, best size)"""
        f = []
        for rho in aligned:
            t = t0 * np.sqrt((rho ** 2).mean() / (t0 ** 2).mean())
            f.append((np.minimum(rho, t) ** 2).sum() / (np.maximum(rho, t) ** 2).sum())
        return float(np.median(f))
    q = fit(tmpl)
    if q < 0.66:                                   # the copies are not one shape
        return None
    assumed = False
    if k == 0 and q < 0.88:
        # round-ish but ragged, many of them, too small to show their own outline: a designer draws a flower here.
        # Size, place, turn and colour still come from each copy; only the petal outline (5, the common blossom)
        # is assumed. Truly round copies (q >= 0.88: dots, bubbles, berries) stay circles.
        k, assumed = 5, True
        shape = _flower(k)[1]
        tmpl = shape * np.sqrt((tmpl ** 2).mean() / (shape ** 2).mean())
    # a darker (or lighter) heart
    inner, outer = [], []
    for rho, cx, cy, r in profs:
        yy, xx = np.mgrid[int(cy - 3 * r):int(cy + 3 * r) + 1, int(cx - 3 * r):int(cx + 3 * r) + 1]
        yy = np.clip(yy, 0, M.shape[0] - 1); xx = np.clip(xx, 0, M.shape[1] - 1)
        dd = np.hypot(xx - cx, yy - cy) / r
        inner.append(lab[yy, xx][(dd < 0.45)].mean(0))
        outer.append(lab[yy, xx][(dd > 0.6) & (dd < 0.95 * tmpl.min()) | ((dd > 0.6) & (dd < 1.0) & M[yy, xx])].mean(0))
    li, lo = np.mean(inner, 0), np.mean(outer, 0)
    # a flower a designer draws gets its heart when the centre is a different shade at all
    heart = (0.26 if assumed else 0.38) if (assumed or np.linalg.norm(li - lo) > 12) else 0
    if assumed and li[0] > lo[0] - 8:              # a drawn blossom always has its heart, and a heart reads darker
        li = li.copy(); li[0] = min(li[0], lo[0]) - 9
    return {"k": k, "rho": tmpl, "n": len(profs), "heart": heart, "assumed": assumed, "fit": round(q, 3), "heart_lab": li, "strength": float(spec[k] / norm) if k else 0.0}


def _place(M, cen, rad, T, mode):
    """put the template on every copy: greedy, best-explaining placement first, explained pixels stop counting.
    Then the colour that is still unexplained is searched again (a pile of touching blossoms has one wide peak, not
    one per blossom), until no new copy fits."""
    from skimage.feature import peak_local_max
    rho, k = T["rho"], T["k"]
    period = 2 * np.pi / k if k else 2 * np.pi
    turns = np.linspace(0, period, 8, endpoint=False) if k else [0.0]
    H, W = M.shape
    todo = M.copy()
    n, lb, st, _ = cv2.connectedComponentsWithStats(M.astype(np.uint8), 8)
    for j in range(1, n):                          # big solid areas (a sun, a sky band) are not piles of copies
        if st[j, 4] > 0.01 * H * W:
            comp = (lb[st[j, 1]:st[j, 1] + st[j, 3], st[j, 0]:st[j, 0] + st[j, 2]] == j).astype(np.uint8)
            cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = cv2.contourArea(cv2.convexHull(np.vstack(cs)))
            if hull > 0 and st[j, 4] / hull > 0.8:
                todo[lb == j] = False
    allowed = todo.copy()
    bank = {}
    res = []

    def mask_at(s, a):
        key = (round(s * 4), round(a, 3))
        if key not in bank:
            bank[key] = _raster(rho, s, a)
        return bank[key]

    def separate(cx, cy, s):
        """a copy is a separate object: just outside its outline there is something else"""
        ring, Rr = mask_at(s * 1.45, 0)
        core, Rc = mask_at(s * 1.12, 0)
        y0, x0 = cy - Rr, cx - Rr
        if y0 < 0 or x0 < 0 or y0 + ring.shape[0] > H or x0 + ring.shape[1] > W:
            return True
        inner = np.zeros_like(ring)
        o = Rr - Rc
        inner[o:o + core.shape[0], o:o + core.shape[1]] = core
        band = ring & ~inner
        return not band.any() or M[y0:y0 + ring.shape[0], x0:x0 + ring.shape[1]][band].mean() <= 0.97

    def attempt(x, y, r, step):
        best = None
        for sc in (0.85, 1.0, 1.15, 1.3, 1.45):
            s = r * sc
            for a in turns:
                m, R = mask_at(s, a)
                for dy in (-step, 0, step):
                    for dx in (-step, 0, step):
                        cx, cy = int(round(x)) + dx, int(round(y)) + dy
                        y0, x0 = cy - R, cx - R
                        if y0 < 0 or x0 < 0 or y0 + m.shape[0] > H or x0 + m.shape[1] > W:
                            continue
                        gain = (todo[y0:y0 + m.shape[0], x0:x0 + m.shape[1]] & m).sum()
                        outside = (m & ~M[y0:y0 + m.shape[0], x0:x0 + m.shape[1]]).sum()
                        score = gain - 1.2 * outside
                        if best is None or score > best[0]:
                            best = (score, gain, outside, m.sum(), cx, cy, s, a, m, R)
        if best is None:
            return False
        score, gain, outside, area, cx, cy, s, a, m, R = best
        if gain < 0.45 * area or outside > 0.3 * area or not separate(cx, cy, s):
            return False
        todo[cy - R:cy - R + m.shape[0], cx - R:cx - R + m.shape[1]] &= ~m
        res.append((cx, cy, s, a))
        return True

    for i in np.argsort(-rad):
        x, y = cen[i]
        if todo[int(y), int(x)]:
            attempt(x, y, min(rad[i], 1.3 * mode), 1)
    for _ in range(4):                             # what is left: touching copies inside one wide blob
        dt = cv2.distanceTransform(todo.astype(np.uint8), cv2.DIST_L2, 5)
        pk = peak_local_max(dt, min_distance=max(2, int(mode * 0.8)), threshold_abs=0.55 * mode, exclude_border=False)
        added = sum(attempt(x, y, mode, 2) for y, x in pk if allowed[y, x])
        if not added:
            break
    return res


def rebuild_repeats(svg: str, rgb: np.ndarray, budget_de: float = 2.0) -> Tuple[str, Dict]:
    """rgb: the input picture (any size; mapped onto the SVG's viewBox). Returns (svg, {"repeats", "copies"})"""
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
    near = np.argmin(dist, 0)
    defs, groups = [], []
    out = svg
    for fi, f in enumerate(fams):
        d = dist[fi]
        alpha = np.clip((45 - d) / 25, 0, 1) * (d < np.min(np.where(np.arange(len(fams))[:, None, None] == fi, 1e9, dist), 0) + 15)
        M = alpha > 0.5
        if M.sum() < 200:
            continue
        found = _find(alpha, M, side)
        if found is None:
            continue
        cen, rad, mode = found
        T = _learn(alpha, cen, rad, lab, M)
        if T is None:
            continue
        place = _place(M, cen, rad, T, mode)
        if len(place) < 8:
            continue
        sizes = np.array([p[2] for p in place])
        med = np.median(sizes)                         # one object repeated has one size, roughly: petals, buds and
        place = [p for p in place if 0.6 * med <= p[2] <= 1.6 * med]   # odd bits stay as they were drawn
        if len(place) < 8:
            continue
        # copy colours: median of the colour under each copy, then at most 3 shades
        cols = []
        for cx, cy, s, a in place:
            m, R = _raster(T["rho"], s, a)
            ys, xs = np.nonzero(m)
            ys, xs = ys + cy - R, xs + cx - R
            ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            ys, xs = ys[ok], xs[ok]
            sel = M[ys, xs]
            cols.append(np.median(rgb[ys[sel], xs[sel]].astype(float), 0) if sel.any() else rgb[cy, cx].astype(float))
        cols = np.array(cols, np.float32)
        nk = min(3, len(cols))
        _, lbl, cent = cv2.kmeans(cols, nk, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS)
        hexes = ["#%02x%02x%02x" % tuple(int(v) for v in c) for c in np.clip(cent, 0, 255)]
        name = {0: "dot", 5: "blossom", 6: "flower", 4: "flower", 3: "trefoil"}.get(T["k"], "star" if T["k"] >= 7 else "flower")
        tid = f"{name}_{fi + 1}" if any(name in g for g in groups) else name
        # template in viewBox units, centred at the origin, unit = 1 inner radius at scale 1
        unit = 4.0                                     # template drawn at radius ~4 (readable numbers), copies scale it
        if T.get("assumed"):
            segs, frho = _flower(T["k"])
            body = f'<path d="{_flower_d(segs, unit * T["rho"].max() / frho.max())}"/>'
        elif T["k"]:
            body = f'<path d="{_bezier_d(_poly(T["rho"], 0, 0, unit, 0), 2)}"/>'
        else:
            body = f'<circle r="{unit * T["rho"].mean():.2f}"/>'
        if T["heart"]:
            hl = T["heart_lab"]
            hr = cv2.cvtColor(np.uint8([[[hl[0] * 255 / 100, hl[1] + 128, hl[2] + 128]]]), cv2.COLOR_LAB2RGB)[0, 0]
            body += f'<circle r="{T["heart"] * unit:.2f}" fill="#%02x%02x%02x"/>' % tuple(int(v) for v in hr)
        tdef = f'<g id="{tid}" data-role="motif" data-symmetry="{T["k"]}">{body}</g>'
        uses = []
        for (cx, cy, s, a), li in zip(place, lbl.ravel()):
            sc = s / unit * sx
            deg = math.degrees(a) % (360 / T["k"]) if T["k"] else 0
            tr = f"translate({cx * sx:.1f} {cy * sx:.1f})" + (f" rotate({deg:.0f})" if deg else "") + f" scale({sc:.2f})"
            tr = re.sub(r"\.0(?=[ )])", "", tr)
            uses.append(f'<use xlink:href="#{tid}" transform="{tr}" fill="{hexes[li]}"/>')
        # which existing paths do the copies explain?
        cover = np.zeros((H, W), np.uint8)
        for cx, cy, s, a in place:
            cv2.fillPoly(cover, [np.round(_poly(T["rho"], cx, cy, s * 1.1, a) * 4).astype(np.int32)], 1, cv2.LINE_8, shift=2)
        cover = cover.astype(bool)
        drop = []
        for st, en, tag, fill in _elements(out):
            c = _fill_rgb(fill, out)
            if c is None or "data-role=\"motif\"" in tag:
                continue
            if np.linalg.norm(_lab(c[None, None])[0, 0] - f) > 30:
                continue
            em = _elem_mask(tag, vb, W, H)
            a_ = em.sum()
            if a_ == 0 or a_ > 0.05 * H * W:
                continue
            if (em & cover).sum() >= 0.6 * a_:
                drop.append((st, en))
        if not drop:
            continue
        cand = out
        last = drop[-1][1]
        group = (f'\n<g id="{tid}s" data-role="object" data-object="{tid}s" data-label="{colour_name(cols.mean(0))} {tid}s">'
                 + "".join(uses) + "</g>")
        cand = cand[:last] + group + cand[last:]
        for st, en in reversed(drop):
            cand = cand[:st] + cand[en:]
        cand = _drop_empty_groups(cand)
        if "<defs>" in cand:
            cand = cand.replace("<defs>", "<defs>" + tdef, 1)
        else:
            cand = re.sub(r"(<svg\b[^>]*>)", r"\1<defs>" + tdef.replace("\\", "\\\\") + "</defs>", cand, count=1)
        if "xmlns:xlink" not in cand:
            cand = cand.replace("<svg ", '<svg xmlns:xlink="http://www.w3.org/1999/xlink" ', 1)
        # render check: the copies may cost a little (outline instead of paint), not a lot
        before = _render(out, W, H).astype(np.float32)
        after = _render(cand, W, H).astype(np.float32)
        tl = lab
        e0 = np.linalg.norm(_lab(before) - tl, axis=2)
        e1 = np.linalg.norm(_lab(after) - tl, axis=2)
        area = cover | (np.abs(after - before).sum(2) > 8)
        inc = float((e1 - e0)[area].mean()) if area.any() else 0.0
        stats.setdefault("checks", []).append({"motif": tid, "k": T["k"], "copies": len(place), "dropped": len(drop),
                                               "learned_from": T["n"], "local_dE_increase": round(inc, 2),
                                               "global_dE": [round(float(e0.mean()), 3), round(float(e1.mean()), 3)]})
        if inc > budget_de * 3 or e1.mean() - e0.mean() > budget_de:
            continue
        out = cand
        stats["repeats"] += 1
        stats["copies"] += len(place)
    return out, stats
