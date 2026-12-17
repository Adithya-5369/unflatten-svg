"""Shapes for the photo route: gradient regions, smooth outlines, completed hidden parts and seam strokes."""

from __future__ import annotations

import heapq
import io

import cv2
import numpy as np


def hex_colour(c) -> str:
    c = np.clip(np.round(c), 0, 255).astype(int)
    return f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}"


# ------------------------------------------------------------------ regions of one linear gradient
def _stats(xy1, rgb):
    """Sufficient statistics for the least-squares fit of rgb on [1, x, y]."""
    return xy1.T @ xy1, xy1.T @ rgb, float((rgb**2).sum()), len(rgb)


def _fit(stats, ridge=1e-3):
    """(squared error, 3 x 3 plane) of the best linear colour model for these statistics."""
    xtx, xty, yy, _ = stats
    plane = np.linalg.solve(xtx + ridge * np.eye(3), xty)
    return max(0.0, yy - float((plane * xty).sum())), plane


def _add(s, t):
    return s[0] + t[0], s[1] + t[1], s[2] + t[2], s[3] + t[3]


def gradient_regions(rgb, mask, scale, rms_max=10.0, px_per_seg=300, min_px=40):
    """Split `mask` into regions whose colour is one linear gradient each.

    SLIC superpixels are merged greedily, cheapest first (least added squared error under the model
    colour = plane.T @ [1, x / scale, y / scale]), while a merged region's RMS error stays under `rms_max`.
    Regions smaller than `min_px` always merge.

    Returns (labels, planes): labels is -1 outside the mask; planes maps a label to its 3 x 3 colour plane.
    """
    from skimage.segmentation import slic

    H, W = mask.shape
    n_seg = max(1, int(mask.sum() / px_per_seg))
    if n_seg > 1:
        labels = slic(rgb, n_segments=n_seg, compactness=8, start_label=0, mask=mask)
    else:
        labels = np.zeros((H, W), np.int64)
    labels = np.where(mask, labels, -1)
    ys, xs = np.mgrid[0:H, 0:W]
    xy1 = np.stack([np.ones(H * W), xs.ravel() / scale, ys.ravel() / scale], 1)
    colours = rgb.reshape(-1, 3).astype(np.float64)
    flat = labels.ravel()
    order = np.argsort(flat, kind="stable")
    sorted_labels = flat[order]
    keys = np.unique(sorted_labels[sorted_labels >= 0])
    starts = np.searchsorted(sorted_labels, keys)
    ends = [*starts[1:], len(sorted_labels)]
    regions = {}
    for key, start, end in zip(keys, starts, ends):
        idx = order[start:end]
        regions[int(key)] = _stats(xy1[idx], colours[idx])
    neighbours = {k: set() for k in regions}
    for a, b in ((labels[:, 1:], labels[:, :-1]), (labels[1:], labels[:-1])):
        edge = (a != b) & (a >= 0) & (b >= 0)
        for p, q in set(zip(a[edge].tolist(), b[edge].tolist())):
            neighbours[p].add(q)
            neighbours[q].add(p)
    error = {k: _fit(s)[0] for k, s in regions.items()}
    parent = {k: k for k in regions}

    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    heap = []

    def push(p, q):
        e = _fit(_add(regions[p], regions[q]))[0]
        heapq.heappush(heap, (e - error[p] - error[q], p, q, regions[p][3], regions[q][3], e))

    for p in regions:
        for q in neighbours[p]:
            if p < q:
                push(p, q)
    while heap:
        _, p, q, n_p, n_q, e = heapq.heappop(heap)
        if find(p) != p or find(q) != q or regions[p][3] != n_p or regions[q][3] != n_q:
            continue  # stale entry
        if min(n_p, n_q) >= min_px and (e / (n_p + n_q) / 3) ** 0.5 > rms_max:
            continue
        regions[p] = _add(regions[p], regions.pop(q))
        error[p] = e
        error.pop(q)
        parent[q] = p
        neighbours[p] = (neighbours[p] | neighbours.pop(q)) - {p, q}
        for r in neighbours[p]:
            neighbours[r].discard(q)
            neighbours[r].add(p)
            push(min(p, r), max(p, r))
    lut = {k: find(k) for k in parent}
    out = np.full(labels.shape, -1, np.int32)
    inside = labels >= 0
    out[inside] = np.vectorize(lut.get)(labels[inside])
    return out, {k: _fit(s)[1] for k, s in regions.items()}


def gradient_fill(mask, plane, scale, gid, defs, min_span=6):
    """A flat colour, or a <linearGradient> (appended to `defs`) along the plane's lightness direction.

    The gradient runs across `mask` only; beyond its ends SVG holds the end colours, so a region continued into a
    hidden area does not drift into colours the photo never had.
    """
    ys, xs = np.nonzero(mask)
    lightness = np.array([0.3, 0.59, 0.11]) @ plane[1:].T
    span = max(xs.max() - xs.min(), ys.max() - ys.min()) / scale
    cx, cy = xs.mean(), ys.mean()
    if np.hypot(*lightness) * span < min_span:
        return hex_colour(plane[0] + plane[1] * cx / scale + plane[2] * cy / scale)
    u = lightness / np.hypot(*lightness)
    t = xs * u[0] + ys * u[1]
    offset = cx * u[0] + cy * u[1]
    p0 = (cx + (t.min() - offset) * u[0], cy + (t.min() - offset) * u[1])
    p1 = (cx + (t.max() - offset) * u[0], cy + (t.max() - offset) * u[1])
    c0 = plane[0] + plane[1] * p0[0] / scale + plane[2] * p0[1] / scale
    c1 = plane[0] + plane[1] * p1[0] / scale + plane[2] * p1[1] / scale
    defs.append(
        f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" '
        f'x2="{p1[0]:.1f}" y2="{p1[1]:.1f}"><stop offset="0" stop-color="{hex_colour(c0)}"/>'
        f'<stop offset="1" stop-color="{hex_colour(c1)}"/></linearGradient>'
    )
    return f"url(#{gid})"


# ------------------------------------------------------------------ outlines
def smooth_path(mask, sigma=1.2, eps=0.8, min_area=6, offset=(0, 0)) -> str:
    """Path data for a mask: each contour smoothed, simplified and drawn as a quadratic spline.

    The path curves through the midpoints of the simplified polygon's edges; corners that turn by more than
    60 degrees stay sharp. Holes are separate subpaths (use fill-rule="evenodd"). `offset` (x, y) is added to every
    point, for a mask cropped out of a bigger picture.
    """
    from scipy.ndimage import gaussian_filter1d

    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE, offset=offset)
    out = []
    for contour in contours:
        if len(contour) < 4 or cv2.contourArea(contour) < min_area:
            continue
        pts = contour[:, 0].astype(np.float64)
        if len(pts) > 8:
            pts = np.stack(
                [gaussian_filter1d(pts[:, 0], sigma, mode="wrap"), gaussian_filter1d(pts[:, 1], sigma, mode="wrap")], 1
            )
        poly = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0]
        n = len(poly)
        if n < 3:
            continue
        sharp = []
        for i in range(n):
            v1, v2 = poly[i] - poly[i - 1], poly[(i + 1) % n] - poly[i]
            sharp.append(float(v1 @ v2 / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-9)) < 0.5)
        mid = [(poly[i] + poly[(i + 1) % n]) / 2 for i in range(n)]

        def pt(p):
            return f"{p[0]:.1f},{p[1]:.1f}"

        d = "M" + pt(mid[-1])
        for i in range(n):
            d += f"L{pt(poly[i])}L{pt(mid[i])}" if sharp[i] else f"Q{pt(poly[i])} {pt(mid[i])}"
        out.append(d + "Z")
    return "".join(out)


def render_tag(tag, shape):
    """Rasterise one unclosed SVG element (as returned by shape_synth) to a mask of `shape`."""
    try:
        import cairosvg
        from PIL import Image

        H, W = shape
        svg = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">'
            f'{tag} fill="#000"/></svg>'
        )
        png = cairosvg.svg2png(bytestring=svg.encode())
        return np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 127
    except Exception:
        return None


# ------------------------------------------------------------------ hidden parts
def complete(visible, hidden_by_front, max_px=150000):
    """Whole outline of a partly hidden part: what is visible plus what it most likely covers under the parts in front.

    The convex hull of the visible part, clipped to visible | hidden, is the guess of the full extent. A primitive
    (rectangle, ellipse, polygon, ...) is fitted to it with shape_synth's MUST / FORBID / FREE check: visible = MUST,
    hidden by the parts in front = FREE, everything else = FORBID. An envelope half under a card comes back as one
    whole rectangle. When no primitive passes, the clipped hull is used if it adds little.

    Returns (mask, result): result is shape_synth's dict with "tag" placed in picture coordinates, or None.
    """
    free = hidden_by_front
    if not free.any():
        return visible, None
    near = cv2.dilate(visible.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
    if not (near & free).any():
        return visible, None
    contours, _ = cv2.findContours(visible.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return visible, None
    hull = np.zeros(visible.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(contours))], 1)
    hull = hull.astype(bool) & (visible | free)
    ys, xs = np.nonzero(hull)
    H, W = visible.shape
    y0, y1, x0, x1 = max(ys.min() - 8, 0), min(ys.max() + 9, H), max(xs.min() - 8, 0), min(xs.max() + 9, W)
    result = None
    if visible.sum() < max_px:
        from ..shape_synth import synth_shape

        v, f, h = visible[y0:y1, x0:x1], free[y0:y1, x0:x1], hull[y0:y1, x0:x1]
        try:
            result = synth_shape(v, ~(v | f), h, curves=False)
        except Exception:
            result = None
    if result is not None and result["kind"] != "path":
        drawn = render_tag(result["tag"], (y1 - y0, x1 - x0))
        if drawn is not None and (drawn & visible[y0:y1, x0:x1]).sum() >= 0.97 * visible.sum():
            full = np.zeros_like(visible)
            full[y0:y1, x0:x1] = drawn
            if x0 or y0:
                result = dict(result, tag=f'<g transform="translate({x0} {y0})">' + result["tag"], wrapped=True)
            return (full & (visible | free)) | visible, result
    if hull.sum() <= 1.6 * visible.sum():
        return hull | visible, None
    return visible, None


# ------------------------------------------------------------------ seams
def thin_lines(rgb, mask, min_len=50, threshold=18):
    """Long straight dark lines (seams between planks, tile joints) inside `mask`.

    Dark thin structures are found with a black-hat filter, straight runs with a probabilistic Hough transform,
    and pieces on one line (a seam broken by wood grain or by objects) are joined.

    Returns (strokes, pixels): strokes are dicts {"a", "b", "width", "colour"} with end points a and b; pixels is the
    mask of the line pixels found.
    """
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hat = cv2.morphologyEx(grey, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    edge = ((hat > threshold) & mask).astype(np.uint8) * 255
    found = cv2.HoughLinesP(edge, 1, np.pi / 360, threshold=40, minLineLength=min_len // 2, maxLineGap=10)
    pixels = np.zeros(mask.shape, bool)
    if found is None:
        return [], pixels
    segments = np.asarray(found).reshape(-1, 4).astype(np.float64)
    lines = []
    for x0, y0, x1, y1 in sorted(segments, key=lambda s: -np.hypot(s[2] - s[0], s[3] - s[1])):
        u = np.array([x1 - x0, y1 - y0])
        u /= np.linalg.norm(u) + 1e-9
        a, b = np.array([x0, y0]), np.array([x1, y1])
        for line in lines:
            v, p = line["u"], line["p"]
            normal = np.array([-v[1], v[0]])
            if abs(u @ v) >= np.cos(np.radians(2.5)) and abs((a - p) @ normal) < 3 and abs((b - p) @ normal) < 3:
                line["t"] += [(a - p) @ v, (b - p) @ v]
                break
        else:
            lines.append({"u": u, "p": a, "t": [0.0, float(np.hypot(x1 - x0, y1 - y0))]})
    strokes = []
    for line in lines:
        t0, t1 = min(line["t"]), max(line["t"])
        if t1 - t0 < min_len:
            continue
        a, b = line["p"] + t0 * line["u"], line["p"] + t1 * line["u"]
        canvas = np.zeros(mask.shape, np.uint8)
        cv2.line(canvas, tuple(int(v) for v in a), tuple(int(v) for v in b), 1, 3)
        on = canvas.astype(bool) & (edge > 0)
        if on.sum() < 0.3 * (t1 - t0):  # mostly not a line after all
            continue
        width = float(np.clip(on.sum() / (t1 - t0), 1.0, 3.0))
        strokes.append({"a": a, "b": b, "width": round(width, 1), "colour": np.median(rgb[on], 0)})
        pixels |= on
    return strokes, pixels


def continue_lines(strokes, hidden, pixels, max_gap=400):
    """Extend straight strokes across `hidden` areas when the same line comes out again on the far side."""
    H, W = hidden.shape
    out = []
    for stroke in strokes:
        a, b = stroke["a"], stroke["b"]
        u = (b - a) / (np.linalg.norm(b - a) + 1e-9)
        ends = []
        for start, step in ((b, u), (a, -u)):
            q, crossed = start.copy(), False
            for _ in range(max_gap):
                nxt = q + step
                x, y = int(round(nxt[0])), int(round(nxt[1]))
                if not (0 <= x < W and 0 <= y < H):
                    break
                if hidden[y, x]:
                    crossed = True
                elif crossed:
                    if pixels[max(y - 3, 0) : y + 4, max(x - 3, 0) : x + 4].any():
                        q = nxt  # the seam is there again: keep the extension
                    break
                else:
                    break
                q = nxt
            x, y = int(round(q[0])), int(round(q[1]))
            ends.append(start if hidden[min(y, H - 1), min(x, W - 1)] else q)
        out.append(dict(stroke, a=ends[1], b=ends[0]))
    return out


def stroke_svg(stroke) -> str:
    a, b = stroke["a"], stroke["b"]
    return (
        f'<path d="M{a[0]:.1f},{a[1]:.1f}L{b[0]:.1f},{b[1]:.1f}" fill="none" stroke="{hex_colour(stroke["colour"])}" '
        f'stroke-width="{stroke["width"]}" stroke-linecap="round"/>'
    )
