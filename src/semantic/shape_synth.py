"""Occlusion-aware shape synthesis: rebuild each layer as the simplest designer shape that fits.

The idea
--------
A picture is drawn back to front: each shape is painted on top of the ones before it. Suppose we are about to
emit shape k. Every pixel of the canvas then falls into one of three classes:

    MUST    pixels where shape k is visible in the target.
            The shape has to cover them.
    FORBID  pixels showing something drawn *before* k (an earlier shape, or the bare canvas).
            The shape must not cover them, or it would hide them.
    FREE    pixels showing something drawn *after* k (a later, opaque shape).
            Anything k does there is painted over, so it does not matter.

FREE pixels are what make the result look designed rather than traced. A designer draws the sun as a full circle
and lets the mountain cover its lower half; a road is one straight band, and the car on top hides part of it.
Tracing the visible outline would give a sun with a bite out of it. Here the hidden part is simply unconstrained.

So instead of tracing the visible outline, this module looks for the *simplest* geometry that covers MUST and
stays out of FORBID. The candidates, from simplest to most general:

    circle, rect, ring, ellipse, arc, regular polygon, rounded rect, star  (named primitives)
    polygon with a few corners                                             (costs grow with the corner count)
    cubic Bezier path with as few segments as possible                     (the last resort)

Every candidate is rasterised and checked against MUST / FORBID on the pixel grid (``_Ctx.ok``). Each kind has a
cost, and the cheapest candidate that passes wins.

A Bezier path is fitted with a weighted version of Schneider's curve-fitting algorithm, in which only outline points
next to FORBID pixels carry any error. Outline stretches that are hidden or painted over therefore cost nothing and
collapse into a few long, smooth curves: hidden or overpainted boundaries are never traced.

Main entry points
-----------------
``synth_shape(must, forbid, full)``
    The simplest shape for one layer, given its MUST and FORBID masks.
``fit_exact(mask)``
    The simplest shape that reproduces a mask exactly (nothing hidden, nothing free), checked against the input's
    anti-aliased edges when the image is given.
``soft_alpha(rgb, mask)``
    Sub-pixel edge coverage of a flat shape, read from the anti-aliasing in the input image.
``paint(tag, colour)``
    Adds the colour attribute to a synthesized element (``fill``, or ``stroke`` for rings and arcs).

All coordinates are pixel centres internally; 0.5 is added when writing SVG, where pixel (0, 0) spans 0..1.
"""

from __future__ import annotations

import os
import re

import cv2
import numpy as np

K3 = np.ones((3, 3), np.uint8)


def _num(v):
    """A number for SVG: one decimal, trailing zeros and point dropped (``2.0`` -> ``"2"``)."""
    return f"{v:.1f}".rstrip("0").rstrip(".")


# ------------------------------------------------------------------ raster checks
class _Ctx:
    """The MUST / FORBID / FREE constraints of one shape, cropped to the shape's box, plus the check of a candidate.

    Args:
        must: Pixels the shape has to cover.
        forbid: Pixels the shape must not cover.
        full: The shape's full (amodal) extent, visible and hidden parts; together with ``must`` it fixes the crop
            box and the area a candidate may spread into.
        pad: Margin in pixels around the box.
        hard: Pixels that must be covered almost exactly (only a small allowance for misses).
        strict: Exact refit of a shape's own outline: every edge pixel counts, inside and outside alike.
        strict_lim: Allowed error per edge pixel in strict mode.
    """

    def __init__(self, must, forbid, full, pad=6, hard=None, strict=False, strict_lim=0.04):
        H, W = must.shape
        ys, xs = np.nonzero(must | full)
        self.y0, self.y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        self.x0, self.x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        box = (slice(self.y0, self.y1), slice(self.x0, self.x1))
        self.must, self.forbid, self.full = must[box], forbid[box], full[box]
        self.hard = hard[box] & self.must if hard is not None else np.zeros_like(self.must)
        self.hard_lim = max(3, 0.1 * int(self.hard.sum()))
        self.n = int(self.must.sum())
        must_edge = self.must & ~cv2.erode(self.must.astype(np.uint8), K3).astype(bool)
        self.core = self.must & ~must_edge
        near = cv2.dilate(self.must.astype(np.uint8), K3).astype(bool)
        # FORBID pixels touching the shape are weighed less: a sub-pixel shift of the edge flips them
        self.forb_core = self.forbid & ~near
        self.forb_band = self.forbid & near
        yy, xx = np.mgrid[self.y0 : self.y1, self.x0 : self.x1]
        self.X, self.Y = xx.astype(np.float64), yy.astype(np.float64)
        # error allowance: about a sub-pixel deviation along the visible edge
        self.lim = max(3.0, 0.06 * float(must_edge.sum()) + 0.0005 * self.n)
        self.band_w = 0.35
        if strict:
            # exact refit of a shape's own outline: no visible seams, so every edge pixel counts in full
            self.lim = max(3.0, strict_lim * float(must_edge.sum()))
            self.band_w = 1.0
        self.allowed = cv2.dilate((self.full | self.must).astype(np.uint8), K3).astype(bool)
        # visible edge pixels: MUST pixels on the shape's edge that border FORBID
        self.band_m = must_edge & cv2.dilate(self.forbid.astype(np.uint8), K3).astype(bool)
        self.cap = 0.3 * max(1, int(self.allowed.sum())) + 3
        # whole-canvas size: a candidate that leaves the canvas is not free
        self.H, self.W = H, W
        self.beyond = forbid.copy()  # what a candidate must not cover outside the crop box
        self.beyond[box] = False

    def escapes(self, kind, tag):
        """True for a circle or ellipse that leaves the crop box and covers FORBID pixels out there.

        ``ok`` sees the crop box only. An arc fitted to one end of a shape can run far past it.
        """
        if kind not in ("circle", "ellipse") or not self.beyond.any():
            return False
        num = {k: float(v) for k, v in re.findall(r' (cx|cy|r|rx|ry)="([-0-9.]+)"', tag)}
        rx, ry = num.get("rx", num.get("r")), num.get("ry", num.get("r"))
        cx, cy, far = num["cx"] - 0.5, num["cy"] - 0.5, max(rx, ry)
        if self.x0 <= cx - far and cx + far < self.x1 and self.y0 <= cy - far and cy + far < self.y1:
            return False
        turn = re.search(r"rotate\(([-0-9.]+)", tag)
        t = np.radians(float(turn.group(1))) if turn else 0.0
        yy, xx = np.nonzero(self.beyond)
        u = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
        v = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
        return int(((u / rx) ** 2 + (v / ry) ** 2 <= 1).sum()) > self.lim

    def ok(self, region):
        """Check a candidate region (bool mask over the crop box).

        Returns:
            (passes, error): ``passes`` when missed MUST pixels, covered FORBID pixels, pixels outside the allowed
            area and missed hard pixels are all within their limits; ``error`` is misses + spill + hard misses.
        """
        miss = int((self.core & ~region).sum()) + self.band_w * int((self.band_m & ~region).sum())
        spill = int((self.forb_core & region).sum()) + self.band_w * int((self.forb_band & region).sum())
        stray = int((region & ~self.allowed).sum())
        hard_miss = int((self.hard & ~region).sum())
        passes = miss <= self.lim and spill <= self.lim and stray <= self.cap and hard_miss <= self.hard_lim
        return passes, float(miss + spill + hard_miss)


# ------------------------------------------------------------------ primitives (pixel-centre coordinates)
AMODAL_KINDS = {"circle", "ellipse", "rect", "rounded_rect", "ring", "regular_polygon", "star"}
# share of a designer shape's own area that may lie hidden behind other shapes
AMODAL_SHARE = float(os.environ.get("AMODAL_SHARE", 0.45))
ROBUST_ITERS = int(os.environ.get("ROBUST_ITERS", 8))


def _robust_keep(err, iteration):
    """Outline points close enough to the current fit to keep for the next refit (looser in the first rounds)."""
    if iteration < 3:
        return err < max(1.5, 2.5 * float(np.median(err)))
    return err < max(0.8, 2.0 * float(np.median(err)))


def _circle(ctx, pts):
    """A circle fitted to outline points (least squares), refitted without outliers.

    Outliers are stray tabs and the corners where a shape in front cuts the outline.
    Returns a candidate ``(kind, region, tag, nodes)`` or None.
    """
    if len(pts) < 8:
        return None
    fit_pts = pts
    for it in range(ROBUST_ITERS):
        x, y = fit_pts[:, 0], fit_pts[:, 1]
        A = np.c_[x, y, np.ones_like(x)]
        sol, *_ = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)
        cx, cy = -sol[0] / 2, -sol[1] / 2
        r2 = cx * cx + cy * cy - sol[2]
        if r2 <= 4:
            return None
        r = float(np.sqrt(r2))
        err = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        keep = _robust_keep(err, it)
        if keep.sum() < 8 or keep.sum() == len(fit_pts):
            break
        fit_pts = pts[keep]
    if r > 0.75 * max(ctx.W, ctx.H) or not (-r < cx < ctx.W + r and -r < cy < ctx.H + r):
        return None  # a huge arc imitating a straight edge is not a circle
    region = (ctx.X - cx) ** 2 + (ctx.Y - cy) ** 2 <= r * r
    return "circle", region, f'<circle cx="{_num(cx + 0.5)}" cy="{_num(cy + 0.5)}" r="{_num(r)}"', 1


def _ellipse(ctx, pts):
    """An ellipse fitted to outline points, refitted without outliers as for the circle. Candidate or None."""
    if len(pts) < 8:
        return None
    fit_pts = pts
    for it in range(ROBUST_ITERS):
        try:
            (cx, cy), (w, h), ang = cv2.fitEllipse(fit_pts.astype(np.float32))
        except cv2.error:
            return None
        if not (min(w, h) > 2 and max(w, h) < 1.5 * max(ctx.W, ctx.H)):  # (axes are in the turned frame)
            return None
        t = np.radians(ang)
        dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        rho = np.hypot((dx * np.cos(t) + dy * np.sin(t)) / (w / 2), (-dx * np.sin(t) + dy * np.cos(t)) / (h / 2))
        err = np.abs(rho - 1) * min(w, h) / 2
        keep = _robust_keep(err, it)
        if keep.sum() < 8 or keep.sum() == len(fit_pts):
            break
        fit_pts = pts[keep]
    if not (min(w, h) > 2 and max(w, h) < 1.5 * max(ctx.W, ctx.H)):  # (axes are in the turned frame)
        return None
    t = np.radians(ang)
    dx, dy = ctx.X - cx, ctx.Y - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    region = (u / (w / 2)) ** 2 + (v / (h / 2)) ** 2 <= 1
    if abs(ang) < 0.5 or abs(ang - 180) < 0.5:
        rot = ""
    else:
        rot = f' transform="rotate({_num(ang)} {_num(cx + 0.5)} {_num(cy + 0.5)})"'
    tag = f'<ellipse cx="{_num(cx + 0.5)}" cy="{_num(cy + 0.5)}" rx="{_num(w / 2)}" ry="{_num(h / 2)}"{rot}'
    return "ellipse", region, tag, 1


def _rect_family(ctx, pts):
    """The minimum-area (possibly turned) rectangle round the points, then rounded versions of it.

    Returns a list of candidates: the plain rect first, then rounded rects (corner radius estimated from the missing
    corner area, plus a few fixed fractions of the short side).
    """
    out = []
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    if w < 2 or h < 2:
        return out
    t = np.radians(ang)
    dx, dy = ctx.X - cx, ctx.Y - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    hw, hh = w / 2, h / 2  # outline points already lie on pixel edges
    if min(abs(ang) % 90, 90 - abs(ang) % 90) < 0.5:
        rot = ""
    else:
        rot = f' transform="rotate({_num(ang)} {_num(cx + 0.5)} {_num(cy + 0.5)})"'
    if rot == "" and abs(abs(ang) % 180 - 90) < 0.5:  # axis-aligned but reported turned by 90 degrees
        hw, hh = hh, hw
        u, v = v, u
    base = f'x="{_num(cx + 0.5 - hw)}" y="{_num(cy + 0.5 - hh)}" width="{_num(2 * hw)}" height="{_num(2 * hh)}"'
    region = (np.abs(u) <= hw) & (np.abs(v) <= hh)
    out.append(("rect", region, f"<rect {base}{rot}", 1))
    radii = [frac * min(2 * hw, 2 * hh) for frac in (0.12, 0.25, 0.4, 0.5)]
    # a rounded corner misses (4 - pi) r^2 of the box, so the missing area gives the radius
    deficit = 4 * hw * hh - abs(cv2.contourArea(pts.astype(np.float32)))
    if deficit > 0:
        r_est = float(np.sqrt(deficit / (4 - np.pi)))
        if 1.0 < r_est < min(hw, hh):
            radii.insert(0, r_est)
    for radius in radii:
        # signed distance to a rounded rectangle
        qx, qy = np.abs(u) - (hw - radius), np.abs(v) - (hh - radius)
        dist = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - radius
        out.append(("rounded_rect", dist <= 0, f'<rect {base} rx="{_num(radius)}"{rot}', 1))
    return out


def _rounded_box(ctx, x0, y0, x1, y1):
    """Upright rounded rectangles with exactly the shape's box; the radius comes from the area missing in the corners.

    Works for shapes that end at the canvas border too, where the traced outline is continued past the border.
    """
    m = (ctx.full | ctx.must).astype(np.uint8)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    solid = np.zeros_like(m)
    cv2.drawContours(solid, cnts, -1, 1, -1)
    w, h = x1 - x0, y1 - y0
    missing = w * h - float(solid.sum())
    if missing < 3:
        return []
    r_est = np.sqrt(missing / (4 - np.pi))
    out = []
    for r in dict.fromkeys(round(min(r_est * k, w / 2, h / 2), 1) for k in (1.0, 0.94, 1.06)):
        qx = np.abs(ctx.X - (x0 + x1) / 2) - (w / 2 - r)
        qy = np.abs(ctx.Y - (y0 + y1) / 2) - (h / 2 - r)
        dist = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
        tag = f'<rect x="{_num(x0 + 0.5)}" y="{_num(y0 + 0.5)}" width="{_num(w)}" height="{_num(h)}" rx="{_num(r)}"'
        out.append(("rounded_rect", dist <= 0, tag, 1))
    return out


PRIMITIVE_KINDS = {"circle", "ellipse", "rect", "rounded_rect", "ring", "arc", "regular_polygon", "star"}


def paint(tag: str, colour: str) -> str:
    """Add the colour attribute to a synthesized element.

    Stroked primitives (ring, arc) carry the colour as their stroke; everything else as its fill.
    """
    return f'{tag} stroke="{colour}"' if " stroke-width=" in tag else f'{tag} fill="{colour}"'


def _strokes(ctx):
    """Stroked candidates: a ring (a circle drawn with a thick outline) and an arc (part of one, butt or round ends).

    The centre line is the skeleton of the visible pixels. A ring that is partly hidden is still offered whole: the
    MUST / FORBID check decides whether the hidden part may be completed (it is FREE) or must stay open (an arc).
    """
    from skimage.morphology import skeletonize

    if ctx.n < 40:
        return []
    must = ctx.must
    skeleton = skeletonize(must)
    ys, xs = np.nonzero(skeleton)
    if len(xs) < 12:
        return []
    x, y = xs + ctx.x0, ys + ctx.y0
    A = np.c_[x, y, np.ones_like(x)].astype(np.float64)
    sol, *_ = np.linalg.lstsq(A, -(x * x + y * y).astype(np.float64), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    if r2 <= 16:
        return []
    r = float(np.sqrt(r2))
    dist = np.hypot(x - cx, y - cy)
    if np.median(np.abs(dist - r)) > max(0.8, 0.03 * r) or r > 0.75 * max(ctx.W, ctx.H):
        return []  # the centre line is not (part of) a circle
    dt = cv2.distanceTransform(np.pad(must, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    w0 = 2 * float(np.median(dt[ys, xs])) - 1.0  # width from the distance to the edge along the centre line
    if not (1.0 <= w0 <= 0.8 * r):
        return []  # a filled disc or blob, not a band
    # refine on the visible edges: the outer and inner edge are two circles round one centre
    ey, ex = np.nonzero(ctx.band_m)
    if len(ex) >= 24:
        ex, ey = (ex + ctx.x0).astype(np.float64), (ey + ctx.y0).astype(np.float64)
        de = np.hypot(ex - cx, ey - cy) - r
        side = np.abs(de) <= 0.75 * w0 + 1.5
        outer, inner = side & (de > 0), side & (de < 0)
        if outer.sum() >= 12 and inner.sum() >= 12:
            # one centre, two radii: x^2 + y^2 + D x + E y + F_side = 0
            A2 = np.c_[ex[side], ey[side], outer[side].astype(float), inner[side].astype(float)]
            b2 = -(ex[side] ** 2 + ey[side] ** 2)
            sol2, *_ = np.linalg.lstsq(A2, b2, rcond=None)
            ccx, ccy = -sol2[0] / 2, -sol2[1] / 2
            ro2, ri2 = ccx * ccx + ccy * ccy - sol2[2], ccx * ccx + ccy * ccy - sol2[3]
            if ro2 > ri2 > 1 and np.hypot(ccx - cx, ccy - cy) < 0.3 * w0 + 1:
                cx, cy = ccx, ccy
            # radii as medians, so the ends of an arc barely count
            de = np.hypot(ex - cx, ey - cy)
            # edge pixel centres sit half a pixel inside the true edge
            ro, ri = float(np.median(de[outer])) + 0.5, float(np.median(de[inner])) - 0.5
            if ro > ri > 1:
                r, w0 = (ro + ri) / 2, ro - ri
    # angular extent of the visible pixels themselves
    my, mx = np.nonzero(must)
    ang = np.arctan2(my + ctx.y0 - cy, mx + ctx.x0 - cx)
    ang_sorted = np.sort(ang)
    gaps = np.diff(np.r_[ang_sorted, ang_sorted[0] + 2 * np.pi])
    gap_i = int(np.argmax(gaps))
    span = 2 * np.pi - float(gaps[gap_i])
    out = []
    w1 = ctx.n / max(1.0, span * r)  # width from the area: band area = length x width
    if not (1.0 <= w1 <= 0.8 * r) or not (1.0 <= w0 <= 0.8 * r):
        return []
    a0 = float(ang_sorted[(gap_i + 1) % len(ang_sorted)])  # arc start: just after the largest gap, clockwise

    def ring_mask(params):
        cx_, cy_, r_, w_ = params
        return np.abs(np.hypot(ctx.X - cx_, ctx.Y - cy_) - r_) <= w_ / 2

    def arc_geom(params, cap):
        """Start angle and sweep of the arc's centre line (a round end reaches half the width past its point)."""
        cx_, cy_, r_, w_ = params
        ext = -(w_ / 2) / r_ if cap == "round" else 0.0
        start, sweep = a0 - ext, min(span + 2 * ext, 2 * np.pi - 0.05)
        return start, sweep

    def arc_mask(params, cap):
        cx_, cy_, r_, w_ = params
        start, sweep = arc_geom(params, cap)
        if sweep <= 0.2:
            return None
        mask = (np.abs(np.hypot(ctx.X - cx_, ctx.Y - cy_) - r_) <= w_ / 2) & (
            np.mod(np.arctan2(ctx.Y - cy_, ctx.X - cx_) - start, 2 * np.pi) <= sweep
        )
        if cap == "round":
            for t_ in (start, start + sweep):
                mask = mask | (np.hypot(ctx.X - cx_ - r_ * np.cos(t_), ctx.Y - cy_ - r_ * np.sin(t_)) <= w_ / 2)
        return mask

    def refine(make):
        """Small coordinate search on centre, radius and width.

        The estimates above can sit a fraction of a pixel off, which a thin stroke shows all along its length.
        Returns ``(error, (cx, cy, r, width), mask)`` or None.
        """
        best = None
        for w_ in (w0 + 0.6, w0, w0 + 1.2, w1):
            mask = make((cx, cy, r, w_))
            if mask is not None:
                err = ctx.ok(mask)[1]
                if best is None or err < best[0]:
                    best = (err, (cx, cy, r, w_), mask)
        if best is None:
            return None
        for step in (0.5, 0.25):
            moved = True
            while moved:
                moved = False
                for i in range(4):
                    for sign in (-1, 1):
                        params = list(best[1])
                        params[i] += sign * step
                        if params[3] < 1.0:
                            continue
                        mask = make(tuple(params))
                        if mask is None:
                            continue
                        err = ctx.ok(mask)[1]
                        if err < best[0] - 0.5:
                            best, moved = (err, tuple(params), mask), True
        return best

    best = refine(ring_mask)
    if best is not None:
        _, (qx, qy, qr, qw), mask = best
        # the raster check only sees the shape's own box, so a whole ring must lie inside it (the hidden part of a
        # ring is in the amodal extent, so a ring completed behind a front shape still fits)
        if (
            qx - qr - qw / 2 >= ctx.x0 - 1.5
            and qx + qr + qw / 2 <= ctx.x1 + 0.5
            and qy - qr - qw / 2 >= ctx.y0 - 1.5
            and qy + qr + qw / 2 <= ctx.y1 + 0.5
        ):
            tag = (
                f'<circle cx="{_num(qx + 0.5)}" cy="{_num(qy + 0.5)}" r="{_num(qr)}" '
                f'fill="none" stroke-width="{_num(qw)}"'
            )
            out.append(("ring", mask, tag, 1))
    if 0.5 < span < 2 * np.pi - 0.35:  # an open arc
        for cap in ("round", "butt"):
            best = refine(lambda params, cap=cap: arc_mask(params, cap))
            if best is None:
                continue
            _, params, mask = best
            qx, qy, qr, qw = params
            start, sweep = arc_geom(params, cap)
            p0 = (qx + qr * np.cos(start), qy + qr * np.sin(start))
            p1 = (qx + qr * np.cos(start + sweep), qy + qr * np.sin(start + sweep))
            d = (
                f"M{_num(p0[0] + 0.5)} {_num(p0[1] + 0.5)}A{_num(qr)} {_num(qr)} 0 {int(sweep > np.pi)} 1 "
                f"{_num(p1[0] + 0.5)} {_num(p1[1] + 0.5)}"
            )
            out.append(("arc", mask, f'<path d="{d}" fill="none" stroke-width="{_num(qw)}" stroke-linecap="{cap}"', 2))
    return out


def _polygon_points(tag):
    """The vertices of a ``<polygon points="...">`` tag as an (n, 2) array, in SVG coordinates."""
    return np.array([[float(t) for t in p.split(",")] for p in tag.split('points="')[1].split('"')[0].split()])


def _regular(ctx, pts, poly):
    """Regular polygons and stars among the polygon candidates ``poly``.

    A polygon whose corners sit evenly round a centre is a regular polygon, or a star when its corners alternate
    between two radii. It is rebuilt from centre, radii, corner count and turn, so the result is exactly regular.
    """
    from skimage.draw import polygon as draw_polygon

    out = []
    for _kind, _region, tag, _nodes in poly:
        v = _polygon_points(tag) - 0.5
        n = len(v)
        if n < 5 and n != 3 or n > 16:
            continue
        corner_centre = v.mean(0)
        rad = np.hypot(*(v - corner_centre).T)
        th = np.arctan2(v[:, 1] - corner_centre[1], v[:, 0] - corner_centre[0])
        order = np.argsort(th)
        rad, th = rad[order], th[order]
        step = np.diff(np.r_[th, th[0] + 2 * np.pi])
        if np.abs(step - 2 * np.pi / n).max() > 0.12:
            continue  # corners not evenly spaced round the centre
        shapes = []
        if rad.std() <= 0.05 * rad.mean() and n <= 12:
            shapes.append(("regular_polygon", [rad.mean()] * n))
        if n % 2 == 0 and n >= 8:
            ra, rb = rad[0::2], rad[1::2]
            if (
                ra.std() <= 0.06 * ra.mean()
                and rb.std() <= 0.06 * rb.mean()
                and abs(ra.mean() - rb.mean()) > 0.15 * rad.mean()
            ):
                shapes.append(("star", [ra.mean() if k % 2 == 0 else rb.mean() for k in range(n)]))
        # centre from the pixels: sharp tips lose pixels to anti-aliasing, but the centre of mass barely moves.
        # A shape that is partly hidden keeps the centre of its corners.
        my, mx = np.nonzero(ctx.must)
        area = 0.5 * abs(float(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1))))
        whole = len(mx) and abs(len(mx) - area) <= 0.06 * area
        centre = np.array([mx.mean() + ctx.x0, my.mean() + ctx.y0]) if whole else corner_centre
        turn = float(np.angle(np.exp(1j * (th - 2 * np.pi * np.arange(n) / n)).mean()))  # angle of the first corner
        for name, radii in shapes:
            radii = np.array(radii)
            if name == "regular_polygon":
                # size from the SIDES: outline points near the middle of each side sit at the apothem
                P = np.asarray(pts, np.float64) - centre
                phi = np.arctan2(P[:, 1], P[:, 0])
                k = np.round((phi - turn) / (2 * np.pi / n) - 0.5)
                mid = turn + 2 * np.pi * (k + 0.5) / n
                dphi = np.angle(np.exp(1j * (phi - mid)))
                near = np.abs(dphi) < 0.5 * np.pi / n
                if near.sum() >= 3 * n:
                    apothem = float(np.median(np.hypot(P[near, 0], P[near, 1]) * np.cos(dphi[near])))
                    radii = np.full(n, apothem / np.cos(np.pi / n))
            best = None
            # star tips are blunted by anti-aliasing: grow the outer radius until the sides fit
            for scale in (1.0, 1.015, 1.03, 1.045, 1.06, 0.985):
                trial = radii.copy()
                if name == "star":
                    trial[trial >= trial.mean()] *= scale
                elif scale != 1.0:
                    continue
                corners = np.array(
                    [
                        [
                            centre[0] + trial[q] * np.cos(turn + 2 * np.pi * q / n),
                            centre[1] + trial[q] * np.sin(turn + 2 * np.pi * q / n),
                        ]
                        for q in range(n)
                    ]
                )
                mask = np.zeros(ctx.must.shape, bool)
                rows, cols = draw_polygon(corners[:, 1] - ctx.y0, corners[:, 0] - ctx.x0, mask.shape)
                mask[rows, cols] = True
                err = ctx.ok(mask)[1]
                if best is None or err < best[0]:
                    best = (err, corners, mask)
            _, corners, mask = best
            points = " ".join(f"{_num(px + 0.5)},{_num(py + 0.5)}" for px, py in corners)
            out.append((name, mask, '<polygon points="' + points + '"', n))
    return out


def _learned_regular(ctx, must, forbid):
    """A star or regular polygon partly hidden behind shapes in front, named by the learned recogniser.

    The recogniser (``shape_net``) names the shape and its corner count from the visible part, and the shape is
    fitted to the visible tips alone (the covered pixels do not count). It is offered as one more candidate; the
    MUST / FORBID check decides as for any other. Returns a list with at most one candidate.
    """
    try:
        from .shape_net import fit_regular, recognise

        free = ~must & ~forbid
        if free.sum() < 0.05 * must.sum():
            return []  # nothing hidden: the corner finder already saw it all
        pred = recognise(must)
        if not pred or pred["p"] < TRUST_P or pred["kind"] not in ("regular_polygon", "star"):
            return []
        star = pred["kind"] == "star"
        n = pred["corners"] // 2 if star else pred["corners"]
        if not 3 <= n <= 12:
            return []
        ys, xs = np.nonzero(must)
        # only the covering pixels near the shape may hide part of it
        pad = int(0.6 * max(np.ptp(xs), np.ptp(ys))) + 2
        window = np.zeros_like(must)
        window[max(0, ys.min() - pad) : ys.max() + pad, max(0, xs.min() - pad) : xs.max() + pad] = True
        fit = fit_regular(must, n, star, ignore=free & window)
        if not fit:
            return []
        H, W = must.shape
        region = (_tag_alpha(fit["tag"], W, H) >= 0.5)[ctx.y0 : ctx.y1, ctx.x0 : ctx.x1]
        return [(fit["kind"], region, fit["tag"], fit["nodes"])]
    except Exception:
        return []


def _sharpen(loop, verts, trim=2.0, max_move=3.0):
    """Move polygon vertices to where their straight sides meet.

    A line is fitted to each side's outline points (leaving out ``trim`` pixels at each end, where the corners are
    rounded off), and every vertex is put where its two side lines cross: sharp designer corners instead of blurred,
    cut-off ones. A vertex moves at most ``max_move`` pixels.
    """
    loop = np.asarray(loop, np.float64)
    verts = np.asarray(verts, np.float64)
    n = len(verts)
    if n < 3:
        return verts
    lines = []
    for i in range(n):
        p, q = verts[i], verts[(i + 1) % n]
        L = np.hypot(*(q - p))
        if 2 * trim + 2 > L:
            lines.append(None)
            continue
        u = (q - p) / L
        t = (loop - p) @ u
        dist = np.abs((loop - p) @ np.array([-u[1], u[0]]))
        side_pts = loop[(t > trim) & (t < L - trim) & (dist < 1.5)]  # outline points along this side, no corners
        if len(side_pts) < max(3, 0.4 * (L - 2 * trim)):
            lines.append(None)
            continue
        c = side_pts.mean(0)
        _, _, vt = np.linalg.svd(side_pts - c)
        lines.append((c, vt[0]))  # point, direction
    out = verts.copy()
    for i in range(n):
        l0, l1 = lines[i - 1], lines[i]  # sides ending / starting at vertex i
        if l0 is None or l1 is None:
            continue
        (c0, d0), (c1, d1) = l0, l1
        M = np.c_[d0, -d1]
        if abs(np.linalg.det(M)) < 0.08:  # (almost) parallel sides: keep the vertex
            continue
        s_, _ = np.linalg.solve(M, c1 - c0)
        v = c0 + s_ * d0
        if np.hypot(*(v - verts[i])) <= max_move:
            out[i] = v
    return out


def _shallow(tag):
    """Count polygon vertices that barely turn (less than 25 degrees).

    Many of them mean a curve drawn as facets, which a designer would not do.
    """
    v = _polygon_points(tag)
    if len(v) < 5:
        return 0
    a, b = v - np.roll(v, 1, 0), np.roll(v, -1, 0) - v
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    return int((cos > np.cos(np.radians(25))).sum())


def _polygon(ctx, pts, loop=None):
    """Polygon candidates with 3 to 16 corners, simplified at several tolerances.

    Simplifies the convex hull of ``pts`` and, when the ordered outline ``loop`` is given (non-convex shapes), the
    outline itself; vertices are then sharpened to where the sides meet.
    """
    from skimage.draw import polygon as draw_polygon

    hull = cv2.convexHull(pts.astype(np.float32))[:, 0, :]
    out = []
    sources = [(hull, eps) for eps in (3.0, 2.0, 1.2)]
    if loop is not None:
        sources += [(loop, eps) for eps in (2.5, 1.6, 1.0)]
    seen = set()
    for src, eps in sources:
        verts = cv2.approxPolyDP(src.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :]
        key = (len(verts), round(float(verts.sum()), 1))
        if key in seen:
            continue
        seen.add(key)
        if 3 <= len(verts) <= 16:
            verts = _sharpen(loop if loop is not None else pts, verts)
            region = np.zeros(ctx.must.shape, bool)
            rows, cols = draw_polygon(verts[:, 1] - ctx.y0, verts[:, 0] - ctx.x0, region.shape)
            region[rows, cols] = True
            points = " ".join(f"{_num(x + 0.5)},{_num(y + 0.5)}" for x, y in verts)
            out.append(("polygon", region, '<polygon points="' + points + '"', len(verts)))
    return out


# ------------------------------------------------------------------ weighted Schneider Bezier fitting
# Curve fitting after P. J. Schneider, "An Algorithm for Automatically Fitting Digitized Curves" (Graphics Gems,
# 1990), with a weight per outline point: points with weight 0 (hidden or overpainted) do not pull on the curve.
# A cubic segment is an array of four control points; P is an (n, 2) run of outline points and u their parameters.


def _bez(ctrl, t):
    """Points of the cubic Bezier ``ctrl`` at parameters ``t``."""
    t = t[:, None]
    mt = 1 - t
    return mt**3 * ctrl[0] + 3 * mt * mt * t * ctrl[1] + 3 * mt * t * t * ctrl[2] + t**3 * ctrl[3]


def _chord_param(P):
    """Initial parameters for the points: cumulative chord length, scaled to 0..1."""
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(P))


def _fit_one(P, u, t1, t2):
    """Schneider's least-squares cubic with fixed ends and fixed end tangents ``t1`` / ``t2``; only the handle
    lengths are solved. Falls back to a third of the chord when the solution is degenerate."""
    p0, p3 = P[0], P[-1]
    b1 = 3 * (1 - u) ** 2 * u
    b2 = 3 * (1 - u) * u**2
    A1, A2 = b1[:, None] * t1, b2[:, None] * t2
    C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    tmp = P - (((1 - u) ** 3 + b1)[:, None] * p0 + (b2 + u**3)[:, None] * p3)
    X = np.array([np.sum(A1 * tmp), np.sum(A2 * tmp)])
    det = C[0, 0] * C[1, 1] - C[0, 1] ** 2
    seg = np.linalg.norm(p3 - p0)
    if abs(det) > 1e-9:
        a1 = (X[0] * C[1, 1] - X[1] * C[0, 1]) / det
        a2 = (C[0, 0] * X[1] - C[0, 1] * X[0]) / det
    else:
        a1 = a2 = seg / 3
    if a1 < 1e-3 * seg or a2 < 1e-3 * seg or a1 > 2 * seg + 3 or a2 > 2 * seg + 3:
        a1 = a2 = seg / 3
    return np.array([p0, p0 + a1 * t1, p3 + a2 * t2, p3])


def _reparam(ctrl, P, u):
    """One Newton-Raphson step moving each parameter towards the closest curve point.

    The old parameters are kept if the new ones would no longer be in order.
    """
    q = _bez(ctrl, u)
    d1 = 3 * (
        (1 - u)[:, None] ** 2 * (ctrl[1] - ctrl[0])
        + 2 * ((1 - u) * u)[:, None] * (ctrl[2] - ctrl[1])
        + (u[:, None] ** 2) * (ctrl[3] - ctrl[2])
    )
    d2 = 6 * ((1 - u)[:, None] * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + u[:, None] * (ctrl[3] - 2 * ctrl[2] + ctrl[1]))
    num = np.sum((q - P) * d1, 1)
    den = np.sum(d1 * d1, 1) + np.sum((q - P) * d2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_new = np.where(np.abs(den) > 1e-9, u - num / den, u)
    u_new = np.clip(u_new, 0, 1)
    return u_new if np.all(np.diff(u_new) >= 0) else u


def _unit(v):
    """``v`` scaled to length 1 (unchanged if it is almost zero)."""
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _fit_free(P, w, u, t1=None, t2=None):
    """Weighted least-squares cubic with fixed end points.

    An end with a tangent (``t1`` / ``t2``) keeps that direction (a smooth G1 joint); an end without one (a real
    corner) gets a fully free handle. Returns the control points, or None if the system is rank deficient.
    """
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u**2 * (1 - u), u**3
    sw = np.sqrt(np.maximum(w, 0))
    rhs = P - np.outer(b0, P[0]) - np.outer(b3, P[-1])
    cols, names = [], []
    base = np.zeros_like(P)
    if t1 is None:
        cols += [np.c_[b1, np.zeros_like(b1)], np.c_[np.zeros_like(b1), b1]]
        names += ["1x", "1y"]
    else:
        base += np.outer(b1, P[0])
        cols.append(b1[:, None] * t1[None, :])
        names.append("1a")
    if t2 is None:
        cols += [np.c_[b2, np.zeros_like(b2)], np.c_[np.zeros_like(b2), b2]]
        names += ["2x", "2y"]
    else:
        base += np.outer(b2, P[-1])
        cols.append(b2[:, None] * t2[None, :])
        names.append("2a")
    rhs = rhs - base
    A = np.stack([c.reshape(-1) for c in cols], 1) * np.repeat(sw, 2)[:, None]
    y = rhs.reshape(-1) * np.repeat(sw, 2)
    x, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)
    if rank < A.shape[1]:
        return None
    v = dict(zip(names, x))
    c1 = np.array([v["1x"], v["1y"]]) if t1 is None else P[0] + max(v["1a"], 0.0) * t1
    c2 = np.array([v["2x"], v["2y"]]) if t2 is None else P[-1] + max(v["2a"], 0.0) * t2
    return np.array([P[0], c1, c2, P[-1]])


def _polish(P, w, u, ctrl, emax, it=12, t1=None, t2=None):
    """Refine an accepted segment with free handles, as long as that brings it closer to the outline.

    A refit is taken only if its mean weighted error drops and its largest error stays within ``emax``.
    """
    e0 = np.linalg.norm(_bez(ctrl, u) - P, axis=1) * w
    best, best_err = ctrl, float(e0.mean())
    for _ in range(it):
        cf = _fit_free(P, w, u, t1, t2)
        if cf is None:
            break
        u = _reparam(cf, P, u)
        ef = np.linalg.norm(_bez(cf, u) - P, axis=1) * w
        if float(ef.mean()) < best_err - 1e-3 and ef.max() <= max(emax, 1e-6) + 1e-6:
            best, best_err = cf, float(ef.mean())
    return best


def _fit_cubic(P, w, t1, t2, tol, depth=0, free1=False, free2=False):
    """Fit cubic segments to the points ``P`` so that no weighted error exceeds ``tol``; split where needed.

    Args:
        P: (n, 2) outline points from one end to the other.
        w: Weight per point; 0 means the point does not count.
        t1, t2: Unit tangents at the start (pointing in) and at the end (pointing back).
        tol: Largest weighted distance allowed.
        depth: Recursion depth (splitting stops after 12 levels).
        free1, free2: That end is a real corner, so its handle may turn freely; otherwise the tangent is kept (G1).

    Returns:
        A list of cubic segments (4 x 2 control point arrays).
    """
    if len(P) == 2:
        s = np.linalg.norm(P[1] - P[0]) / 3
        return [np.array([P[0], P[0] + s * t1, P[1] + s * t2, P[1]])]
    k1, k2 = (None if free1 else t1), (None if free2 else t2)
    u = _chord_param(P)
    ctrl = _fit_one(P, u, t1, t2)
    for _ in range(4):
        e = np.linalg.norm(_bez(ctrl, u) - P, axis=1) * w
        if e.max() <= tol:
            return [_polish(P, w, u, ctrl, e.max(), t1=k1, t2=k2)]
        u = _reparam(ctrl, P, u)
        ctrl = _fit_one(P, u, t1, t2)
    e = np.linalg.norm(_bez(ctrl, u) - P, axis=1) * w
    if e.max() <= tol or depth > 12 or len(P) < 6:
        return [ctrl]
    # tangents estimated on a blurred outline can be off by a few degrees at corners: let corner handles turn freely
    uf = u.copy()
    for _ in range(10):
        cf = _fit_free(P, w, uf, k1, k2)
        if cf is None:
            break
        uf = _reparam(cf, P, uf)
        ef = np.linalg.norm(_bez(cf, uf) - P, axis=1) * w
        if ef.max() <= tol:
            return [_polish(P, w, uf, cf, ef.max(), t1=k1, t2=k2)]
    # split at the worst point, with a shared tangent there
    s = int(np.clip(np.argmax(e[1:-1]) + 1, 2, len(P) - 3))
    tc = _unit(P[s - 1] - P[s + 1])
    return _fit_cubic(P[: s + 1], w[: s + 1], t1, tc, tol, depth + 1, free1, False) + _fit_cubic(
        P[s:], w[s:], -tc, t2, tol, depth + 1, False, free2
    )


def _fit_loop(P, w, tol, corner_cos=0.5):
    """Fit a closed outline with cubic segments; hard corners are kept as joints between segments.

    Args:
        P: (n, 2) points of the closed outline, in order.
        w: Weight per point (see ``_fit_cubic``).
        tol: Largest weighted distance allowed.
        corner_cos: A point is a corner when the angle between its neighbours on either side is sharper than
            ``arccos(-corner_cos)``.

    Returns:
        A list of cubic segments (straight ones written as lines), or None if the outline is too short.
    """
    from skimage.measure import approximate_polygon

    n = len(P)
    if n < 8:
        return None
    poly = approximate_polygon(P, 1.0)
    corners = []
    for p in poly[:-1] if np.allclose(poly[0], poly[-1]) else poly:
        i = int(np.argmin(np.linalg.norm(P - p, axis=1)))
        a, b = P[(i - 6) % n] - P[i], P[(i + 6) % n] - P[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na > 0 and nb > 0 and float(a @ b / (na * nb)) > -corner_cos:
            corners.append(i)
    corners = sorted(set(corners))
    if len(corners) < 2:  # smooth loop: split at two far-apart points
        i0 = 0
        i1 = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
        corners = sorted({i0, i1})
        smooth_joint = True
    else:
        smooth_joint = False
    # sharp corners: the blurred outline cuts every corner off, so put it where the two sides' tangent lines meet
    sharp = {}
    if not smooth_joint:

        def side(i, sgn):
            """Line through the outline 3..12 points away from corner i, directed away from the corner."""
            Q = P[[(i + sgn * k) % n for k in range(3, 13)]]
            c = Q.mean(0)
            _, _, vt = np.linalg.svd(Q - c)
            return c, (vt[0] if vt[0] @ (Q[-1] - Q[0]) > 0 else -vt[0])

        for i in corners:
            (ca, da), (cb, db) = side(i, -1), side(i, 1)
            M = np.c_[da, -db]
            if abs(np.linalg.det(M)) < 0.15:
                continue
            s_, _ = np.linalg.solve(M, cb - ca)
            v = ca + s_ * da
            if np.hypot(*(v - P[i])) <= 3.0:
                sharp[i] = (v, da, db)
    segs = []
    n_corners = len(corners)
    for j in range(n_corners):
        a, b = corners[j], corners[(j + 1) % n_corners]
        idx = np.arange(a, b + 1) if b > a else np.r_[np.arange(a, n), np.arange(0, b + 1)]
        Q, wq = P[idx].copy(), w[idx].copy()
        if len(Q) < 2:
            continue
        if smooth_joint:
            t1 = _unit(P[(a + 2) % n] - P[(a - 2) % n])
            t2 = _unit(P[(b - 2) % n] - P[(b + 2) % n])
        else:
            t1 = _unit(Q[min(2, len(Q) - 1)] - Q[0])
            t2 = _unit(Q[max(-3, -len(Q))] - Q[-1])
            if len(Q) > 8:
                # end the run at the sharp corner; the rounded-off points near it do not count
                if a in sharp:
                    Q[0] = sharp[a][0]
                    t1 = sharp[a][2]
                    wq[1:][np.hypot(*(Q[1:] - Q[0]).T) < 2.5] = 0
                if b in sharp:
                    Q[-1] = sharp[b][0]
                    t2 = sharp[b][1]
                    wq[:-1][np.hypot(*(Q[:-1] - Q[-1]).T) < 2.5] = 0
        segs += _fit_cubic(Q, wq, t1, t2, tol, free1=not smooth_joint, free2=not smooth_joint)
    return [_straighten(c) for c in segs]


def _straighten(c, eps=0.35):
    """A cubic whose handles lie on its chord is a straight line: rewrite it with handles at 1/3 and 2/3 of the chord,
    which ``_loops_d`` writes as ``L`` instead of ``C``."""
    d = c[3] - c[0]
    L = float(np.hypot(*d))
    if L < 1e-6:
        return c
    nrm = np.array([-d[1], d[0]]) / L
    t1, t2 = (c[1] - c[0]) @ d / L**2, (c[2] - c[0]) @ d / L**2
    if (
        abs((c[1] - c[0]) @ nrm) <= eps
        and abs((c[2] - c[0]) @ nrm) <= eps
        and -0.05 <= t1 <= 1.05
        and -0.05 <= t2 <= 1.05
    ):
        return np.array([c[0], c[0] + d / 3, c[0] + 2 * d / 3, c[3]])
    return c


def _raster_loops(ctx, loops):
    """Rasterise closed loops of cubic segments over the crop box, combined with the even-odd rule."""
    from skimage.draw import polygon as draw_polygon

    region = np.zeros(ctx.must.shape, bool)
    for segs in loops:
        pts = []
        for c in segs:
            L = np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
            t = np.linspace(0, 1, max(4, int(L / 0.7)))
            pts.append(_bez(c, t))
        q = np.concatenate(pts)
        mask = np.zeros_like(region)
        rows, cols = draw_polygon(q[:, 1] - ctx.y0, q[:, 0] - ctx.x0, region.shape)
        mask[rows, cols] = True
        region ^= mask
    return region


def _loops_d(loops):
    """SVG path data for closed loops of cubic segments (straight segments as ``L``)."""
    out = []
    for segs in loops:
        c0 = segs[0][0]
        parts = [f"M{_num(c0[0] + 0.5)} {_num(c0[1] + 0.5)}"]
        for c in segs:
            if np.allclose(c[1], c[0] + (c[3] - c[0]) / 3, atol=0.05) and np.allclose(
                c[2], c[0] + 2 * (c[3] - c[0]) / 3, atol=0.05
            ):
                parts.append(f"L{_num(c[3][0] + 0.5)} {_num(c[3][1] + 0.5)}")
            else:
                parts.append("C" + " ".join(f"{_num(p[0] + 0.5)} {_num(p[1] + 0.5)}" for p in c[1:]))
        out.append(" ".join(parts) + " Z")
    return " ".join(out)


def _score(item):
    return item[0]


# ------------------------------------------------------------------ main entry
def _is_round(tag):
    """True for the tag of a (nearly) square box whose corner radius is (nearly) half its side."""
    w, h, rx = (float(re.search(rf' {k}="([-0-9.]+)"', tag).group(1)) for k in ("width", "height", "rx"))
    return abs(w - h) <= 0.05 * max(w, h) and rx >= 0.48 * min(w, h)


def synth_shape(
    must: np.ndarray,
    forbid: np.ndarray,
    full: np.ndarray,
    tols=(4.0, 2.5, 1.6, 1.0, 0.7),
    primitives: bool = True,
    hard: np.ndarray | None = None,
    strict: bool = False,
    curves: bool = True,
    return_all: bool = False,
    strict_lim: float = 0.04,
    soft: np.ndarray | None = None,
    faithful: bool = False,
):
    """Find the simplest geometry that covers MUST and stays out of FORBID (everything else is FREE).

    Args:
        must: Bool mask (H x W) of the pixels the shape shows.
        forbid: Bool mask of the pixels the shape must not cover.
        full: Bool mask of the shape's full (amodal) extent, including parts hidden behind later shapes.
        tols: Bezier fitting tolerances, coarsest first; the first one that passes is used.
        primitives: Try primitives and polygons before Bezier paths.
        hard: Pixels that must be covered almost exactly.
        strict: Exact refit of the shape's own outline (no tucking under neighbours, every edge pixel counts).
        curves: Allow a Bezier path when no primitive or polygon passes.
        return_all: Return every passing candidate, best first, instead of only the best one.
        strict_lim: Allowed error per edge pixel in strict mode.
        soft: Optional sub-pixel coverage (H x W, 0..1) to take the outline from, e.g. from ``soft_alpha``.
        faithful: Simplify only what is hidden. Edge errors cost more, so a rounded box is not drawn as a plain
            one, polygons that cut off rounded corners are out, and curves follow visible edges within a pixel.

    Returns:
        A dict with ``kind``, ``tag`` (an SVG element without colour or closing ``/>``; see ``paint``), ``nodes``
        and ``err`` (Bezier paths also carry ``tol``; a near-primitive also carries ``residual``, the full-size
        mask of visible pixels it leaves for a patch on top). None when nothing passes, in which case the caller
        keeps the traced outline. With ``return_all``, a list of such dicts.
    """
    if must.sum() < 12:
        return None  # specks keep their exact outline
    if faithful:
        tols = tuple(t for t in tols if t <= 1.0)
    # lines and bars (at most about 4 px thick) get primitives only
    thin = cv2.distanceTransform(np.pad(must, 1).astype(np.uint8), cv2.DIST_L2, 3).max() <= 2.0
    if thin:  # a bar has no hidden extent: it keeps exactly its own pixels
        forbid = forbid | ~must
        full, hard, strict = must, None, True
    from scipy.ndimage import gaussian_filter
    from skimage.measure import find_contours

    if not strict:
        # an isolated speck of "earlier" colour enclosed by this shape is a labelling slip, not a hole
        n_parts, forbid_labels, forbid_stats, _ = cv2.connectedComponentsWithStats(
            forbid.astype(np.uint8), connectivity=8
        )
        small = [i for i in range(1, n_parts) if forbid_stats[i, 4] <= max(30, 0.006 * must.sum())]
        if small and n_parts > 2:
            big = np.isin(forbid_labels, [i for i in range(1, n_parts) if i not in small])
            reach = cv2.dilate(big.astype(np.uint8), K3, iterations=2).astype(bool)
            # the corners outside a rounded icon that fills the picture are small too, but they are not enclosed
            rim = np.r_[forbid_labels[0], forbid_labels[-1], forbid_labels[:, 0], forbid_labels[:, -1]]
            enclosed = [i for i in small if not (reach & (forbid_labels == i)).any() and i not in rim]
            if enclosed:
                forbid = forbid & ~np.isin(forbid_labels, enclosed)
    ctx = _Ctx(must, forbid, full, hard=hard, strict=strict, strict_lim=strict_lim)
    err_weight = 0.1 if faithful else 0.12 / ctx.lim  # price of one wrong edge pixel, in nodes
    forbid_near = cv2.dilate(ctx.forbid.astype(np.uint8), K3, iterations=2).astype(bool)

    # outline points of the (amodal) shape, sub-pixel, in absolute pixel-centre coordinates.
    # The outline is tucked a little way into FREE pixels next to the shape, so no gap opens along a front shape.
    free = ~ctx.forbid & ~ctx.must
    tuck = cv2.dilate(ctx.must.astype(np.uint8), K3, iterations=2).astype(bool) & free
    # gaps left by front shapes in hard pixels: tuck well past them
    tuck |= cv2.dilate(ctx.hard.astype(np.uint8), K3, iterations=3).astype(bool) & free
    if strict:  # exact refit: the outline is the shape's own edge, no tucking
        tuck[:] = False
    src = ctx.full | ctx.must | tuck
    # a hole that holds nothing forbidden (e.g. letters printed on top of a band) is no hole: the shape continues
    # under it, and may extend there
    n_gaps, gap_labels = cv2.connectedComponents((~src).astype(np.uint8), connectivity=4)
    on_border = set(np.unique(np.r_[gap_labels[0], gap_labels[-1], gap_labels[:, 0], gap_labels[:, -1]]).tolist())
    holds_forbid = set(np.unique(gap_labels[ctx.forbid & ~src]).tolist())
    filled_holes = np.isin(gap_labels, [i for i in range(1, n_gaps) if i not in on_border and i not in holds_forbid])
    ctx.allowed |= filled_holes
    ctx.cap = 0.3 * max(1, int(ctx.allowed.sum())) + 3
    src = (src | filled_holes).astype(np.float32)
    padded = np.pad(src, 4)

    # shapes running off the canvas continue past its border (a tip that merely touches it does not: no spike)
    def cut_off(at_border, inside):
        """True when the shape is as wide at the border as just inside it, i.e. really cut off."""
        return at_border.sum() >= 8 and at_border.sum() >= 0.7 * inside.sum()

    if ctx.y0 == 0 and cut_off(padded[4], padded[8]):
        padded[:4] = padded[4]
    if ctx.y1 == ctx.H and cut_off(padded[-5], padded[-9]):
        padded[-4:] = padded[-5]
    if ctx.x0 == 0 and cut_off(padded[:, 4], padded[:, 8]):
        padded[:, :4] = padded[:, 4:5]
    if ctx.x1 == ctx.W and cut_off(padded[:, -5], padded[:, -9]):
        padded[:, -4:] = padded[:, -5:-4]
    padded = np.pad(padded, 2)  # empty rim: outlines always close (never open at the array edge)
    level = gaussian_filter(padded, 0.6)
    if soft is not None:  # sub-pixel outline read from the input's own anti-aliasing
        level = np.pad(np.pad(soft[ctx.y0 : ctx.y1, ctx.x0 : ctx.x1].astype(np.float64), 4), 2)
    # find_contours gives (row, col) in the padded array: swap to (x, y) and remove the 4 + 2 padding
    loops_pts = [c[:, ::-1] - 6 + np.array([ctx.x0, ctx.y0]) for c in find_contours(level, 0.5) if len(c) >= 8]
    if not loops_pts:
        return None
    all_pts = np.concatenate(loops_pts)

    def edge_weight(P):
        """1 for outline points that face FORBID (visible edges, constrained), 0 for the others (free)."""
        ix = np.clip(np.round(P[:, 0]).astype(int) - ctx.x0, 0, ctx.must.shape[1] - 1)
        iy = np.clip(np.round(P[:, 1]).astype(int) - ctx.y0, 0, ctx.must.shape[0] - 1)
        return forbid_near[iy, ix].astype(np.float64)

    visible_pts = all_pts[edge_weight(all_pts) > 0]
    # cost of each primitive kind; polygons and paths cost by their number of nodes
    COST = {
        "circle": 1.0,
        "ellipse": 1.4,
        "rect": 1.2,
        "rounded_rect": 1.6,
        "ring": 1.3,
        "arc": 1.5,
        "regular_polygon": 1.5,
        "star": 1.6,
    }
    designer = not os.environ.get("NO_DESIGNER_SHAPES")  # ring / arc / regular polygon / star
    passing = []
    longest = max(len(loop) for loop in loops_pts)
    main_only = len(loops_pts) > 1 and all(len(loop) < 0.12 * longest for loop in loops_pts if len(loop) < longest)
    if main_only:
        # only tiny pockets besides the main outline: fit the primitive to the main outline
        # (the raster check still counts the pockets)
        loops_pts = [max(loops_pts, key=len)]
        all_pts = loops_pts[0]
        visible_pts = all_pts[edge_weight(all_pts) > 0]
    if primitives and len(loops_pts) == 1:
        candidates = []
        fit_pts = visible_pts if len(visible_pts) >= 0.35 * len(all_pts) else all_pts
        for fit in (_circle, _ellipse):
            # fit to the visible-edge points, and to the whole outline
            for pts in (fit_pts, all_pts) if fit_pts is not all_pts else (all_pts,):
                cand = fit(ctx, pts)
                if cand:
                    candidates.append(cand)
        candidates += _rect_family(ctx, all_pts)
        # the axis-aligned box of the (amodal) shape itself, which gap tucks and stray pixels cannot tilt
        ys, xs = np.nonzero(ctx.full | ctx.must)
        if len(ys):
            bx0, bx1, by0, by1 = (
                xs.min() + ctx.x0 - 0.5,
                xs.max() + ctx.x0 + 0.5,
                ys.min() + ctx.y0 - 0.5,
                ys.max() + ctx.y0 + 0.5,
            )
            box = np.array([[bx0, by0], [bx1, by0], [bx1, by1], [bx0, by1]], np.float64)
            candidates += _rect_family(ctx, box)[:1]
            if faithful:
                candidates += _rounded_box(ctx, bx0, by0, bx1, by1)
        if faithful:  # a box as round as its sides allow is a circle: offer it only as one
            candidates = [c for c in candidates if c[0] != "rounded_rect" or not _is_round(c[2])]
        poly = _polygon(ctx, all_pts, loops_pts[0])
        candidates += poly
        if designer:
            candidates += _regular(ctx, all_pts, poly) + _strokes(ctx)
            if not strict and not any(c[0] in ("regular_polygon", "star") for c in candidates):
                candidates += _learned_regular(ctx, must, forbid)
        for kind, region, tag, nodes in candidates:
            if faithful and ctx.escapes(kind, tag):
                continue
            ok, err = ctx.ok(region)
            if (
                not ok
                and not strict
                and kind in AMODAL_KINDS
                and err <= 0.5 * ctx.lim
                and int((ctx.hard & ~region).sum()) <= ctx.hard_lim
            ):
                # a designer shape that follows its visible edge closely may go further behind what covers it than a
                # free outline: its few parameters are pinned by the visible edge (half an ellipse fixes the rest)
                ok = int((region & ~ctx.allowed).sum()) <= AMODAL_SHARE * int(region.sum())
            if ok and kind in ("ring", "arc") and not strict and err > 0.5 * ctx.lim:
                ok = False  # a thin stroke shows any drift along its whole length
            if os.environ.get("DBG_SYNTH"):
                print("cand", kind, ok, round(err, 1), round(ctx.lim, 1), tag[:90])
            if ok and faithful and kind == "polygon":
                ok = _shallow(tag) == 0 and err <= 0.5 * ctx.lim
            cost = COST.get(kind, 0.55 * nodes) + (0.35 * _shallow(tag) if kind == "polygon" else 0.0)
            if ok:  # error relative to the allowed deviation (independent of size)
                passing.append((cost + err_weight * err, {"kind": kind, "tag": tag, "nodes": nodes, "err": err}))
            elif kind in COST and ctx.n >= 1500:
                # near-primitive: no spill, and the few visible pixels it misses are small patches.
                # Emit the primitive plus a residual patch for the missed pixels.
                residual = ctx.must & ~region
                spill = int((ctx.forb_core & region).sum()) + 0.35 * int((ctx.forb_band & region).sum())
                if (
                    spill <= ctx.lim
                    and int((region & ~ctx.allowed).sum()) <= ctx.cap
                    and residual.sum() <= 0.02 * ctx.n
                ):
                    full_res = np.zeros((ctx.H, ctx.W), bool)
                    full_res[ctx.y0 : ctx.y1, ctx.x0 : ctx.x1] = (
                        cv2.dilate(residual.astype(np.uint8), K3).astype(bool) & ~ctx.forbid
                    )
                    passing.append(
                        (
                            cost + 1.0 + (err_weight if faithful else 0.0005) * float(residual.sum()),
                            {
                                "kind": kind,
                                "tag": tag,
                                "nodes": nodes,
                                "err": float(residual.sum()),
                                "residual": full_res,
                            },
                        )
                    )
        if passing and min(passing, key=_score)[0] <= 1.7 and not return_all:  # a true primitive: done
            return min(passing, key=_score)[1]
    if primitives and designer and len(loops_pts) == 2:  # a band round a hole: a ring?
        rings = []
        for kind, region, tag, nodes in _strokes(ctx):
            ok, err = ctx.ok(region)
            if ok and kind == "ring" and (strict or err <= 0.5 * ctx.lim):
                rings.append(
                    (COST[kind] + 0.12 * err / ctx.lim, {"kind": kind, "tag": tag, "nodes": nodes, "err": err})
                )
        if rings:
            passing.append(min(rings, key=_score))
            if not return_all:
                return passing[-1][1]
    if primitives and len(loops_pts) > 1:  # several parts or holes: one polygon per loop
        from skimage.draw import polygon as draw_polygon

        for eps in (1.0,) if faithful else (2.5, 1.6, 1.0):
            polys = [cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :] for P in loops_pts]
            polys = [verts for verts in polys if len(verts) >= 3]
            n_verts = sum(len(verts) for verts in polys)
            if not polys or max(len(verts) for verts in polys) > 16:
                continue
            region = np.zeros(ctx.must.shape, bool)
            for verts in polys:
                mask = np.zeros_like(region)
                rows, cols = draw_polygon(verts[:, 1] - ctx.y0, verts[:, 0] - ctx.x0, region.shape)
                mask[rows, cols] = True
                region ^= mask
            ok, err = ctx.ok(region)
            if ok:
                d = " ".join(
                    "M" + " L".join(f"{_num(x + 0.5)} {_num(y + 0.5)}" for x, y in verts) + " Z" for verts in polys
                )
                passing.append(
                    (
                        0.55 * n_verts + 0.002 * err,
                        {"kind": "polygon", "tag": f'<path d="{d}" fill-rule="evenodd"', "nodes": n_verts, "err": err},
                    )
                )
                break
    if thin or not curves:  # a thin bar is a rect / polygon or nothing
        if return_all:
            return [c for _, c in sorted(passing, key=_score)]
        return min(passing, key=_score)[1] if passing else None
    # fewest-segment Bezier path (the coarsest tolerance that passes)
    loop_weights = [np.maximum(edge_weight(P), 0.0) for P in loops_pts]
    for tol in tols:
        loops = []
        for P, w in zip(loops_pts, loop_weights):
            if w.sum() == 0:  # whole loop hidden or overpainted: still keep its shape
                w = np.full(len(P), 0.25)
            segs = _fit_loop(P, w, tol)
            if segs:
                loops.append(segs)
        if not loops:
            break
        region = _raster_loops(ctx, loops)
        ok, err = ctx.ok(region)
        if ok:
            n_segs = sum(len(s) for s in loops)
            passing.append(
                (
                    0.9 * n_segs + 0.002 * err,
                    {
                        "kind": "path",
                        "tag": f'<path d="{_loops_d(loops)}" fill-rule="evenodd"',
                        "nodes": n_segs,
                        "err": err,
                        "tol": tol,
                    },
                )
            )
            if not return_all:
                break
    if return_all:
        return [c for _, c in sorted(passing, key=_score)]
    return min(passing, key=_score)[1] if passing else None


def soft_alpha(rgb: np.ndarray, mask: np.ndarray, vis: np.ndarray | None = None):
    """Sub-pixel coverage of a flat shape, read from the anti-aliased input.

    An edge pixel is taken as a mix of the shape's colour (from the nearest inner pixel) and the colour beyond the
    edge (from the nearest outer pixel); the mixing weight is the coverage.

    Args:
        rgb: The input image (H x W x 3).
        mask: Bool mask of the shape.
        vis: Optional bool mask of the shape's visible part; inner colours and checked pixels are taken from it.

    Returns:
        ``(alpha, care)``: ``alpha`` is the coverage (0..1) on the edge band and the mask elsewhere; ``care`` marks the
        edge pixels where the two-colour model holds (enough contrast, visible part of the shape, no third colour).
        ``(None, None)`` if the shape is too small.
    """
    from scipy.ndimage import distance_transform_edt

    m8 = mask.astype(np.uint8)
    inner = cv2.erode(m8, K3, iterations=2).astype(bool)
    outer = ~cv2.dilate(m8, K3, iterations=2).astype(bool)
    if vis is not None:
        inner &= vis
    if inner.sum() < 4 or outer.sum() < 4:
        return None, None
    img = rgb.astype(np.float64)
    _, (iy, ix) = distance_transform_edt(~inner, return_indices=True)
    _, (oy, ox) = distance_transform_edt(~outer, return_indices=True)
    inner_col, outer_col = img[iy, ix], img[oy, ox]
    diff = inner_col - outer_col
    diff2 = (diff * diff).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.clip(((img - outer_col) * diff).sum(-1) / np.maximum(diff2, 1e-9), 0, 1)
    resid = np.linalg.norm(img - (a[..., None] * inner_col + (1 - a[..., None]) * outer_col), axis=-1)
    band = cv2.dilate(m8, K3).astype(bool) & ~cv2.erode(m8, K3).astype(bool)
    care = band & (diff2 > 30.0**2) & (resid < 20)
    if vis is not None:
        care &= cv2.dilate(vis.astype(np.uint8), K3, iterations=2).astype(bool)
    alpha = np.where(band, a, mask.astype(np.float64))
    return alpha, care


TRUST_P = float(os.environ.get("TRUST_P", 0.85))  # recogniser confidence needed to propose a shape
TRUST_SLACK = float(os.environ.get("TRUST_SLACK", 1.8))  # edge error allowed for the named shape (one-shape picture)
TRUST_IOU = float(os.environ.get("TRUST_IOU", 0.975))  # ... or its overlap with the mask (one-shape picture)
TRUST_SLACK_PART = float(os.environ.get("TRUST_SLACK_PART", 1.3))  # ... and inside a busy picture


def fit_exact(
    mask: np.ndarray,
    exact_dev: float = 0.4,
    curves: bool = True,
    rgb: np.ndarray | None = None,
    vis: np.ndarray | None = None,
    whole: bool = False,
    faithful: bool = False,
) -> dict | None:
    """Find the simplest geometry for a shape that must keep exactly its own outline.

    Nothing is hidden and nothing around it is free: MUST is the mask and FORBID is everything outside it. Used
    before falling back to a traced outline.

    Args:
        mask: Bool mask of the shape.
        exact_dev: Allowed coverage difference from the traced outline, per edge pixel (used when there is no
            anti-aliased reference from ``rgb``).
        curves: Ignored; Bezier candidates are only tried when the ``EXACT_CURVES`` environment variable is set.
        rgb: Optional input image, used to read the shape's own anti-aliased edges (``soft_alpha``).
        vis: Optional mask of the shape's visible part (passed to ``soft_alpha``).
        whole: The picture is this one shape on a plain page.
        faithful: A polygon must follow the input's edges about as closely as the fitted outline (``fitted_path_d``)
            would, so rounded corners are not cut off.

    Returns:
        A candidate dict as from ``synth_shape``, or None to keep the traced outline.
    """
    if mask.sum() < 12:
        return None
    forbid = ~mask
    # primitives and polygons only: a free-form outline is better written by progressive.fitted_path_d (exact lines,
    # sub-pixel edges), which the caller falls back to, and the Bezier search here is slow
    curves = bool(os.environ.get("EXACT_CURVES"))
    # With the input's own anti-aliased edges to check against (below), the pixel-centre test only screens out wrong
    # shapes: a fit a twentieth of a pixel off flips many edge pixels yet renders closer to the input than the trace.
    # (whole = the picture is this one shape on a plain page: its edges are all clean two-colour edges, so the check
    # against the input below sees all of it. Inside a busy picture it does not, and the strict test stays.)
    lim = 0.4 if rgb is not None and whole else 0.04  # (sharp tips lose a few pixels to anti-aliasing)
    alpha, care = soft_alpha(rgb, mask, vis) if rgb is not None else (None, None)
    cands = synth_shape(
        mask,
        forbid,
        mask,
        strict=True,
        curves=curves,
        tols=(2.5, 1.6, 1.0, 0.7, 0.5),
        return_all=True,
        strict_lim=lim,
        soft=alpha if whole else None,
    )
    cands = [c for c in (cands or []) if "residual" not in c]
    # The learned recogniser (shape_net, CPU) says what the shape is meant to be. It only proposes: a star or regular
    # polygon whose corners the ragged outline hid is fitted straight to the mask, and a shape of the kind it names is
    # tried first and allowed a little more edge error (JPEG / grain raggedness). Every one still passes the checks.
    pred = None
    try:
        from .shape_net import fit_regular, recognise

        pred = recognise(mask)
        if pred and pred["p"] < TRUST_P:
            pred = None
        if pred and pred["kind"] in ("regular_polygon", "star") and not any(c["kind"] == pred["kind"] for c in cands):
            star = pred["kind"] == "star"
            n = pred["corners"] // 2 if star else pred["corners"]
            fit = fit_regular(mask, n, star) if 3 <= n <= 12 else None
            if fit:
                cands.append(fit)
        if pred:
            cands.sort(key=lambda c: c["kind"] != pred["kind"])
    except Exception:
        pred = None
    if os.environ.get("DBG_EXACT"):
        print("shape_net", pred)
    if not cands:
        return None
    # Sub-pixel check: pixel-centre tests let an edge drift, and anti-aliased edges show that as a seam. The reference
    # is the input's own edge coverage (soft_alpha) when available: the geometry must reproduce it at least as well as
    # the trace does.
    from .progressive import smooth_path_d

    d = smooth_path_d(mask)
    if not d:
        return cands[0]
    H, W = mask.shape
    ref = _tag_alpha(f'<path d="{d}"', W, H)
    if alpha is not None and care.sum() >= 8:
        # compare where the edges ARE, not how sharp they are: the difference is blurred before it is measured, so a
        # crisp edge against a soft (resampled, JPEG) one cancels out across the edge, while a shifted edge does not
        from scipy.ndimage import gaussian_filter

        sigma = float(os.environ.get("EXACT_SIGMA", 1.0))

        def edge_gap(cov):
            """Total difference between a coverage map and the input's edge coverage, over the trusted edge pixels."""
            dif = cov - alpha
            if sigma > 0:
                dif = gaussian_filter(np.where(care, dif, 0.0), sigma) / np.maximum(
                    gaussian_filter(care.astype(float), sigma), 1e-3
                )
            return float(np.abs(dif)[care].sum())

        base = edge_gap(ref)
        curved = None
        for cand in cands:
            if faithful and cand["kind"] == "polygon":
                if curved is None:
                    from .progressive import fitted_path_d

                    d = fitted_path_d(mask, alpha, tol=0.6)
                    curved = edge_gap(_tag_alpha(f'<path d="{d}"', W, H)) if d else base
                if edge_gap(_tag_alpha(cand["tag"], W, H)) > 1.05 * curved + 0.3:
                    continue
            cand_alpha = _tag_alpha(cand["tag"], W, H)
            dev = edge_gap(cand_alpha)
            # the recogniser named this shape and the picture is this one shape: on a ragged (JPEG, grain) outline the
            # trace follows the noise and always looks closer, so the named shape is held to an absolute overlap
            if pred and whole and cand["kind"] == pred["kind"]:
                cand_mask = cand_alpha >= 0.5
                iou = (cand_mask & mask).sum() / max((cand_mask | mask).sum(), 1)
                if os.environ.get("DBG_EXACT"):
                    print("trusted", cand["kind"], "iou", round(float(iou), 4))
                if iou >= TRUST_IOU:
                    return cand
            if os.environ.get("DBG_EXACT"):
                print("exact", cand["kind"], cand["nodes"], "dev", round(dev, 1), "traced", round(base, 1))
            # a named designer shape (circle, star...) is worth a sliver of edge accuracy over an anonymous outline;
            # thin strokes (ring, arc) get no slack
            slack = 1.3 if whole and cand["kind"] in PRIMITIVE_KINDS - {"ring", "arc"} else 1.05
            if pred and cand["kind"] == pred["kind"]:
                slack = max(slack, TRUST_SLACK if whole else TRUST_SLACK_PART)
            if dev <= slack * base + 2:
                return cand
        return None
    perim = int((mask & ~cv2.erode(mask.astype(np.uint8), K3).astype(bool)).sum())
    for cand in cands:
        dev = float(np.abs(_tag_alpha(cand["tag"], W, H) - ref).sum())
        if os.environ.get("DBG_EXACT"):
            print("exact", cand["kind"], cand["nodes"], round(dev / max(perim, 1), 3))
        if dev <= exact_dev * perim + 2:
            return cand
    return None


def _tag_alpha(tag: str, W: int, H: int) -> np.ndarray:
    """Anti-aliased coverage (0..1, H x W) of one SVG element, rendered with cairo."""
    import io

    import cairosvg
    from PIL import Image

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f"{paint(tag, '#000')}/></svg>"
    )
    return np.array(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode()))).convert("RGBA"))[..., 3] / 255.0
