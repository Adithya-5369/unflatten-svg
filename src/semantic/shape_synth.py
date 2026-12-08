"""
Occlusion-aware designer shape synthesis  (replaces boundary tracing at emission time).

For a shape k drawn at position i of the back-to-front order, every pixel of the canvas is one of
    MUST    pixels k shows in the target                         -> the shape has to cover them
    FORBID  pixels shown by an EARLIER shape or the bare canvas   -> the shape must not cover them (it would hide them)
    FREE    pixels shown by a LATER (opaque) shape                -> don't care: whatever k does there is painted over
A designer exploits FREE: a sun is drawn as a full circle behind the mountain, a road as one straight band under the car.
So instead of tracing the visible outline we search for the SIMPLEST geometry that satisfies (MUST, FORBID):
    circle  >  ellipse  >  rect  >  rounded rect  >  polygon (<= 8 corners)  >  fewest-segment cubic Bezier path
Bezier paths are fitted with weighted Schneider fitting where only outline points that touch FORBID carry error,
so hidden / overpainted stretches collapse into a few long curves.  Every candidate is verified on the raster.
No training, no tracing of hidden or overpainted boundaries.
"""
from __future__ import annotations
from typing import Dict, List, Optional
import os
import numpy as np
import cv2

K3 = np.ones((3, 3), np.uint8)


def _f(v):
    return f"{v:.1f}".rstrip("0").rstrip(".")


# ------------------------------------------------------------------ raster checks
class _Ctx:
    def __init__(self, must, forbid, full, pad=6, hard=None, strict=False, strict_lim=0.04):
        H, W = must.shape
        ys, xs = np.nonzero(must | full)
        self.y0, self.y1 = max(0, ys.min() - pad), min(H, ys.max() + pad + 1)
        self.x0, self.x1 = max(0, xs.min() - pad), min(W, xs.max() + pad + 1)
        sl = (slice(self.y0, self.y1), slice(self.x0, self.x1))
        self.must, self.forbid, self.full = must[sl], forbid[sl], full[sl]
        self.hard = hard[sl] & self.must if hard is not None else np.zeros_like(self.must)   # must be covered exactly
        self.hard_lim = max(3, 0.1 * int(self.hard.sum()))
        self.n = int(self.must.sum())
        band_m = self.must & ~cv2.erode(self.must.astype(np.uint8), K3).astype(bool)
        self.core = self.must & ~band_m
        near = cv2.dilate(self.must.astype(np.uint8), K3).astype(bool)
        self.forb_core = self.forbid & ~near
        self.forb_band = self.forbid & near
        yy, xx = np.mgrid[self.y0:self.y1, self.x0:self.x1]
        self.X, self.Y = xx.astype(np.float64), yy.astype(np.float64)
        self.lim = max(3.0, 0.06 * float(band_m.sum()) + 0.0005 * self.n)   # ~ sub-pixel deviation along the visible edge
        self.band_w = 0.35
        if strict:                                                # exact refit of a shape's own outline: no visible seams --
            self.lim = max(3.0, strict_lim * float(band_m.sum()))      # every edge pixel counts, inside and outside alike
            self.band_w = 1.0
        self.allowed = cv2.dilate((self.full | self.must).astype(np.uint8), K3).astype(bool)
        self.band_m = band_m & cv2.dilate(self.forbid.astype(np.uint8), K3).astype(bool)   # visible edge pixels
        self.cap = 0.3 * max(1, int(self.allowed.sum())) + 3
        # whole-canvas extent: a candidate that leaves the canvas is not free
        self.H, self.W = H, W

    def ok(self, R):
        miss = int((self.core & ~R).sum()) + self.band_w * int((self.band_m & ~R).sum())
        spill = int((self.forb_core & R).sum()) + self.band_w * int((self.forb_band & R).sum())
        stray = int((R & ~self.allowed).sum())
        hm = int((self.hard & ~R).sum())
        return miss <= self.lim and spill <= self.lim and stray <= self.cap and hm <= self.hard_lim, float(miss + spill + hm)


# ------------------------------------------------------------------ primitives (pixel-centre coordinates)
AMODAL_KINDS = {"circle", "ellipse", "rect", "rounded_rect", "ring", "regular_polygon", "star"}
AMODAL_SHARE = float(os.environ.get("AMODAL_SHARE", 0.45))   # of the shape's own area may be hidden behind others
ROBUST_ITERS = int(os.environ.get("ROBUST_ITERS", 8))


def _circle(ctx, pts):
    if len(pts) < 8:
        return None
    P = pts
    for it in range(ROBUST_ITERS):                                # robust: refit without outlier points (stray tabs,
        x, y = P[:, 0], P[:, 1]                                   # the corners where a shape in front cuts the outline)
        A = np.c_[x, y, np.ones_like(x)]
        s, *_ = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)
        cx, cy = -s[0] / 2, -s[1] / 2
        r2 = cx * cx + cy * cy - s[2]
        if r2 <= 4:
            return None
        r = float(np.sqrt(r2))
        e = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        keep = e < (max(1.5, 2.5 * float(np.median(e))) if it < 3 else max(0.8, 2.0 * float(np.median(e))))
        if keep.sum() < 8 or keep.sum() == len(P):
            break
        P = pts[keep]
    if r > 0.75 * max(ctx.W, ctx.H) or not (-r < cx < ctx.W + r and -r < cy < ctx.H + r):
        return None                                               # a huge arc imitating a straight edge is not a circle
    R = (ctx.X - cx) ** 2 + (ctx.Y - cy) ** 2 <= r * r
    return "circle", R, f'<circle cx="{_f(cx + .5)}" cy="{_f(cy + .5)}" r="{_f(r)}"', 1


def _ellipse(ctx, pts):
    if len(pts) < 8:
        return None
    P = pts
    for it in range(ROBUST_ITERS):                                # robust refit, as for the circle
        try:
            (cx, cy), (w, h), ang = cv2.fitEllipse(P.astype(np.float32))
        except cv2.error:
            return None
        if not (2 < min(w, h) and max(w, h) < 1.5 * max(ctx.W, ctx.H)):   # (axes are in the turned frame)
            return None
        t = np.radians(ang); dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
        rho = np.hypot((dx * np.cos(t) + dy * np.sin(t)) / (w / 2), (-dx * np.sin(t) + dy * np.cos(t)) / (h / 2))
        e = np.abs(rho - 1) * min(w, h) / 2
        keep = e < (max(1.5, 2.5 * float(np.median(e))) if it < 3 else max(0.8, 2.0 * float(np.median(e))))
        if keep.sum() < 8 or keep.sum() == len(P):
            break
        P = pts[keep]
    if not (2 < min(w, h) and max(w, h) < 1.5 * max(ctx.W, ctx.H)):   # (axes are in the turned frame)
        return None
    t = np.radians(ang)
    dx, dy = ctx.X - cx, ctx.Y - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    R = (u / (w / 2)) ** 2 + (v / (h / 2)) ** 2 <= 1
    rot = "" if abs(ang) < 0.5 or abs(ang - 180) < 0.5 else f' transform="rotate({_f(ang)} {_f(cx + .5)} {_f(cy + .5)})"'
    return "ellipse", R, f'<ellipse cx="{_f(cx + .5)}" cy="{_f(cy + .5)}" rx="{_f(w / 2)}" ry="{_f(h / 2)}"{rot}', 1


def _rect_family(ctx, pts):
    out = []
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
    if w < 2 or h < 2:
        return out
    t = np.radians(ang)
    dx, dy = ctx.X - cx, ctx.Y - cy
    u = dx * np.cos(t) + dy * np.sin(t)
    v = -dx * np.sin(t) + dy * np.cos(t)
    hw, hh = w / 2, h / 2                                  # outline points already lie on pixel edges
    rot = "" if min(abs(ang) % 90, 90 - abs(ang) % 90) < 0.5 else f' transform="rotate({_f(ang)} {_f(cx + .5)} {_f(cy + .5)})"'
    if rot == "" and abs(abs(ang) % 180 - 90) < 0.5:       # axis-aligned but reported rotated by 90
        hw, hh = hh, hw
        u, v = v, u
    base = f'x="{_f(cx + .5 - hw)}" y="{_f(cy + .5 - hh)}" width="{_f(2 * hw)}" height="{_f(2 * hh)}"'
    R = (np.abs(u) <= hw) & (np.abs(v) <= hh)
    out.append(("rect", R, f'<rect {base}{rot}', 1))
    radii = [fr * min(2 * hw, 2 * hh) for fr in (0.12, 0.25, 0.4, 0.5)]
    deficit = 4 * hw * hh - abs(cv2.contourArea(pts.astype(np.float32)))   # a rounded corner misses (4 - pi) r^2 of the box
    if deficit > 0:
        r_est = float(np.sqrt(deficit / (4 - np.pi)))
        if 1.0 < r_est < min(hw, hh):
            radii.insert(0, r_est)
    for rr in radii:                                        # rounded rect
        qx, qy = np.abs(u) - (hw - rr), np.abs(v) - (hh - rr)
        R2 = (np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - rr) <= 0
        out.append(("rounded_rect", R2, f'<rect {base} rx="{_f(rr)}"{rot}', 1))
    return out


PRIMITIVE_KINDS = {"circle", "ellipse", "rect", "rounded_rect", "ring", "arc", "regular_polygon", "star"}


def paint(tag: str, colour: str) -> str:
    """the colour attribute of a synthesized element: stroked primitives (ring, arc) carry it as their stroke"""
    return f'{tag} stroke="{colour}"' if " stroke-width=" in tag else f'{tag} fill="{colour}"'


def _strokes(ctx):
    """stroked primitives: a ring (circle drawn with a thick outline) and an arc (part of one, butt or round ends).
    The centre line is the skeleton of the visible pixels; a ring hidden in part is still offered whole -- the
    MUST / FORBID check decides whether the hidden part may be completed (FREE) or must stay open (an arc)."""
    from skimage.morphology import skeletonize
    if ctx.n < 40:
        return []
    m = ctx.must
    sk = skeletonize(m)
    ys, xs = np.nonzero(sk)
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
        return []                                               # centre line is not (part of) a circle
    dt = cv2.distanceTransform(np.pad(m, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
    w0 = 2 * float(np.median(dt[ys, xs])) - 1.0
    if not (1.0 <= w0 <= 0.8 * r):
        return []                                               # a filled disc / blob, not a band
    # refine on the visible edges: outer and inner edge are two circles round one centre
    ey, ex = np.nonzero(ctx.band_m)
    if len(ex) >= 24:
        ex, ey = (ex + ctx.x0).astype(np.float64), (ey + ctx.y0).astype(np.float64)
        de = np.hypot(ex - cx, ey - cy) - r
        side = np.abs(de) <= 0.75 * w0 + 1.5
        o, i_ = side & (de > 0), side & (de < 0)
        if o.sum() >= 12 and i_.sum() >= 12:
            # one centre, two radii: x^2+y^2 + D x + E y + F_side = 0
            A2 = np.c_[ex[side], ey[side], o[side].astype(float), i_[side].astype(float)]
            b2 = -(ex[side] ** 2 + ey[side] ** 2)
            q, *_ = np.linalg.lstsq(A2, b2, rcond=None)
            ccx, ccy = -q[0] / 2, -q[1] / 2
            ro2, ri2 = ccx * ccx + ccy * ccy - q[2], ccx * ccx + ccy * ccy - q[3]
            if ro2 > ri2 > 1 and np.hypot(ccx - cx, ccy - cy) < 0.3 * w0 + 1:
                cx, cy = ccx, ccy
            de = np.hypot(ex - cx, ey - cy)                     # radii as medians: the ends of an arc barely count
            ro, ri = float(np.median(de[o])) + 0.5, float(np.median(de[i_])) - 0.5   # pixel centres sit half inside
            if ro > ri > 1:
                r, w0 = (ro + ri) / 2, ro - ri
    my, mx = np.nonzero(m)                                       # angular extent of the visible pixels themselves
    ang = np.arctan2(my + ctx.y0 - cy, mx + ctx.x0 - cx)
    a_s = np.sort(ang)
    gaps = np.diff(np.r_[a_s, a_s[0] + 2 * np.pi])
    gi = int(np.argmax(gaps))
    span = 2 * np.pi - float(gaps[gi])
    out = []
    w1 = ctx.n / max(1.0, span * r)                             # width from the area: band area = length x width
    if not (1.0 <= w1 <= 0.8 * r) or not (1.0 <= w0 <= 0.8 * r):
        return []
    a0 = float(a_s[(gi + 1) % len(a_s)])                        # arc start: just after the largest gap, clockwise

    def ring_mask(q):
        cx_, cy_, r_, w_ = q
        return np.abs(np.hypot(ctx.X - cx_, ctx.Y - cy_) - r_) <= w_ / 2

    def arc_geom(q, cap):
        cx_, cy_, r_, w_ = q
        ext = -(w_ / 2) / r_ if cap == "round" else 0.0          # a round end reaches half the width past its point
        s0, sp = a0 - ext, min(span + 2 * ext, 2 * np.pi - 0.05)
        return s0, sp

    def arc_mask(q, cap):
        cx_, cy_, r_, w_ = q
        s0, sp = arc_geom(q, cap)
        if sp <= 0.2:
            return None
        M = (np.abs(np.hypot(ctx.X - cx_, ctx.Y - cy_) - r_) <= w_ / 2) & (np.mod(np.arctan2(ctx.Y - cy_, ctx.X - cx_) - s0, 2 * np.pi) <= sp)
        if cap == "round":
            for t_ in (s0, s0 + sp):
                M = M | (np.hypot(ctx.X - cx_ - r_ * np.cos(t_), ctx.Y - cy_ - r_ * np.sin(t_)) <= w_ / 2)
        return M

    def refine(make):
        """small coordinate search on centre, radius and width: the estimates above can sit a fraction of a pixel off,
        which a thin stroke shows all along its length"""
        best = None
        for w_ in (w0 + 0.6, w0, w0 + 1.2, w1):
            M = make((cx, cy, r, w_))
            if M is not None:
                e = ctx.ok(M)[1]
                if best is None or e < best[0]:
                    best = (e, (cx, cy, r, w_), M)
        if best is None:
            return None
        for step in (0.5, 0.25):
            moved = True
            while moved:
                moved = False
                for i in range(4):
                    for sg in (-1, 1):
                        q = list(best[1]); q[i] += sg * step
                        if q[3] < 1.0:
                            continue
                        M = make(tuple(q))
                        if M is None:
                            continue
                        e = ctx.ok(M)[1]
                        if e < best[0] - 0.5:
                            best, moved = (e, tuple(q), M), True
        return best

    best = refine(ring_mask)
    if best is not None:
        _, (qx, qy, qr, qw), M = best
        # the raster check only sees the shape's own box: a whole ring must lie inside it (the hidden part of a ring
        # is in the amodal extent, so a ring completed behind a front shape still fits)
        if (qx - qr - qw / 2 >= ctx.x0 - 1.5 and qx + qr + qw / 2 <= ctx.x1 + 0.5 and
                qy - qr - qw / 2 >= ctx.y0 - 1.5 and qy + qr + qw / 2 <= ctx.y1 + 0.5):
            out.append(("ring", M, f'<circle cx="{_f(qx + .5)}" cy="{_f(qy + .5)}" r="{_f(qr)}" fill="none" stroke-width="{_f(qw)}"', 1))
    if 0.5 < span < 2 * np.pi - 0.35:                           # an open arc
        for cap in ("round", "butt"):
            best = refine(lambda q: arc_mask(q, cap))
            if best is None:
                continue
            _, q, M = best
            qx, qy, qr, qw = q
            s0, sp = arc_geom(q, cap)
            p0 = (qx + qr * np.cos(s0), qy + qr * np.sin(s0))
            p1 = (qx + qr * np.cos(s0 + sp), qy + qr * np.sin(s0 + sp))
            dd = (f'M{_f(p0[0] + .5)} {_f(p0[1] + .5)}A{_f(qr)} {_f(qr)} 0 {int(sp > np.pi)} 1 '
                  f'{_f(p1[0] + .5)} {_f(p1[1] + .5)}')
            out.append(("arc", M, f'<path d="{dd}" fill="none" stroke-width="{_f(qw)}" stroke-linecap="{cap}"', 2))
    return out


def _regular(ctx, pts, poly):
    """a polygon whose corners sit evenly round a centre: a regular polygon, or a star (corners alternating between
    two radii). Rebuilt from centre, radii, count and turn, so it is exactly regular."""
    from skimage.draw import polygon as dpoly
    out = []
    for kind, R_, tag, nodes in poly:
        v = np.array([[float(t) for t in p.split(",")] for p in tag.split('points="')[1].split('"')[0].split()]) - .5
        n = len(v)
        if n < 5 and n != 3 or n > 16:
            continue
        c = v.mean(0)
        rad = np.hypot(*(v - c).T)
        th = np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0])
        order = np.argsort(th)
        rad, th = rad[order], th[order]
        step = np.diff(np.r_[th, th[0] + 2 * np.pi])
        if np.abs(step - 2 * np.pi / n).max() > 0.12:
            continue
        shapes = []
        if rad.std() <= 0.05 * rad.mean() and n <= 12:
            shapes.append(("regular_polygon", [rad.mean()] * n))
        if n % 2 == 0 and n >= 8:
            ra, rb = rad[0::2], rad[1::2]
            if ra.std() <= 0.06 * ra.mean() and rb.std() <= 0.06 * rb.mean() and abs(ra.mean() - rb.mean()) > 0.15 * rad.mean():
                shapes.append(("star", [ra.mean() if k % 2 == 0 else rb.mean() for k in range(n)]))
        # centre from the pixels (sharp tips lose pixels to anti-aliasing; the centre of mass barely moves)
        my, mx = np.nonzero(ctx.must)
        area = 0.5 * abs(float(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1))))
        whole = len(mx) and abs(len(mx) - area) <= 0.06 * area        # (a shape partly hidden keeps its corner centre)
        cc = np.array([mx.mean() + ctx.x0, my.mean() + ctx.y0]) if whole else c
        t0 = float(np.angle(np.exp(1j * (th - 2 * np.pi * np.arange(n) / n)).mean()))   # turn of the first corner
        for name, rr in shapes:
            rr = np.array(rr)
            if name == "regular_polygon":
                # size from the SIDES: outline points near each side's middle sit at the apothem
                P = np.asarray(pts, np.float64) - cc
                phi = np.arctan2(P[:, 1], P[:, 0])
                k = np.round((phi - t0) / (2 * np.pi / n) - 0.5)
                mid = t0 + 2 * np.pi * (k + 0.5) / n
                dphi = np.angle(np.exp(1j * (phi - mid)))
                near = np.abs(dphi) < 0.5 * np.pi / n
                if near.sum() >= 3 * n:
                    apo = float(np.median(np.hypot(P[near, 0], P[near, 1]) * np.cos(dphi[near])))
                    rr = np.full(n, apo / np.cos(np.pi / n))
            best = None
            for sc in (1.0, 1.015, 1.03, 1.045, 1.06, 0.985):     # star tips: grow the outer radius until the sides fit
                r2 = rr.copy()
                if name == "star":
                    r2[r2 >= r2.mean()] *= sc
                elif sc != 1.0:
                    continue
                a = np.array([[cc[0] + r2[q] * np.cos(t0 + 2 * np.pi * q / n), cc[1] + r2[q] * np.sin(t0 + 2 * np.pi * q / n)]
                              for q in range(n)])
                M = np.zeros(ctx.must.shape, bool)
                yy, xx = dpoly(a[:, 1] - ctx.y0, a[:, 0] - ctx.x0, M.shape)
                M[yy, xx] = True
                e = ctx.ok(M)[1]
                if best is None or e < best[0]:
                    best = (e, a, M)
            _, a, M = best
            out.append((name, M, '<polygon points="' + " ".join(f"{_f(px + .5)},{_f(py + .5)}" for px, py in a) + '"', n))
    return out


def _learned_regular(ctx, must, forbid):
    """a star or regular polygon partly hidden behind shapes in front: the learned recogniser (shape_net) names it from
    the visible part and its corner count, and it is fitted to the visible tips alone (the covered pixels do not
    count). Offered as one more candidate; the MUST / FORBID check decides as for any other."""
    try:
        from .shape_net import recognise, fit_regular
        free = ~must & ~forbid
        if free.sum() < 0.05 * must.sum():
            return []                                             # nothing hidden: the corner finder already saw it all
        pred = recognise(must)
        if not pred or pred["p"] < TRUST_P or pred["kind"] not in ("regular_polygon", "star"):
            return []
        star = pred["kind"] == "star"
        n = pred["corners"] // 2 if star else pred["corners"]
        if not 3 <= n <= 12:
            return []
        ys, xs = np.nonzero(must)
        pad = int(0.6 * max(xs.ptp(), ys.ptp())) + 2              # hidden part: only the covering pixels near the shape
        win = np.zeros_like(must)
        win[max(0, ys.min() - pad):ys.max() + pad, max(0, xs.min() - pad):xs.max() + pad] = True
        h = fit_regular(must, n, star, ignore=free & win)
        if not h:
            return []
        H, W = must.shape
        R = (_tag_alpha(h["tag"], W, H) >= 0.5)[ctx.y0:ctx.y1, ctx.x0:ctx.x1]
        return [(h["kind"], R, h["tag"], h["nodes"])]
    except Exception:
        return []


def _sharpen(loop, a, trim=2.0, max_move=3.0):
    """polygon vertices from straight SIDES: fit a line to each side's outline points (away from the rounded corners)
    and put every vertex where its two sides meet -- sharp designer corners instead of blurred, cut-off ones"""
    loop = np.asarray(loop, np.float64); a = np.asarray(a, np.float64)
    n = len(a)
    if n < 3:
        return a
    lines = []
    for i in range(n):
        p, q = a[i], a[(i + 1) % n]
        L = np.hypot(*(q - p))
        if L < 2 * trim + 2:
            lines.append(None); continue
        u = (q - p) / L
        t = (loop - p) @ u
        dist = np.abs((loop - p) @ np.array([-u[1], u[0]]))
        seg = loop[(t > trim) & (t < L - trim) & (dist < 1.5)]      # outline points along this side, corners left out
        if len(seg) < max(3, 0.4 * (L - 2 * trim)):
            lines.append(None); continue
        c = seg.mean(0)
        _, _, vt = np.linalg.svd(seg - c)
        lines.append((c, vt[0]))                         # point, direction
    out = a.copy()
    for i in range(n):
        l0, l1 = lines[i - 1], lines[i]                  # sides ending / starting at vertex i
        if l0 is None or l1 is None:
            continue
        (c0, d0), (c1, d1) = l0, l1
        M = np.c_[d0, -d1]
        if abs(np.linalg.det(M)) < 0.08:                 # (almost) parallel sides: keep the vertex
            continue
        s_, _ = np.linalg.solve(M, c1 - c0)
        v = c0 + s_ * d0
        if np.hypot(*(v - a[i])) <= max_move:
            out[i] = v
    return out


def _shallow(tag):
    """vertices of a polygon that barely turn (< 25 deg): a curve drawn as facets, which a designer would not do"""
    v = np.array([[float(t) for t in p.split(",")] for p in tag.split('points="')[1].split('"')[0].split()])
    if len(v) < 5:
        return 0
    a, b = v - np.roll(v, 1, 0), np.roll(v, -1, 0) - v
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-9)
    return int((cos > np.cos(np.radians(25))).sum())


def _polygon(ctx, pts, loop=None):
    from skimage.draw import polygon as dpoly
    hull = cv2.convexHull(pts.astype(np.float32))[:, 0, :]
    out = []
    srcs = [(hull, e) for e in (3.0, 2.0, 1.2)]
    if loop is not None:                                    # non-convex: simplify the outline itself
        srcs += [(loop, e) for e in (2.5, 1.6, 1.0)]
    seen = set()
    for src, eps in srcs:
        a = cv2.approxPolyDP(src.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :]
        key = (len(a), round(float(a.sum()), 1))
        if key in seen:
            continue
        seen.add(key)
        if 3 <= len(a) <= 16:
            a = _sharpen(loop if loop is not None else pts, a)
            R = np.zeros(ctx.must.shape, bool)
            rr, cc = dpoly(a[:, 1] - ctx.y0, a[:, 0] - ctx.x0, R.shape)
            R[rr, cc] = True
            out.append(("polygon", R, '<polygon points="' + " ".join(f"{_f(x + .5)},{_f(y + .5)}" for x, y in a) + '"', len(a)))
    return out


# ------------------------------------------------------------------ weighted Schneider Bezier fitting
def _bez(ctrl, t):
    t = t[:, None]
    mt = 1 - t
    return mt ** 3 * ctrl[0] + 3 * mt * mt * t * ctrl[1] + 3 * mt * t * t * ctrl[2] + t ** 3 * ctrl[3]


def _chord_param(P):
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    return d / d[-1] if d[-1] > 0 else np.linspace(0, 1, len(P))


def _fit_one(P, u, t1, t2):
    p0, p3 = P[0], P[-1]
    b1 = 3 * (1 - u) ** 2 * u
    b2 = 3 * (1 - u) * u ** 2
    A1, A2 = b1[:, None] * t1, b2[:, None] * t2
    C = np.array([[np.sum(A1 * A1), np.sum(A1 * A2)], [np.sum(A1 * A2), np.sum(A2 * A2)]])
    tmp = P - (((1 - u) ** 3 + b1)[:, None] * p0 + (b2 + u ** 3)[:, None] * p3)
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
    q = _bez(ctrl, u)
    d1 = 3 * ((1 - u)[:, None] ** 2 * (ctrl[1] - ctrl[0]) + 2 * ((1 - u) * u)[:, None] * (ctrl[2] - ctrl[1]) + (u[:, None] ** 2) * (ctrl[3] - ctrl[2]))
    d2 = 6 * ((1 - u)[:, None] * (ctrl[2] - 2 * ctrl[1] + ctrl[0]) + u[:, None] * (ctrl[3] - 2 * ctrl[2] + ctrl[1]))
    num = np.sum((q - P) * d1, 1)
    den = np.sum(d1 * d1, 1) + np.sum((q - P) * d2, 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        un = np.where(np.abs(den) > 1e-9, u - num / den, u)
    un = np.clip(un, 0, 1)
    return un if np.all(np.diff(un) >= 0) else u


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-9 else v


def _fit_free(P, w, u, t1=None, t2=None):
    """cubic with fixed end points; an end with a tangent (t1 / t2) keeps that direction (smooth joint, G1), an end
    without one (a real corner) has a fully free handle. Weighted least squares."""
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3
    sw = np.sqrt(np.maximum(w, 0))
    rhs = P - np.outer(b0, P[0]) - np.outer(b3, P[-1])
    cols, names = [], []
    base = np.zeros_like(P)
    if t1 is None:
        cols += [np.c_[b1, np.zeros_like(b1)], np.c_[np.zeros_like(b1), b1]]; names += ["1x", "1y"]
    else:
        base += np.outer(b1, P[0]); cols.append(b1[:, None] * t1[None, :]); names.append("1a")
    if t2 is None:
        cols += [np.c_[b2, np.zeros_like(b2)], np.c_[np.zeros_like(b2), b2]]; names += ["2x", "2y"]
    else:
        base += np.outer(b2, P[-1]); cols.append(b2[:, None] * t2[None, :]); names.append("2a")
    rhs = rhs - base
    A = np.stack([c.reshape(-1) for c in cols], 1) * np.repeat(sw, 2)[:, None]
    y = rhs.reshape(-1) * np.repeat(sw, 2)
    x, _, rank, _ = np.linalg.lstsq(A, y, rcond=None)       # lstsq reports the rank itself: one SVD, not two
    if rank < A.shape[1]:
        return None
    v = dict(zip(names, x))
    c1 = np.array([v["1x"], v["1y"]]) if t1 is None else P[0] + max(v["1a"], 0.0) * t1
    c2 = np.array([v["2x"], v["2y"]]) if t2 is None else P[-1] + max(v["2a"], 0.0) * t2
    return np.array([P[0], c1, c2, P[-1]])


def _polish(P, w, u, ctrl, emax, it=12, t1=None, t2=None):
    """an accepted segment is refined further (free handles) when that brings it closer to the outline"""
    e0 = np.linalg.norm(_bez(ctrl, u) - P, axis=1) * w
    best, be = ctrl, float(e0.mean())
    for _ in range(it):
        cf = _fit_free(P, w, u, t1, t2)
        if cf is None:
            break
        u = _reparam(cf, P, u)
        ef = np.linalg.norm(_bez(cf, u) - P, axis=1) * w
        if float(ef.mean()) < be - 1e-3 and ef.max() <= max(emax, 1e-6) + 1e-6:
            best, be = cf, float(ef.mean())
    return best


def _fit_cubic(P, w, t1, t2, tol, depth=0, free1=False, free2=False):
    """free1 / free2: that end is a real corner, so its handle may turn freely; otherwise the tangent is kept (G1)"""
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
    s = int(np.clip(np.argmax(e[1:-1]) + 1, 2, len(P) - 3))
    tc = _unit(P[s - 1] - P[s + 1])
    return (_fit_cubic(P[:s + 1], w[:s + 1], t1, tc, tol, depth + 1, free1, False) +
            _fit_cubic(P[s:], w[s:], -tc, t2, tol, depth + 1, False, free2))


def _fit_loop(P, w, tol, corner_cos=0.5):
    """closed loop -> list of cubic segments; hard corners are kept as segment joints"""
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
    if len(corners) < 2:                                       # smooth loop: split at two far-apart points
        i0 = 0
        i1 = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
        corners = sorted({i0, i1})
        smooth_joint = True
    else:
        smooth_joint = False
    # sharp corners: the blurred outline cuts every corner off; put it where the two sides' tangent lines meet
    sharp = {}
    if not smooth_joint:
        def side(i, sgn):                                   # line through the outline 3..12 points away from corner i
            Q = P[[(i + sgn * k) % n for k in range(3, 13)]]
            c = Q.mean(0); _, _, vt = np.linalg.svd(Q - c)
            return c, (vt[0] if vt[0] @ (Q[-1] - Q[0]) > 0 else -vt[0])   # direction pointing away from the corner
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
    m = len(corners)
    for j in range(m):
        a, b = corners[j], corners[(j + 1) % m]
        idx = np.arange(a, b + 1) if b > a else np.r_[np.arange(a, n), np.arange(0, b + 1)]
        Q, wq = P[idx].copy(), w[idx].copy()
        if len(Q) < 2:
            continue
        if smooth_joint:
            t1 = _unit(P[(a + 2) % n] - P[(a - 2) % n]); t2 = _unit(P[(b - 2) % n] - P[(b + 2) % n])
        else:
            t1 = _unit(Q[min(2, len(Q) - 1)] - Q[0]); t2 = _unit(Q[max(-3, -len(Q))] - Q[-1])
            if len(Q) > 8:
                if a in sharp:                                       # rounded-off corner points do not count
                    Q[0] = sharp[a][0]; t1 = sharp[a][2]; wq[1:][np.hypot(*(Q[1:] - Q[0]).T) < 2.5] = 0
                if b in sharp:
                    Q[-1] = sharp[b][0]; t2 = sharp[b][1]; wq[:-1][np.hypot(*(Q[:-1] - Q[-1]).T) < 2.5] = 0
        segs += _fit_cubic(Q, wq, t1, t2, tol, free1=not smooth_joint, free2=not smooth_joint)
    return [_straighten(c) for c in segs]


def _straighten(c, eps=0.35):
    """a cubic whose handles lie on its chord is a straight line: write it as one (L, not C)"""
    d = c[3] - c[0]
    L = float(np.hypot(*d))
    if L < 1e-6:
        return c
    nrm = np.array([-d[1], d[0]]) / L
    t1, t2 = (c[1] - c[0]) @ d / L ** 2, (c[2] - c[0]) @ d / L ** 2
    if abs((c[1] - c[0]) @ nrm) <= eps and abs((c[2] - c[0]) @ nrm) <= eps and -0.05 <= t1 <= 1.05 and -0.05 <= t2 <= 1.05:
        return np.array([c[0], c[0] + d / 3, c[0] + 2 * d / 3, c[3]])
    return c


def _raster_loops(ctx, loops):
    from skimage.draw import polygon as dpoly
    R = np.zeros(ctx.must.shape, bool)
    for segs in loops:
        pts = []
        for c in segs:
            L = np.linalg.norm(c[3] - c[0]) + np.linalg.norm(c[1] - c[0]) + np.linalg.norm(c[2] - c[3])
            t = np.linspace(0, 1, max(4, int(L / 0.7)))
            pts.append(_bez(c, t))
        q = np.concatenate(pts)
        M = np.zeros_like(R)
        rr, cc = dpoly(q[:, 1] - ctx.y0, q[:, 0] - ctx.x0, R.shape)
        M[rr, cc] = True
        R ^= M                                                   # even-odd
    return R


def _loops_d(loops):
    out = []
    for segs in loops:
        c0 = segs[0][0]
        s = [f"M{_f(c0[0] + .5)} {_f(c0[1] + .5)}"]
        for c in segs:
            if np.allclose(c[1], c[0] + (c[3] - c[0]) / 3, atol=0.05) and np.allclose(c[2], c[0] + 2 * (c[3] - c[0]) / 3, atol=0.05):
                s.append(f"L{_f(c[3][0] + .5)} {_f(c[3][1] + .5)}")
            else:
                s.append("C" + " ".join(f"{_f(p[0] + .5)} {_f(p[1] + .5)}" for p in c[1:]))
        out.append(" ".join(s) + " Z")
    return " ".join(out)


# ------------------------------------------------------------------ main entry
def synth_shape(must: np.ndarray, forbid: np.ndarray, full: np.ndarray, tols=(4.0, 2.5, 1.6, 1.0, 0.7),
                primitives: bool = True, hard: Optional[np.ndarray] = None, strict: bool = False, curves: bool = True,
                return_all: bool = False, strict_lim: float = 0.04, soft: Optional[np.ndarray] = None):
    """simplest geometry covering MUST and avoiding FORBID (FREE = everything else). None -> keep the traced outline."""
    if must.sum() < 12:
        return None                                               # specks keep their exact outline
    thin = cv2.distanceTransform(np.pad(must, 1).astype(np.uint8), cv2.DIST_L2, 3).max() <= 2.0   # lines / bars: primitives only
    if thin:                                                      # a bar has no hidden extent: it keeps exactly its own pixels
        forbid = forbid | ~must
        full, hard, strict = must, None, True
    from scipy.ndimage import gaussian_filter
    from skimage.measure import find_contours
    if not strict:                                                # an isolated speck of "earlier" colour enclosed by this
        n_f, lab_f, st_f, _ = cv2.connectedComponentsWithStats(forbid.astype(np.uint8), connectivity=8)   # shape is a
        small = [i for i in range(1, n_f) if st_f[i, 4] <= max(30, 0.006 * must.sum())]                 # label slip,
        if small and n_f > 2:                                                                          # not a hole
            big = np.isin(lab_f, [i for i in range(1, n_f) if i not in small])
            reach = cv2.dilate(big.astype(np.uint8), K3, iterations=2).astype(bool)
            enclosed = [i for i in small if not (reach & (lab_f == i)).any()]
            if enclosed:
                forbid = forbid & ~np.isin(lab_f, enclosed)
    ctx = _Ctx(must, forbid, full, hard=hard, strict=strict, strict_lim=strict_lim)
    forb_near = cv2.dilate(ctx.forbid.astype(np.uint8), K3, iterations=2).astype(bool)
    # outline points of the (amodal) shape, sub-pixel, in absolute pixel-centre coordinates
    free = ~ctx.forbid & ~ctx.must
    tuck = cv2.dilate(ctx.must.astype(np.uint8), K3, iterations=2).astype(bool) & free
    tuck |= cv2.dilate(ctx.hard.astype(np.uint8), K3, iterations=3).astype(bool) & free   # gaps left by front shapes: tuck well past
    if strict:                                                    # exact refit: the outline is the shape's own edge, no tucking
        tuck[:] = False
    src = ctx.full | ctx.must | tuck
    # a hole that holds nothing forbidden (e.g. letters printed on top of a band) is no hole: the shape continues under it
    n_h, lab_h = cv2.connectedComponents((~src).astype(np.uint8), connectivity=4)
    edge = set(np.unique(np.r_[lab_h[0], lab_h[-1], lab_h[:, 0], lab_h[:, -1]]).tolist())
    bad = set(np.unique(lab_h[ctx.forbid & ~src]).tolist())
    fill = np.isin(lab_h, [i for i in range(1, n_h) if i not in edge and i not in bad])
    ctx.allowed |= fill                                           # ...and the shape may extend there
    ctx.cap = 0.3 * max(1, int(ctx.allowed.sum())) + 3
    src = (src | fill).astype(np.float32)
    pd = np.pad(src, 4)
    # shapes running off the canvas continue past its border (a tip that merely touches it does not: no spike)
    cut = lambda e, e3: e.sum() >= 8 and e.sum() >= 0.7 * e3.sum()   # as wide at the border as just inside: really cut off
    if ctx.y0 == 0 and cut(pd[4], pd[8]): pd[:4] = pd[4]
    if ctx.y1 == ctx.H and cut(pd[-5], pd[-9]): pd[-4:] = pd[-5]
    if ctx.x0 == 0 and cut(pd[:, 4], pd[:, 8]): pd[:, :4] = pd[:, 4:5]
    if ctx.x1 == ctx.W and cut(pd[:, -5], pd[:, -9]): pd[:, -4:] = pd[:, -5:-4]
    pd = np.pad(pd, 2)                                            # empty rim: outlines always close (never open at the array edge)
    m = gaussian_filter(pd, 0.6)
    if soft is not None:                                          # sub-pixel outline read from the input's own anti-aliasing
        m = np.pad(np.pad(soft[ctx.y0:ctx.y1, ctx.x0:ctx.x1].astype(np.float64), 4), 2)
    loops_pts = [c[:, ::-1] - 6 + np.array([ctx.x0, ctx.y0]) for c in find_contours(m, 0.5) if len(c) >= 8]
    if not loops_pts:
        return None
    allp = np.concatenate(loops_pts)
    # constrained = outline points that face FORBID (visible edges); the others may be anything
    def wts(P):
        ix = np.clip(np.round(P[:, 0]).astype(int) - ctx.x0, 0, ctx.must.shape[1] - 1)
        iy = np.clip(np.round(P[:, 1]).astype(int) - ctx.y0, 0, ctx.must.shape[0] - 1)
        return forb_near[iy, ix].astype(np.float64)
    cons = allp[wts(allp) > 0]
    COST = {"circle": 1.0, "ellipse": 1.4, "rect": 1.2, "rounded_rect": 1.6, "ring": 1.3, "arc": 1.5,
            "regular_polygon": 1.5, "star": 1.6}
    designer = not os.environ.get("NO_DESIGNER_SHAPES")         # ring / arc / regular polygon / star
    passing = []
    main_only = len(loops_pts) > 1 and all(len(L) < 0.12 * max(len(M) for M in loops_pts) for L in loops_pts
                                           if len(L) < max(len(M) for M in loops_pts))
    if main_only:                                                  # tiny pockets: fit the primitive to the main outline
        loops_pts = [max(loops_pts, key=len)]                      # (the raster check still counts the pockets)
        allp = loops_pts[0]
        cons = allp[wts(allp) > 0]
    if primitives and len(loops_pts) == 1:
        cand = []
        fitp = cons if len(cons) >= 0.35 * len(allp) else allp
        for fn in (_circle, _ellipse):
            for P_ in ((fitp, allp) if fitp is not allp else (allp,)):   # visible-edge points, and the whole outline
                r = fn(ctx, P_)
                if r:
                    cand.append(r)
        cand += _rect_family(ctx, allp)
        ys_, xs_ = np.nonzero(ctx.full | ctx.must)                 # axis-aligned box of the (amodal) shape itself:
        if len(ys_):                                               # gap tucks / stray pixels cannot tilt it
            x0_, x1_, y0_, y1_ = xs_.min() + ctx.x0 - .5, xs_.max() + ctx.x0 + .5, ys_.min() + ctx.y0 - .5, ys_.max() + ctx.y0 + .5
            cand += _rect_family(ctx, np.array([[x0_, y0_], [x1_, y0_], [x1_, y1_], [x0_, y1_]], np.float64))[:1]
        poly = _polygon(ctx, allp, loops_pts[0])
        cand += poly
        if designer:
            cand += _regular(ctx, allp, poly) + _strokes(ctx)
            if not strict and not any(c[0] in ("regular_polygon", "star") for c in cand):
                cand += _learned_regular(ctx, must, forbid)
        for kind, R, tag, nodes in cand:
            ok, err = ctx.ok(R)
            if (not ok and not strict and kind in AMODAL_KINDS and err <= 0.5 * ctx.lim
                    and int((ctx.hard & ~R).sum()) <= ctx.hard_lim):
                # a designer shape that follows its visible edge closely may go further behind what covers it than a
                # free outline: its few parameters are pinned by the visible edge (half an ellipse fixes the rest)
                ok = int((R & ~ctx.allowed).sum()) <= AMODAL_SHARE * int(R.sum())
            if ok and kind in ("ring", "arc") and not strict and err > 0.5 * ctx.lim:
                ok = False                                         # a thin stroke shows any drift along its whole length
            if os.environ.get("DBG_SYNTH"): print("cand", kind, ok, round(err, 1), round(ctx.lim, 1), tag[:90])
            cost = COST.get(kind, 0.55 * nodes) + (0.35 * _shallow(tag) if kind == "polygon" else 0.0)
            if ok:                                                 # error relative to the allowed deviation (size-free)
                passing.append((cost + 0.12 * err / ctx.lim, {"kind": kind, "tag": tag, "nodes": nodes, "err": err}))
            elif kind in COST and ctx.n >= 1500:
                # near-primitive: no spill, and the few visible pixels it misses are small patches -> primitive + residual
                res = ctx.must & ~R
                spill = int((ctx.forb_core & R).sum()) + 0.35 * int((ctx.forb_band & R).sum())
                if spill <= ctx.lim and int((R & ~ctx.allowed).sum()) <= ctx.cap and res.sum() <= 0.02 * ctx.n:
                    full_res = np.zeros((ctx.H, ctx.W), bool)
                    full_res[ctx.y0:ctx.y1, ctx.x0:ctx.x1] = cv2.dilate(res.astype(np.uint8), K3).astype(bool) & ~ctx.forbid
                    passing.append((cost + 1.0 + 0.0005 * float(res.sum()), {"kind": kind, "tag": tag, "nodes": nodes,
                                                                          "err": float(res.sum()), "residual": full_res}))
        if passing and min(passing, key=lambda x: x[0])[0] <= 1.7 and not return_all:   # a true primitive: done
            return min(passing, key=lambda x: x[0])[1]
    if primitives and designer and len(loops_pts) == 2:         # a band round a hole: a ring?
        rings = []
        for kind, R, tag, nodes in _strokes(ctx):
            ok, err = ctx.ok(R)
            if ok and kind == "ring" and (strict or err <= 0.5 * ctx.lim):
                rings.append((COST[kind] + 0.12 * err / ctx.lim, {"kind": kind, "tag": tag, "nodes": nodes, "err": err}))
        if rings:
            passing.append(min(rings, key=lambda x: x[0]))
            if not return_all:
                return passing[-1][1]
    if primitives and len(loops_pts) > 1:                              # several parts / holes: one polygon per loop
        from skimage.draw import polygon as dpoly
        for eps in (2.5, 1.6, 1.0):
            polys = [cv2.approxPolyDP(P.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :] for P in loops_pts]
            polys = [a for a in polys if len(a) >= 3]
            nv = sum(len(a) for a in polys)
            if not polys or max(len(a) for a in polys) > 16:
                continue
            R = np.zeros(ctx.must.shape, bool)
            for a in polys:
                M = np.zeros_like(R); rr, cc = dpoly(a[:, 1] - ctx.y0, a[:, 0] - ctx.x0, R.shape); M[rr, cc] = True; R ^= M
            ok, err = ctx.ok(R)
            if ok:
                d = " ".join("M" + " L".join(f"{_f(x + .5)} {_f(y + .5)}" for x, y in a) + " Z" for a in polys)
                passing.append((0.55 * nv + 0.002 * err, {"kind": "polygon", "tag": f'<path d="{d}" fill-rule="evenodd"', "nodes": nv, "err": err}))
                break
    if thin or not curves:                                        # a thin bar is a rect / polygon or nothing
        if return_all:
            return [c for _, c in sorted(passing, key=lambda x: x[0])]
        return min(passing, key=lambda x: x[0])[1] if passing else None
    # fewest-segment Bezier path (coarsest tolerance that passes)
    W_ = [np.maximum(wts(P), 0.0) for P in loops_pts]
    for tol in tols:
        loops = []
        for P, w in zip(loops_pts, W_):
            if w.sum() == 0:                                       # whole loop hidden / overpainted: still keep its shape
                w = np.full(len(P), 0.25)
            segs = _fit_loop(P, w, tol)
            if segs:
                loops.append(segs)
        if not loops:
            break
        R = _raster_loops(ctx, loops)
        ok, err = ctx.ok(R)
        if ok:
            n = sum(len(s) for s in loops)
            passing.append((0.9 * n + 0.002 * err, {"kind": "path", "tag": f'<path d="{_loops_d(loops)}" fill-rule="evenodd"',
                                                     "nodes": n, "err": err, "tol": tol}))
            if not return_all:
                break
    if return_all:
        return [c for _, c in sorted(passing, key=lambda x: x[0])]
    return min(passing, key=lambda x: x[0])[1] if passing else None


def soft_alpha(rgb: np.ndarray, mask: np.ndarray, vis: Optional[np.ndarray] = None):
    """sub-pixel coverage of a flat shape read from the anti-aliased input: an edge pixel is a mix of the shape's colour
    (nearest inner pixel) and the colour beyond the edge (nearest outer pixel). Returns (alpha, care): care = edge pixels
    where that two-colour model holds (enough contrast, visible part of the shape, no third colour)."""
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
    ck, cn = img[iy, ix], img[oy, ox]
    dv = ck - cn
    den = (dv * dv).sum(-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.clip(((img - cn) * dv).sum(-1) / np.maximum(den, 1e-9), 0, 1)
    resid = np.linalg.norm(img - (a[..., None] * ck + (1 - a[..., None]) * cn), axis=-1)
    band = cv2.dilate(m8, K3).astype(bool) & ~cv2.erode(m8, K3).astype(bool)
    care = band & (den > 30.0 ** 2) & (resid < 20)
    if vis is not None:
        care &= cv2.dilate(vis.astype(np.uint8), K3, iterations=2).astype(bool)
    alpha = np.where(band, a, mask.astype(np.float64))
    return alpha, care


TRUST_P = float(os.environ.get("TRUST_P", 0.85))              # recogniser confidence needed to propose a shape
TRUST_SLACK = float(os.environ.get("TRUST_SLACK", 1.8))       # edge error allowed for the named shape (one-shape picture)
TRUST_IOU = float(os.environ.get("TRUST_IOU", 0.975))         # ... or its overlap with the mask (one-shape picture)
TRUST_SLACK_PART = float(os.environ.get("TRUST_SLACK_PART", 1.3))   # ... and inside a busy picture


def fit_exact(mask: np.ndarray, exact_dev: float = 0.4, curves: bool = True, rgb: Optional[np.ndarray] = None,
              vis: Optional[np.ndarray] = None, whole: bool = False) -> Optional[Dict]:
    """simplest geometry for a shape that must keep exactly its own outline (no hidden part, nothing free around it):
    MUST = the mask, FORBID = everything outside it. Used before falling back to a traced outline."""
    if mask.sum() < 12:
        return None
    forbid = ~mask
    # primitives and polygons only: a free-form outline is better written by progressive.fitted_path_d (exact lines,
    # sub-pixel edges), which the caller falls back to -- and the Bezier search here was most of the run time
    if os.environ.get("EXACT_CURVES"):
        curves = True
    else:
        curves = False
    # with the input's own anti-aliased edges to check against (below), the pixel-centre test only screens out wrong
    # shapes: a fit a twentieth of a pixel off flips many edge pixels yet renders closer to the input than the trace
    # (whole = the picture is this one shape on a plain page: its edges are all clean two-colour edges, so the check
    # against the input below sees all of it. Inside a busy picture it does not, and the strict test stays.)
    lim = 0.4 if rgb is not None and whole else 0.04            # (sharp tips lose a few pixels to anti-aliasing)
    alpha, care = soft_alpha(rgb, mask, vis) if rgb is not None else (None, None)
    cands = synth_shape(mask, forbid, mask, strict=True, curves=curves, tols=(2.5, 1.6, 1.0, 0.7, 0.5), return_all=True,
                        strict_lim=lim, soft=alpha if whole else None)
    cands = [c for c in (cands or []) if "residual" not in c]
    # the learned recogniser (shape_net, CPU) says what the shape is meant to be. It only proposes: a star or regular
    # polygon whose corners the ragged outline hid is fitted straight to the mask, and a shape of the kind it names is
    # tried first and allowed a little more edge error (JPEG / grain raggedness) -- every one still passes the checks.
    pred = None
    try:
        from .shape_net import recognise, fit_regular
        pred = recognise(mask)
        if pred and pred["p"] < TRUST_P:
            pred = None
        if pred and pred["kind"] in ("regular_polygon", "star") and not any(c["kind"] == pred["kind"] for c in cands):
            star = pred["kind"] == "star"
            n = pred["corners"] // 2 if star else pred["corners"]
            h = fit_regular(mask, n, star) if 3 <= n <= 12 else None
            if h:
                cands.append(h)
        if pred:
            cands.sort(key=lambda c: c["kind"] != pred["kind"])
    except Exception:
        pred = None
    if os.environ.get("DBG_EXACT"): print("shape_net", pred)
    if not cands:
        return None
    # sub-pixel check: pixel-centre tests let an edge drift; anti-aliased edges show that as a seam. The reference is the
    # input's own edge coverage (soft_alpha) when available: the geometry must reproduce it at least as well as the trace.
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
        sig = float(os.environ.get("EXACT_SIGMA", 1.0))
        def gap(a):
            dif = a - alpha
            if sig > 0:
                dif = gaussian_filter(np.where(care, dif, 0.0), sig) / np.maximum(gaussian_filter(care.astype(float), sig), 1e-3)
            return float(np.abs(dif)[care].sum())
        base = gap(ref)
        for r in cands:
            ra = _tag_alpha(r["tag"], W, H)
            dev = gap(ra)
            # the recogniser named this shape and the picture is this one shape: on a ragged (JPEG, grain) outline the
            # trace follows the noise and always looks closer, so the named shape is held to an absolute overlap instead
            if pred and whole and r["kind"] == pred["kind"]:
                rb = ra >= 0.5
                iou = (rb & mask).sum() / max((rb | mask).sum(), 1)
                if os.environ.get("DBG_EXACT"): print("trusted", r["kind"], "iou", round(float(iou), 4))
                if iou >= TRUST_IOU:
                    return r
            if os.environ.get("DBG_EXACT"): print("exact", r["kind"], r["nodes"], "dev", round(dev, 1), "traced", round(base, 1))
            # a named designer shape (circle, ring, star...) is worth a sliver of edge accuracy over an anonymous outline
            slack = 1.3 if whole and r["kind"] in PRIMITIVE_KINDS - {"ring", "arc"} else 1.05   # (thin strokes: none)
            if pred and r["kind"] == pred["kind"]:
                slack = max(slack, TRUST_SLACK if whole else TRUST_SLACK_PART)
            if dev <= slack * base + 2:
                return r
        return None
    perim = int((mask & ~cv2.erode(mask.astype(np.uint8), K3).astype(bool)).sum())
    for r in cands:
        dev = float(np.abs(_tag_alpha(r["tag"], W, H) - ref).sum())
        if os.environ.get("DBG_EXACT"): print("exact", r["kind"], r["nodes"], round(dev / max(perim, 1), 3))
        if dev <= exact_dev * perim + 2:
            return r
    return None


def _tag_alpha(tag: str, W: int, H: int) -> np.ndarray:
    """anti-aliased coverage (0..1) of one SVG element (cairo)"""
    import io
    import cairosvg
    from PIL import Image
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{paint(tag, "#000")}/></svg>'
    return np.array(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode()))).convert("RGBA"))[..., 3] / 255.0

