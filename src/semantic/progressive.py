"""
ProgressiveLayeredGenerator — progressive primitive peeling with render feedback (training-free).

Why: on real SVG-Stack files the old pipeline lost 21 % of occluded shapes completely (same-colour shapes such as the two
bars of an "X", a line behind three dots, or a two-tone pill were merged into ONE region and emitted as one traced path),
and amodal completion only fired when a single primitive explained a whole region.

Idea (one rule for both problems):
    every layer is the SIMPLEST primitive that explains as much of the still-unexplained pixels (the residual) as possible
    while staying inside the ALLOWED region  A = own visible pixels  U  pixels of everything drawn above it.
  * Inside A a shape may continue invisibly - under a later layer (amodal completion), or under a same-coloured piece of
    itself (decomposition of an "X" into two bars).  Outside A it would change the picture, so that is forbidden.
  * Fitting is progressive: fit one primitive to the largest residual component, subtract it, re-compute the residual,
    repeat (render-in-the-loop on the segment canvas).  A decomposition is accepted only if its pixel error is no worse
    than an exact traced outline (the non-destructive guard), otherwise the traced outline is used.
  * Non-primitive shapes get "hull completion": their outline is closed with the convex hull, but ONLY under occluders.
  * Final render-feedback check: the composed SVG is rendered and compared with the target; if it is worse than the
    traced-only canvas by more than a tolerance, the offending layers fall back to traced outlines.

Every element is tagged data-source = primitive | path and data-completed, so how much was fitted vs traced is reportable.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi

from .pipeline import _hex, fit_fill, render_svg
from .segmenter import Segment, classical_segments

K3 = np.ones((3, 3), np.uint8)


def _f(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


# ---------------------------------------------------------------------------------------------------------- primitives
@dataclass
class Prim:
    kind: str  # circle | ellipse | rect
    p: np.ndarray  # circle: cx,cy,r | ellipse: cx,cy,a,b,deg | rect: cx,cy,w,h,deg,rx

    def clamp(self):
        p = self.p
        if self.kind == "circle":
            p[2] = max(p[2], 1.0)
        elif self.kind == "ellipse":
            p[2] = max(p[2], 1.0)
            p[3] = max(p[3], 1.0)
        else:
            p[2] = max(p[2], 1.0)
            p[3] = max(p[3], 1.0)
            p[5] = float(np.clip(p[5], 0.0, min(p[2], p[3]) / 2))
        return self

    def poly(self) -> np.ndarray:
        """outline as float polygon (N,2)."""
        p = self.p
        if self.kind == "circle":
            t = np.linspace(0, 2 * np.pi, max(24, int(p[2] * 1.5)), endpoint=False)
            return np.c_[p[0] + p[2] * np.cos(t), p[1] + p[2] * np.sin(t)]
        if self.kind == "ellipse":
            t = np.linspace(0, 2 * np.pi, max(24, int(max(p[2], p[3]) * 1.5)), endpoint=False)
            x, y = p[2] * np.cos(t), p[3] * np.sin(t)
        else:
            w, h, rx = p[2] / 2, p[3] / 2, p[5]
            if rx < 0.5:
                x, y = np.array([-w, w, w, -w]), np.array([-h, -h, h, h])
            else:
                pts = []
                for sx, sy, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)):
                    cx_, cy_ = sx * (w - rx), sy * (h - rx)
                    for a in np.radians(np.linspace(a0, a0 + 90, 7)):
                        pts.append((cx_ + rx * np.cos(a), cy_ + rx * np.sin(a)))
                x, y = np.array(pts).T
        th = np.radians(p[4])
        c, s = np.cos(th), np.sin(th)
        return np.c_[p[0] + c * x - s * y, p[1] + s * x + c * y]

    def raster(self, shape, off=(0, 0)) -> np.ndarray:
        m = np.zeros(shape, np.uint8)
        pts = ((self.poly() - np.array(off)) * 16).round().astype(np.int32)
        cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
        return m.astype(bool)

    def svg(self, fill: str) -> str:
        """raster frame: pixel index i <-> SVG pixel [i, i+1]; so centres shift by +0.5 and a filled shape covering pixel
        centres a..b spans b-a+1 in SVG (rect sizes +1, radii +0.5). Without this every shape lost ~half a pixel per side."""
        p = self.p.copy()
        p[0] += 0.5
        p[1] += 0.5
        if self.kind == "circle":
            p[2] += 0.5
        elif self.kind == "ellipse":
            p[2] += 0.5
            p[3] += 0.5
        else:
            p[2] += 1.0
            p[3] += 1.0
        if self.kind == "circle":
            return f'<circle cx="{_f(p[0])}" cy="{_f(p[1])}" r="{_f(p[2])}" fill="{fill}"/>'
        rot = "" if abs(((p[4] + 90) % 180) - 90) < 0.05 else f' transform="rotate({_f(p[4])} {_f(p[0])} {_f(p[1])})"'
        if self.kind == "ellipse":
            return f'<ellipse cx="{_f(p[0])}" cy="{_f(p[1])}" rx="{_f(p[2])}" ry="{_f(p[3])}"{rot} fill="{fill}"/>'
        rx = f' rx="{_f(p[5])}"' if p[5] >= 0.5 else ""
        return (
            f'<rect x="{_f(p[0] - p[2] / 2)}" y="{_f(p[1] - p[3] / 2)}" width="{_f(p[2])}" height="{_f(p[3])}"{rx}{rot} '
            f'fill="{fill}"/>'
        )


def _fit_circle_pts(pts):
    if len(pts) < 6:
        return None
    x, y = pts[:, 0].astype(float), pts[:, 1].astype(float)
    A = np.c_[x, y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    return (cx, cy, float(np.sqrt(r2))) if r2 > 1 else None


def _rect_from_box(box):
    """minAreaRect -> (cx, cy, w, h, deg) using the box corners (OpenCV angle conventions vary between versions)."""
    pts = cv2.boxPoints(box)
    e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
    w, h = float(np.hypot(*e1)), float(np.hypot(*e2))
    ang = float(np.degrees(np.arctan2(e1[1], e1[0])))
    ang = ((ang + 90) % 180) - 90
    if ang > 45:
        ang -= 90
        w, h = h, w
    elif ang < -45:
        ang += 90
        w, h = h, w
    return box[0][0], box[0][1], w, h, ang


# ---------------------------------------------------------------------------------------------------------- smooth outlines
def smooth_path_d(mask: np.ndarray, tol: float = 0.6, corner_cos: float = 0.55, tension: float = 0.22) -> str:
    """sub-pixel outline of a mask as corner-aware cubic Beziers (C on smooth runs, L at sharp corners).
    The boundary is taken half-way between inside and outside pixel centres (= on the pixel edges, SVG coordinates)."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import approximate_polygon, find_contours

    m = gaussian_filter(np.pad(mask.astype(np.float32), 2), 0.55)
    parts = []
    for c in find_contours(m, 0.5):
        if len(c) < 5:
            continue
        xy = c[:, ::-1] - 2 + 0.5  # undo padding; pixel centre -> SVG coordinate
        poly = approximate_polygon(xy, tol)
        if len(poly) > 2 and np.allclose(poly[0], poly[-1]):
            poly = poly[:-1]
        if len(poly) < 3:
            continue
        parts.append(_bezier_loop(poly, corner_cos, tension))
    return " ".join(parts)


def _dp_idx(P: np.ndarray, eps: float) -> list[int]:
    """Douglas-Peucker on a closed loop -> sorted vertex indices"""
    n = len(P)
    Pe = np.vstack([P, P[:1]])
    i1 = int(np.argmax(np.linalg.norm(P - P[0], axis=1)))
    keep, stack = {0, i1, n}, [(0, i1), (i1, n)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        Q, d = Pe[a + 1 : b] - Pe[a], Pe[b] - Pe[a]
        L = float(np.hypot(*d))
        dist = np.abs(d[0] * Q[:, 1] - d[1] * Q[:, 0]) / L if L > 1e-9 else np.linalg.norm(Q, axis=1)
        k = int(np.argmax(dist))
        if dist[k] > eps:
            m = a + 1 + k
            keep.add(m)
            stack += [(a, m), (m, b)]
    return sorted({k % n for k in keep})


def _fit_outline(P: np.ndarray, tol: float, line_tol: float):
    """closed outline -> cubic segments with exact straight lines.
    Douglas-Peucker proposes vertices; an edge is a LINE when it is long and shows no systematic bend (a fitted
    parabola's sagitta is tiny), else part of a CURVE run. Lines are least-squares fitted; two lines meet at their
    intersection (a sharp corner); a curve meeting a line takes the line's direction (smooth joint) unless the turn
    is sharp. Returns None when the loop has no straight edge (caller falls back to the curve fitter)."""
    from .shape_synth import _fit_cubic, _straighten, _unit

    n = len(P)
    vid = _dp_idx(P, line_tol)
    m = len(vid)
    if m < 3:
        return None
    idx = lambda a, b: np.arange(a, b + 1) if b > a else np.r_[np.arange(a, n), np.arange(0, b + 1)]
    Lmin = max(5.0, 3.0 * line_tol)

    def line_fit(Q):
        k = min(len(Q) // 5, 3)
        R = Q[k : len(Q) - k] if len(Q) - 2 * k >= 3 else Q
        c = R.mean(0)
        _, _, vt = np.linalg.svd(R - c)
        u = vt[0] if vt[0] @ (Q[-1] - Q[0]) >= 0 else -vt[0]
        if np.abs(u).min() * np.hypot(*(Q[-1] - Q[0])) <= 0.5:  # half a pixel off level or upright: make it so
            u = np.round(u)
        return c, u

    def is_line(Q):
        d = Q[-1] - Q[0]
        L = float(np.hypot(*d))
        if Lmin > L or len(Q) < 4:
            return False
        u = d / L
        nv = np.array([-u[1], u[0]])
        x, y = (Q - Q[0]) @ u, (Q - Q[0]) @ nv
        k = 3 if len(Q) >= 12 else 0  # the blurred corners at both ends would look like a bow
        c2 = np.polyfit(x[k : len(x) - k], y[k : len(x) - k], 2)[0]
        c, uu = line_fit(Q)
        res = np.abs((Q - c) @ np.array([-uu[1], uu[0]]))
        sag = abs(c2) * (L / 2) ** 2  # a long gentle arc has a small but steady bow
        return sag <= min(0.25 * line_tol, 0.003 * L + 0.08) and res.max() <= line_tol

    edges = []  # [a, b, is_line]
    for j in range(m):
        a, b = vid[j], vid[(j + 1) % m]
        edges.append([a, b, is_line(P[idx(a, b)])])
    # merge neighbouring line edges that are really one line (DP split it on a wobble)
    merged = True
    while merged and len(edges) > 2:
        merged = False
        for j in range(len(edges)):
            e1, e2 = edges[j], edges[(j + 1) % len(edges)]
            if e1[2] and e2[2]:
                Q = P[idx(e1[0], e2[1])]
                if is_line(Q):
                    e1[1] = e2[1]
                    edges.pop((j + 1) % len(edges))
                    merged = True
                    break
    # a short "line" between two shallow turns is a facet of a curve (an arc cut into chords): make it curve again
    chord = lambda e: _unit(P[e[1]] - P[e[0]])
    turn = lambda e1, e2: np.degrees(np.arccos(np.clip(chord(e1) @ chord(e2), -1, 1)))
    E0 = len(edges)
    demote = [
        j
        for j, e in enumerate(edges)
        if e[2]
        and np.hypot(*(P[e[1]] - P[e[0]])) < 5 * Lmin
        and turn(edges[j - 1], e) < 20
        and turn(e, edges[(j + 1) % E0]) < 20
    ]
    for j in demote:
        edges[j][2] = False
    if not any(e[2] for e in edges) or len(edges) < 2:
        return None
    # mostly-curved outline (a heart, a blob) with a few accidental "lines": the smooth corner-based fitter is better
    perim = float(np.linalg.norm(np.diff(np.vstack([P, P[:1]]), axis=0), axis=1).sum())
    line_len = sum(float(np.hypot(*(P[e[1]] - P[e[0]]))) for e in edges if e[2])
    if line_len < 0.3 * perim:
        return None
    k0 = next(j for j, e in enumerate(edges) if e[2])  # start on a line edge
    edges = edges[k0:] + edges[:k0]
    E = len(edges)
    fits = [line_fit(P[idx(a, b)]) if ln else None for a, b, ln in edges]

    def proj(p, f):
        c, u = f
        return c + ((p - c) @ u) * u

    V = []  # vertex j = start of edge j
    for j in range(E):
        fp, fc = fits[j - 1], fits[j]
        p = P[edges[j][0]]
        if fp is not None and fc is not None:
            u1, u2 = fp[1], fc[1]
            M = np.c_[u1, -u2]
            if abs(np.linalg.det(M)) > np.sin(np.radians(8)):
                s, _ = np.linalg.solve(M, fc[0] - fp[0])
                q = fp[0] + s * u1
                V.append(q if np.hypot(*(q - p)) <= 4 * line_tol else (proj(p, fp) + proj(p, fc)) / 2)
            else:
                V.append((proj(p, fp) + proj(p, fc)) / 2)
        elif fc is not None:
            V.append(proj(p, fc))
        elif fp is not None:
            V.append(proj(p, fp))
        else:
            V.append(p.copy())
    segs = []
    j = 0
    while j < E:
        a, b, ln = edges[j]
        if ln:
            p0, p3 = V[j], V[(j + 1) % E]
            segs.append(np.array([p0, p0 + (p3 - p0) / 3, p0 + 2 * (p3 - p0) / 3, p3]))
            j += 1
            continue
        s = j  # curve run: edges s..e-1
        while j < E and not edges[j][2]:
            j += 1
        e = j % E
        Q = P[idx(edges[s][0], edges[j - 1][1])].copy()
        Q[0], Q[-1] = V[s], V[e]
        if len(Q) < 3:
            Q = np.array([V[s], (V[s] + V[e]) / 2, V[e]])
        loc1 = _unit(Q[min(3, len(Q) - 1)] - Q[0])
        loc2 = _unit(Q[max(-4, -len(Q))] - Q[-1])
        t1, free1, t2, free2 = loc1, True, loc2, True
        if fits[s - 1] is not None and loc1 @ fits[s - 1][1] > np.cos(np.radians(30)):
            t1, free1 = fits[s - 1][1], False  # smooth continuation of the line before
        if fits[e] is not None and loc2 @ -fits[e][1] > np.cos(np.radians(30)):
            t2, free2 = -fits[e][1], False
        w = np.ones(len(Q))
        segs += [_straighten(c) for c in _fit_cubic(Q, w, t1, t2, tol, free1=free1, free2=free2)]
    return segs


def _round_loop(P: np.ndarray, dev: float = 0.45):
    """A closed outline that is a circle or an ellipse, as four cubics (the way drawing programs write one).

    None when any outline point is more than `dev` pixels off. An ellipse is only tried when no circle fits.
    """
    circle = _fit_circle_pts(P)
    if circle is None or len(P) < 16:
        return None
    cx, cy, r = circle
    if np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r).max() <= dev:
        a = b = r
        t = 0.0
    else:
        (cx, cy), (wa, wb), deg = cv2.fitEllipse(P.astype(np.float32))
        a, b, t = wa / 2, wb / 2, np.radians(deg)
        if not np.isfinite([cx, cy, a, b]).all() or min(a, b) < 2:
            return None
        if abs(np.sin(2 * t)) < 0.05:  # (almost) upright: make it so
            t = np.pi / 2 * round(t / (np.pi / 2))
        u = np.c_[P[:, 0] - cx, P[:, 1] - cy] @ np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        if (np.abs(np.hypot(u[:, 0] / a, u[:, 1] / b) - 1) * min(a, b)).max() > dev:
            return None
    k = 0.5522847
    unit = np.array(
        [
            [1, 0],
            [1, k],
            [k, 1],
            [0, 1],
            [-k, 1],
            [-1, k],
            [-1, 0],
            [-1, -k],
            [-k, -1],
            [0, -1],
            [k, -1],
            [1, -k],
            [1, 0],
        ]
    )
    q = unit * [a, b] @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]]) + [cx, cy]
    if cv2.contourArea(P.astype(np.float32), True) * cv2.contourArea(q.astype(np.float32), True) < 0:
        q = q[::-1]  # same direction as the traced loop: holes stay holes under either fill rule
    return [q[i : i + 4] for i in (0, 3, 6, 9)]


def fitted_path_d(
    mask: np.ndarray,
    soft: np.ndarray | None = None,
    tol: float = 0.8,
    line_tol: float | None = None,
    hairline: bool = False,
) -> str:
    """clean outline of a mask: straight runs become exact lines, curves least-squares cubics, corners stay sharp.
    soft = per-pixel coverage (0..1) read from the anti-aliased input; the edge is then placed with sub-pixel accuracy
    instead of on the pixel staircase. Pixels just outside the mask keep their partial coverage (and may overlap a
    neighbouring piece of the same colour by < 1 px, so cut pieces never show a seam)."""
    from scipy.ndimage import gaussian_filter
    from skimage.measure import approximate_polygon, find_contours

    from .shape_synth import _fit_loop, _loops_d

    line_tol = line_tol or max(0.9, 1.25 * tol)
    m8 = mask.astype(np.uint8)
    if m8.sum() < 20 and not cv2.erode(m8, np.ones((3, 3), np.uint8)).any():
        return ""  # a 1-px anti-aliasing sliver, not a shape
    if soft is not None:
        reach = cv2.dilate(m8, np.ones((3, 3), np.uint8)).astype(bool)
        f = np.where(reach, np.clip(soft, 0, 1), 0).astype(np.float32)
        if hairline:  # faint hairlines: edge at half their OWN local peak
            lmax = cv2.dilate(f, np.ones((5, 5), np.uint8))
            f = np.where(lmax < 0.9, np.clip(f / np.maximum(lmax, 0.2), 0, 1), f).astype(np.float32)
        f = np.maximum(f, cv2.erode(m8, np.ones((3, 3), np.uint8)).astype(np.float32))  # no pinholes inside
        f = gaussian_filter(f, 0.45)  # scanner / JPEG noise
    else:
        f = gaussian_filter(m8.astype(np.float32), 0.6)
    loops, small = [], []
    for c in find_contours(np.pad(f, 2), 0.5):
        P = c[:, ::-1] - 2
        if len(P) > 2 and np.allclose(P[0], P[-1]):
            P = P[:-1]
        if len(P) < 5 or abs(cv2.contourArea(P.astype(np.float32))) < 2.0:  # anti-aliasing crumbs, not shapes
            continue
        q0 = approximate_polygon(P, 0.6)  # a 1-px sliver collapses to a line: not a shape
        if len(q0) - (1 if np.allclose(q0[0], q0[-1]) else 0) < 3:
            continue
        segs = None
        if len(P) >= 12:
            segs = _round_loop(P) or _fit_outline(P, tol, line_tol) or _fit_loop(P, np.ones(len(P)), tol)
        if segs:
            loops.append(segs)
        else:
            q = approximate_polygon(P, 0.5)
            if len(q) > 2 and np.allclose(q[0], q[-1]):
                q = q[:-1]
            if len(q) >= 3:
                small.append(q)
    f_ = lambda v: f"{v:.2f}".rstrip("0").rstrip(".")
    parts = [_loops_d(loops)] if loops else []
    parts += ["M" + " L".join(f"{f_(x + 0.5)} {f_(y + 0.5)}" for x, y in q) + " Z" for q in small]
    return " ".join(parts)


def _bezier_loop(P: np.ndarray, corner_cos: float, tension: float) -> str:
    n = len(P)
    f = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")
    if n <= 4:
        return "M" + " L".join(f"{f(x)} {f(y)}" for x, y in P) + " Z"
    corner = np.zeros(n, bool)
    for i in range(n):
        v1, v2 = P[i] - P[i - 1], P[(i + 1) % n] - P[i]
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        corner[i] = n1 < 1e-6 or n2 < 1e-6 or float(v1 @ v2 / (n1 * n2)) < corner_cos
    out = [f"M{f(P[0][0])} {f(P[0][1])}"]
    for i in range(n):
        p0, p3 = P[i], P[(i + 1) % n]
        if (corner[i] and corner[(i + 1) % n]) or np.linalg.norm(p3 - p0) < 1.5:
            out.append(f"L{f(p3[0])} {f(p3[1])}")
            continue
        c1 = p0 + ((p3 - p0) / 3 if corner[i] else tension * (p3 - P[i - 1]))
        c2 = p3 - ((p3 - p0) / 3 if corner[(i + 1) % n] else tension * (P[(i + 2) % n] - p0))
        out.append(f"C{f(c1[0])} {f(c1[1])} {f(c2[0])} {f(c2[1])} {f(p3[0])} {f(p3[1])}")
    return " ".join(out) + " Z"


def smooth_path(mask: np.ndarray, fill: str) -> str:
    return f'<path d="{smooth_path_d(mask)}" fill-rule="evenodd" fill="{fill}"/>'


# ---------------------------------------------------------------------------------------------------------- fitting
class _Window:
    """all masks cropped to a window so every candidate evaluation is cheap."""

    def __init__(self, x0, y0, x1, y1):
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1

    def crop(self, m):
        return m[self.y0 : self.y1, self.x0 : self.x1]

    @property
    def shape(self):
        return (self.y1 - self.y0, self.x1 - self.x0)

    @property
    def off(self):
        return (self.x0, self.y0)


def _score(P, C, Rrest, Aok, hidden, lam_out, lam_hid, w_rest):
    return float((P & C).sum() + w_rest * (P & Rrest).sum() - lam_out * (P & ~Aok).sum() - lam_hid * (P & hidden).sum())


def _refine(prim: Prim, win: _Window, C, Rrest, Aok, hidden, lam_out, lam_hid, w_rest, iters=120):
    """coordinate ascent with shrinking steps; parameters in pixels/degrees."""
    prim.clamp()
    best = _score(prim.raster(win.shape, win.off), C, Rrest, Aok, hidden, lam_out, lam_hid, w_rest)
    size = max(4.0, float(np.sqrt(C.sum())))
    step = {
        "circle": [size / 4, size / 4, size / 4],
        "ellipse": [size / 4, size / 4, size / 4, size / 4, 8.0],
        "rect": [size / 4, size / 4, size / 4, size / 4, 6.0, size / 6],
    }[prim.kind]
    step = np.array(step, float)
    n = 0

    def moves(pr, st):
        for k in range(len(st)):
            for sgn in (1, -1):
                q = Prim(pr.kind, pr.p.copy())
                q.p[k] += sgn * st[k]
                yield q
        if pr.kind in ("rect", "ellipse"):  # one-sided moves: grow / shrink ONE end, the other end stays put
            th = np.radians(pr.p[4])
            ax = (np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)]))
            for k, u in ((2, ax[0]), (3, ax[1])):
                for end in (1, -1):
                    for sgn in (1, -1):
                        d = sgn * st[k]
                        q = Prim(pr.kind, pr.p.copy())
                        q.p[k] += d if pr.kind == "rect" else d / 2
                        q.p[:2] += end * u * d / 2
                        yield q

    while n < iters and step.max() > 0.35:
        improved = False
        for q in moves(prim, step):
            q.clamp()
            s = _score(q.raster(win.shape, win.off), C, Rrest, Aok, hidden, lam_out, lam_hid, w_rest)
            n += 1
            if s > best + 1e-6:
                best, prim, improved = s, q, True
                break
        if not improved:
            step *= 0.5
    return prim, best


def _seeds(C_full: np.ndarray, edge_pts: np.ndarray, kinds) -> list[Prim]:
    cs, _ = cv2.findContours(C_full.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = np.concatenate([c[:, 0, :] for c in cs]).astype(np.float32)
    out = []
    if "circle" in kinds:
        (cx, cy), r = cv2.minEnclosingCircle(pts)
        out.append(Prim("circle", np.array([cx, cy, r])))
        c = _fit_circle_pts(edge_pts) if len(edge_pts) >= 6 else None
        if c is not None and c[2] < 4 * max(np.ptp(pts[:, 0]), np.ptp(pts[:, 1]), 4):
            out.append(Prim("circle", np.array(c)))
    if "ellipse" in kinds:
        for src in ([edge_pts] if len(edge_pts) >= 8 else []) + [pts]:
            if len(src) >= 6:
                try:
                    (cx, cy), (w, h), ang = cv2.fitEllipse(src.astype(np.float32))
                    if 1 < w < 2000 and 1 < h < 2000:
                        out.append(Prim("ellipse", np.array([cx, cy, w / 2, h / 2, ang])))
                except cv2.error:
                    pass
    if "rect" in kinds:
        cx, cy, w, h, ang = _rect_from_box(cv2.minAreaRect(pts))
        for rxf in (0.0, 0.25, 0.5):
            out.append(Prim("rect", np.array([cx, cy, w, h, ang, rxf * min(w, h)])))
        if len(edge_pts) >= 8:
            cx, cy, w, h, ang = _rect_from_box(cv2.minAreaRect(edge_pts.astype(np.float32)))
            out.append(Prim("rect", np.array([cx, cy, w, h, ang, 0.0])))
    out += _skeleton_seeds(C_full, kinds)
    return out


def _skeleton_seeds(C: np.ndarray, kinds, max_branches: int = 4) -> list[Prim]:
    """Seeds for shapes made of several overlapping parts (an X = two bars, dots on a line): every long straight skeleton branch
    proposes a bar along it (width = 2 x distance to the edge), the deepest inside point proposes a disc."""
    from skimage.morphology import skeletonize

    ys0, xs0 = np.nonzero(C)
    x0, y0 = max(xs0.min() - 2, 0), max(ys0.min() - 2, 0)
    Cc = C[y0 : ys0.max() + 3, x0 : xs0.max() + 3]
    dt = cv2.distanceTransform(Cc.astype(np.uint8), cv2.DIST_L2, 5)
    out = []
    if "circle" in kinds and dt.max() >= 2:
        yy, xx = np.unravel_index(dt.argmax(), dt.shape)
        out.append(Prim("circle", np.array([xx + x0, yy + y0, float(dt.max())])))
    if "rect" not in kinds:
        return out
    sk = skeletonize(Cc)
    if sk.sum() < 8:
        return out
    nb = cv2.filter2D(sk.astype(np.uint8), -1, np.ones((3, 3), np.float32)) - 1
    branches = sk & ~(cv2.dilate(((nb >= 3) & sk).astype(np.uint8), K3, iterations=2).astype(bool))
    n, cc = cv2.connectedComponents(branches.astype(np.uint8), connectivity=8)
    cand = []
    for i in range(1, n):
        yy, xx = np.nonzero(cc == i)
        if len(yy) < 8:
            continue
        P = np.c_[xx, yy].astype(np.float64)
        mu = P.mean(0)
        u, sv, vt = np.linalg.svd(P - mu, full_matrices=False)
        if sv[1] > 0.25 * sv[0]:  # curved branch: not a bar
            continue
        d = vt[0]
        t = (P - mu) @ d
        width = 2 * float(np.median(dt[yy, xx]))
        ang = float(np.degrees(np.arctan2(d[1], d[0])))
        length = float(t.max() - t.min()) + width
        cand.append(
            (
                len(yy),
                Prim("rect", np.array([mu[0] + x0, mu[1] + y0, length, max(width, 2.0), ang, 0.0])),
                P + [x0, y0],
                width,
            )
        )
    # collinear branches (the two halves of one bar, split by a crossing) -> one long bar through the crossing
    merged = []
    for i in range(len(cand)):
        for j in range(i + 1, len(cand)):
            a, b = cand[i][1].p, cand[j][1].p
            da = abs(((a[4] - b[4]) + 90) % 180 - 90)
            th = np.radians(a[4])
            nrm = np.array([-np.sin(th), np.cos(th)])
            if da < 8 and abs((b[:2] - a[:2]) @ nrm) < 0.5 * max(cand[i][3], 2):
                P = np.vstack([cand[i][2], cand[j][2]])
                mu = P.mean(0)
                u, sv, vt = np.linalg.svd(P - mu, full_matrices=False)
                d = vt[0]
                t = (P - mu) @ d
                w = min(cand[i][3], cand[j][3])
                merged.append(
                    (
                        len(P),
                        Prim(
                            "rect",
                            np.array(
                                [
                                    mu[0],
                                    mu[1],
                                    float(t.max() - t.min()) + w,
                                    max(w, 2.0),
                                    float(np.degrees(np.arctan2(d[1], d[0]))),
                                    0.0,
                                ]
                            ),
                        ),
                    )
                )
    cand = (
        sorted(merged, key=lambda c: -c[0])[:max_branches]
        + sorted([(c[0], c[1]) for c in cand], key=lambda c: -c[0])[:max_branches]
    )
    for _, p in cand[: 2 * max_branches]:
        out.append(p)
        q = Prim("rect", p.p.copy())
        q.p[5] = q.p[3] / 2
        out.append(q)  # pill variant
    return out


# ---------------------------------------------------------------------------------------------------------- generator
class ProgressiveLayeredGenerator:
    def __init__(
        self,
        merge_de: float = 8.0,
        step_de: float = 5.0,
        sliver_frac: float = 0.001,
        w_sol: float = 1.0,
        w_area: float = 2.0,
        max_pieces: float = 4,
        lam_out: float = 4.0,
        lam_hid: float = 0.08,
        w_rest: float = 0.5,
        err_tol: float = 0.015,
        min_piece_frac: float = 0.12,
        use_decompose: bool = True,
        use_hullfill: bool = True,
        use_canvas_white: bool = False,
        use_gradients: bool = True,
        use_render_check: bool = True,
        kinds: tuple[str, ...] = ("circle", "ellipse", "rect"),
        keep_trace: bool = False,
        detail_passes: float = 3,
        tau: float = 0.96,
        detail_thresh: float = 0.10,
        detail_min_frac: float = 2e-5,
        max_detail_layers: float = 80,
        detail_min_gain: float = 0.01,
        use_grouping: bool = True,
        namer=None,
        group_thresh: float = -1,
        w_dent: float = 4.0,
        group_hybrid: float = 1.0,
        plate_frac: float = 0.2,
        object_max_frac: float = 0.35,
        max_object_parts: float = 8,
        clip_min_p: float = 0.3,
        use_lineart: bool = True,
        use_designer: bool = True,
    ):
        self.seg_kw = dict(merge_de=merge_de, step_de=step_de, sliver_frac=sliver_frac, w_sol=w_sol, w_area=w_area)
        self.max_pieces, self.lam_out, self.lam_hid, self.w_rest = int(max_pieces), lam_out, lam_hid, w_rest
        self.err_tol, self.min_piece_frac = err_tol, min_piece_frac
        self.use_decompose, self.use_hullfill, self.use_canvas_white = use_decompose, use_hullfill, use_canvas_white
        self.use_gradients, self.use_render_check, self.kinds, self.keep_trace = (
            use_gradients,
            use_render_check,
            kinds,
            keep_trace,
        )
        self.detail_passes, self.tau, self.detail_thresh = int(detail_passes), tau, detail_thresh
        self.detail_min_frac, self.max_detail_layers = detail_min_frac, int(max_detail_layers)
        self.detail_min_gain = detail_min_gain
        self.use_grouping, self.namer = use_grouping, namer
        self.group_thresh = None if group_thresh < 0 else group_thresh
        self.w_dent = w_dent
        self.use_lineart = use_lineart
        self.use_designer = use_designer
        self.group_mode = "hybrid" if group_hybrid else "learned"
        self.plate_frac, self.object_max_frac, self.max_object_parts, self.clip_min_p = (
            plate_frac,
            object_max_frac,
            int(max_object_parts),
            clip_min_p,
        )
        self._gmodel = None

    # ------------------------------------------------------------------ public
    def generate(self, rgb: np.ndarray) -> dict:
        H, W = rgb.shape[:2]
        if self.use_lineart:  # two-tone line art (seals, emblems): designer part layers
            from .lineart import LineArtLayering, detect_lineart

            tones = detect_lineart(rgb)
            if tones is not None:
                return LineArtLayering(namer=self.namer).generate(rgb, tones)
        if self.use_designer:  # detailed art: exact regions + designer groups
            from .designer import DesignerLayering, is_detailed

            if is_detailed(rgb):
                return DesignerLayering(namer=self.namer).generate(rgb)
        segs: list[Segment] = classical_segments(rgb, **self.seg_kw)
        if self.w_dent > 0:  # re-order with the bite cue added (designer drawing order)
            from .segmenter import infer_z_order

            infer_z_order(segs, w_sol=self.seg_kw["w_sol"], w_area=self.seg_kw["w_area"], w_dent=self.w_dent)
        canvas_ids = set()
        if self.use_canvas_white:  # white regions touching the border are the empty canvas, not shapes
            border = np.zeros((H, W), bool)
            border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
            for s in segs:
                if min(s.color) >= 247 and (s.mask & border).any():
                    canvas_ids.add(s.id)
        order = sorted(segs, key=lambda s: s.z)
        above = {}
        acc = np.zeros((H, W), bool)
        for s in reversed(order):  # union of everything drawn later (= potential occluders)
            above[s.id] = acc.copy()
            if s.id not in canvas_ids:
                acc |= s.mask
        elems, defs = [], []
        stats = {"primitive": 0, "path": 0, "neural": 0, "completed": 0, "decomposed_segments": 0, "pieces": 0}
        trace = []
        for s in order:
            if s.id in canvas_ids:
                continue
            fill, d_xml, _ = fit_fill(rgb, s.mask, f"g{s.id}") if self.use_gradients else (_hex(s.color), "", "flat")
            if d_xml:
                defs.append(d_xml)
            if s.is_background:
                elems.append(
                    self._el(
                        s,
                        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{fill}"/>',
                        "rect",
                        "primitive",
                        False,
                        np.ones((H, W), bool),
                    )
                )
                stats["primitive"] += 1
            else:
                pieces = self._segment_layers(s, above[s.id], rgb, fill)
                if len(pieces) > 1:
                    stats["decomposed_segments"] += 1
                for svg_el, kind, src, done, m in pieces:
                    elems.append(self._el(s, svg_el, kind, src, done, m))
                    stats[src] += 1
                    stats["completed"] += int(done)
                    stats["pieces"] += 1
            if self.keep_trace:
                trace.append({"t": len(trace) + 1, "segment": s.id, "svg": self._assemble(elems, W, H, defs)})
        if self.use_render_check:
            self._render_check(elems, defs, rgb, stats)
        if self.use_grouping:
            elems[:] = self._group_objects(elems, rgb, stats)
        stats["fg_quality_base"] = self._fg_quality(elems, defs, rgb)
        self._detail_passes(elems, defs, rgb, stats, trace)
        svg = self._assemble(elems, W, H, defs)
        n = max(len(elems), 1)
        cnt = {k: sum(e["source"] == k for e in elems) for k in ("primitive", "path", "detail")}
        stats.update(
            primitive=cnt["primitive"],
            path=cnt["path"],
            detail=cnt["detail"],
            completed=sum(bool(e["completed"]) for e in elems),
            n_elements=len(elems),
            primitive_share=cnt["primitive"] / n,
            path_share=(cnt["path"] + cnt["detail"]) / n,
            detail_share=cnt["detail"] / n,
            neural_share=0.0,
            n_gradients=sum("url(#" in e["svg"] for e in elems),
        )
        stats["fg_quality"] = self._fg_quality(elems, defs, rgb)
        return {"svg": svg, "elements": elems, "segments": segs, "stats": stats, "trace": trace}

    # ------------------------------------------------------------------ progressive coarse-to-fine detail passes (Stage 3)
    def _fg_quality(self, elems, defs, rgb):
        """FG-Qual: 1 - mean |I - P| over pixels where target or canvas is not blank white (white canvas cannot inflate it)."""
        H, W = rgb.shape[:2]
        out = render_svg(self._assemble(elems, W, H, defs), W).astype(np.float32)
        tgt = rgb.astype(np.float32)
        fg = (tgt.min(-1) < 245) | (out.min(-1) < 245)
        if not fg.any():
            return 1.0
        return float(1.0 - (np.abs(out - tgt).mean(-1) / 255.0)[fg].mean())

    @staticmethod
    def _residual_clusters(rgb, M, k=6):
        """colour clusters of the TARGET inside the high-error zone only (k-means in Lab, no smoothing filter: thin strokes such
        as small lettering survive). Yields one boolean mask per cluster."""
        from skimage.color import rgb2lab

        px = rgb2lab(rgb[M].reshape(-1, 1, 3).astype(np.float32) / 255.0).reshape(-1, 3).astype(np.float32)
        k = int(min(k, max(1, len(px) // 30)))
        if k <= 1:
            yield M
            return
        _, lbl, _ = cv2.kmeans(
            px, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5), 3, cv2.KMEANS_PP_CENTERS
        )
        full = -np.ones(M.shape, np.int32)
        full[M] = lbl.ravel()
        for c in range(k):
            yield full == c

    def _detail_passes(self, elems, defs, rgb, stats, trace):
        """Render -> residual -> finer layers on top where the canvas is still wrong; stop when FG-Qual >= tau.
        Each pass segments the TARGET more finely (no sliver absorption, smaller palette step) and keeps only the parts of those
        regions that lie in the high-error zone.  A pass is kept only if it really lowers the error (non-destructive guard)."""
        H, W = rgb.shape[:2]
        tgt = rgb.astype(np.float32)
        for t in range(self.detail_passes):
            q = self._fg_quality(elems, defs, rgb)
            if q >= self.tau:
                break
            out = render_svg(self._assemble(elems, W, H, defs), W).astype(np.float32)
            delta = np.abs(out - tgt).mean(-1) / 255.0
            M = delta > self.detail_thresh
            M = cv2.morphologyEx(M.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)).astype(bool)
            if M.sum() < 20:
                break
            min_px = max(6, int(self.detail_min_frac * H * W))
            cand = []
            for part in self._residual_clusters(rgb, M, k=6 + 2 * t):
                if part.sum() < min_px:
                    continue
                n, cc = cv2.connectedComponents(part.astype(np.uint8), connectivity=8)
                for i in range(1, n):
                    c = cc == i
                    if c.sum() >= min_px:
                        cand.append(c)
            cand = sorted(cand, key=lambda c: -c.sum())[: self.max_detail_layers]
            if not cand:
                break
            added = []
            for k, c in enumerate(cand):
                er = cv2.erode(c.astype(np.uint8), K3).astype(bool)
                col = np.median(rgb[er] if er.sum() >= 5 else rgb[c], axis=0).astype(int)
                p = smooth_path(c, "{fill}")
                added.append(
                    {
                        "seg": -1000 * (t + 1) - k,
                        "id": -1,
                        "z": 10**6,
                        "label": None,
                        "kind": "visible_path",
                        "source": "detail",
                        "completed": False,
                        "svg": p.replace("{fill}", _hex(col)).replace("/>", ' data-source="detail"/>', 1),
                        "mask": c,
                        "vis": c,
                        "fill": _hex(col),
                        "stage": t + 2,
                    }
                )
            q_new = self._fg_quality(elems + added, defs, rgb)
            if self.keep_trace:
                trace.append(
                    {
                        "t": f"detail {t + 1}",
                        "segment": None,
                        "svg": self._assemble(elems + added, W, H, defs),
                        "fg_q_before": q,
                        "fg_q_after": q_new,
                    }
                )
            if q_new < q + self.detail_min_gain:  # a pass must buy a real quality gain, not edge-rim clutter
                break
            elems.extend(added)
            stats["detail_passes"] = t + 1

    # ------------------------------------------------------------------ one segment -> 1..k layers
    def _segment_layers(self, s: Segment, occ: np.ndarray, rgb, fill):
        H, W = s.mask.shape
        S = s.mask
        A = S | occ
        Aok = cv2.dilate(A.astype(np.uint8), K3).astype(bool)  # 1-px anti-alias tolerance
        hidden = occ & ~S
        path_layer = self._path_layer(S, occ, fill)
        if not self.use_decompose or s.area < 30:
            return [path_layer]
        # window around the segment, generous enough for completion under occluders
        ys, xs = np.nonzero(S)
        pad = int(0.6 * max(np.ptp(xs), np.ptp(ys))) + 8
        win = _Window(
            max(xs.min() - pad, 0), max(ys.min() - pad, 0), min(xs.max() + pad + 1, W), min(ys.max() + pad + 1, H)
        )
        Sw, Aw, Hw = win.crop(S), win.crop(Aok), win.crop(hidden)
        R = Sw.copy()
        pieces: list[tuple[Prim, np.ndarray]] = []
        min_px = max(12, int(self.min_piece_frac * Sw.sum()))
        for _ in range(self.max_pieces):
            n, cc = cv2.connectedComponents(R.astype(np.uint8), connectivity=8)
            comps = sorted([(cc == i) for i in range(1, n)], key=lambda m: -m.sum())
            comps = [c for c in comps if c.sum() >= min_px]
            if not comps:
                break
            C = comps[0]
            Rrest = R & ~C
            # reliable edge points: boundary pixels of C whose outside neighbour is NOT allowed (a real, visible edge)
            ring = cv2.dilate(C.astype(np.uint8), K3).astype(bool) & ~C
            edge_out = ring & ~win.crop(A)
            edge = C & cv2.dilate(edge_out.astype(np.uint8), K3).astype(bool)
            ey, ex = np.nonzero(edge)
            edge_pts = np.c_[ex + win.x0, ey + win.y0].astype(np.float32)
            Cg = np.zeros((H, W), bool)
            Cg[win.y0 : win.y1, win.x0 : win.x1] = C
            best, best_s = None, -np.inf
            for seed in _seeds(Cg, edge_pts, self.kinds):
                q, sc = _refine(seed, win, C, Rrest, Aw, Hw, self.lam_out, self.lam_hid, self.w_rest)
                sc -= (
                    0.5 * {"circle": 3, "ellipse": 5, "rect": 6}[q.kind] * (1 + int(q.kind == "rect" and q.p[5] >= 0.5))
                )  # Occam
                if sc > best_s:
                    best, best_s = q, sc
            if best is None:
                break
            P = best.raster(win.shape, win.off)
            gain = (P & R).sum()
            if gain < min_px or (P & ~Aw).sum() > 0.04 * P.sum() + 4:
                break
            pieces.append((best, P))
            R = R & ~P
        if not pieces:
            return [path_layer]
        U = np.zeros_like(Sw)
        for _, P in pieces:
            U |= P
        err_dec = int((Sw & ~U).sum() + (U & ~Aw).sum())
        err_path = int((path_layer[4] ^ S)[~occ].sum())  # exact outline is not pixel perfect either (polygon approx)
        tol = self.err_tol * s.area + 6
        if err_dec > err_path + tol:
            return [path_layer]
        out = []
        for prim, P in sorted(pieces, key=lambda t: -t[1].sum()):  # bigger pieces first (lower)
            m = np.zeros((H, W), bool)
            m[win.y0 : win.y1, win.x0 : win.x1] = P
            done = bool((m & hidden).sum() > max(8, 0.02 * m.sum()))
            out.append((prim.svg(fill), prim.kind, "primitive", done, m))
        return out

    def _path_layer(self, S, occ, fill):
        """exact traced outline; with hull completion the outline is closed by the convex hull ONLY under occluders."""
        m, done = S, False
        if self.use_hullfill and occ.any():
            occ_d = cv2.dilate(occ.astype(np.uint8), K3).astype(bool)
            contact = cv2.dilate(S.astype(np.uint8), K3, iterations=2).astype(bool) & occ_d & ~S
            if contact.sum() >= 6:
                cs, _ = cv2.findContours(S.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                hm = np.zeros(S.shape, np.uint8)
                for c in cs:  # per component: never bridge two separate blobs
                    if len(c) >= 3:
                        cv2.fillPoly(hm, [cv2.convexHull(c)], 1)
                add = hm.astype(bool) & occ_d & ~S
                filled = ndi.binary_fill_holes(S) & occ_d & ~S  # holes covered by something on top
                add |= filled
                if add.sum() >= 8:
                    m = S | add
                    done = True
        p = smooth_path(m, "{fill}")
        return (p.replace("{fill}", fill), "visible_path", "path", done, m)

    # ------------------------------------------------------------------ render feedback (non-destructive guard, whole canvas)
    def _render_check(self, elems, defs, rgb, stats):
        H, W = rgb.shape[:2]
        tgt = rgb.astype(np.float32)
        out = render_svg(self._assemble(elems, W, H, defs), W).astype(np.float32)
        err = np.abs(out - tgt).mean(-1) / 255.0
        bad = err > 0.25
        if bad.sum() < 0.002 * H * W:
            return
        # a primitive whose drawn pixels overlap many badly rendered pixels is replaced by its segment's exact outline
        by_seg: dict[int, list[int]] = {}
        for k, e in enumerate(elems):
            by_seg.setdefault(e["seg"], []).append(k)
        for sid, ks in by_seg.items():
            if all(
                elems[k]["source"] != "primitive"
                or elems[k]["kind"] == "rect"
                and elems[k]["svg"].startswith('<rect x="0" y="0"')
                for k in ks
            ):
                continue
            union = np.zeros((H, W), bool)
            for k in ks:
                union |= elems[k]["mask"]
            if (bad & union).sum() > 0.05 * union.sum() + 20:
                vis = elems[ks[0]]["vis"]
                fill = elems[ks[0]]["fill"]
                p, m = smooth_path(vis, "{fill}"), vis.copy()
                first = ks[0]
                elems[first].update(
                    svg=p.replace("{fill}", fill).replace("/>", ' data-source="path"/>', 1),
                    kind="visible_path",
                    source="path",
                    completed=False,
                    mask=m,
                )
                for k in sorted(ks[1:], reverse=True):
                    del elems[k]
                stats["render_fallbacks"] = stats.get("render_fallbacks", 0) + 1
                return self._render_check(
                    elems, defs, rgb, stats
                )  # re-check after each repair (few iterations in practice)

    # ------------------------------------------------------------------ designer-style object grouping
    def _group_objects(self, elems, rgb, stats):
        """learned 'same object?' model (trained on real designers' <g> groups) -> groups made contiguous in drawing order
        without changing the render -> optional CLIP name per object. Background and detail layers are never grouped."""
        from .grouping import load_weights, make_contiguous, predict_groups, shape_desc

        if self._gmodel is None:
            self._gmodel = load_weights() or {}
        if not self._gmodel:
            return elems
        idx = [k for k, e in enumerate(elems) if not e.get("background") and e["source"] != "detail"]
        if len(idx) < 2:
            return elems
        descs = []
        for z, k in enumerate(idx):
            e = elems[k]
            col = (
                tuple(int(e["fill"][i : i + 2], 16) for i in (1, 3, 5))
                if e["fill"].startswith("#") and len(e["fill"]) == 7
                else tuple(int(v) for v in np.median(rgb[e["vis"]], 0))
                if e["vis"].any()
                else (128, 128, 128)
            )
            descs.append(
                shape_desc(
                    e["mask"], e["vis"] & e["mask"] if (e["vis"] & e["mask"]).any() else e["mask"], col, z, e["kind"]
                )
            )
        groups = predict_groups(descs, self._gmodel, self.group_thresh)
        if (
            self.group_mode == "hybrid" and self.namer is not None
        ):  # touch alone over-merges icons (tune F1 0.50 -> 0.32); needs CLIP
            groups = self._touch_objects(idx, elems, rgb, groups)
        order = list(range(len(elems)))
        masks = [e["mask"] for e in elems]
        made = []
        for g in sorted(groups, key=len, reverse=True):
            members = [idx[m] for m in g]
            new = make_contiguous(order, members, masks)
            if new is not None:
                order = new
                made.append(members)
        out = [elems[k] for k in order]
        seen = {}
        for gi, members in enumerate(made):
            union = np.zeros_like(elems[members[0]]["mask"])
            for k in members:
                union |= elems[k]["vis"] & elems[k]["mask"]
            label, p = ("object", 0.0)
            if self.namer is not None:
                try:
                    label, p = self.namer.name(rgb, union)
                except Exception:
                    pass
            seen[label] = seen.get(label, 0) + 1
            info = {"id": f"{label.replace(' ', '_')}_{seen[label]}", "label": label, "p": p}
            for k in members:
                elems[k]["group"] = info
        stats["n_object_groups"] = len(made)
        stats["grouped_shapes"] = sum(len(m) for m in made)
        return out

    def _touch_objects(self, idx, elems, rgb, learned):
        """designer objects = parts that physically touch (a trunk under a crown, a door on a wall), excluding plates
        (background-like shapes: large or spanning two canvas borders). A touching cluster becomes one object if it is
        compact (not most of the canvas) and, when a CLIP namer is given, CLIP names it as a real thing. Shapes not in an
        accepted cluster keep the learned model's groups."""
        import cv2

        H, W = rgb.shape[:2]
        A = float(H * W)

        def plate(m):
            if m.sum() > self.plate_frac * A:
                return True
            ys, xs = np.nonzero(m)
            if not len(xs):
                return True
            borders = (xs.min() <= 1) + (xs.max() >= W - 2) + (ys.min() <= 1) + (ys.max() >= H - 2)
            return borders >= 2

        cand = [j for j, k in enumerate(idx) if not plate(elems[idx[j]]["mask"])]
        ker = np.ones((5, 5), np.uint8)
        dil = {j: cv2.dilate(elems[idx[j]]["mask"].astype(np.uint8), ker).astype(bool) for j in cand}
        parent = {j: j for j in cand}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for a_ in range(len(cand)):
            for b_ in range(a_ + 1, len(cand)):
                i, j = cand[a_], cand[b_]
                if (dil[i] & elems[idx[j]]["mask"]).sum() >= 3:
                    parent[find(i)] = find(j)
        comps = {}
        for j in cand:
            comps.setdefault(find(j), []).append(j)
        accepted = []
        for mem in comps.values():
            if not (2 <= len(mem) <= self.max_object_parts):
                continue
            union = np.zeros((H, W), bool)
            for j in mem:
                union |= elems[idx[j]]["mask"]
            ys, xs = np.nonzero(union)
            if (np.ptp(xs) + 1) * (np.ptp(ys) + 1) > self.object_max_frac * A:
                continue
            if self.namer is not None:
                try:
                    lab, p = self.namer.name(rgb, union)
                    if p < self.clip_min_p or lab in (
                        "shape",
                        "icon",
                        "circle",
                        "square",
                        "button",
                        "symbol",
                        "pattern",
                        "background",
                    ):
                        continue
                except Exception:
                    continue  # cannot confirm -> do not merge
            accepted.append(sorted(mem))
        used = set(j for g in accepted for j in g)
        rest = [[j for j in g if j not in used] for g in learned]
        return accepted + [g for g in rest if len(g) >= 2]

    # ------------------------------------------------------------------ svg assembly
    @staticmethod
    def _el(s, svg_el, kind, src, done, m):
        fill = svg_el.split('fill="', 1)[1].split('"', 1)[0] if 'fill="' in svg_el else "#000"
        tagged = svg_el.replace("/>", f' data-source="{src}"/>', 1)
        return {
            "seg": s.id,
            "id": s.id,
            "z": s.z,
            "label": s.label,
            "kind": kind,
            "source": src,
            "completed": done,
            "svg": tagged,
            "mask": m,
            "vis": s.mask,
            "fill": fill,
            "background": bool(s.is_background),
        }

    @staticmethod
    def _assemble(elems, W, H, defs=()) -> str:
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
        if defs:
            out.append("  <defs>" + "".join(defs) + "</defs>")
        groups = (
            ("layer_1_background", lambda e: e.get("background")),
            ("layer_2_objects", lambda e: not e.get("background") and e["source"] != "detail"),
            ("layer_3_details", lambda e: e["source"] == "detail"),
        )
        k = 0
        for gname, sel in groups:  # z-order is preserved: background < objects < details already holds
            members = [e for e in elems if sel(e)]
            if not members:
                continue
            out.append(f'  <g id="{gname}" data-role="stage">')
            open_g = None
            for e in members:
                k += 1
                g = e.get("group")
                if g != open_g:  # object groups are contiguous by construction (see _group_objects)
                    if open_g is not None:
                        out.append("    </g>")
                    if g is not None:
                        out.append(
                            f'    <g id="{g["id"]}" data-role="object" data-object="{g["label"]}" data-p="{g["p"]:.2f}">'
                        )
                    open_g = g
                ind = "      " if g is not None else "    "
                out.append(
                    f'{ind}<g id="shape_{k}" data-kind="{e["kind"]}" data-segment="{e["seg"]}" data-completed="{str(e["completed"]).lower()}">{e["svg"]}</g>'
                )
            if open_g is not None:
                out.append("    </g>")
            out.append("  </g>")
        out.append("</svg>")
        return "\n".join(out)
