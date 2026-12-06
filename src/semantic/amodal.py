"""
Amodal completion  (the "recreative ability": draw the WHOLE shape, even where it is hidden).

Rule (geometric, no training):  a hidden part may only exist where something is drawn on top.
So a candidate full shape is valid iff
    (1) it covers the visible pixels                       coverage      >= 0.96
    (2) everything it adds beyond the visible pixels lies inside occluder pixels   excess <= 3 %
    (3) it follows the NON-occluded part of the outline     mean edge dist <= tol
We try primitives from simplest to most general and keep the first valid one
(circle > ellipse > rotated rect > convex hull > visible path with holes).
This matches ShapeAR's finding that artist shapes are simple, convex, symmetric.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional, Tuple
import cv2
import numpy as np


@dataclass
class Completed:
    kind: str                 # circle | ellipse | rect | hull_polygon | visible_path
    svg: str                  # element string with {fill} placeholder
    mask: np.ndarray          # bool HxW, the COMPLETE shape (clipped to canvas)
    completed: bool           # True if it extends under an occluder
    fit_err: float
    occluded_frac: float      # share of the visible outline touching an occluder


def _largest_contour(vis: np.ndarray):
    cs, _ = cv2.findContours(vis.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cs = [c for c in cs if len(c) >= 3]
    return np.concatenate([c[:, 0, :] for c in cs]) if cs else None   # ALL fragments, so split shapes are fitted jointly


def _edge_dist_sampler(cand: np.ndarray):
    outline = cand & ~cv2.erode(cand.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not outline.any():                                   # empty candidate (e.g. fitted shape lies off-canvas): OpenCV returns FLT_MAX
        return np.full(cand.shape, 1e4, np.float64)         # everywhere, whose mean overflows float32 -> make it a large FINITE value
    return np.minimum(cv2.distanceTransform((~outline).astype(np.uint8), cv2.DIST_L2, 3), 1e4).astype(np.float64)


def _fmt(v: float) -> str:
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _span_deg(p: np.ndarray, cx: float, cy: float) -> float:
    """angular coverage of the free outline points around a fitted centre (a short arc cannot pin a circle/ellipse)."""
    a = np.sort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))
    gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
    return float(360.0 - np.degrees(gaps.max()))


MIN_SPAN = 100.0


def _fit_circle(p: np.ndarray):
    if len(p) < 6:
        return None
    x, y = p[:, 0].astype(float), p[:, 1].astype(float)
    A = np.c_[x, y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    return (cx, cy, np.sqrt(r2)) if r2 > 1 else None


def _candidates(vis, free, allpts, H, W):
    """yield (kind, svg_template, mask) from simplest to most general."""
    out = []
    c = _fit_circle(free)
    vb = max(np.ptp(allpts[:, 0]), np.ptp(allpts[:, 1])) + 1
    if c is not None and c[2] < 2.5 * vb and _span_deg(free, c[0], c[1]) >= MIN_SPAN:
        m = np.zeros((H, W), np.uint8); cv2.circle(m, (int(round(c[0])), int(round(c[1]))), int(round(c[2])), 1, -1)
        out.append(("circle", f'<circle cx="{_fmt(c[0])}" cy="{_fmt(c[1])}" r="{_fmt(c[2])}" fill="{{fill}}"/>', m.astype(bool)))
    if len(free) >= 6:
        try:
            (cx, cy), (w, h), ang = cv2.fitEllipse(free.astype(np.float32))
            if 2 < w < 3 * vb and 2 < h < 3 * vb and _span_deg(free, cx, cy) >= MIN_SPAN:
                m = np.zeros((H, W), np.uint8)
                cv2.ellipse(m, ((cx, cy), (w, h), ang), 1, -1)
                out.append(("ellipse", f'<ellipse cx="{_fmt(cx)}" cy="{_fmt(cy)}" rx="{_fmt(w/2)}" ry="{_fmt(h/2)}" '
                            f'transform="rotate({_fmt(ang)} {_fmt(cx)} {_fmt(cy)})" fill="{{fill}}"/>', m.astype(bool)))
        except cv2.error:
            pass
    (cx, cy), (w0, h0), ang0 = cv2.minAreaRect(allpts.astype(np.float32))
    if w0 > 1 and h0 > 1:
        box = cv2.boxPoints(((cx, cy), (w0, h0), ang0))
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [box.astype(np.int32)], 1)
        # Derive the SVG rect from the box CORNERS, not from minAreaRect's (w, h, angle): OpenCV >= 4.5 returns angle 90 with w/h
        # swapped for axis-aligned rectangles, which silently rendered a 90-degree-rotated rect.
        e1, e2 = box[1] - box[0], box[2] - box[1]
        w, h = float(np.hypot(*e1)), float(np.hypot(*e2))
        ang = float(np.degrees(np.arctan2(e1[1], e1[0])))
        if abs(ang) < 1e-3 or abs(abs(ang) - 180) < 1e-3:
            svg = f'<rect x="{_fmt(cx - w/2)}" y="{_fmt(cy - h/2)}" width="{_fmt(w)}" height="{_fmt(h)}" fill="{{fill}}"/>'
        elif abs(abs(ang) - 90) < 1e-3:
            svg = f'<rect x="{_fmt(cx - h/2)}" y="{_fmt(cy - w/2)}" width="{_fmt(h)}" height="{_fmt(w)}" fill="{{fill}}"/>'
        else:
            svg = (f'<rect x="{_fmt(cx - w/2)}" y="{_fmt(cy - h/2)}" width="{_fmt(w)}" height="{_fmt(h)}" '
                   f'transform="rotate({_fmt(ang)} {_fmt(cx)} {_fmt(cy)})" fill="{{fill}}"/>')
        out.append(("rect", svg, m.astype(bool)))
    hull = cv2.convexHull(allpts.astype(np.int32))[:, 0, :]
    hull = cv2.approxPolyDP(hull.reshape(-1, 1, 2), 1.2, True)[:, 0, :]
    if len(hull) >= 3:
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [hull], 1)
        out.append(("hull_polygon", '<polygon points="' + " ".join(f"{x},{y}" for x, y in hull) + '" fill="{fill}"/>', m.astype(bool)))
    return out


def _visible_path(vis: np.ndarray) -> Tuple[str, np.ndarray]:
    cs, hier = cv2.findContours(vis.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    d = []
    for c in cs:
        a = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
        if len(a) >= 3:
            d.append("M" + " L".join(f"{x} {y}" for x, y in a) + " Z")
    return f'<path d="{" ".join(d)}" fill-rule="evenodd" fill="{{fill}}"/>', vis.copy()


def complete_segment(vis: np.ndarray, occ: np.ndarray, allow_completion: bool = True,
                     cov_min: float = 0.96, excess_max: float = 0.03, hidden_max: float = 0.65, vis_iou_min: float = 0.965,
                     vis_iou_free: float = 0.985, rgb=None, contrast_budget: float = 0.0005,
                     use_primitives: bool = True) -> Completed:
    """vis: visible mask of the segment. occ: union mask of segments drawn directly above it."""
    H, W = vis.shape
    cnt = _largest_contour(vis)
    if cnt is None:
        p, m = _visible_path(vis)
        return Completed("visible_path", p, m, False, 0.0, 0.0)
    occ_d = cv2.dilate(occ.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) if allow_completion else np.zeros_like(vis)
    on_border = (cnt[:, 0] <= 0) | (cnt[:, 1] <= 0) | (cnt[:, 0] >= W - 1) | (cnt[:, 1] >= H - 1)
    contact = occ_d[cnt[:, 1], cnt[:, 0]]
    occ_frac = float(contact.mean())
    free = cnt[~contact & ~on_border]
    if len(free) < 6:
        free = cnt[~on_border] if (~on_border).sum() >= 6 else cnt
    allpts = cnt
    area = float(vis.sum())
    tol = 1.5 + 0.01 * np.sqrt(area)
    if not use_primitives:                                   # ablation / max-fidelity mode: exact visible outline only
        p0, m0 = _visible_path(vis)
        return Completed("visible_path", p0, m0, False, 0.0, occ_frac)
    # CONTRAST-WEIGHTED FIDELITY BUDGET: a boundary error only costs pixels where the shape differs from its surround.
    contrast = 1.0
    if rgb is not None:
        ring = cv2.dilate(vis.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool) & ~vis & ~occ_d
        if ring.sum() >= 10:
            med = np.median(rgb[vis], axis=0)
            contrast = float(max(0.05, np.abs(rgb[ring].astype(np.float32) - med).mean() / 255.0))
    # FIDELITY GUARD: where nothing is occluded a primitive buys editability but can only lose pixels, so it must be near-exact
    vis_need = vis_iou_min if occ_frac >= 0.02 else vis_iou_free
    for kind, svg, cand in _candidates(vis, free, allpts, H, W):
        if cand.sum() < 12:                                 # degenerate / off-canvas candidate
            continue
        cov = (cand & vis).sum() / max(area, 1)
        extra = cand & ~vis
        excess = (extra & ~occ_d).sum() / max(cand.sum(), 1)
        hidden = (extra & occ_d).sum() / max(cand.sum(), 1)
        dist = _edge_dist_sampler(cand)[free[:, 1], free[:, 0]].mean()
        seen = ~occ_d                                                      # judge accuracy only where nothing can hide the truth
        vis_iou = ((cand & vis) & seen).sum() / max(((cand | vis) & seen).sum(), 1)
        cost = float(((cand ^ vis) & seen).sum()) * contrast          # symmetric-difference pixels x contrast = expected L1 mass
        if cost > contrast_budget * H * W:
            continue
        if cov >= cov_min and excess <= excess_max and hidden <= hidden_max and dist <= tol and vis_iou >= (max(vis_need, vis_iou_free) if kind == "hull_polygon" else vis_need):
            return Completed(kind, svg, cand, bool(hidden > 0.02), float(dist), occ_frac)
    p, m = _visible_path(vis)
    return Completed("visible_path", p, m, False, 0.0, occ_frac)


def merge_fragments(segs, color_de: float = 8.0):
    """Re-unite pieces of ONE shape that another shape cut in two: same colour AND the union is explained by a
    single circle/ellipse/rect whose hidden part (the gap) lies under occluders. Returns new list (ids kept)."""
    from skimage.color import rgb2lab
    lab = {s.id: rgb2lab(np.array([[s.color]], np.float32) / 255.0)[0, 0] for s in segs}
    by = {s.id: s for s in segs}
    merged = True
    while merged:
        merged = False
        ids = [s.id for s in segs if not s.is_background]
        for i, a_id in enumerate(ids):
            for b_id in ids[i + 1:]:
                if a_id not in by or b_id not in by or np.linalg.norm(lab[a_id] - lab[b_id]) > color_de:
                    continue
                a, b = by[a_id], by[b_id]
                occ = np.zeros_like(a.mask)
                for o in set(a.occluders) | set(b.occluders):
                    if o in by and o not in (a_id, b_id):
                        occ |= by[o].mask
                u = a.mask | b.mask
                # union must be explained by a primitive that is NOT a simple hull of two blobs
                c = complete_segment(u, occ)
                if c.kind in ("circle", "ellipse", "rect") and c.completed:
                    a.mask = u; a.area = int(u.sum())
                    a.bbox = (int(np.nonzero(u)[1].min()), int(np.nonzero(u)[0].min()), int(np.nonzero(u)[1].max()) + 1, int(np.nonzero(u)[0].max()) + 1)
                    a.occluders = sorted((set(a.occluders) | set(b.occluders)) - {a_id, b_id})
                    segs.remove(b); del by[b_id]; merged = True
                    break
            if merged:
                break
    return segs
