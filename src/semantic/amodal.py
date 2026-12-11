"""Amodal completion: draw the whole shape, even where part of it is hidden behind other shapes.

The rule is geometric (no training): a hidden part may only exist where something is drawn on top. So a candidate
full shape is accepted only if

    1. it covers the visible pixels (coverage at least 0.96 by default),
    2. everything it adds beyond the visible pixels lies inside occluder pixels (at most 3 % elsewhere by default),
    3. it follows the outline where that outline is not occluded (mean edge distance within a tolerance).

Candidates are tried from simplest to most general and the first valid one is kept:
circle, ellipse, rotated rect, convex hull polygon, and finally the visible outline itself (a path with holes).

Main entry points:
    ``complete_segment(vis, occ)``: the completed shape of one segment, as a ``Completed``.
    ``merge_fragments(segs)``: re-unite pieces of one shape that another shape cut in two.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Completed:
    """The completed shape of one segment."""

    kind: str  # circle | ellipse | rect | hull_polygon | visible_path
    svg: str  # element string with a {fill} placeholder
    mask: np.ndarray  # bool H x W, the COMPLETE shape (clipped to the canvas)
    completed: bool  # True if it extends under an occluder
    fit_err: float
    occluded_frac: float  # share of the visible outline touching an occluder


def _largest_contour(vis: np.ndarray):
    """Outline points of ALL fragments of the mask, so a split shape is fitted jointly; None if there are none."""
    contours, _ = cv2.findContours(vis.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 3]
    return np.concatenate([c[:, 0, :] for c in contours]) if contours else None


def _edge_dist_sampler(cand: np.ndarray):
    """Distance from every pixel to the outline of the candidate mask (capped at 1e4)."""
    outline = cand & ~cv2.erode(cand.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not outline.any():
        # empty candidate (e.g. the fitted shape lies off the canvas): OpenCV would return FLT_MAX everywhere, whose
        # mean overflows float32, so use a large FINITE value instead
        return np.full(cand.shape, 1e4, np.float64)
    return np.minimum(cv2.distanceTransform((~outline).astype(np.uint8), cv2.DIST_L2, 3), 1e4).astype(np.float64)


def _fmt(v: float) -> str:
    """A number for SVG: two decimals, trailing zeros and point dropped."""
    return f"{v:.2f}".rstrip("0").rstrip(".")


def _span_deg(p: np.ndarray, cx: float, cy: float) -> float:
    """Angular coverage, in degrees, of the free outline points around a fitted centre.

    A short arc cannot pin down a circle or ellipse.
    """
    a = np.sort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))
    gaps = np.diff(np.r_[a, a[0] + 2 * np.pi])
    return float(360.0 - np.degrees(gaps.max()))


MIN_SPAN = 100.0  # least angular coverage (degrees) of the free outline for a circle or ellipse fit


def _fit_circle(p: np.ndarray):
    """Least-squares circle through the points: (cx, cy, r), or None."""
    if len(p) < 6:
        return None
    x, y = p[:, 0].astype(float), p[:, 1].astype(float)
    A = np.c_[x, y, np.ones_like(x)]
    sol, *_ = np.linalg.lstsq(A, -(x * x + y * y), rcond=None)
    cx, cy = -sol[0] / 2, -sol[1] / 2
    r2 = cx * cx + cy * cy - sol[2]
    return (cx, cy, np.sqrt(r2)) if r2 > 1 else None


def _candidates(vis, free, allpts, H, W):
    """Candidate full shapes as (kind, svg_template, mask), from simplest to most general.

    Circle and ellipse are fitted to the free (non-occluded) outline points ``free``; the rect and hull to all
    outline points ``allpts``.
    """
    out = []
    c = _fit_circle(free)
    visible_size = max(np.ptp(allpts[:, 0]), np.ptp(allpts[:, 1])) + 1
    if c is not None and c[2] < 2.5 * visible_size and _span_deg(free, c[0], c[1]) >= MIN_SPAN:
        m = np.zeros((H, W), np.uint8)
        cv2.circle(m, (int(round(c[0])), int(round(c[1]))), int(round(c[2])), 1, -1)
        out.append(
            (
                "circle",
                f'<circle cx="{_fmt(c[0])}" cy="{_fmt(c[1])}" r="{_fmt(c[2])}" fill="{{fill}}"/>',
                m.astype(bool),
            )
        )
    if len(free) >= 6:
        try:
            (cx, cy), (w, h), ang = cv2.fitEllipse(free.astype(np.float32))
            if 2 < w < 3 * visible_size and 2 < h < 3 * visible_size and _span_deg(free, cx, cy) >= MIN_SPAN:
                m = np.zeros((H, W), np.uint8)
                cv2.ellipse(m, ((cx, cy), (w, h), ang), 1, -1)
                out.append(
                    (
                        "ellipse",
                        f'<ellipse cx="{_fmt(cx)}" cy="{_fmt(cy)}" rx="{_fmt(w / 2)}" ry="{_fmt(h / 2)}" '
                        f'transform="rotate({_fmt(ang)} {_fmt(cx)} {_fmt(cy)})" fill="{{fill}}"/>',
                        m.astype(bool),
                    )
                )
        except cv2.error:
            pass
    (cx, cy), (w0, h0), ang0 = cv2.minAreaRect(allpts.astype(np.float32))
    if w0 > 1 and h0 > 1:
        box = cv2.boxPoints(((cx, cy), (w0, h0), ang0))
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [box.astype(np.int32)], 1)
        # Derive the SVG rect from the box CORNERS, not from minAreaRect's (w, h, angle): OpenCV >= 4.5 returns
        # angle 90 with w and h swapped for axis-aligned rectangles, which would render a rect turned by 90 degrees.
        e1, e2 = box[1] - box[0], box[2] - box[1]
        w, h = float(np.hypot(*e1)), float(np.hypot(*e2))
        ang = float(np.degrees(np.arctan2(e1[1], e1[0])))
        if abs(ang) < 1e-3 or abs(abs(ang) - 180) < 1e-3:
            svg = (
                f'<rect x="{_fmt(cx - w / 2)}" y="{_fmt(cy - h / 2)}" width="{_fmt(w)}" height="{_fmt(h)}" '
                f'fill="{{fill}}"/>'
            )
        elif abs(abs(ang) - 90) < 1e-3:
            svg = (
                f'<rect x="{_fmt(cx - h / 2)}" y="{_fmt(cy - w / 2)}" width="{_fmt(h)}" height="{_fmt(w)}" '
                f'fill="{{fill}}"/>'
            )
        else:
            svg = (
                f'<rect x="{_fmt(cx - w / 2)}" y="{_fmt(cy - h / 2)}" width="{_fmt(w)}" height="{_fmt(h)}" '
                f'transform="rotate({_fmt(ang)} {_fmt(cx)} {_fmt(cy)})" fill="{{fill}}"/>'
            )
        out.append(("rect", svg, m.astype(bool)))
    hull = cv2.convexHull(allpts.astype(np.int32))[:, 0, :]
    hull = cv2.approxPolyDP(hull.reshape(-1, 1, 2), 1.2, True)[:, 0, :]
    if len(hull) >= 3:
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [hull], 1)
        out.append(
            (
                "hull_polygon",
                '<polygon points="' + " ".join(f"{x},{y}" for x, y in hull) + '" fill="{fill}"/>',
                m.astype(bool),
            )
        )
    return out


def _visible_path(vis: np.ndarray) -> tuple[str, np.ndarray]:
    """The visible outline itself as an even-odd path (holes included), and a copy of the mask."""
    contours, _ = cv2.findContours(vis.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    d = []
    for c in contours:
        a = cv2.approxPolyDP(c, 1.0, True)[:, 0, :]
        if len(a) >= 3:
            d.append("M" + " L".join(f"{x} {y}" for x, y in a) + " Z")
    return f'<path d="{" ".join(d)}" fill-rule="evenodd" fill="{{fill}}"/>', vis.copy()


def complete_segment(
    vis: np.ndarray,
    occ: np.ndarray,
    allow_completion: bool = True,
    cov_min: float = 0.96,
    excess_max: float = 0.03,
    hidden_max: float = 0.65,
    vis_iou_min: float = 0.965,
    vis_iou_free: float = 0.985,
    rgb=None,
    contrast_budget: float = 0.0005,
    use_primitives: bool = True,
) -> Completed:
    """Complete one segment to its simplest full shape.

    Args:
        vis: Visible mask of the segment.
        occ: Union mask of the segments drawn directly above it.
        allow_completion: Allow the shape to extend under occluders.
        cov_min: Least share of the visible pixels the shape must cover.
        excess_max: Largest share of the shape that may lie outside the visible and occluded pixels.
        hidden_max: Largest share of the shape that may lie hidden under occluders.
        vis_iou_min: Least overlap (IoU) with the visible pixels, judged where nothing is occluded, for a partly
            occluded segment.
        vis_iou_free: The same for a segment with (almost) nothing on top, and always for the hull polygon.
        rgb: Optional image, used to weigh boundary errors by the contrast with the surroundings.
        contrast_budget: Largest contrast-weighted error, as a share of the canvas area.
        use_primitives: False keeps the exact visible outline only.

    Returns:
        The first candidate that passes every test, or the visible outline (``visible_path``) if none does.
    """
    H, W = vis.shape
    contour = _largest_contour(vis)
    if contour is None:
        path, mask = _visible_path(vis)
        return Completed("visible_path", path, mask, False, 0.0, 0.0)
    if allow_completion:
        occ_near = cv2.dilate(occ.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    else:
        occ_near = np.zeros_like(vis)
    on_border = (contour[:, 0] <= 0) | (contour[:, 1] <= 0) | (contour[:, 0] >= W - 1) | (contour[:, 1] >= H - 1)
    contact = occ_near[contour[:, 1], contour[:, 0]]
    occ_frac = float(contact.mean())
    free = contour[~contact & ~on_border]
    if len(free) < 6:
        free = contour[~on_border] if (~on_border).sum() >= 6 else contour
    allpts = contour
    area = float(vis.sum())
    tol = 1.5 + 0.01 * np.sqrt(area)
    if not use_primitives:  # max-fidelity mode: exact visible outline only
        path, mask = _visible_path(vis)
        return Completed("visible_path", path, mask, False, 0.0, occ_frac)
    # contrast-weighted fidelity budget: a boundary error only costs where the shape differs from its surroundings
    contrast = 1.0
    if rgb is not None:
        ring = cv2.dilate(vis.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool) & ~vis & ~occ_near
        if ring.sum() >= 10:
            med = np.median(rgb[vis], axis=0)
            contrast = float(max(0.05, np.abs(rgb[ring].astype(np.float32) - med).mean() / 255.0))
    # fidelity guard: where nothing is occluded, a primitive buys editability but can only lose pixels, so it must be
    # near-exact
    vis_need = vis_iou_min if occ_frac >= 0.02 else vis_iou_free
    for kind, svg, cand in _candidates(vis, free, allpts, H, W):
        if cand.sum() < 12:  # degenerate or off-canvas candidate
            continue
        cov = (cand & vis).sum() / max(area, 1)
        extra = cand & ~vis
        excess = (extra & ~occ_near).sum() / max(cand.sum(), 1)
        hidden = (extra & occ_near).sum() / max(cand.sum(), 1)
        dist = _edge_dist_sampler(cand)[free[:, 1], free[:, 0]].mean()
        seen = ~occ_near  # judge accuracy only where nothing can hide the truth
        vis_iou = ((cand & vis) & seen).sum() / max(((cand | vis) & seen).sum(), 1)
        # symmetric-difference pixels x contrast = expected L1 error
        cost = float(((cand ^ vis) & seen).sum()) * contrast
        if cost > contrast_budget * H * W:
            continue
        if (
            cov >= cov_min
            and excess <= excess_max
            and hidden <= hidden_max
            and dist <= tol
            and vis_iou >= (max(vis_need, vis_iou_free) if kind == "hull_polygon" else vis_need)
        ):
            return Completed(kind, svg, cand, bool(hidden > 0.02), float(dist), occ_frac)
    path, mask = _visible_path(vis)
    return Completed("visible_path", path, mask, False, 0.0, occ_frac)


def merge_fragments(segs, color_de: float = 8.0):
    """Re-unite pieces of ONE shape that another shape cut in two.

    Two segments are merged when they have the same colour (Lab distance at most ``color_de``) AND their union is
    explained by a single circle, ellipse or rect whose hidden part (the gap) lies under occluders. The merged
    segment keeps the first segment's id. Returns the updated list (the same list object, changed in place).
    """
    from skimage.color import rgb2lab

    lab = {s.id: rgb2lab(np.array([[s.color]], np.float32) / 255.0)[0, 0] for s in segs}
    by_id = {s.id: s for s in segs}
    merged = True
    while merged:
        merged = False
        ids = [s.id for s in segs if not s.is_background]
        for i, a_id in enumerate(ids):
            for b_id in ids[i + 1 :]:
                if a_id not in by_id or b_id not in by_id or np.linalg.norm(lab[a_id] - lab[b_id]) > color_de:
                    continue
                a, b = by_id[a_id], by_id[b_id]
                occ = np.zeros_like(a.mask)
                for o in set(a.occluders) | set(b.occluders):
                    if o in by_id and o not in (a_id, b_id):
                        occ |= by_id[o].mask
                union = a.mask | b.mask
                # the union must be explained by a primitive, not by a plain hull round two blobs
                completed = complete_segment(union, occ)
                if completed.kind in ("circle", "ellipse", "rect") and completed.completed:
                    a.mask = union
                    a.area = int(union.sum())
                    a.bbox = (
                        int(np.nonzero(union)[1].min()),
                        int(np.nonzero(union)[0].min()),
                        int(np.nonzero(union)[1].max()) + 1,
                        int(np.nonzero(union)[0].max()) + 1,
                    )
                    a.occluders = sorted((set(a.occluders) | set(b.occluders)) - {a_id, b_id})
                    segs.remove(b)
                    del by_id[b_id]
                    merged = True
                    break
            if merged:
                break
    return segs
