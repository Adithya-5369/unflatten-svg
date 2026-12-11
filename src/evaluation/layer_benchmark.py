"""Synthetic ground-truth benchmark for complete, correctly ordered, editable shapes.

Scenes are drawn procedurally from known shapes, so the true full shape of every object (including its hidden
part) and the true z-order are known. All metrics are computed from the emitted SVG, rendered with cairosvg:

  recon_l1 / recon_ssim   pixel fidelity of the full render
  full_iou_all            Hungarian-matched IoU between each ground-truth full shape and a predicted element
                          (hidden part included)
  full_iou_occluded       the same, only for ground-truth shapes that are partly hidden; this measures how well
                          hidden parts are recreated
  recovered_at_0_9        share of ground-truth shapes recovered with full IoU >= 0.9
  fragmentation           number of elements / number of ground-truth shapes (1.0 = one element per object)
  z_acc                   order accuracy over overlapping ground-truth pairs

Only shapes with at least 25% of their area visible count as recoverable; "occluded" means recoverable and
less than 90% visible.

The same functions also score real SVG scenes: pass ``("masks", full_masks)`` instead of a list of shapes
(see ``real_benchmark.py``). ``visible_trace_svg`` is the tracer-style baseline that traces only visible regions.
This benchmark tests the geometric and layering machinery only.
"""

from __future__ import annotations

import io

import cv2
import numpy as np
from lxml import etree
from scipy.optimize import linear_sum_assignment
from skimage.metrics import structural_similarity

S = 256
PALETTE = [
    (220, 60, 60),
    (60, 120, 220),
    (60, 170, 90),
    (240, 190, 40),
    (150, 80, 190),
    (240, 130, 50),
    (40, 170, 180),
    (200, 80, 150),
    (110, 110, 110),
    (120, 80, 40),
]


def _shape_mask(shape) -> np.ndarray:
    """Boolean S x S mask of one shape dict (circle, ellipse or rotated rect), without anti-aliasing."""
    mask = np.zeros((S, S), np.uint8)
    kind = shape["type"]
    if kind == "circle":
        cv2.circle(mask, (shape["cx"], shape["cy"]), shape["r"], 1, -1)
    elif kind == "ellipse":
        cv2.ellipse(mask, ((shape["cx"], shape["cy"]), (2 * shape["rx"], 2 * shape["ry"]), shape["ang"]), 1, -1)
    elif kind == "rect":
        box = cv2.boxPoints(((shape["cx"], shape["cy"]), (shape["w"], shape["h"]), shape["ang"])).astype(np.int32)
        cv2.fillPoly(mask, [box], 1)
    return mask.astype(bool)


def draw_scene(shapes, bg=(245, 245, 235)) -> np.ndarray:
    """Render a list of shape dicts to an S x S RGB image with anti-aliased edges.

    List order is z-order (last on top). A shape with a ``color2`` key is filled with a horizontal linear
    gradient from ``color`` to ``color2``.
    """
    img = np.full((S, S, 3), bg, np.uint8)
    for shape in shapes:
        # Draw at 4x and downsample with area averaging to get anti-aliased coverage.
        big = np.zeros((S * 4, S * 4), np.uint8)
        k = 4
        kind = shape["type"]
        if kind == "circle":
            cv2.circle(big, (shape["cx"] * k, shape["cy"] * k), shape["r"] * k, 255, -1)
        elif kind == "ellipse":
            cv2.ellipse(
                big,
                ((shape["cx"] * k, shape["cy"] * k), (2 * shape["rx"] * k, 2 * shape["ry"] * k), shape["ang"]),
                255,
                -1,
            )
        else:
            cv2.fillPoly(
                big,
                [
                    cv2.boxPoints(
                        ((shape["cx"] * k, shape["cy"] * k), (shape["w"] * k, shape["h"] * k), shape["ang"])
                    ).astype(np.int32)
                ],
                255,
            )
        alpha = cv2.resize(big, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
        color = np.array(shape["color"], np.float32)
        if "color2" in shape:
            ramp = (np.arange(S, dtype=np.float32)[None, :, None] - (shape["cx"] - 40)) / 80.0
            color = color + np.clip(ramp, 0, 1) * (np.array(shape["color2"], np.float32) - color)
            color = np.broadcast_to(color, (S, S, 3))
        img = (img * (1 - alpha) + color * alpha).astype(np.uint8)
    return img


def random_scene(rng: np.random.Generator, n: int):
    """Return ``n`` random circles, ellipses and rects with distinct palette colours, most placed to overlap."""
    colors = [PALETTE[i] for i in rng.permutation(len(PALETTE))[:n]]
    shapes = []
    for i in range(n):
        kind = rng.choice(["circle", "ellipse", "rect"])
        cx, cy = int(rng.integers(60, 196)), int(rng.integers(60, 196))
        if shapes and rng.random() < 0.85:  # anchor near a previous shape so overlaps happen
            anchor = shapes[int(rng.integers(len(shapes)))]
            cx, cy = (
                int(np.clip(anchor["cx"] + rng.integers(-35, 36), 40, 216)),
                int(np.clip(anchor["cy"] + rng.integers(-35, 36), 40, 216)),
            )
        shape = {"type": kind, "cx": cx, "cy": cy, "color": colors[i], "ang": float(rng.integers(0, 90))}
        if kind == "circle":
            shape["r"] = int(rng.integers(22, 45))
        elif kind == "ellipse":
            shape["rx"], shape["ry"] = int(rng.integers(25, 50)), int(rng.integers(16, 32))
        else:
            shape["w"], shape["h"] = int(rng.integers(40, 90)), int(rng.integers(30, 70))
        shapes.append(shape)
    return shapes


def artist_scene(rng: np.random.Generator, n: int, swap_p: float = 0.12):
    """Like ``random_scene``, but ordered the way real art is usually drawn: biggest shapes first.

    Shapes are sorted by area (largest first), then neighbouring pairs are swapped with probability ``swap_p``.
    """
    shapes = random_scene(rng, n)
    shapes.sort(key=lambda shape: -int(_shape_mask(shape).sum()))
    for i in range(len(shapes) - 1):
        if rng.random() < swap_p:
            shapes[i], shapes[i + 1] = shapes[i + 1], shapes[i]
    return shapes


def gradient_scene(rng: np.random.Generator, n: int):
    """Like ``artist_scene``, with every shape filled by a linear gradient, as in many real icons.

    Palette clustering would cut such shapes into bands.
    """
    shapes = artist_scene(rng, n)
    for shape in shapes:
        color = np.array(shape["color"])
        shape["color2"] = tuple(int(v) for v in np.clip(color + rng.integers(-70, 70, 3), 0, 255))
    return shapes


def tree_scene(rng: np.random.Generator):
    """A small fixed scene: ground, a trunk behind a round crown, and a fruit on the crown."""
    cx = int(rng.integers(90, 166))
    base = 200
    return [
        {"type": "rect", "cx": 128, "cy": 235, "w": 300, "h": 40, "ang": 0.0, "color": (90, 170, 80)},  # ground
        {
            "type": "rect",
            "cx": cx,
            "cy": base - 35,
            "w": 20,
            "h": 90,
            "ang": 0.0,
            "color": (120, 80, 40),
        },  # trunk (behind)
        {
            "type": "circle",
            "cx": cx,
            "cy": base - 100,
            "r": int(rng.integers(40, 52)),
            "color": (30, 120, 50),
        },  # crown (in front of trunk)
        {"type": "circle", "cx": cx + 14, "cy": base - 108, "r": 6, "color": (220, 50, 50)},  # fruit
    ]


def gt_info(shapes):
    """Return (full masks, visible fraction of each mask) for the ground truth.

    ``shapes`` is either a list of shape dicts or, for real SVG ground truth, a tuple ``("masks", full_masks)``.
    The visible fraction of a shape is the share of its pixels not covered by any later shape.
    """
    if isinstance(shapes, tuple) and shapes and shapes[0] == "masks":
        full = shapes[1]
    else:
        full = [_shape_mask(s) for s in shapes]
    owner = -np.ones((S, S), int)
    for i, mask in enumerate(full):
        owner[mask] = i
    vis_frac = [float((owner == i).sum() / max(full[i].sum(), 1)) for i in range(len(full))]
    return full, vis_frac


# Predicted SVG -> per-element masks


def _render(svg: str, size=S) -> np.ndarray:
    """Render SVG text to a size x size RGB array on a white background."""
    import cairosvg
    from PIL import Image

    return np.array(
        Image.open(
            io.BytesIO(
                cairosvg.svg2png(
                    bytestring=svg.encode(), output_width=size, output_height=size, background_color="white"
                )
            )
        ).convert("RGB")
    )


def element_masks(svg: str) -> list[np.ndarray]:
    """Render every drawable element alone (document order = z order) and return its alpha mask."""
    import cairosvg
    from PIL import Image

    root = etree.fromstring(svg.encode())
    ns = "{http://www.w3.org/2000/svg}"
    leaves = [
        e
        for e in root.iter()
        if isinstance(e.tag, str)
        and e.tag.replace(ns, "") in ("rect", "circle", "ellipse", "polygon", "path", "svg")
        and not len(e)
        and e is not root
    ]
    out = []
    for e in leaves:
        single = etree.Element(ns + "svg", nsmap={None: "http://www.w3.org/2000/svg"})
        single.set("viewBox", f"0 0 {S} {S}")
        single.set("width", str(S))
        single.set("height", str(S))
        for d in root.iter():  # keep <defs> and <style> so url(#gradient) fills and CSS classes resolve
            if isinstance(d.tag, str) and d.tag.replace(ns, "") in ("defs", "style"):
                single.append(etree.fromstring(etree.tostring(d)))
        single.append(e.__copy__() if hasattr(e, "__copy__") else etree.fromstring(etree.tostring(e)))
        png = cairosvg.svg2png(bytestring=etree.tostring(single), output_width=S, output_height=S)
        out.append(np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 127)
    return out


# Baseline: trace visible regions only


def visible_trace_svg(rgb: np.ndarray, bg_rect: bool = False) -> str:
    """Tracer-style baseline: one polygon path per visible colour region, biggest first, nothing completed.

    With ``bg_rect=True`` the background region becomes a full-canvas rect drawn first, which gives the baseline
    the same background element the generators emit (a fair comparison).
    """
    from src.semantic.segmenter import classical_segments

    segs = classical_segments(rgb)
    parts = []
    for s in sorted(segs, key=lambda s: -s.area):  # big first, as tracers do
        if bg_rect and s.is_background:
            parts.insert(0, f'<rect x="0" y="0" width="{S}" height="{S}" fill="#%02x%02x%02x"/>' % s.color)
            continue
        contours, _ = cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        d = " ".join(
            "M" + " L".join(f"{x} {y}" for x, y in cv2.approxPolyDP(c, 1.0, True)[:, 0, :]) + " Z"
            for c in contours
            if len(c) >= 3
        )
        parts.append(f'<path d="{d}" fill-rule="evenodd" fill="#%02x%02x%02x"/>' % s.color)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">'
        + "".join(parts)
        + "</svg>"
    )


# Metrics


def evaluate(svg: str, rgb: np.ndarray, shapes) -> dict[str, float]:
    """Score an emitted SVG against the target image and its ground-truth shapes (see the module docstring).

    Besides the main metrics, the result holds ``n_elements``, ``n_occluded``, ``*_rm`` variants of the IoU
    metrics (matching restricted to recoverable shapes) and ``iou_vis*`` scores by visible-fraction band.
    """
    full, vis_frac = gt_info(shapes)
    pred = element_masks(svg)
    render = _render(svg)
    res = {
        "recon_l1": float(np.abs(render.astype(float) - rgb.astype(float)).mean() / 255),
        "recon_ssim": float(structural_similarity(render, rgb, channel_axis=2)),
        "n_elements": len(pred),
    }
    G, P = len(full), len(pred)
    iou = np.zeros((G, max(P, 1)))
    for i in range(G):
        for j in range(P):
            union = (full[i] | pred[j]).sum()
            iou[i, j] = (full[i] & pred[j]).sum() / union if union else 0
    rows, cols = linear_sum_assignment(-iou) if P else ([], [])
    match = {int(i): int(j) for i, j in zip(rows, cols)}
    best = np.array([iou[i, match[i]] if i in match else 0.0 for i in range(G)])
    vf = np.array(vis_frac)
    recoverable = vf >= 0.25  # enough of the shape is visible to be evidence (hidden shapes are excluded)
    occluded = recoverable & (vf < 0.9)
    res.update(
        full_iou_all=float(best[recoverable].mean()) if recoverable.any() else float("nan"),
        full_iou_occluded=float(best[occluded].mean()) if occluded.any() else float("nan"),
        recovered_at_0_9=float((best[recoverable] >= 0.9).mean()) if recoverable.any() else float("nan"),
        fragmentation=P / max(int((vf >= 0.05).sum()), 1),
        n_occluded=int(occluded.sum()),
    )
    # Recoverable-only matching: ground-truth shapes the metric never scores (visible < 25%, e.g. a fully hidden
    # duplicate of a visible shape) must not compete for a predicted element in the assignment, so they cannot
    # cause tie-break artefacts.
    rec_idx = np.flatnonzero(recoverable)
    if rec_idx.size and P:
        rows_rm, cols_rm = linear_sum_assignment(-iou[rec_idx])
        best_rm = np.zeros(G)
        best_rm[rec_idx[rows_rm]] = iou[rec_idx[rows_rm], cols_rm]
        res.update(
            full_iou_all_rm=float(best_rm[recoverable].mean()),
            full_iou_occluded_rm=float(best_rm[occluded].mean()) if occluded.any() else float("nan"),
        )
    else:
        res.update(full_iou_all_rm=float("nan"), full_iou_occluded_rm=float("nan"))
    for lo, hi, key in ((0.25, 0.5, "iou_vis25_50"), (0.5, 0.9, "iou_vis50_90"), (0.9, 1.01, "iou_vis90_100")):
        sel = (vf >= lo) & (vf < hi)
        res[key] = float(best[sel].mean()) if sel.any() else float("nan")
    n_correct = n_pairs = 0
    for a in range(G):
        for b in range(a + 1, G):
            if (full[a] & full[b]).sum() > 20 and a in match and b in match and best[a] > 0.5 and best[b] > 0.5:
                n_pairs += 1
                n_correct += int(match[b] > match[a])  # b is above a in the ground truth; must come later in the doc
    res["z_acc"] = n_correct / n_pairs if n_pairs else float("nan")
    return res


def reveal_eval(svg: str, shapes) -> dict[str, float]:
    """Edit test: delete one occluding shape's element and check what is revealed underneath.

    For every recoverable shape that lies on top of an earlier (lower) recoverable shape, its matched element
    (IoU > 0.5) is removed and the SVG re-rendered; the result should equal the ground-truth scene drawn without
    that shape. The L1 error is measured only on the pixels the removed shape covered on the shapes below it.
    If no element matches, nothing is removed (the worst case). Lower is better.
    """
    full, vis_frac = gt_info(shapes)
    pred = element_masks(svg)
    ns = "{http://www.w3.org/2000/svg}"
    G, P = len(full), len(pred)
    iou = np.zeros((G, max(P, 1)))
    for i in range(G):
        for j in range(P):
            union = (full[i] | pred[j]).sum()
            iou[i, j] = (full[i] & pred[j]).sum() / union if union else 0
    rows, cols = linear_sum_assignment(-iou) if P else ([], [])
    match = {int(i): int(j) for i, j in zip(rows, cols) if iou[i, j] > 0.5}
    errs = []
    for k in range(G):
        covers = [i for i in range(k) if (full[i] & full[k]).sum() > 20 and vis_frac[i] >= 0.25]
        if not covers or vis_frac[k] < 0.25:
            continue
        region = np.zeros((S, S), bool)
        for i in covers:
            region |= full[i] & full[k]
        gt_after = draw_scene([s for q, s in enumerate(shapes) if q != k])
        edited = etree.fromstring(svg.encode())
        edited_leaves = [
            e
            for e in edited.iter()
            if isinstance(e.tag, str)
            and e.tag.replace(ns, "") in ("rect", "circle", "ellipse", "polygon", "path", "svg")
            and not len(e)
            and e is not edited
        ]
        if k in match:
            el = edited_leaves[match[k]]
            el.getparent().remove(el)
        out = _render(etree.tostring(edited).decode())
        errs.append(
            float(np.abs(out[region].astype(float) - gt_after[region].astype(float)).mean() / 255)
            if region.any()
            else np.nan
        )
    return {"reveal_l1": float(np.nanmean(errs)) if errs else float("nan"), "n_edits": len(errs)}
