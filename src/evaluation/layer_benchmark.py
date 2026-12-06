"""
Synthetic ground-truth benchmark for the CLAIM: "complete, correctly-ordered, editable shapes".

Scenes are drawn procedurally from known shapes, so we know the TRUE full shape of every object,
including the hidden part, and the true z-order. Metrics (all computed from the emitted SVG, rendered with cairosvg):
  recon_l1 / recon_ssim   : pixel fidelity of the full render
  full_iou_all            : Hungarian-matched IoU between GT full shape and predicted element (hidden part included)
  full_iou_occluded       : same, only for GT shapes that are >=10% hidden   <- the "recreative ability"
  recovered@0.9           : share of GT shapes recovered with full IoU >= 0.9
  fragmentation           : #elements / #GT shapes (1.0 = one element per object)
  z_acc                   : order accuracy over overlapping GT pairs
Methods: visible_trace (VTracer-style: trace only visible regions), ours_no_amodal, ours_full.
This tests the geometric/semantic machinery. It says NOTHING about StarVector itself.
"""
from __future__ import annotations
import io, math, re, sys, json
from typing import Dict, List, Tuple
import cv2
import numpy as np
from lxml import etree
from scipy.optimize import linear_sum_assignment
from skimage.metrics import structural_similarity

S = 256
PALETTE = [(220, 60, 60), (60, 120, 220), (60, 170, 90), (240, 190, 40), (150, 80, 190), (240, 130, 50), (40, 170, 180), (200, 80, 150), (110, 110, 110), (120, 80, 40)]


def _shape_mask(sh) -> np.ndarray:
    m = np.zeros((S, S), np.uint8)
    t = sh["type"]
    if t == "circle":
        cv2.circle(m, (sh["cx"], sh["cy"]), sh["r"], 1, -1)
    elif t == "ellipse":
        cv2.ellipse(m, ((sh["cx"], sh["cy"]), (2 * sh["rx"], 2 * sh["ry"]), sh["ang"]), 1, -1)
    elif t == "rect":
        box = cv2.boxPoints(((sh["cx"], sh["cy"]), (sh["w"], sh["h"]), sh["ang"])).astype(np.int32)
        cv2.fillPoly(m, [box], 1)
    return m.astype(bool)


def draw_scene(shapes, bg=(245, 245, 235)) -> np.ndarray:  # a shape may carry color2 => horizontal-ish linear gradient
    img = np.full((S, S, 3), bg, np.uint8)
    for sh in shapes:                                     # list order == z (last on top); anti-aliased edges
        layer = np.zeros((S, S), np.uint8)
        big = np.zeros((S * 4, S * 4), np.uint8)
        k = 4
        t = sh["type"]
        if t == "circle":   cv2.circle(big, (sh["cx"] * k, sh["cy"] * k), sh["r"] * k, 255, -1)
        elif t == "ellipse": cv2.ellipse(big, ((sh["cx"] * k, sh["cy"] * k), (2 * sh["rx"] * k, 2 * sh["ry"] * k), sh["ang"]), 255, -1)
        else: cv2.fillPoly(big, [cv2.boxPoints(((sh["cx"] * k, sh["cy"] * k), (sh["w"] * k, sh["h"] * k), sh["ang"])).astype(np.int32)], 255)
        a = cv2.resize(big, (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0
        col = np.array(sh["color"], np.float32)
        if "color2" in sh:
            gx = (np.arange(S, dtype=np.float32)[None, :, None] - (sh["cx"] - 40)) / 80.0
            col = col + np.clip(gx, 0, 1) * (np.array(sh["color2"], np.float32) - col)
            col = np.broadcast_to(col, (S, S, 3))
        img = (img * (1 - a) + col * a).astype(np.uint8)
    return img


def random_scene(rng: np.random.Generator, n: int):
    cols = [PALETTE[i] for i in rng.permutation(len(PALETTE))[:n]]
    shapes = []
    for i in range(n):
        t = rng.choice(["circle", "ellipse", "rect"])
        cx, cy = int(rng.integers(60, 196)), int(rng.integers(60, 196))
        if shapes and rng.random() < 0.85:                # anchor near a previous shape so overlaps happen
            p = shapes[int(rng.integers(len(shapes)))]; cx, cy = int(np.clip(p["cx"] + rng.integers(-35, 36), 40, 216)), int(np.clip(p["cy"] + rng.integers(-35, 36), 40, 216))
        sh = {"type": t, "cx": cx, "cy": cy, "color": cols[i], "ang": float(rng.integers(0, 90))}
        if t == "circle": sh["r"] = int(rng.integers(22, 45))
        elif t == "ellipse": sh["rx"], sh["ry"] = int(rng.integers(25, 50)), int(rng.integers(16, 32))
        else: sh["w"], sh["h"] = int(rng.integers(40, 90)), int(rng.integers(30, 70))
        shapes.append(sh)
    return shapes


def artist_scene(rng: np.random.Generator, n: int, swap_p: float = 0.12):
    """Real art is mostly drawn BIG FIRST. Same shapes as random_scene, ordered by area desc, then a few random swaps."""
    sh = random_scene(rng, n)
    sh.sort(key=lambda q: -int(_shape_mask(q).sum()))
    for i in range(len(sh) - 1):
        if rng.random() < swap_p:
            sh[i], sh[i + 1] = sh[i + 1], sh[i]
    return sh


def gradient_scene(rng: np.random.Generator, n: int):
    """Shapes filled with a linear gradient (real icons): palette clustering would cut these into bands."""
    sh = artist_scene(rng, n)
    for q in sh:
        c = np.array(q["color"]); q["color2"] = tuple(int(v) for v in np.clip(c + rng.integers(-70, 70, 3), 0, 255))
    return sh


def tree_scene(rng: np.random.Generator):
    cx = int(rng.integers(90, 166)); base = 200
    return [
        {"type": "rect", "cx": 128, "cy": 235, "w": 300, "h": 40, "ang": 0.0, "color": (90, 170, 80)},                       # ground
        {"type": "rect", "cx": cx, "cy": base - 35, "w": 20, "h": 90, "ang": 0.0, "color": (120, 80, 40)},                    # trunk (behind)
        {"type": "circle", "cx": cx, "cy": base - 100, "r": int(rng.integers(40, 52)), "color": (30, 120, 50)},              # crown (in front of trunk)
        {"type": "circle", "cx": cx + 14, "cy": base - 108, "r": 6, "color": (220, 50, 50)},                                  # fruit
    ]


def gt_info(shapes):
    if isinstance(shapes, tuple) and shapes and shapes[0] == "masks":       # real SVG GT: ("masks", full_masks)
        full = shapes[1]
    else:
        full = [_shape_mask(s) for s in shapes]
    owner = -np.ones((S, S), int)
    for i, m in enumerate(full): owner[m] = i
    vis_frac = [float((owner == i).sum() / max(full[i].sum(), 1)) for i in range(len(full))]
    return full, vis_frac


# ----------------------------------------------------------------- predicted-SVG -> element masks
def _render(svg: str, size=S) -> np.ndarray:
    import cairosvg
    from PIL import Image
    return np.array(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_width=size, output_height=size, background_color="white"))).convert("RGB"))


def element_masks(svg: str) -> List[np.ndarray]:
    """Render every drawable element alone (document order = z order) and return its alpha mask."""
    import cairosvg
    from PIL import Image
    root = etree.fromstring(svg.encode())
    ns = "{http://www.w3.org/2000/svg}"
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(ns, "") in ("rect", "circle", "ellipse", "polygon", "path", "svg") and not len(e) and e is not root]
    out = []
    for e in leaves:
        r = etree.Element(ns + "svg", nsmap={None: "http://www.w3.org/2000/svg"}); r.set("viewBox", f"0 0 {S} {S}"); r.set("width", str(S)); r.set("height", str(S))
        for d in root.iter():                                   # BUGFIX: keep <defs> so url(#gradient) fills resolve
            if isinstance(d.tag, str) and d.tag.replace(ns, "") in ("defs", "style"):
                r.append(etree.fromstring(etree.tostring(d)))
        r.append(e.__copy__() if hasattr(e, "__copy__") else etree.fromstring(etree.tostring(e)))
        png = cairosvg.svg2png(bytestring=etree.tostring(r), output_width=S, output_height=S)
        out.append(np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 127)
    return out


# ----------------------------------------------------------------- baseline: trace visible regions only
def visible_trace_svg(rgb: np.ndarray, bg_rect: bool = False) -> str:
    from src.semantic.segmenter import classical_segments
    segs = classical_segments(rgb)
    parts = []
    for s in sorted(segs, key=lambda s: -s.area):                      # big first, as tracers do
        if bg_rect and s.is_background:                                # FAIR baseline: give the tracer the same full-canvas background rect
            parts.insert(0, f'<rect x="0" y="0" width="{S}" height="{S}" fill="#%02x%02x%02x"/>' % s.color); continue   # drawn FIRST
        cs, _ = cv2.findContours(s.mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        d = " ".join("M" + " L".join(f"{x} {y}" for x, y in cv2.approxPolyDP(c, 1.0, True)[:, 0, :]) + " Z" for c in cs if len(c) >= 3)
        parts.append(f'<path d="{d}" fill-rule="evenodd" fill="#%02x%02x%02x"/>' % s.color)
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">' + "".join(parts) + "</svg>"


# ----------------------------------------------------------------- metrics
def evaluate(svg: str, rgb: np.ndarray, shapes) -> Dict[str, float]:
    full, vis_frac = gt_info(shapes)
    pred = element_masks(svg)
    render = _render(svg)
    res = {"recon_l1": float(np.abs(render.astype(float) - rgb.astype(float)).mean() / 255),
           "recon_ssim": float(structural_similarity(render, rgb, channel_axis=2)), "n_elements": len(pred)}
    G, P = len(full), len(pred)
    iou = np.zeros((G, max(P, 1)))
    for i in range(G):
        for j in range(P):
            u = (full[i] | pred[j]).sum(); iou[i, j] = (full[i] & pred[j]).sum() / u if u else 0
    r, c = linear_sum_assignment(-iou) if P else ([], [])
    match = {int(i): int(j) for i, j in zip(r, c)}
    best = np.array([iou[i, match[i]] if i in match else 0.0 for i in range(G)])
    vf = np.array(vis_frac)
    rec = vf >= 0.25                      # recoverable: enough of the shape is visible to be evidence (hidden shapes are excluded)
    occl = rec & (vf < 0.9)
    res.update(full_iou_all=float(best[rec].mean()) if rec.any() else float("nan"),
               full_iou_occluded=float(best[occl].mean()) if occl.any() else float("nan"),
               recovered_at_0_9=float((best[rec] >= 0.9).mean()) if rec.any() else float("nan"),
               fragmentation=P / max(int((vf >= 0.05).sum()), 1), n_occluded=int(occl.sum()))
    # recoverable-only matching: GT shapes the metric never scores (visible < 25%, e.g. a fully hidden duplicate of a
    # visible shape) must not compete for a predicted element in the assignment -> no tie-break artefacts.
    ri = np.flatnonzero(rec)
    if ri.size and P:
        r2, c2 = linear_sum_assignment(-iou[ri])
        b2 = np.zeros(G); b2[ri[r2]] = iou[ri[r2], c2]
        res.update(full_iou_all_rm=float(b2[rec].mean()), full_iou_occluded_rm=float(b2[occl].mean()) if occl.any() else float("nan"))
    else:
        res.update(full_iou_all_rm=float("nan"), full_iou_occluded_rm=float("nan"))
    for lo, hi, nm in ((0.25, 0.5, "iou_vis25_50"), (0.5, 0.9, "iou_vis50_90"), (0.9, 1.01, "iou_vis90_100")):
        sel = (vf >= lo) & (vf < hi); res[nm] = float(best[sel].mean()) if sel.any() else float("nan")
    ok = tot = 0
    for a in range(G):
        for b in range(a + 1, G):
            if (full[a] & full[b]).sum() > 20 and a in match and b in match and best[a] > .5 and best[b] > .5:
                tot += 1; ok += int(match[b] > match[a])            # b is above a in GT; must come later in doc
    res["z_acc"] = ok / tot if tot else float("nan")
    return res


def reveal_eval(svg: str, shapes) -> Dict[str, float]:
    """EDIT test: delete one occluding layer and re-render. What appears must equal the GT scene WITHOUT that shape.
    Error is measured only on the pixels the deleted shape used to cover. Lower = better. Missing match => nothing removed (worst case)."""
    full, vis_frac = gt_info(shapes)
    pred = element_masks(svg)
    root = etree.fromstring(svg.encode()); ns = "{http://www.w3.org/2000/svg}"
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(ns, "") in ("rect", "circle", "ellipse", "polygon", "path", "svg") and not len(e) and e is not root]
    G, P = len(full), len(pred)
    iou = np.zeros((G, max(P, 1)))
    for i in range(G):
        for j in range(P):
            u = (full[i] | pred[j]).sum(); iou[i, j] = (full[i] & pred[j]).sum() / u if u else 0
    r, c = linear_sum_assignment(-iou) if P else ([], [])
    match = {int(i): int(j) for i, j in zip(r, c) if iou[i, j] > 0.5}
    errs = []
    for k in range(G):
        covers = [i for i in range(k) if (full[i] & full[k]).sum() > 20 and vis_frac[i] >= 0.25]
        if not covers or vis_frac[k] < 0.25:
            continue
        region = np.zeros((S, S), bool)
        for i in covers: region |= (full[i] & full[k])
        gt_after = draw_scene([s for q, s in enumerate(shapes) if q != k])
        pr = etree.fromstring(svg.encode())
        pl = [e for e in pr.iter() if isinstance(e.tag, str) and e.tag.replace(ns, "") in ("rect", "circle", "ellipse", "polygon", "path", "svg") and not len(e) and e is not pr]
        if k in match:
            el = pl[match[k]]; el.getparent().remove(el)
        out = _render(etree.tostring(pr).decode())
        reg = region & ~np.zeros((S, S), bool)
        errs.append(float(np.abs(out[reg].astype(float) - gt_after[reg].astype(float)).mean() / 255) if reg.any() else np.nan)
    return {"reveal_l1": float(np.nanmean(errs)) if errs else float("nan"), "n_edits": len(errs)}
