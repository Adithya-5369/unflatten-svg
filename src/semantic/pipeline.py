"""
SemanticLayeredGenerator — segment -> label -> z-order -> amodal completion -> layered editable SVG.

Every emitted element carries data-source = primitive | path | neural, so the report can state exactly
how much of the result is generated vs traced (this fixes the "contour fallback did the work" weakness).
Optional neural_fn plugs StarVector in per segment: it is accepted only if it beats the primitive on
the VISIBLE region and also obeys the occlusion rule.
"""
from __future__ import annotations
import io, re
from typing import Callable, Dict, List, Optional, Sequence
import numpy as np
from PIL import Image
from .segmenter import Segment, classical_segments
from .amodal import complete_segment, merge_fragments, _visible_path
from .segmenter import infer_z_order
from .labeler import group_objects, segment_crop


def render_svg(svg: str, size: int = 256) -> np.ndarray:
    """render at `size` px wide; the height follows the viewBox aspect (non-square images used to come out square)"""
    import re
    import cairosvg
    hgt = size
    m = re.search(r'viewBox="\s*[-\d.]+[\s,]+[-\d.]+[\s,]+([\d.]+)[\s,]+([\d.]+)', svg[:400])
    if m and float(m.group(1)) > 0:
        hgt = max(1, int(round(size * float(m.group(2)) / float(m.group(1)))))
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=size, output_height=hgt, background_color="white")
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _hex(c): return "#%02x%02x%02x" % tuple(c)


def fit_fill(rgb: np.ndarray, mask: np.ndarray, gid: str, min_gain: float = 0.45, min_span: float = 14.0):
    """Flat colour, or a fitted linear gradient if it explains the colour variation clearly better.
    Returns (fill_attr, defs_xml_or_empty, kind). Planes c = a*x + b*y + c0 per channel; direction = dominant singular vector."""
    import cv2
    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    m = er if er.sum() >= 30 else mask
    ys, xs = np.nonzero(m)
    px = rgb[m].astype(np.float64)
    flat = np.median(px, 0)
    flat_err = np.abs(px - flat).mean()
    A = np.c_[xs, ys, np.ones_like(xs)].astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, px, rcond=None)                  # 3 x 3
    err = np.abs(A @ coef - px).mean()
    G = coef[:2, :].T                                              # (3 channels) x (dx, dy)
    _, sv, vt = np.linalg.svd(G, full_matrices=False)
    d = vt[0]
    t = (xs - xs.mean()) * d[0] + (ys - ys.mean()) * d[1]
    span = sv[0] * (t.max() - t.min())
    if flat_err > 1.5 and err < (1 - min_gain) * flat_err and span >= min_span:
        p0 = np.array([xs.mean() + t.min() * d[0], ys.mean() + t.min() * d[1]]); p1 = np.array([xs.mean() + t.max() * d[0], ys.mean() + t.max() * d[1]])
        c0 = np.clip(np.r_[p0, 1] @ coef, 0, 255).astype(int); c1 = np.clip(np.r_[p1, 1] @ coef, 0, 255).astype(int)
        defs = (f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}">'
                f'<stop offset="0" stop-color="{_hex(c0)}"/><stop offset="1" stop-color="{_hex(c1)}"/></linearGradient>')
        return f"url(#{gid})", defs, "gradient"
    return _hex(np.median(px, 0).astype(int)), "", "flat"


def _iou(a, b): 
    u = (a | b).sum(); return float((a & b).sum() / u) if u else 0.0


class SemanticLayeredGenerator:
    def __init__(self, segmenter: Callable = classical_segments, labeler=None, queries: Sequence[str] = (),
                 amodal: bool = True, merge: bool = True, gradients: bool = True, vis_iou_free: float = 0.985, contrast_budget: float = 0.0005, primitives: bool = True, thresh: float = 0.8, neural_fn: Optional[Callable] = None, neural_margin: float = 0.02,
                 progressive: bool = False, prog_tol: float = 3e-4, residual_thresh: float = 0.25, residual_min_px: int = 40, max_residual: int = 6):
        self.segmenter, self.labeler, self.queries = segmenter, labeler, list(queries)
        self.thresh, self.vis_iou_free = thresh, vis_iou_free
        self.contrast_budget, self.primitives = contrast_budget, primitives
        self.progressive, self.prog_tol = progressive, prog_tol
        self.residual_thresh, self.residual_min_px, self.max_residual = residual_thresh, residual_min_px, max_residual
        self.gradients, self.amodal, self.merge, self.neural_fn, self.neural_margin = gradients, amodal, merge, neural_fn, neural_margin

    def generate(self, rgb: np.ndarray) -> Dict:
        H, W = rgb.shape[:2]
        segs: List[Segment] = self.segmenter(rgb)
        if self.amodal and self.merge:
            segs = merge_fragments(segs); infer_z_order(segs)
        groups = group_objects(rgb, segs, self.labeler, self.queries, self.thresh) if (self.labeler and self.queries) else []
        gid = {m: k for k, g in enumerate(groups) for m in g["member_ids"]}
        by = {s.id: s for s in segs}
        painted = np.zeros((H, W), bool)                                  # visible pixels of everything drawn so far
        elems, defs, stats = [], [], {"primitive": 0, "path": 0, "neural": 0, "completed": 0, "residual": 0}
        trace = []
        for s in sorted(segs, key=lambda s: s.z):
            occ = np.zeros((H, W), bool)
            for o in s.occluders:
                occ |= by[o].mask
            fill, d_xml, fk = (fit_fill(rgb, s.mask, f"g{s.id}") if self.gradients else (_hex(s.color), "", "flat"))
            if d_xml: defs.append(d_xml)
            if s.is_background:
                svg_el, kind, src, full, done = f'<rect x="0" y="0" width="{W}" height="{H}" fill="{fill}"/>', "rect", "primitive", np.ones((H, W), bool), False
            else:
                c = complete_segment(s.mask, occ, allow_completion=self.amodal, vis_iou_free=self.vis_iou_free,
                                     rgb=rgb, contrast_budget=self.contrast_budget, use_primitives=self.primitives)
                svg_el, kind, full, done = c.svg.replace("{fill}", fill), c.kind, c.mask, c.completed
                src = "path" if c.kind in ("visible_path", "hull_polygon") else "primitive"
                # RENDER-CONSISTENCY GUARD: a completed shape may never overpaint pixels already drawn (wrong depth guess => damage)
                if c.kind != "visible_path" and (full & painted).sum() > 0.015 * s.area + 10:
                    p_, m_ = _visible_path(s.mask)
                    svg_el, kind, full, done, src = p_.replace("{fill}", fill), "visible_path", m_, False, "path"
                if self.progressive and c.kind != "visible_path":
                    # PROGRESSIVE STEP: compose the candidate onto the canvas drawn so far, render, and keep whichever
                    # candidate (fitted shape vs exact traced outline) leaves the smaller error inside this layer's visible region
                    p_, m_ = _visible_path(s.mask)
                    e_prim = self._layer_err(elems, defs, d_xml, svg_el, s, rgb)
                    e_path = self._layer_err(elems, defs, d_xml, p_.replace("{fill}", fill), s, rgb)
                    if e_prim > e_path + self.prog_tol:
                        svg_el, kind, full, done, src = p_.replace("{fill}", fill), "visible_path", m_, False, "path"
                if self.neural_fn is not None and src == "path":
                    cand = self._try_neural(rgb, s, full, occ, fill)
                    if cand is not None:
                        svg_el, src = cand
            painted |= s.mask
            stats[src] += 1; stats["completed"] += int(done)
            lab = (s.label or kind)
            elems.append({"id": s.id, "z": s.z, "label": s.label, "kind": kind, "source": src, "completed": done,
                          "group": gid.get(s.id), "svg": svg_el.replace("/>", f' data-source="{src}"/>', 1) if svg_el.endswith("/>") else svg_el, "mask": full})
            if self.progressive:
                trace.append({"t": len(elems), "layer_id": s.id, "kind": kind, "source": src, "canvas_err": self._canvas_err(elems, defs, rgb)})
        if self.progressive:
            self._residual_pass(elems, defs, rgb, stats, trace)
        svg = self._assemble(elems, groups, W, H, defs)
        n = max(len(elems), 1)
        stats.update(n_gradients=sum('url(#' in e['svg'] for e in elems), n_elements=len(elems), primitive_share=stats["primitive"] / n, neural_share=stats["neural"] / n,
                     path_share=stats["path"] / n, n_groups=len(groups))
        stats["residual_share"] = stats["residual"] / n
        return {"svg": svg, "elements": elems, "groups": groups, "segments": segs, "stats": stats, "trace": trace}


    # ------------------------------------------------------------------ progressive (render-in-the-loop) helpers
    def _partial_svg(self, elems, defs, extra_def, extra_el, W, H):
        tmp = list(elems) + ([{"id": -1, "z": 10**6, "label": None, "kind": "tmp", "source": "tmp", "completed": False, "group": None, "svg": extra_el, "mask": None}] if extra_el else [])
        return self._assemble(tmp, [], W, H, list(defs) + ([extra_def] if extra_def else []))

    def _layer_err(self, elems, defs, extra_def, extra_el, seg, rgb):
        H, W = rgb.shape[:2]
        out = render_svg(self._partial_svg(elems, defs, extra_def, extra_el, W, H), W).astype(np.float32)
        return float(np.abs(out[seg.mask] - rgb[seg.mask].astype(np.float32)).sum() / (255.0 * 3 * H * W))

    def _canvas_err(self, elems, defs, rgb):
        H, W = rgb.shape[:2]
        out = render_svg(self._assemble(elems, [], W, H, defs), W).astype(np.float32)
        return float(np.abs(out - rgb.astype(np.float32)).mean() / 255.0)

    def _residual_pass(self, elems, defs, rgb, stats, trace):
        """Feedback step: render, find large leftover error blobs (wrong depth guess, missed detail), cover them with exact traced
        patches on top. Kept only if the full-image error really drops; otherwise discarded."""
        import cv2
        H, W = rgb.shape[:2]
        base = self._canvas_err(elems, defs, rgb)
        out = render_svg(self._assemble(elems, [], W, H, defs), W).astype(np.float32)
        delta = np.abs(out - rgb.astype(np.float32)).mean(-1) / 255.0
        m = (delta > self.residual_thresh).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, cc = cv2.connectedComponents(m, connectivity=8)
        comps = sorted([(cc == i) for i in range(1, n)], key=lambda x: -x.sum())
        comps = [c for c in comps if c.sum() >= self.residual_min_px][: self.max_residual]
        if not comps:
            return
        added = []
        for i, c in enumerate(comps):
            col = tuple(int(v) for v in np.median(rgb[c], axis=0))
            p_, _ = _visible_path(c)
            el = p_.replace("{fill}", _hex(col)).replace("/>", ' data-source="residual"/>', 1)
            added.append({"id": -(i + 1), "z": 10**5 + i, "label": None, "kind": "visible_path", "source": "residual", "completed": False, "group": None, "svg": el, "mask": c})
        new_err = self._canvas_err(elems + added, defs, rgb)
        trace.append({"t": "residual", "n_patches": len(added), "canvas_err_before": base, "canvas_err_after": new_err})
        if new_err < 0.9 * base and base - new_err >= 5e-4:          # a patch must buy a real error drop, not clutter the layers
            elems.extend(added); stats["residual"] += len(added)

    def _try_neural(self, rgb, seg, full, occ, fill):
        """neural_fn(PIL crop) -> svg str. Wrapped as a nested <svg> placed at the crop's bbox."""
        x0, y0, x1, y1 = seg.bbox
        pad = 6
        x0, y0, x1, y1 = max(x0 - pad, 0), max(y0 - pad, 0), min(x1 + pad, rgb.shape[1]), min(y1 + pad, rgb.shape[0])
        crop = segment_crop(rgb, seg.mask, pad=pad)
        try:
            raw = self.neural_fn(crop)
        except Exception:
            return None
        if not raw:
            return None
        body = re.sub(r"^<svg[^>]*>|</svg>\s*$", "", raw.strip(), flags=re.S)
        vb = re.search(r'viewBox="([^"]+)"', raw)
        nested = (f'<svg x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" viewBox="{vb.group(1) if vb else f"0 0 {crop.width} {crop.height}"}" '
                  f'preserveAspectRatio="none" data-source="neural">{body}</svg>')
        try:
            m = (render_svg(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {rgb.shape[1]} {rgb.shape[0]}" width="{rgb.shape[1]}" height="{rgb.shape[0]}">{nested}</svg>', rgb.shape[0]) < 250).any(-1)
        except Exception:
            return None
        occ_d = occ
        prim_iou = _iou(full, seg.mask)
        neu_iou = _iou(m & ~occ_d, seg.mask)
        excess = (m & ~seg.mask & ~occ_d).sum() / max(m.sum(), 1)
        if neu_iou >= prim_iou + self.neural_margin and excess <= 0.05:
            return nested, "neural"
        return None

    @staticmethod
    def _assemble(elems, groups, W, H, defs=()) -> str:
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
        if defs:
            out.append("  <defs>" + "".join(defs) + "</defs>")
        done_groups = set()
        pos = {}
        for k, e in enumerate(elems):
            if e["group"] is not None:
                pos.setdefault(e["group"], []).append(k)
        contiguous = {g: (max(v) - min(v) + 1 == len(v)) for g, v in pos.items()}   # never break z-order for grouping
        for k, e in enumerate(elems):
            g = e["group"]
            if g is not None and not contiguous[g]:
                out.append(f'  <g id="layer_{e["z"] + 1}" data-kind="{e["kind"]}" data-object="{groups[g]["query"]}" data-completed="{str(e["completed"]).lower()}">{e["svg"]}</g>')
                continue
            if g is not None:
                if g in done_groups:
                    continue
                done_groups.add(g)
                members = [x for x in elems if x["group"] == g]
                out.append(f'  <g id="object_{groups[g]["query"].replace(" ", "_")}_{g + 1}" data-object="{groups[g]["query"]}" data-p="{groups[g]["p"]:.2f}">')
                out += [f'    <g id="layer_{x["z"] + 1}" data-kind="{x["kind"]}" data-completed="{str(x["completed"]).lower()}">{x["svg"]}</g>' for x in members]
                out.append("  </g>")
            else:
                out.append(f'  <g id="layer_{e["z"] + 1}" data-kind="{e["kind"]}" data-completed="{str(e["completed"]).lower()}">{e["svg"]}</g>')
        out.append("</svg>")
        return "\n".join(out)
