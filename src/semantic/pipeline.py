"""
SemanticLayeredGenerator: segment -> label -> z-order -> amodal completion -> layered, editable SVG.

Every emitted element carries a data-source attribute (primitive, path, neural or residual), so a report can
state exactly how much of the result is a generated shape and how much is a traced outline.

An optional `neural_fn` callback can propose an SVG for a segment from a crop of it. Its proposal is accepted
only if it matches the segment's visible region clearly better than the fitted shape and does not paint over
the shapes in front of it.

The module also holds shared helpers used by other generators: render_svg (rasterise an SVG with cairo) and
fit_fill (flat colour or fitted linear gradient for a region).
"""

from __future__ import annotations

import io
import re
from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image

from .amodal import _visible_path, complete_segment, merge_fragments
from .labeler import group_objects, segment_crop
from .segmenter import Segment, classical_segments, infer_z_order


def render_svg(svg: str, size: int = 256) -> np.ndarray:
    """Render an SVG string to an RGB array `size` pixels wide on a white background.

    The height follows the aspect ratio of the viewBox, so non-square images keep their shape.
    """
    import cairosvg

    height = size
    viewbox = re.search(r'viewBox="\s*[-\d.]+[\s,]+[-\d.]+[\s,]+([\d.]+)[\s,]+([\d.]+)', svg[:400])
    if viewbox and float(viewbox.group(1)) > 0:
        height = max(1, int(round(size * float(viewbox.group(2)) / float(viewbox.group(1)))))
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=size, output_height=height, background_color="white")
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _hex(c):
    """Colour as "#rrggbb" from three integer channels."""
    return "#%02x%02x%02x" % tuple(c)  # noqa: UP031 - %x rejects non-integer channels, unlike a format spec


def fit_fill(rgb: np.ndarray, mask: np.ndarray, gid: str, min_gain: float = 0.45, min_span: float = 14.0):
    """Choose a flat colour, or a linear gradient if it explains the colour variation clearly better.

    Each channel is fitted with a plane c = a*x + b*y + c0; the gradient runs along the dominant singular vector
    of the fitted slopes. The gradient is used only if it cuts the mean error by at least `min_gain` and the
    colour changes by at least `min_span` along it.

    Returns (fill attribute value, gradient defs XML or "", kind), where kind is "gradient" or "flat".
    """
    import cv2

    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    inner = eroded if eroded.sum() >= 30 else mask  # ignore anti-aliased edge pixels when there is enough inside
    ys, xs = np.nonzero(inner)
    px = rgb[inner].astype(np.float64)
    flat = np.median(px, 0)
    flat_err = np.abs(px - flat).mean()
    A = np.c_[xs, ys, np.ones_like(xs)].astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, px, rcond=None)  # 3 x 3
    err = np.abs(A @ coef - px).mean()
    slopes = coef[:2, :].T  # (3 channels) x (dx, dy)
    _, sv, vt = np.linalg.svd(slopes, full_matrices=False)
    direction = vt[0]
    t = (xs - xs.mean()) * direction[0] + (ys - ys.mean()) * direction[1]
    span = sv[0] * (t.max() - t.min())
    if flat_err > 1.5 and err < (1 - min_gain) * flat_err and span >= min_span:
        p0 = np.array([xs.mean() + t.min() * direction[0], ys.mean() + t.min() * direction[1]])
        p1 = np.array([xs.mean() + t.max() * direction[0], ys.mean() + t.max() * direction[1]])
        c0 = np.clip(np.r_[p0, 1] @ coef, 0, 255).astype(int)
        c1 = np.clip(np.r_[p1, 1] @ coef, 0, 255).astype(int)
        defs = (
            f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{p0[0]:.1f}" y1="{p0[1]:.1f}" x2="{p1[0]:.1f}" y2="{p1[1]:.1f}">'
            f'<stop offset="0" stop-color="{_hex(c0)}"/><stop offset="1" stop-color="{_hex(c1)}"/></linearGradient>'
        )
        return f"url(#{gid})", defs, "gradient"
    return _hex(np.median(px, 0).astype(int)), "", "flat"


def _iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


class SemanticLayeredGenerator:
    """Turn an image into a layered SVG: one element per segment, drawn back to front.

    Args:
        segmenter: function rgb -> list of Segment.
        labeler, queries, thresh: optional semantic labelling; touching segments with the same label are
            wrapped in one object group (see labeler.group_objects).
        amodal, merge: complete the hidden parts of occluded segments, and merge fragments of one shape first.
        gradients: allow fitted linear gradients instead of flat fills.
        vis_iou_free, contrast_budget, primitives: passed to amodal.complete_segment.
        neural_fn, neural_margin: optional callback crop -> SVG string, accepted when its visible IoU beats the
            fitted shape by at least `neural_margin` (see _try_neural).
        progressive: render after every layer and keep the candidate (fitted shape or traced outline) with the
            smaller error; also run a final residual pass.
        prog_tol: how much lower the traced outline's error must be before it replaces the fitted shape.
        residual_thresh, residual_min_px, max_residual: settings of the residual pass (see _residual_pass).
    """

    def __init__(
        self,
        segmenter: Callable = classical_segments,
        labeler=None,
        queries: Sequence[str] = (),
        amodal: bool = True,
        merge: bool = True,
        gradients: bool = True,
        vis_iou_free: float = 0.985,
        contrast_budget: float = 0.0005,
        primitives: bool = True,
        thresh: float = 0.8,
        neural_fn: Callable | None = None,
        neural_margin: float = 0.02,
        progressive: bool = False,
        prog_tol: float = 3e-4,
        residual_thresh: float = 0.25,
        residual_min_px: int = 40,
        max_residual: int = 6,
    ):
        self.segmenter = segmenter
        self.labeler = labeler
        self.queries = list(queries)
        self.thresh = thresh
        self.vis_iou_free = vis_iou_free
        self.contrast_budget = contrast_budget
        self.primitives = primitives
        self.progressive = progressive
        self.prog_tol = prog_tol
        self.residual_thresh = residual_thresh
        self.residual_min_px = residual_min_px
        self.max_residual = max_residual
        self.gradients = gradients
        self.amodal = amodal
        self.merge = merge
        self.neural_fn = neural_fn
        self.neural_margin = neural_margin

    def generate(self, rgb: np.ndarray) -> dict:
        """Convert an RGB image.

        Returns a dict with "svg", "elements" (one dict per emitted element, back to front), "groups",
        "segments", "stats" (counts per data-source and shares) and "trace" (per-layer errors when progressive).
        """
        H, W = rgb.shape[:2]
        segs: list[Segment] = self.segmenter(rgb)
        if self.amodal and self.merge:
            segs = merge_fragments(segs)
            infer_z_order(segs)
        groups = (
            group_objects(rgb, segs, self.labeler, self.queries, self.thresh) if (self.labeler and self.queries) else []
        )
        group_of = {m: k for k, g in enumerate(groups) for m in g["member_ids"]}
        by_id = {s.id: s for s in segs}
        painted = np.zeros((H, W), bool)  # visible pixels of everything drawn so far
        elems, defs, stats = [], [], {"primitive": 0, "path": 0, "neural": 0, "completed": 0, "residual": 0}
        trace = []
        for s in sorted(segs, key=lambda s: s.z):
            occluders = np.zeros((H, W), bool)
            for o in s.occluders:
                occluders |= by_id[o].mask
            fill, grad_xml, _ = fit_fill(rgb, s.mask, f"g{s.id}") if self.gradients else (_hex(s.color), "", "flat")
            if grad_xml:
                defs.append(grad_xml)
            if s.is_background:
                svg_el = f'<rect x="0" y="0" width="{W}" height="{H}" fill="{fill}"/>'
                kind = "rect"
                src = "primitive"
                full = np.ones((H, W), bool)
                done = False
            else:
                c = complete_segment(
                    s.mask,
                    occluders,
                    allow_completion=self.amodal,
                    vis_iou_free=self.vis_iou_free,
                    rgb=rgb,
                    contrast_budget=self.contrast_budget,
                    use_primitives=self.primitives,
                )
                svg_el, kind, full, done = c.svg.replace("{fill}", fill), c.kind, c.mask, c.completed
                src = "path" if c.kind in ("visible_path", "hull_polygon") else "primitive"
                # Render-consistency guard: a completed shape may never paint over pixels already drawn
                # (a wrong depth guess would damage them), so it falls back to the visible outline.
                if c.kind != "visible_path" and (full & painted).sum() > 0.015 * s.area + 10:
                    path_xml, path_mask = _visible_path(s.mask)
                    svg_el, kind, full, done, src = (
                        path_xml.replace("{fill}", fill),
                        "visible_path",
                        path_mask,
                        False,
                        "path",
                    )
                if self.progressive and c.kind != "visible_path":
                    # Progressive step: compose each candidate (fitted shape or exact traced outline) onto the canvas
                    # drawn so far, render, and keep the one with the smaller error inside this segment.
                    path_xml, path_mask = _visible_path(s.mask)
                    e_prim = self._layer_err(elems, defs, grad_xml, svg_el, s, rgb)
                    e_path = self._layer_err(elems, defs, grad_xml, path_xml.replace("{fill}", fill), s, rgb)
                    if e_prim > e_path + self.prog_tol:
                        svg_el, kind, full, done, src = (
                            path_xml.replace("{fill}", fill),
                            "visible_path",
                            path_mask,
                            False,
                            "path",
                        )
                if self.neural_fn is not None and src == "path":
                    cand = self._try_neural(rgb, s, full, occluders, fill)
                    if cand is not None:
                        svg_el, src = cand
            painted |= s.mask
            stats[src] += 1
            stats["completed"] += int(done)
            elems.append(
                {
                    "id": s.id,
                    "z": s.z,
                    "label": s.label,
                    "kind": kind,
                    "source": src,
                    "completed": done,
                    "group": group_of.get(s.id),
                    "svg": svg_el.replace("/>", f' data-source="{src}"/>', 1) if svg_el.endswith("/>") else svg_el,
                    "mask": full,
                }
            )
            if self.progressive:
                trace.append(
                    {
                        "t": len(elems),
                        "layer_id": s.id,
                        "kind": kind,
                        "source": src,
                        "canvas_err": self._canvas_err(elems, defs, rgb),
                    }
                )
        if self.progressive:
            self._residual_pass(elems, defs, rgb, stats, trace)
        svg = self._assemble(elems, groups, W, H, defs)
        n = max(len(elems), 1)
        stats.update(
            n_gradients=sum("url(#" in e["svg"] for e in elems),
            n_elements=len(elems),
            primitive_share=stats["primitive"] / n,
            neural_share=stats["neural"] / n,
            path_share=stats["path"] / n,
            n_groups=len(groups),
        )
        stats["residual_share"] = stats["residual"] / n
        return {"svg": svg, "elements": elems, "groups": groups, "segments": segs, "stats": stats, "trace": trace}

    # ------------------------------------------------------------------ progressive (render-in-the-loop) helpers
    def _partial_svg(self, elems, defs, extra_def, extra_el, W, H):
        """The SVG of the elements drawn so far plus one candidate element (and its gradient def) on top."""
        tmp = list(elems) + (
            [
                {
                    "id": -1,
                    "z": 10**6,
                    "label": None,
                    "kind": "tmp",
                    "source": "tmp",
                    "completed": False,
                    "group": None,
                    "svg": extra_el,
                    "mask": None,
                }
            ]
            if extra_el
            else []
        )
        return self._assemble(tmp, [], W, H, list(defs) + ([extra_def] if extra_def else []))

    def _layer_err(self, elems, defs, extra_def, extra_el, seg, rgb):
        """Error of the canvas with a candidate on top, summed inside the segment and normalised by image size."""
        H, W = rgb.shape[:2]
        out = render_svg(self._partial_svg(elems, defs, extra_def, extra_el, W, H), W).astype(np.float32)
        return float(np.abs(out[seg.mask] - rgb[seg.mask].astype(np.float32)).sum() / (255.0 * 3 * H * W))

    def _canvas_err(self, elems, defs, rgb):
        """Mean absolute error (0..1) of the rendered canvas against the target over the whole image."""
        H, W = rgb.shape[:2]
        out = render_svg(self._assemble(elems, [], W, H, defs), W).astype(np.float32)
        return float(np.abs(out - rgb.astype(np.float32)).mean() / 255.0)

    def _residual_pass(self, elems, defs, rgb, stats, trace):
        """Cover large leftover error blobs with exact traced patches on top.

        Renders the canvas, finds blobs where the error is above `residual_thresh` (a wrong depth guess or a
        missed detail) and adds up to `max_residual` patches. They are kept only if the full-image error really
        drops; otherwise they are discarded.
        """
        import cv2

        H, W = rgb.shape[:2]
        base = self._canvas_err(elems, defs, rgb)
        out = render_svg(self._assemble(elems, [], W, H, defs), W).astype(np.float32)
        delta = np.abs(out - rgb.astype(np.float32)).mean(-1) / 255.0
        bad = (delta > self.residual_thresh).astype(np.uint8)
        bad = cv2.morphologyEx(bad, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        n, labels = cv2.connectedComponents(bad, connectivity=8)
        comps = sorted([(labels == i) for i in range(1, n)], key=lambda x: -x.sum())
        comps = [c for c in comps if c.sum() >= self.residual_min_px][: self.max_residual]
        if not comps:
            return
        added = []
        for i, comp in enumerate(comps):
            col = tuple(int(v) for v in np.median(rgb[comp], axis=0))
            path_xml, _ = _visible_path(comp)
            el = path_xml.replace("{fill}", _hex(col)).replace("/>", ' data-source="residual"/>', 1)
            added.append(
                {
                    "id": -(i + 1),
                    "z": 10**5 + i,
                    "label": None,
                    "kind": "visible_path",
                    "source": "residual",
                    "completed": False,
                    "group": None,
                    "svg": el,
                    "mask": comp,
                }
            )
        new_err = self._canvas_err(elems + added, defs, rgb)
        trace.append({"t": "residual", "n_patches": len(added), "canvas_err_before": base, "canvas_err_after": new_err})
        # the patches must buy a real error drop, not clutter the layers
        if new_err < 0.9 * base and base - new_err >= 5e-4:
            elems.extend(added)
            stats["residual"] += len(added)

    def _try_neural(self, rgb, seg, full, occ, fill):
        """Ask `neural_fn` for an SVG of the segment and accept it only if it clearly beats the fitted shape.

        `neural_fn(PIL crop)` returns an SVG string. Its body is wrapped in a nested <svg> placed at the crop's
        bounding box. Returns (nested svg, "neural") if its visible IoU is at least `neural_margin` higher than
        the current shape's and at most 5% of what it paints falls outside the segment and its occluders;
        otherwise None.
        """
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
        viewbox = re.search(r'viewBox="([^"]+)"', raw)
        viewbox_value = viewbox.group(1) if viewbox else f"0 0 {crop.width} {crop.height}"
        nested = (
            f'<svg x="{x0}" y="{y0}" width="{x1 - x0}" height="{y1 - y0}" viewBox="{viewbox_value}" '
            f'preserveAspectRatio="none" data-source="neural">{body}</svg>'
        )
        img_h, img_w = rgb.shape[0], rgb.shape[1]
        try:
            painted = (
                render_svg(
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {img_w} {img_h}" '
                    f'width="{img_w}" height="{img_h}">{nested}</svg>',
                    img_h,
                )
                < 250
            ).any(-1)
        except Exception:
            return None
        prim_iou = _iou(full, seg.mask)
        neu_iou = _iou(painted & ~occ, seg.mask)
        excess = (painted & ~seg.mask & ~occ).sum() / max(painted.sum(), 1)
        if neu_iou >= prim_iou + self.neural_margin and excess <= 0.05:
            return nested, "neural"
        return None

    @staticmethod
    def _assemble(elems, groups, W, H, defs=()) -> str:
        """Build the SVG document from the elements in drawing order.

        Members of a labelled group are wrapped in one object <g> only when they are contiguous in drawing order;
        otherwise each keeps its own layer <g>, so grouping never changes the z-order.
        """
        out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
        if defs:
            out.append("  <defs>" + "".join(defs) + "</defs>")
        done_groups = set()
        pos = {}
        for k, e in enumerate(elems):
            if e["group"] is not None:
                pos.setdefault(e["group"], []).append(k)
        contiguous = {g: (max(v) - min(v) + 1 == len(v)) for g, v in pos.items()}
        for e in elems:
            g = e["group"]
            completed = str(e["completed"]).lower()
            if g is not None and not contiguous[g]:
                out.append(
                    f'  <g id="layer_{e["z"] + 1}" data-kind="{e["kind"]}" data-object="{groups[g]["query"]}" '
                    f'data-completed="{completed}">{e["svg"]}</g>'
                )
                continue
            if g is not None:
                if g in done_groups:
                    continue
                done_groups.add(g)
                members = [x for x in elems if x["group"] == g]
                query = groups[g]["query"]
                out.append(
                    f'  <g id="object_{query.replace(" ", "_")}_{g + 1}" data-object="{query}" '
                    f'data-p="{groups[g]["p"]:.2f}">'
                )
                out += [
                    f'    <g id="layer_{x["z"] + 1}" data-kind="{x["kind"]}" '
                    f'data-completed="{str(x["completed"]).lower()}">{x["svg"]}</g>'
                    for x in members
                ]
                out.append("  </g>")
            else:
                out.append(
                    f'  <g id="layer_{e["z"] + 1}" data-kind="{e["kind"]}" data-completed="{completed}">{e["svg"]}</g>'
                )
        out.append("</svg>")
        return "\n".join(out)
