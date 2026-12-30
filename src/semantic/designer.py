"""
Designer layering for detailed rasters (colour logos, illustrations, seals): exact detail and designer-style groups.

The progressive primitive generator is built for flat icons with few shapes. Detailed art needs a different approach:
the picture is first made exact, then organised the way a designer would organise it.

  1. palette        colours by k-means in Lab; k grows until the palette error is invisible (mean dE < tol on
                    non-edge pixels). Anti-aliasing specks are absorbed into the neighbouring region.
  2. whole shapes   every connected region of one colour is traced at full resolution as a whole shape: its holes
                    are filled and whatever sits in them is drawn on top (shapes are stacked by filled area). The
                    result is pixel-exact, and every shape can be moved or recoloured without leaving a hole behind.
  3. grouping       rings (ink that circles the centre), text runs (chains of glyph-sized pieces of one colour),
                    illustrations (dense clusters of small regions), repeated look-alikes, and finally the
                    designer-grouping model learned from the <g> structure of real SVG files (grouping_weights.json).
                    Groups are made contiguous in drawing order only where that cannot change the picture.

Two-tone line art is handed to LineArtLayering (rings, text band, emblem parts).

Main entry points: is_detailed (routing test), palette_labels (adaptive palette label map) and
DesignerLayering.generate (raster to layered SVG).
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.color import lab2rgb, rgb2lab

from .lineart import LineArtLayering, _fill_holes, _hex, _hu, _ring_band


def is_detailed(rgb: np.ndarray, min_regions: int = 25) -> bool:
    """Return True for detailed art: many separate colour regions after a coarse 8-colour quantisation."""
    lab = rgb2lab(rgb).astype(np.float32)
    small = cv2.resize(lab, (min(256, rgb.shape[1]), min(256, rgb.shape[0])), interpolation=cv2.INTER_AREA)
    samples = small.reshape(-1, 3)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, labels, _ = cv2.kmeans(samples, 8, None, crit, 1, cv2.KMEANS_PP_CENTERS)
    label_map = labels.reshape(small.shape[:2])
    n = 0
    for c in range(8):
        _, _, stats, _ = cv2.connectedComponentsWithStats((c == label_map).astype(np.uint8), connectivity=8)
        n += int((stats[1:, 4] >= 6).sum())
    return n >= min_regions


def _absorb_halos(lbl, lab, cen, K, max_frac=0.02, between=6.0, near=10.0):
    """Absorb thin bands of an in-between colour along edges (blur, upscaling, JPEG ringing) into their neighbours.

    Such bands are not shapes. Each pixel of a band goes to the neighbouring region whose colour it is closest to,
    so the edge lands in the middle of the band. A band is absorbed only if it has no body (a 3x3 erosion removes
    more than 80% of it) and its colour lies between two of its neighbours' colours, or next to one of them. A real
    thin stroke has its own colour and stays.

    Args:
        lbl: label map, modified in place.
        lab: the image in Lab, shape (H, W, 3).
        cen: palette centres in Lab, one per label.
        K: 3x3 structuring element.
        max_frac: bands larger than this share of the image are left alone.
        between: max Lab distance from the segment joining two neighbour colours.
        near: max Lab distance to one neighbour colour.
    """
    H, W = lbl.shape
    max_area = max(30, int(max_frac * H * W))
    for c in range(len(cen)):
        n, comp, stats, _ = cv2.connectedComponentsWithStats((lbl == c).astype(np.uint8), connectivity=8)
        for q in range(1, n):
            x, y, w, h, area = stats[q]
            if area > max_area:
                continue
            y0, y1, x0, x1 = max(y - 1, 0), min(y + h + 1, H), max(x - 1, 0), min(x + w + 1, W)
            sub = lbl[y0:y1, x0:x1]
            frag = comp[y0:y1, x0:x1] == q
            if cv2.erode(frag.astype(np.uint8), K).sum() > 0.2 * area:
                continue
            ring = cv2.dilate(frag.astype(np.uint8), K).astype(bool) & ~frag
            neighbours = np.array([k for k in np.unique(sub[ring]) if k != c])
            if not len(neighbours):
                continue
            color = lab[y0:y1, x0:x1][frag].mean(0)
            absorb = min(np.linalg.norm(color - cen[k]) for k in neighbours) < near
            if not absorb and len(neighbours) > 1:
                for i in range(len(neighbours)):
                    for j in range(i + 1, len(neighbours)):
                        start, end = cen[neighbours[i]], cen[neighbours[j]]
                        v = end - start
                        t = np.clip((color - start) @ v / max(float(v @ v), 1e-9), 0, 1)
                        if np.linalg.norm(color - (start + t * v)) < between:
                            absorb = True
                            break
                    if absorb:
                        break
            if not absorb:
                continue
            px = lab[y0:y1, x0:x1][frag]
            dist = np.stack([np.linalg.norm(px - cen[k], axis=1) for k in neighbours], 1)
            sub[frag] = neighbours[np.argmin(dist, 1)]


def palette_labels(rgb, tol=2.5, kmax=24, min_piece=6, tail=None, halo=False):
    """Label every pixel with an adaptive palette.

    The palette size k grows from 2 to `kmax` until the colour error on flat (non-edge) pixels is small: mean below
    `tol`, 99.7th percentile below 4 * tol, and (if `tail` is set) at most a `tail` share of pixels above 2 * tol.
    The tail test catches a whole region that is one shade off (e.g. a light face merged into a darker rim at
    dE 9), which passes the mean and percentile tests. Components smaller than `min_piece` pixels are merged into
    their neighbour. With `halo`, thin in-between colour bands along edges are absorbed too (see _absorb_halos).

    Returns:
        (labels, palette_rgb): an (H, W) label map and the palette as float RGB (0-255), one row per label.
    """
    cv2.setRNGSeed(0)  # deterministic k-means (reproducible results)
    H, W = rgb.shape[:2]
    lab = rgb2lab(rgb).astype(np.float32).reshape(-1, 3)
    laplacian = cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)
    flat = (np.abs(laplacian) < 8).reshape(-1)  # palette error is judged away from edges
    sample = lab[:: max(1, len(lab) // 60000)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    cen = None
    for k in range(2, kmax + 1):
        _, _, cen = cv2.kmeans(sample, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        dist = np.min(np.stack([np.linalg.norm(lab[flat] - c, axis=1) for c in cen], 1), 1)
        # the percentile test makes small details get their own colour too
        if dist.mean() < tol and np.percentile(dist, 99.7) < 4 * tol and (not tail or np.mean(dist > 2 * tol) < tail):
            break
    lbl = np.argmin(np.stack([np.linalg.norm(lab - c, axis=1) for c in cen], 1), 1).reshape(H, W)
    # absorb anti-aliasing specks into the neighbour they touch most
    K = np.ones((3, 3), np.uint8)
    for _ in range(3):
        changed = False
        for c in range(len(cen)):
            n, comp, stats, _ = cv2.connectedComponentsWithStats((lbl == c).astype(np.uint8), connectivity=8)
            for q in np.nonzero(stats[1:, 4] < min_piece)[0] + 1:
                x, y, w, h, _ = stats[q]
                y0, y1, x0, x1 = max(y - 1, 0), min(y + h + 1, H), max(x - 1, 0), min(x + w + 1, W)
                frag = comp[y0:y1, x0:x1] == q
                ring = cv2.dilate(frag.astype(np.uint8), K).astype(bool) & ~frag
                if ring.any():
                    lbl[y0:y1, x0:x1][frag] = np.bincount(lbl[y0:y1, x0:x1][ring]).argmax()
                    changed = True
        if not changed:
            break
    if halo:
        _absorb_halos(lbl, lab.reshape(H, W, 3), cen, K)
    pal = np.clip(lab2rgb(cen.reshape(1, -1, 3).astype(np.float64)).reshape(-1, 3) * 255, 0, 255)
    # exact region colour = median of its pixels (palette centres also average over anti-aliasing)
    for c in range(len(cen)):
        core = cv2.erode((lbl == c).astype(np.uint8), K).astype(bool)
        if core.sum() > 20:
            pal[c] = np.median(rgb[core], 0)
    return lbl, pal


def _box_gap(box_a, box_b):
    """Euclidean gap between two (x, y, w, h) boxes; 0 if they touch or overlap."""
    xa, ya, wa, ha = box_a
    xb, yb, wb, hb = box_b
    gap_x = max(0, max(xa, xb) - min(xa + wa, xb + wb))
    gap_y = max(0, max(ya, yb) - min(ya + ha, yb + hb))
    return np.hypot(gap_x, gap_y)


class DesignerLayering:
    """Convert detailed art into exact whole shapes organised into designer-style groups.

    Subclasses customise grouping through the hooks _first_groups, _extra_groups and _after_grouping, and can turn
    off the learned grouping step with the `use_learned` class attribute.

    Args:
        namer: optional object with `name(rgb, mask) -> (label, probability)` (e.g. grouping.ClipNamer) used to
            name groups.
        tol, kmax, min_piece: palette settings, see palette_labels.
        group_model: grouping model dict; defaults to the bundled weights.
        group_thresh: clustering threshold for the learned grouping; None uses the model's own.
        gradients: merge adjacent regions that form one smooth colour ramp into a gradient shape.
        grad_rms: max RMS colour error of a gradient fit.
    """

    use_learned = True

    def __init__(
        self,
        namer=None,
        tol=2.5,
        kmax=24,
        min_piece=6,
        group_model=None,
        group_thresh=None,
        gradients=True,
        grad_rms=7.0,
    ):
        self.namer = namer
        self.tol = tol
        self.kmax = kmax
        self.min_piece = min_piece
        self.gradients = gradients
        self.grad_rms = grad_rms
        self.ill_min = 15  # regions in a dense cluster that make an illustration
        self.group_model = group_model
        self.group_thresh = group_thresh

    # ---------------------------------------------------------------- naming (optional CLIP)
    def _name(self, rgb, mask, fallback):
        """Name the object under `mask` with the namer, or return `fallback` if unsure or generic."""
        if self.namer is None:
            return fallback
        try:
            label, p = self.namer.name(rgb, mask)
            if p >= 0.35 and label not in ("shape", "icon", "circle", "button", "pattern"):
                return label
            return fallback
        except Exception:
            return fallback

    def generate(self, rgb: np.ndarray) -> dict:
        """Convert an RGB image to a layered SVG.

        Returns a dict with "svg", "elements" (one per group and per ungrouped shape), "segments", "stats" and
        "trace".
        """
        from .lineart import detect_lineart

        tones = detect_lineart(rgb)
        if tones is not None:
            return LineArtLayering(namer=self.namer).generate(rgb, tones)
        H, W = rgb.shape[:2]
        lbl, pal = palette_labels(rgb, self.tol, self.kmax, self.min_piece)
        # background colour: the one owning most of the canvas border
        border = np.r_[lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]
        bgc = int(np.bincount(border, minlength=len(pal)).argmax())

        # regions --------------------------------------------------------------------------------
        regs = []
        for c in range(len(pal)):
            # background colour 4-connected (dual of 8-connected strokes): the inside of a thin outline stays inside
            n, comp, stats, _ = cv2.connectedComponentsWithStats(
                (lbl == c).astype(np.uint8), connectivity=4 if c == bgc else 8
            )
            for q in range(1, n):
                x, y, w, h, area = stats[q]
                if area < self.min_piece:
                    continue
                mask = comp == q
                if c == bgc and (x == 0 or y == 0 or x + w == W or y + h == H):
                    continue  # the canvas background itself
                regs.append({"color": c, "mask": mask, "box": (x, y, w, h), "area": int(area)})
        if self.gradients:
            regs = self._merge_gradients(regs, rgb, pal)
        for r in regs:
            r["full"] = _fill_holes(r["mask"])  # the whole shape (holes are drawn by shapes on top)
            r["farea"] = int(r["full"].sum())
        regs.sort(key=lambda r: -r["farea"])  # big whole shapes behind, what sits in them on top
        # seam-free: each shape extends 1px under the shapes drawn after it
        later = np.zeros((H, W), bool)
        K = np.ones((3, 3), np.uint8)
        for r in reversed(regs):
            r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K).astype(bool) & later)
            later |= r["full"]

        return self._emit(regs, rgb, pal, bgc)

    def _extra_groups(self, regs, rgb, free, shape):
        """Hook: groups made after the repeated look-alikes, before the learned grouping."""
        return []

    def _first_groups(self, regs, rgb, free, shape):
        """Hook: groups made before all built-in grouping steps."""
        return []

    def _after_grouping(self, regs, groups):
        """Hook: called with the final groups before the SVG is written."""
        pass

    def _emit(self, regs, rgb, pal, bgc, mode="designer"):
        """Group the regions, order them and write the SVG.

        `regs` must be in a render-valid drawing order (back to front). Each region has mask (visible pixels),
        full (whole shape), farea, box, color and draw (the mask actually painted).
        """
        from .progressive import smooth_path_d

        H, W = rgb.shape[:2]
        groups = self._group(regs, rgb, (H, W))
        self._after_grouping(regs, groups)
        # SVG ------------------------------------------------------------------------------------
        order = list(range(len(regs)))
        from .grouping import arrange_group

        masks = [r["draw"] for r in regs]
        made = []
        owner = {k: g["id"] for g in groups for k in g["members"]}
        by_id = {g["id"]: g for g in groups}

        def bbox(members):
            b = np.array([regs[k]["box"] for k in members])
            return b[:, 0].min(), b[:, 1].min(), (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()

        merged_away = set()
        for g in sorted(groups, key=lambda g: -len(g["members"])):
            if g["id"] in merged_away:
                continue
            members = list(g["members"])
            new = None
            for _ in range(6):
                new, blockers = arrange_group(order, members, masks)
                if new is not None:
                    break
                biggest = max(regs[k]["farea"] for k in members)
                add = set()
                for k in blockers:
                    other = owner.get(k)
                    if other is None:
                        # a free shape that can go neither below nor above the group is painted on it (letter hole,
                        # detail on an object): it joins the group if it is not larger than the group's largest member
                        if regs[k]["farea"] <= biggest:
                            add.add(k)
                    elif other != g["id"] and other not in merged_away and by_id[other] not in made:
                        # another pending group interlocked with this one: merge if it lies inside this group's box
                        # or both are plain objects from the learned grouping
                        g2 = by_id[other]
                        X0, Y0, X1, Y1 = bbox(members)
                        x0, y0, x1, y1 = bbox(g2["members"])
                        inside = x0 >= X0 - 2 and y0 >= Y0 - 2 and x1 <= X1 + 2 and y1 <= Y1 + 2
                        if inside or (g.get("kind") == "object" and g2.get("kind") == "object"):
                            add |= set(g2["members"])
                            merged_away.add(other)
                if not add:
                    break
                members = sorted(set(members) | add)
            if new is not None:
                g["members"] = members
                for k in members:
                    owner[k] = g["id"]
                order = new
                made.append(g)
        group_of = {}
        for g in made:
            for k in g["members"]:
                group_of[k] = g
        body, els, open_g, defs = [], [], None, []
        for pos, k in enumerate(order):
            r = regs[k]
            d = smooth_path_d(r["draw"])
            if not d:
                continue
            g = group_of.get(k)
            if g is not open_g:
                if open_g is not None:
                    body.append("    </g>")
                if g is not None:
                    body.append(f'    <g id="{g["id"]}" data-role="object" data-object="{g["label"]}">')
                open_g = g
            indent = "      " if g is not None else "    "
            amodal = ' data-amodal="1"' if r.get("completed") else ""
            body.append(f'{indent}<path id="shape_{pos + 1}"{amodal} d="{d}" fill="{self._fill(r, pal, defs)}"/>')
        if open_g is not None:
            body.append("    </g>")
        bg = (
            f'  <g id="background" data-role="stage">'
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(pal[bgc])}"/></g>'
        )
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        defs_block = ["  <defs>" + "".join(defs) + "</defs>"] if defs else []
        svg = "\n".join([head, *defs_block, bg, '  <g id="artwork" data-role="stage">', *body, "  </g>", "</svg>"])
        # elements for the demo / benchmark: one per group, one per ungrouped shape
        for g in made:
            union = np.zeros((H, W), bool)
            for k in g["members"]:
                union |= regs[k]["draw"]
            paths = "".join(
                f'<path d="{smooth_path_d(regs[k]["draw"])}" fill="{self._fill(regs[k], pal, defs)}"/>'
                for k in sorted(g["members"], key=order.index)
            )
            els.append(
                {
                    "svg": paths,
                    "kind": g["label"],
                    "name": g["id"],
                    "source": mode,
                    "completed": any(regs[k].get("completed") for k in g["members"]),
                    "mask": union,
                    "vis": union,
                    "fill": "#000",
                    "background": False,
                    "group": None,
                }
            )
        dropped = [g["id"] for g in groups if g not in made and g["id"] not in merged_away]
        stats = {
            "mode": mode,
            "dropped_groups": dropped,
            "palette": len(pal),
            "n_shapes": len(regs),
            "n_groups": len(made),
            "grouped_shapes": int(sum(len(g["members"]) for g in made)),
            "groups": {g["id"]: {"label": g["label"], "shapes": len(g["members"])} for g in made},
        }
        trace = [{"t": 0, "svg": svg}]
        return {"svg": svg, "elements": els, "segments": [], "stats": stats, "trace": trace}

    # ---------------------------------------------------------------- gradients
    @staticmethod
    def _fit_grad(rgb, mask):
        """Fit a linear colour ramp to a region by least squares.

        Returns (rms, (p0, p1, c0, c1)) with the ramp's end points and end colours, or (1e9, None) if the region has
        no usable direction or is less than 2 px long along it.
        """
        ys, xs = np.nonzero(mask)
        if len(xs) > 6000:
            sel = np.random.default_rng(0).choice(len(xs), 6000, replace=False)
            ys, xs = ys[sel], xs[sel]
        colors = rgb[ys, xs].astype(np.float64)
        plane = np.stack([np.ones_like(xs), xs, ys], 1).astype(np.float64)
        coef, *_ = np.linalg.lstsq(plane, colors, rcond=None)
        grad = coef[1:].T  # per-channel gradient (3x2)
        direction = grad[np.argmax(np.linalg.norm(grad, axis=1))]  # of the channel that changes most
        if np.linalg.norm(direction) < 1e-6:
            return 1e9, None
        direction = direction / np.linalg.norm(direction)
        t = xs * direction[0] + ys * direction[1]
        t0, t1 = float(t.min()), float(t.max())
        if t1 - t0 < 2:
            return 1e9, None
        ramp = np.stack([np.ones_like(t), t], 1).astype(np.float64)
        ramp_coef, *_ = np.linalg.lstsq(ramp, colors, rcond=None)
        rms = float(np.sqrt(((ramp @ ramp_coef - colors) ** 2).mean()))
        c0 = np.clip(ramp_coef[0] + ramp_coef[1] * t0, 0, 255)
        c1 = np.clip(ramp_coef[0] + ramp_coef[1] * t1, 0, 255)
        normal = np.array([-direction[1], direction[0]])
        offset = float(xs.mean() * normal[0] + ys.mean() * normal[1])
        p0 = (direction[0] * t0 + offset * normal[0], direction[1] * t0 + offset * normal[1])
        p1 = (direction[0] * t1 + offset * normal[0], direction[1] * t1 + offset * normal[1])
        return rms, (p0, p1, c0, c1)

    def _merge_gradients(self, regs, rgb, pal):
        """Merge adjacent regions whose colours form one smooth ramp into one shape with a linear gradient.

        Greedy, closest colours first; a merge is kept only if one ramp explains the union within grad_rms and, with
        `ramp_test`, only if the ramp explains it better than one flat colour per region does. Two flat halves of an
        icon (light and dark side) have a hard step between them: they are two shapes, not a gradient.
        """
        H, W = rgb.shape[:2]
        if len(regs) < 2 or len(regs) > 1500:
            return regs
        region_of = -np.ones((H, W), int)
        for i, r in enumerate(regs):
            region_of[r["mask"]] = i
        pairs = set()
        for left, right in ((region_of[:, :-1], region_of[:, 1:]), (region_of[:-1], region_of[1:])):
            m = (left >= 0) & (right >= 0) & (left != right)
            for a, b in zip(left[m].tolist(), right[m].tolist()):
                pairs.add((min(a, b), max(a, b)))
        lab = rgb2lab(np.clip(pal / 255.0, 0, 1).reshape(1, -1, 3)).reshape(-1, 3)
        alive = {i: {"mask": r["mask"], "colors": {r["color"]}} for i, r in enumerate(regs)}
        parent = list(range(len(regs)))
        ramp_test = getattr(self, "ramp_test", False)

        def flat_error(i):
            """(interior mask, squared error of one flat colour on it) of region i; anti-aliased edges left out."""
            mask = regs[i]["mask"]
            core = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            core = core if core.sum() >= 12 else mask
            colors = rgb[core].astype(np.float64)
            return core, float(((colors - np.median(colors, 0)) ** 2).sum())

        if ramp_test:
            for i in alive:
                alive[i]["core"], alive[i]["sse"] = flat_error(i)

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        candidates = sorted(pairs, key=lambda p: np.linalg.norm(lab[regs[p[0]]["color"]] - lab[regs[p[1]]["color"]]))
        for a, b in candidates:
            root_a, root_b = find(a), find(b)
            if root_a == root_b:
                continue
            colors_a, colors_b = alive[root_a]["colors"], alive[root_b]["colors"]
            if min(np.linalg.norm(lab[x] - lab[y]) for x in colors_a for y in colors_b) > 18:
                continue
            union = alive[root_a]["mask"] | alive[root_b]["mask"]
            rms, ramp = self._fit_grad(rgb, union)
            if ramp is None or rms > self.grad_rms:
                continue
            extra = {}
            if ramp_test:
                core = alive[root_a]["core"] | alive[root_b]["core"]
                sse = alive[root_a]["sse"] + alive[root_b]["sse"]
                if np.sqrt(sse / (3 * core.sum())) <= self._fit_grad(rgb, core)[0]:
                    continue
                extra = {"core": core, "sse": sse}
            parent[root_b] = root_a
            alive[root_a] = {"mask": union, "colors": colors_a | colors_b, "grad": ramp, **extra}
            del alive[root_b]
        out = []
        for i, a in alive.items():
            r = dict(regs[i])
            r["mask"] = a["mask"]
            ys, xs = np.nonzero(a["mask"])
            r["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
            r["area"] = int(a["mask"].sum())
            if "grad" in a:
                r["grad"] = a["grad"]
            out.append(r)
        return out

    def _fill(self, r, pal, defs):
        """Fill value for region `r`: a hex colour, or a url() to a linear gradient appended to `defs` once."""
        if "grad" not in r:
            return _hex(pal[r["color"]])
        if "grad_id" not in r:
            r["grad_id"] = f"grad{len(defs) + 1}"
            (x1, y1), (x2, y2), c0, c1 = r["grad"]
            defs.append(
                f'<linearGradient id="{r["grad_id"]}" gradientUnits="userSpaceOnUse" '
                f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}">'
                f'<stop offset="0" stop-color="{_hex(c0)}"/><stop offset="1" stop-color="{_hex(c1)}"/></linearGradient>'
            )
        return f"url(#{r['grad_id']})"

    # ---------------------------------------------------------------- grouping
    def _group(self, regs, rgb, shape):
        """Build the designer groups.

        Steps, each on the shapes not yet grouped: _first_groups, rings, text runs, illustrations, repeated
        look-alikes, _extra_groups, then the learned grouping model. Each group is a dict with "id", "label",
        "members" (indices into `regs`) and "kind".
        """
        H, W = shape
        n = len(regs)
        free = set(range(n))
        groups: list[dict] = self._first_groups(regs, rgb, free, shape)
        tiny = max(12, int(0.00005 * H * W))  # specks never form groups of their own
        centre = np.array([W / 2, H / 2])
        # 1) rings
        for k in range(n):
            if regs[k]["area"] > 0.002 * H * W and _ring_band(regs[k]["mask"], centre) is not None:
                groups.append(
                    {
                        "id": f"ring_{len([g for g in groups if g['label'] == 'ring']) + 1}",
                        "label": "ring",
                        "members": [k],
                        "kind": "ring",
                    }
                )
                free.discard(k)
        # 2) text runs: chains of glyph-sized pieces of one colour, similar height, close together
        glyph = [
            k
            for k in free
            if regs[k]["box"][3] <= 0.09 * H
            and regs[k]["farea"] < 0.01 * H * W
            and regs[k]["farea"] >= tiny
            and max(regs[k]["box"][2], regs[k]["box"][3]) / max(min(regs[k]["box"][2], regs[k]["box"][3]), 1) < 5
        ]  # the aspect limit excludes thin arcs and rules
        # a letter sits on ONE background (the region around it); posterised photo fragments border many regions
        region_of = -np.ones((H, W), np.int32)
        for k in range(n):
            region_of[regs[k]["mask"]] = k
        K5 = np.ones((5, 5), np.uint8)

        def on_one_ground(k):
            x, y, w, h = regs[k]["box"]
            y0, y1, x0, x1 = max(0, y - 3), min(H, y + h + 3), max(0, x - 3), min(W, x + w + 3)
            full = regs[k]["full"][y0:y1, x0:x1]
            ring = cv2.dilate(full.astype(np.uint8), K5).astype(bool) & ~full
            around = region_of[y0:y1, x0:x1][ring]
            around = around[around >= 0]
            return len(around) > 0 and np.bincount(around).max() >= 0.7 * len(around)

        glyph = [k for k in glyph if on_one_ground(k)]
        # Lab colour of each region (median of its visible pixels)
        region_lab = (
            rgb2lab(
                np.clip(np.array([np.median(rgb[regs[k]["mask"]], 0) for k in range(n)]) / 255.0, 0, 1).reshape(
                    1, -1, 3
                )
            ).reshape(-1, 3)
            if n
            else np.zeros((0, 3))
        )

        def same_col(a, b):
            return np.linalg.norm(region_lab[a] - region_lab[b]) < 22

        parent = {k: k for k in glyph}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        # first pass: tightly spaced letters - same colour, similar height, gap under 0.9 heights
        for i in range(len(glyph)):
            a = glyph[i]
            ha = regs[a]["box"][3]
            for j in range(i + 1, len(glyph)):
                b = glyph[j]
                hb = regs[b]["box"][3]
                if not same_col(a, b) or min(ha, hb) / max(ha, hb) < 0.45:
                    continue
                if _box_gap(regs[a]["box"], regs[b]["box"]) < 0.9 * max(ha, hb):
                    parent[find(a)] = find(b)
        # second pass: letter-spaced text (ring captions) - same colour and height, within 2.5 heights
        for i in range(len(glyph)):
            a = glyph[i]
            ha = regs[a]["box"][3]
            for j in range(i + 1, len(glyph)):
                b = glyph[j]
                if find(a) == find(b) or not same_col(a, b):
                    continue
                hb = regs[b]["box"][3]
                if min(ha, hb) / max(ha, hb) < 0.6:
                    continue
                if _box_gap(regs[a]["box"], regs[b]["box"]) < 2.5 * max(ha, hb):
                    parent[find(a)] = find(b)
        chains = {}
        for k in glyph:
            chains.setdefault(find(k), []).append(k)

        # words of one caption (e.g. two words on an arc) -> one text run: similar colour and height, gap < 4 heights
        def size(k):
            return max(regs[k]["box"][2], regs[k]["box"][3])

        runs = [m for m in chains.values() if len(m) >= 3]
        merged = True
        while merged:
            merged = False
            for i in range(len(runs)):
                for j in range(i + 1, len(runs)):
                    A, B = runs[i], runs[j]
                    ha, hb = np.median([regs[k]["box"][3] for k in A]), np.median([regs[k]["box"][3] for k in B])
                    if (
                        min(ha, hb) / max(ha, hb) < 0.7
                        or np.linalg.norm(np.median(region_lab[A], 0) - np.median(region_lab[B], 0)) > 15
                    ):
                        continue
                    gap = min(_box_gap(regs[a]["box"], regs[b]["box"]) for a in A for b in B)
                    if gap < 4 * max(ha, hb):
                        runs[i] = A + B
                        del runs[j]
                        merged = True
                        break
                if merged:
                    break
        chains = {m[0]: m for m in runs}
        for key, members in chains.items():
            median_size = np.median([size(k) for k in members])
            # a rule or arc caught in the run is not a letter
            chains[key] = [k for k in members if size(k) <= 2.5 * median_size]
        n_text = 0
        for members in chains.values():
            if len(members) >= 4:
                n_text += 1
                groups.append({"id": f"text_{n_text}", "label": "text", "members": sorted(members), "kind": "text"})
                free -= set(members)
        # 2b) illustrations: a dense cluster of many small regions (a photo-like or textured part) is ONE object
        small = [k for k in free if regs[k]["farea"] < 0.004 * H * W]
        if len(small) >= self.ill_min:
            canvas = np.zeros((H, W), np.int32)
            for k in small:
                canvas[regs[k]["mask"]] = k + 1
            blob = cv2.morphologyEx((canvas > 0).astype(np.uint8), cv2.MORPH_CLOSE, K5)
            n_blobs, blobs = cv2.connectedComponents(blob, connectivity=8)
            n_ill = 0
            for q in range(1, n_blobs):
                members = sorted(set(np.unique(canvas[(blobs == q) & (canvas > 0)]) - 1))
                members = [k for k in members if k in free]
                if len(members) >= self.ill_min:
                    n_ill += 1
                    union = np.any([regs[k]["mask"] for k in members], 0)
                    # pull in larger shapes lying inside the cluster's outline too
                    hull = _fill_holes(
                        cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(
                            bool
                        )
                    )
                    members += [
                        k for k in free if k not in members and (regs[k]["full"] & hull).sum() > 0.9 * regs[k]["farea"]
                    ]
                    label = self._name(rgb, union, "illustration")
                    groups.append(
                        {
                            "id": f"{label.replace(' ', '_')}_{n_ill}",
                            "label": label,
                            "members": sorted(set(members)),
                            "kind": "illustration",
                        }
                    )
                    free -= set(members)
        # 3) repeated look-alikes (same colour, same shape and size), not text
        free_sorted = sorted(free)
        hu = {k: _hu(regs[k]["full"]) for k in free_sorted}
        used = set()
        n_rep = 0
        for i in free_sorted:
            if i in used or regs[i]["farea"] < max(30, tiny):
                continue
            mates = [
                j
                for j in free_sorted
                if j != i
                and j not in used
                and regs[j]["color"] == regs[i]["color"]
                and min(regs[i]["farea"], regs[j]["farea"]) / max(regs[i]["farea"], regs[j]["farea"]) > 0.8
                and np.abs(hu[i] - hu[j]).sum() < 0.5
            ]
            if len(mates) >= 2:
                n_rep += 1
                members = [i] + mates
                used.update(members)
                groups.append(
                    {
                        "id": f"repeated_{n_rep}",
                        "label": self._name(rgb, np.any([regs[k]["mask"] for k in members], 0), "repeated"),
                        "members": members,
                        "kind": "repeated",
                    }
                )
        free -= used
        groups += self._extra_groups(regs, rgb, free, shape)
        # 4) learned designer grouping on what is left (the model trained on real SVG <g> structure)
        if not self.use_learned:
            return groups
        from .grouping import load_weights, predict_groups, shape_desc

        model = self.group_model or load_weights()
        rest = sorted(k for k in free if regs[k]["farea"] >= tiny)
        if model and len(rest) >= 2 and len(rest) <= 400:
            descs = []
            for z, k in enumerate(rest):
                color = tuple(int(v) for v in np.median(rgb[regs[k]["mask"]], 0))
                descs.append(shape_desc(regs[k]["full"], regs[k]["mask"], color, z, "visible_path"))
            for n_obj, g in enumerate(predict_groups(descs, model, self.group_thresh), 1):
                members = [rest[i] for i in g]
                union = np.any([regs[k]["mask"] for k in members], 0)
                label = self._name(rgb, union, "object")
                groups.append(
                    {"id": f"{label.replace(' ', '_')}_{n_obj}", "label": label, "members": members, "kind": "object"}
                )
        return groups
