"""
Semantic flat vectorisation: turn a raster into the kind of vector file a designer would have drawn.

The work happens in three steps:

  1. Flat regions. Shading, highlights and texture are ignored. An exact over-segmentation of the picture is merged
     region by region in Lab colour space, closest neighbours first, until neighbours differ by more than
     `merge_de`. Smooth colour ramps become one shape with a linear gradient, and specks are absorbed.
  2. Amodal shapes. Every shape is completed underneath the shapes in front of it, re-imagined from what is visible:
       - pieces of one shape split by an occluder are joined (a pillar seen above and below a number);
       - shapes are completed geometrically: ellipse, elliptic ring (a "0" whose bottom is behind a statue),
         rotated rectangle, mirror image, convex hull.
     A completion may only add pixels that are hidden by shapes in front of it, so the rendered picture does not
     change. The drawing order is then derived from these occlusion relations, which are kept free of cycles.
  3. Groups. Shapes are grouped as in DesignerLayering (rings, text runs, illustrations, repeated elements, learned
     grouping), plus figures and large lettering found from the flat regions.

Main entry points:
  flat_regions(rgb)                        label map of flat regions.
  FlatSemanticLayering(...).generate(rgb)  the full layered SVG and its statistics.
"""

from __future__ import annotations

import heapq

import cv2
import numpy as np
from skimage.color import rgb2lab

from .designer import DesignerLayering, palette_labels
from .lineart import _fill_holes, _hex


# ---------------------------------------------------------------------------------------------------- segmentation
def _adjacency(L, step=None):
    """Find which labels touch each other in a label map.

    Args:
        L: (H, W) integer label map.
        step: optional pair (horizontal, vertical) of colour steps between neighbouring pixels, shaped (H, W - 1)
            and (H - 1, W).

    Returns:
        (pairs, length, step_sum, soft_count): the unique touching label pairs (smaller label first) as an (m, 2)
        array and the boundary length of each pair in pixels. When `step` is given, also the summed step along each
        boundary and the number of its pixels whose step is at most 3 (a soft boundary); otherwise both are None.
    """
    pairs, steps = [], []
    for k, (a, b) in enumerate(((L[:, :-1], L[:, 1:]), (L[:-1], L[1:]))):
        differ = a != b
        x, y = a[differ], b[differ]
        pairs.append(np.stack([np.minimum(x, y), np.maximum(x, y)], 1))
        if step is not None:
            steps.append(step[k][differ])
    all_pairs = np.concatenate(pairs)
    unique, inverse, counts = np.unique(all_pairs, axis=0, return_inverse=True, return_counts=True)
    if step is None:
        return unique, counts, None, None
    step_values = np.concatenate(steps)
    step_sum = np.bincount(inverse.ravel(), step_values, len(unique))
    soft_count = np.bincount(inverse.ravel(), (step_values <= 3.0).astype(float), len(unique))
    return unique, counts, step_sum, soft_count


def flat_regions(
    rgb,
    merge_de=20.0,
    min_area=None,
    smooth=True,
    edge_step=5.0,
    free_de=8.0,
    small_frac=0.0015,
    ramp_soft=0.7,
    ramp_de=45.0,
):
    """Segment a picture into flat regions, with shading merged into the surface it lies on.

    Args:
        rgb: (H, W, 3) uint8 picture.
        merge_de: neighbouring regions stop merging once the cheapest merge costs more than this (Lab distance).
        min_area: regions smaller than this are first merged into their most similar neighbour as specks
            (default: 0.003% of the picture, at least 16 px).
        smooth: apply an edge-preserving bilateral filter before segmenting.
        edge_step: a boundary whose mean colour step is at most this counts as soft (shading, not an object edge).
        free_de: colours closer than this merge across any boundary.
        small_frac: regions smaller than this fraction of the picture (folds, highlights, texture flecks) merge
            across any boundary.
        ramp_soft: share of soft pixels that makes a long boundary part of a colour ramp.
        ramp_de: largest colour difference that may still merge across a colour ramp.

    Returns:
        (H, W) integer label map with labels 0..n-1.
    """
    H, W = rgb.shape[:2]
    min_area = min_area or max(16, int(0.00003 * H * W))
    src = cv2.bilateralFilter(rgb, 7, 30, 5) if smooth else rgb
    palette_lbl, _ = palette_labels(src, tol=2.5, kmax=24, min_piece=3)
    # The initial regions are the connected components of each palette colour.
    regions = -np.ones((H, W), np.int64)
    n = 0
    for colour in np.unique(palette_lbl):
        count, cc = cv2.connectedComponents((palette_lbl == colour).astype(np.uint8), connectivity=8)
        inside = cc > 0
        regions[inside] = cc[inside] - 1 + n
        n += count - 1
    lab = rgb2lab(src).reshape(-1, 3)
    region_ids = regions.reshape(-1)
    area = np.bincount(region_ids, minlength=n).astype(np.float64)
    lab_sum = np.stack([np.bincount(region_ids, lab[:, i], minlength=n) for i in range(3)], 1)
    # Crispness of every boundary: the colour step across 3 px. A shading ramp changes slowly, an object edge jumps.
    lab_unsmoothed = rgb2lab(rgb)
    step_x = np.zeros((H, W - 1))
    step_y = np.zeros((H - 1, W))
    padded = np.pad(lab_unsmoothed, ((1, 1), (1, 1), (0, 0)), mode="edge")
    step_x[:] = np.linalg.norm(padded[1:-1, 3:] - padded[1:-1, :-3], axis=2)[:, : W - 1] / 2
    step_y[:] = np.linalg.norm(padded[3:, 1:-1] - padded[:-3, 1:-1], axis=2)[: H - 1] / 2
    pairs, lengths, step_sums, soft_counts = _adjacency(regions, (step_x, step_y))
    # For every region: neighbour -> [boundary length, summed step, soft boundary pixels].
    neighbours = [{} for _ in range(n)]
    for (a, b), length, step_sum, soft in zip(
        pairs.tolist(), lengths.tolist(), step_sums.tolist(), soft_counts.tolist()
    ):
        neighbours[a][b] = [length, step_sum, soft]
        neighbours[b][a] = [length, step_sum, soft]
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def colour_distance(a, b):
        return float(np.linalg.norm(lab_sum[a] / area[a] - lab_sum[b] / area[b]))

    def merge(a, b):
        """Merge region b into region a."""
        parent[b] = a
        area[a] += area[b]
        lab_sum[a] += lab_sum[b]
        for other, (length, step_sum, soft) in neighbours[b].items():
            if other == a:
                continue
            old = neighbours[a].get(other, [0, 0.0, 0.0])
            combined = [old[0] + length, old[1] + step_sum, old[2] + soft]
            neighbours[a][other] = combined
            neighbours[other][a] = list(combined)
            neighbours[other].pop(b, None)
        neighbours[a].pop(b, None)
        neighbours[b] = {}

    # 1) Specks first, each into its most similar neighbour.
    for a in np.argsort(area):
        a = find(int(a))
        if area[a] >= min_area or not neighbours[a]:
            continue
        b = min(neighbours[a], key=lambda x: colour_distance(a, x))
        merge(b, a)

    # 2) Closest neighbours first, with mean colours updated as regions grow: shading and texture merge, real edges
    #    stay.
    def cost(a, b):
        d = colour_distance(a, b)
        length, step_sum, soft = neighbours[a][b]
        crisp = step_sum / max(length, 1)
        small = min(area[a], area[b]) < small_frac * H * W  # folds, highlights, texture flecks
        # A long, mostly soft boundary: one surface under a colour ramp.
        if soft >= ramp_soft * length and length >= 40 and d <= ramp_de:
            return min(d, merge_de)
        # Similar colours merge freely; moderately different ones only across a soft (shading) boundary.
        return d if (d <= free_de or crisp <= edge_step or small) else d + 1000.0

    heap = [(cost(a, b), a, b) for a in range(n) if parent[a] == a for b in neighbours[a] if a < b]
    heapq.heapify(heap)
    while heap:
        d, a, b = heapq.heappop(heap)
        if parent[a] != a or parent[b] != b or b not in neighbours[a]:
            continue
        current = cost(a, b)
        if abs(current - d) > 1e-6:  # stale entry: the regions changed since it was pushed
            heapq.heappush(heap, (current, a, b))
            continue
        if current > merge_de:
            break
        if area[a] < area[b]:
            a, b = b, a
        merge(a, b)
        for x in neighbours[a]:
            heapq.heappush(heap, (cost(a, x), min(a, x), max(a, x)))
    roots = np.array([find(i) for i in range(n)])
    _, out = np.unique(roots, return_inverse=True)
    return out[regions]


class FlatSemanticLayering(DesignerLayering):
    """Layered SVG from flat regions, with amodal completion and occlusion-based drawing order.

    Args:
        namer: optional object that names shapes and groups.
        merge_de, free_de, small_frac, edge_step: segmentation settings passed to `flat_regions`.
        grad_rms: gradient fitting threshold, passed to DesignerLayering.
        complete: complete hidden parts of shapes and order them by occlusion; otherwise order by area.
        geom_first: prefer clean geometric primitives over mirror completion.
        target_ssim: when set, try the levels in `LEVELS` from coarsest to finest and keep the first whose render
            reaches this SSIM.
        translucency: detect see-through shapes and draw them once with an opacity.
        **kw: passed to DesignerLayering.
    """

    def __init__(
        self,
        namer=None,
        merge_de=20.0,
        grad_rms=9.0,
        complete=True,
        free_de=8.0,
        small_frac=0.0015,
        edge_step=5.0,
        geom_first=False,
        target_ssim=None,
        translucency=True,
        **kw,
    ):
        super().__init__(namer=namer, grad_rms=grad_rms, **kw)
        self.geom_first = bool(geom_first)
        self.seg_kw = dict(free_de=free_de, small_frac=small_frac, edge_step=edge_step)
        self.target_ssim = target_ssim
        self.translucency = translucency
        self.merge_de = merge_de
        self.complete = complete
        self.ill_min = 10**9  # flat art: figures come from the material rule (_first_groups), not dense clusters

    # ------------------------------------------------------------------------------------------ pipeline
    # Segmentation levels as (merge_de, free_de, small_frac), from the coarsest (most editable) to the finest.
    LEVELS = [(30.0, 10.0, 0.003), (20.0, 8.0, 0.0015), (14.0, 6.0, 0.0008), (10.0, 4.0, 0.0003), (6.0, 3.0, 0.0001)]

    def generate(self, rgb: np.ndarray) -> dict:
        """Build the layered SVG for a picture.

        Without `target_ssim` this runs the pipeline once. With it, the refinement is progressive and checks the
        render: the coarsest (most editable) level whose render reaches the target wins. If no level does, the exact
        DesignerLayering result is used when it scores better than the best level. The tried levels are reported in
        stats["refine"].
        """
        if self.target_ssim is None:
            return self._generate_once(rgb)
        from skimage.metrics import structural_similarity

        from .pipeline import render_svg

        W = rgb.shape[1]
        tried = []
        saved = (self.merge_de, dict(self.seg_kw))
        best = None
        try:
            for level, (merge_de, free_de, small_frac) in enumerate(self.LEVELS):
                self.merge_de = merge_de
                self.seg_kw.update(free_de=free_de, small_frac=small_frac)
                out = self._generate_once(rgb)
                if out["stats"].get("mode") != "flat":  # line art went to its own mode
                    return out
                render = render_svg(out["svg"], W)
                score = float(structural_similarity(render, rgb, channel_axis=2))
                tried.append(
                    {"level": level, "merge_de": merge_de, "ssim": round(score, 4), "shapes": out["stats"]["n_shapes"]}
                )
                if best is None or score > best[0]:
                    best = (score, out)
                if score >= self.target_ssim:
                    out["stats"]["refine"] = tried
                    return out
        finally:
            self.merge_de, self.seg_kw = saved
        exact = DesignerLayering(namer=self.namer).generate(rgb)  # exact fallback with its own grouping
        render = render_svg(exact["svg"], W)
        score = float(structural_similarity(render, rgb, channel_axis=2))
        tried.append({"level": "exact", "ssim": round(score, 4), "shapes": exact["stats"]["n_shapes"]})
        out = exact if score > best[0] else best[1]
        out["stats"]["refine"] = tried
        return out

    def _generate_once(self, rgb: np.ndarray) -> dict:
        """Run the pipeline once with the current settings; line art goes to LineArtLayering instead."""
        from .lineart import LineArtLayering, detect_lineart

        tones = detect_lineart(rgb)
        if tones is not None:
            return LineArtLayering(namer=self.namer).generate(rgb, tones)
        regs, pal, bg, stats_c = self._build(rgb)
        out = self._emit(regs, rgb, pal, bg, mode="flat")
        out["stats"]["amodal"] = stats_c
        return out

    def _build(self, rgb: np.ndarray):
        """Build the shapes: flat regions, gradients, translucency, amodal completion and occlusion order.

        Returns:
            (regs, pal, bg, stats): the shapes in drawing order (back to front), the median colour of every region,
            the index of the background region and the completion statistics.
        """
        H, W = rgb.shape[:2]
        labels = flat_regions(rgb, self.merge_de, **self.seg_kw)
        n = int(labels.max()) + 1
        # The background is the region owning most of the canvas border.
        border = np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]]
        bg = int(np.bincount(border, minlength=n).argmax())
        pal = np.zeros((n, 3))
        regs = []
        for c in range(n):
            mask = c == labels
            pal[c] = np.median(rgb[mask], 0)
            if c == bg:
                continue
            ys, xs = np.nonzero(mask)
            regs.append(
                {
                    "color": c,
                    "mask": mask,
                    "box": (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)),
                    "area": int(mask.sum()),
                }
            )
        if self.gradients:
            regs = self._merge_gradients(regs, rgb, pal)
        stats_c = {"joined": 0, "completed": 0, "kinds": {}}
        if self.translucency:
            regs = self._translucency(regs, rgb, stats_c)
        visible = -np.ones((H, W), np.int64)
        for i, r in enumerate(regs):
            visible[r["mask"]] = i
        areas = np.array([r["area"] for r in regs])
        for r in regs:
            r["full"] = self._fill_inlays(r["mask"], visible, areas)
            if "under" in r:  # continues under a see-through shape
                r["full"] = r["full"] | r.pop("under")
            r["farea"] = int(r["full"].sum())
            # Big surfaces under a colour ramp keep it as ONE gradient fill (light-dark-light needs several stops).
            if self.gradients and r["area"] >= 0.01 * H * W and "grad" not in r and "opacity" not in r:
                rms_flat, rms_grad, params = self._profile_grad(rgb, r["mask"])
                if params is not None and rms_flat - rms_grad > 3 and rms_grad < 0.7 * rms_flat:
                    r["mgrad"] = params
        regs = self._amodal(regs, pal, (H, W), stats_c) if self.complete else regs
        regs = self._order(regs)
        # Each shape is drawn 1 px wider where a later shape covers it, so no seam shows between neighbours.
        later = np.zeros((H, W), bool)
        kernel = np.ones((3, 3), np.uint8)
        for r in reversed(regs):
            r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), kernel).astype(bool) & later)
            later |= r["mask"]
        return regs, pal, bg, stats_c

    use_learned = False  # the learned model was trained on designer-file elements, not on flat regions

    def _first_groups(self, regs, rgb, free, shape):
        """Group figures, before text (the dark folds of a statue are glyph-sized).

        A figure is a set of at least three touching regions of one material: only their lightness differs
        (shading, folds), their hue and chroma are alike. Members are removed from `free`.
        """
        H, W = shape
        out = []
        candidates = [
            k for k in free if regs[k]["area"] >= max(12, int(0.00005 * H * W)) and regs[k]["area"] < 0.04 * H * W
        ]
        lab = {k: rgb2lab(np.median(rgb[regs[k]["mask"]], 0)[None, None] / 255.0)[0, 0] for k in candidates}
        owner = -np.ones((H, W), np.int32)
        for k in candidates:
            owner[regs[k]["mask"]] = k
        pairs, lengths, _, _ = _adjacency(owner)
        touch = {(int(a), int(b)): int(c) for (a, b), c in zip(pairs, lengths) if a >= 0 and b >= 0}
        perimeter = {
            k: max(
                1,
                int(
                    cv2.morphologyEx(
                        regs[k]["mask"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)
                    ).sum()
                ),
            )
            for k in candidates
        }
        parent = {k: k for k in candidates}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for (a, b), length in touch.items():
            same_material = np.hypot(*(lab[a][1:] - lab[b][1:])) < 6
            if same_material and (length >= 0.05 * min(perimeter[a], perimeter[b]) or length >= 15):
                parent[find(a)] = find(b)
        clusters = {}
        for k in candidates:
            clusters.setdefault(find(k), []).append(k)
        n_figures = 0
        for members in clusters.values():
            if len(members) >= 3:
                n_figures += 1
                union = np.any([regs[k]["mask"] for k in members], 0)
                name = self._name(rgb, union, "figure")
                out.append(
                    {
                        "id": f"{name.replace(' ', '_')}_{n_figures}",
                        "label": name,
                        "members": sorted(members),
                        "kind": "figure",
                    }
                )
                free -= set(members)
        return out

    def _extra_groups(self, regs, rgb, free, shape):
        """Group large lettering: same-colour glyphs of one height side by side (a number, a word in display type).

        Members are removed from `free`.
        """
        H, W = shape
        out = []
        candidates = [
            k for k in free if regs[k]["area"] >= max(12, int(0.00005 * H * W)) and regs[k]["area"] < 0.08 * H * W
        ]
        lab = {k: rgb2lab(np.median(rgb[regs[k]["mask"]], 0)[None, None] / 255.0)[0, 0] for k in candidates}
        big = [k for k in free if k in lab and regs[k]["box"][3] > 0.09 * H]
        used = set()
        n_words = 0
        for i in big:
            if i in used:
                continue
            run = [i]
            for j in big:
                if j == i or j in used or j in run:
                    continue
                xi, yi, wi, hi = regs[i]["box"]
                xj, yj, wj, hj = regs[j]["box"]
                if np.linalg.norm(lab[i] - lab[j]) > 10 or min(hi, hj) / max(hi, hj) < 0.8:
                    continue
                vertical_overlap = max(0, min(yi + hi, yj + hj) - max(yi, yj)) / min(hi, hj)
                gap = max(0, max(xi, xj) - min(xi + wi, xj + wj))
                if vertical_overlap > 0.7 and gap < 0.5 * max(hi, hj):
                    run.append(j)
            if len(run) >= 2:
                n_words += 1
                used |= set(run)
                out.append({"id": f"lettering_{n_words}", "label": "lettering", "members": sorted(run), "kind": "text"})
        free -= used
        return out

    def _after_grouping(self, regs, groups):
        """Drop hidden parts that only lie under members of the same group.

        A hidden part under another member of the SAME group (one fragment of a statue under another) never shows
        when the group is edited as a whole, so only completions under other objects are kept. Figures get no
        guessed geometry at all: their members keep just their filled visible shape.
        """
        H, W = regs[0]["mask"].shape if regs else (0, 0)
        kernel = np.ones((3, 3), np.uint8)
        changed = False
        for g in groups:
            if g.get("kind") == "figure":
                for k in g["members"]:
                    if regs[k].get("completed") and regs[k]["completed"] != "joined":
                        regs[k]["full"] = _fill_holes(regs[k]["mask"])
                        regs[k]["completed"] = None
                        changed = True
                continue
            if len(g["members"]) < 2:
                continue
            union = np.zeros((H, W), bool)
            for k in g["members"]:
                union |= regs[k]["mask"]
            for k in g["members"]:
                r = regs[k]
                if not r.get("completed") or r["completed"] == "joined":
                    continue
                hidden = r["full"] & ~_fill_holes(r["mask"])
                own = hidden & union & ~r["mask"]
                if own.sum() > 0.5 * hidden.sum():
                    r["full"] = r["full"] & ~own
                    if (r["full"] & ~_fill_holes(r["mask"])).sum() < 0.02 * r["mask"].sum():
                        r["completed"] = None
                    changed = True
        if changed:  # redo the 1 px seam extension
            later = np.zeros((H, W), bool)
            for r in reversed(regs):
                r["farea"] = int(r["full"].sum())
                r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), kernel).astype(bool) & later)
                later |= r["mask"]

    @staticmethod
    def _fill_inlays(mask, vis, areas):
        """Fill a shape's holes, except see-through gaps.

        A hole showing part of a shape that continues outside the hole (the "10" seen between a statue's arm and
        body) stays open. Inlays (letter counters, painted details) are filled, and drawn on top later.

        Args:
            mask: (H, W) bool visible pixels of the shape.
            vis: (H, W) index of the shape visible at each pixel, -1 for none.
            areas: visible area of every shape, indexed like `vis`.
        """
        full = _fill_holes(mask)
        holes = full & ~mask
        if not holes.any():
            return full
        n, cc = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
        for hole_id in range(1, n):
            hole = cc == hole_id
            seen = vis[hole]
            seen = seen[seen >= 0]
            if len(seen) == 0:
                continue
            ids, counts = np.unique(seen, return_counts=True)
            # Shapes that lie mostly outside this hole make it a window onto them.
            through = sum(c for i, c in zip(ids, counts) if c < 0.5 * areas[i])
            if through > 0.3 * hole.sum():
                full &= ~hole
        return full

    # ------------------------------------------------------------------------------------------ translucency
    def _translucency(self, regs, rgb, st):
        """Detect see-through shapes and fold their overlaps into them.

        A see-through shape A crossing a surface B leaves an overlap region O. With A at opacity a over G (what A
        covers elsewhere) and over B:

            c(A over G) - c(O) = (1 - a) * (c(G) - c(B))

        When the colours satisfy this, O is folded into A (drawn once, with fill-opacity a and its true colour) and
        G and B continue underneath A. The count of folded overlaps is added to st["translucent"].
        """
        H, W = rgb.shape[:2]
        n = len(regs)
        if n < 3:
            return regs
        vis = -np.ones((H, W), np.int64)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        pairs, lengths, _, _ = _adjacency(vis)
        neighbours = [{} for _ in range(n)]  # neighbour -> boundary length
        for (a, b), length in zip(pairs.tolist(), lengths.tolist()):
            if a >= 0 and b >= 0:
                neighbours[a][b] = length
                neighbours[b][a] = length
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        img = rgb.astype(np.float64)
        dilated = {}

        def near(a, b):
            """Median colour of a's pixels within 6 px of b, or None when there are too few of them."""
            if b not in dilated:
                dilated[b] = cv2.dilate(regs[b]["mask"].astype(np.uint8), kernel).astype(bool)
            m = regs[a]["mask"] & dilated[b]
            return np.median(img[m], 0) if m.sum() >= 15 else None

        min_area = max(40, int(0.0002 * H * W))
        fold = {}  # O -> (A, B, G, alpha, colour)
        for o in range(n):
            if regs[o]["area"] < min_area or len(neighbours[o]) < 2:
                continue
            best = None
            for A in neighbours[o]:
                for B in neighbours[o]:
                    if A == B or regs[A]["area"] < regs[o]["area"] * 0.3 or regs[B]["area"] < regs[o]["area"] * 0.3:
                        continue
                    # An overlap is a real part of both shapes and lies along both of them. Smooth ramps are not
                    # see-through shapes (their bands fit the colour model by coincidence).
                    if (
                        regs[o]["area"] < 0.04 * min(regs[A]["area"], regs[B]["area"])
                        or min(neighbours[o][A], neighbours[o][B]) < 0.15 * sum(neighbours[o].values())
                        or any(("grad" in regs[q] or "mgrad" in regs[q]) for q in (o, A, B))
                    ):
                        continue
                    common = [g for g in neighbours[A] if g in neighbours[B] and g not in (o, A, B)]
                    for G in common:
                        # The four colours of the model, each measured next to the boundary where it matters:
                        # A over G, the overlap O, B, and G.
                        cAv, cO, cB, cG = near(A, o), near(o, A), near(B, o), near(G, B)
                        if any(c is None for c in (cAv, cO, cB, cG)):
                            continue
                        lhs, rhs = cAv - cO, cG - cB
                        if np.linalg.norm(rhs) < 12:
                            continue
                        k = float(lhs @ rhs / (rhs @ rhs))  # k = 1 - alpha
                        residual = float(np.linalg.norm(lhs - k * rhs))
                        if not (0.1 <= k <= 0.6) or residual > 10:  # opacity >= 0.4: lower ones amplify colour noise
                            continue
                        alpha = 1 - k
                        cA = (cAv - k * cG) / alpha
                        if cA.min() < -15 or cA.max() > 270:  # the true colour must be a real colour
                            continue
                        cA = np.clip(cA, 0, 255)
                        lab_true = rgb2lab(cA[None, None] / 255.0)[0, 0]
                        lab_seen = rgb2lab(cAv[None, None] / 255.0)[0, 0]
                        if np.hypot(lab_true[1] - lab_seen[1], lab_true[2] - lab_seen[2]) > 25:
                            continue  # seen through, a colour keeps its hue
                        # The hue shift in the overlap must follow the surfaces underneath (a darker band of a
                        # gradient changes lightness, not hue towards B).
                        lab4 = rgb2lab(np.stack([cAv, cO, cG, cB])[None] / 255.0)[0]
                        shift_overlap, shift_under = lab4[0, 1:] - lab4[1, 1:], lab4[2, 1:] - lab4[3, 1:]
                        if np.linalg.norm(shift_overlap - k * shift_under) > max(
                            6.0, 0.35 * np.linalg.norm(k * shift_under)
                        ):
                            continue
                        if best is None or residual < best[0]:
                            best = (residual, A, B, G, alpha, cA)
            if best is not None:
                fold[o] = best[1:]
        if not fold:
            return regs
        # One opacity and colour per see-through shape: the median over its overlaps.
        per_shape = {}
        for A, _B, _G, a, c in fold.values():
            per_shape.setdefault(A, []).append((a, c))
        for A, overlaps in per_shape.items():
            if A in fold:  # an overlap cannot itself be see-through
                continue
            a = float(np.median([x[0] for x in overlaps]))
            c = np.median([x[1] for x in overlaps], 0)
            under = regs[A]["mask"].copy()
            regs[A]["opacity"] = round(a, 2)
            regs[A]["solid"] = c
            regs[A].pop("grad", None)
            regs[A].pop("mgrad", None)
            for o, (A2, B, G, _, _) in fold.items():
                if A2 != A or o in per_shape:
                    continue
                regs[A]["mask"] = regs[A]["mask"] | regs[o]["mask"]
                regs[B]["under"] = regs[B].get("under", np.zeros((H, W), bool)) | regs[o]["mask"]
                regs[G]["under"] = regs[G].get("under", np.zeros((H, W), bool)) | under
                regs[o]["dead"] = True
                st["translucent"] = st.get("translucent", 0) + 1
            ys, xs = np.nonzero(regs[A]["mask"])
            regs[A]["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
            regs[A]["area"] = int(regs[A]["mask"].sum())
        return [r for r in regs if not r.get("dead")]

    # ------------------------------------------------------------------------------------------ fills
    @staticmethod
    def _profile_grad(rgb, mask, knots=5):
        """Fit the colour of a region as a piecewise-linear function along the best of 12 directions.

        Returns:
            (rms_flat, rms, params): the RMS error of a flat fill (median colour), the RMS error of the best
            gradient, and that gradient as (p0, p1, stops) with stops [(offset, rgb)], or None when the region is
            too small in every direction.
        """
        ys, xs = np.nonzero(mask)
        if len(xs) > 8000:
            sel = np.random.default_rng(0).choice(len(xs), 8000, replace=False)
            ys, xs = ys[sel], xs[sel]
        colours = rgb[ys, xs].astype(np.float64)
        rms_flat = float(np.sqrt(((colours - np.median(colours, 0)) ** 2).mean()))
        best = (1e9, None)
        for angle in np.deg2rad(np.arange(0, 180, 15)):
            direction = np.array([np.cos(angle), np.sin(angle)])
            t = xs * direction[0] + ys * direction[1]
            t0, t1 = t.min(), t.max()
            if t1 - t0 < 4:
                continue
            u = (t - t0) / (t1 - t0)
            knot_pos = np.linspace(0, 1, knots)
            # Hat basis functions: a least-squares fit on them is linear interpolation between the knots.
            basis = np.clip(1 - np.abs(u[:, None] - knot_pos[None]) * (knots - 1), 0, 1)
            coef, *_ = np.linalg.lstsq(basis, colours, rcond=None)
            rms = float(np.sqrt(((basis @ coef - colours) ** 2).mean()))
            if rms < best[0]:
                cx, cy = xs.mean(), ys.mean()
                normal = np.array([-direction[1], direction[0]])
                offset = cx * normal[0] + cy * normal[1]
                p0 = direction * t0 + offset * normal
                p1 = direction * t1 + offset * normal
                stops = [(float(k), np.clip(c, 0, 255)) for k, c in zip(knot_pos, coef)]
                best = (rms, (tuple(p0), tuple(p1), stops))
        return rms_flat, best[0], best[1]

    def _fill(self, r, pal, defs):
        """SVG fill value for a shape: a solid see-through colour, a multi-stop gradient, or the parent's fill.

        For a see-through shape the returned value closes the fill attribute and appends a fill-opacity attribute.
        """
        if "solid" in r:
            return _hex(r["solid"]) + (f'" fill-opacity="{r["opacity"]:.2f}' if "opacity" in r else "")
        if "field" in r:
            if "grad_id" not in r:
                from .fields import field_def

                r["grad_id"] = f"grad{len(defs) + 1}"
                defs.append(field_def(r["field"], r["grad_id"], _hex))
            return f"url(#{r['grad_id']})"
        if "mgrad" not in r:
            return super()._fill(r, pal, defs)
        if "grad_id" not in r:
            r["grad_id"] = f"grad{len(defs) + 1}"
            (x1, y1), (x2, y2), stops = r["mgrad"]
            stop_tags = "".join(f'<stop offset="{o:.2f}" stop-color="{_hex(c)}"/>' for o, c in stops)
            defs.append(
                f'<linearGradient id="{r["grad_id"]}" gradientUnits="userSpaceOnUse" '
                f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}">{stop_tags}</linearGradient>'
            )
        return f"url(#{r['grad_id']})"

    # ------------------------------------------------------------------------------------------ amodal completion
    @staticmethod
    def _ell_inliers(P, e, tol):
        """Boolean mask of the points P (n, 2) lying within about `tol` px of the ellipse e = (cx, cy, A, B, angle)."""
        cx, cy, A, B, ang = e
        t = np.deg2rad(ang)
        c, s = np.cos(t), np.sin(t)
        x, y = P[:, 0] - cx, P[:, 1] - cy
        u, v = x * c + y * s, -x * s + y * c
        a, b = max(A / 2, 1e-3), max(B / 2, 1e-3)
        r = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        return np.abs(r - 1) * np.sqrt(a * b) < tol

    @classmethod
    def _ellipse_ransac(cls, pts, iters=300, tol=1.5, min_axis=6):
        """Fit an ellipse to contour points with RANSAC (fixed seed), then refine it on its inliers.

        Returns:
            (ellipse, inliers): the ellipse as (cx, cy, A, B, angle) in cv2.fitEllipse terms and the inlier mask of
            `pts`, or (None, None) when there are too few points or no valid fit.
        """
        rng = np.random.default_rng(0)
        if len(pts) < 20:
            return None, None
        P = pts.astype(np.float32)
        span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
        best, best_inliers = None, None
        for _ in range(iters):
            sample = P[rng.choice(len(P), 5, replace=False)]
            try:
                (cx, cy), (A, B), ang = cv2.fitEllipse(sample)
            except cv2.error:
                continue
            if not (np.isfinite([cx, cy, A, B]).all() and min_axis <= min(A, B) and max(A, B) < 3 * span + 10):
                continue
            inliers = cls._ell_inliers(P, (cx, cy, A, B, ang), tol)
            if best is None or inliers.sum() > best_inliers.sum():
                best, best_inliers = (cx, cy, A, B, ang), inliers
        if best is None:
            return None, None
        if best_inliers.sum() >= 5:  # refine on the inliers
            try:
                (cx, cy), (A, B), ang = cv2.fitEllipse(P[best_inliers])
                e = (cx, cy, A, B, ang)
                inliers = cls._ell_inliers(P, e, tol)
                if inliers.sum() >= best_inliers.sum():
                    best, best_inliers = e, inliers
            except cv2.error:
                pass
        return best, best_inliers

    @staticmethod
    def _ell_mask(e, shape):
        """Filled ellipse e = (cx, cy, A, B, angle) as a bool mask of the given (H, W) shape."""
        m = np.zeros(shape, np.uint8)
        cx, cy, A, B, ang = e
        cv2.ellipse(m, ((float(cx), float(cy)), (float(A), float(B)), float(ang)), 1, -1)
        return m.astype(bool)

    @staticmethod
    def _mirror(V, unknown, axis):
        """Complete a shape by mirroring it.

        Reflects the visible shape V about the axis position that agrees best with what is visible, and adds the
        reflected pixels that fall in `unknown` (hidden) territory.

        Args:
            V: (H, W) bool visible shape.
            unknown: (H, W) bool pixels hidden by shapes that may be in front.
            axis: "v" flips top and bottom (reflects y), "h" flips left and right (reflects x).

        Returns:
            The completed (H, W) bool mask, or None when no axis agrees well enough.
        """
        ys, xs = np.nonzero(V)
        H, W = V.shape
        known = ~unknown
        u, other = (ys, xs) if axis == "v" else (xs, ys)
        lim = H if axis == "v" else W
        best = None
        # A reflection maps u to axis_sum - u, where axis_sum is twice the axis position.
        for axis_sum in range(2 * u.min() + 2, 2 * u.max() - 1):
            mirrored = axis_sum - u
            ok = (mirrored >= 0) & (mirrored < lim)
            if ok.mean() < 0.9:
                continue
            yy, xx = (mirrored[ok], other[ok]) if axis == "v" else (other[ok], mirrored[ok])
            seen = known[yy, xx]
            if seen.sum() < 0.6 * len(yy):
                continue
            agree = V[yy, xx][seen].mean()
            new = (~V[yy, xx] & ~seen).sum()
            if best is None or (agree, new) > (best[0], best[1]):
                best = (agree, new, axis_sum)
        if best is None or best[0] < 0.95:
            return None
        mirrored = best[2] - u
        ok = (mirrored >= 0) & (mirrored < lim)
        P = V.copy()
        yy, xx = (mirrored[ok], other[ok]) if axis == "v" else (other[ok], mirrored[ok])
        P[yy, xx] |= unknown[yy, xx]
        return cv2.morphologyEx(P.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & (
            P | unknown
        )

    def _candidates(self, V, unknown):
        """Re-imagined whole shapes for a visible part V, most specific first.

        Returns:
            A list of (kind, mask, max_add_fraction), where max_add_fraction caps how much the completion may add,
            as a fraction of the visible area.
        """
        H, W = V.shape
        contours, _ = cv2.findContours(V.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return []
        pts = np.concatenate([c.reshape(-1, 2) for c in contours])
        out = []
        if len(pts) < 20:
            return out
        e1, in1 = self._ellipse_ransac(pts)
        outer = None
        if e1 is not None and in1.mean() > 0.3:
            outer = self._ell_mask(e1, (H, W))
            # A second, smaller ellipse with about the same centre among the remaining points makes a ring.
            rest = pts[~in1]
            e2, in2 = self._ellipse_ransac(rest) if len(rest) >= 20 else (None, None)
            if (
                e2 is not None
                and in2.sum() > 0.25 * in1.sum()
                and np.hypot(e2[0] - e1[0], e2[1] - e1[1]) < 0.2 * max(e1[2], e1[3])
                and max(e2[2], e2[3]) < max(e1[2], e1[3])
            ):
                out.append(("elliptic_ring", outer & ~self._ell_mask(e2, (H, W)), 1.0))
        for ax in ("v", "h"):
            P = self._mirror(V, unknown, ax)
            if P is not None:
                out.append((f"mirror_{ax}", P, 0.6))
        if outer is not None:
            out.append(("ellipse", outer, 1.0))
        rect = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.int32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [rect], 1)
        out.append(("rectangle", m.astype(bool), 1.0))
        # Bridge: close narrow hidden gaps with a disc about 40% of the shape's smaller side.
        _, _, w, h = cv2.boundingRect(pts)
        k = max(5, int(0.4 * min(w, h))) | 1
        closed = cv2.morphologyEx(
            V.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        ).astype(bool)
        out.append(("bridge", V | (closed & unknown), 0.5))
        hull = cv2.convexHull(pts)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [hull], 1)
        out.append(("convex", m.astype(bool), 0.35))
        if self.geom_first:  # clean primitives before symmetry
            rank = {
                "elliptic_ring": 0,
                "ellipse": 1,
                "rectangle": 2,
                "mirror_v": 3,
                "mirror_h": 3,
                "bridge": 4,
                "convex": 5,
            }
            out.sort(key=lambda t: rank[t[0]])
        return out

    def _amodal(self, regs, pal, shape, st):
        """Complete the hidden parts of shapes and build the occlusion graph.

        Joins pieces of one shape split by an occluder, then completes every sizeable shape geometrically. A
        completion may only cover pixels of shapes that can go in front of it, and must keep the occlusion graph
        free of cycles. The graph (a -> b: a is drawn before b) is stored in self._succ for `_order`, indexed by the
        position in the returned list. Counts go to st["joined"], st["completed"] and st["kinds"].

        Returns:
            The surviving shapes (joined pieces removed).
        """
        H, W = shape
        min_area = max(60, int(0.0004 * H * W))
        n = len(regs)
        vis = -np.ones((H, W), np.int32)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        lab_pal = rgb2lab(np.clip(pal / 255.0, 0, 1).reshape(1, -1, 3)).reshape(-1, 3)
        # Occlusion graph: edge a -> b (a drawn before b) when a's whole shape covers b's visible pixels.
        succ = []
        for k in range(n):
            hit = np.unique(vis[regs[k]["full"] & ~regs[k]["mask"]])
            succ.append({int(h) for h in hit if h >= 0 and h != k})

        def nodes_on_cycles(alive_):
            """Nodes that Kahn's algorithm cannot order (on or behind a cycle)."""
            indeg = {a: 0 for a in alive_}
            for a in alive_:
                for b in succ[a]:
                    if b in indeg:
                        indeg[b] += 1
            queue = [a for a in alive_ if indeg[a] == 0]
            while queue:
                a = queue.pop()
                for b in succ[a]:
                    if b in indeg:
                        indeg[b] -= 1
                        if indeg[b] == 0:
                            queue.append(b)
            return [a for a in alive_ if indeg[a] > 0]

        # Whole shapes from hole filling can interlock (spirals, merged gradients): those keep their visible shape.
        for a in nodes_on_cycles(range(n)):
            regs[a]["full"] = regs[a]["mask"].copy()
            regs[a]["farea"] = int(regs[a]["mask"].sum())
            succ[a] = set()
        for a in nodes_on_cycles(range(n)):
            succ[a] = set()

        def reach(src, dst):
            """True when dst can be reached from src in the occlusion graph."""
            stack, seen = [src], set()
            while stack:
                u = stack.pop()
                if u == dst:
                    return True
                if u in seen:
                    continue
                seen.add(u)
                stack.extend(succ[u])
            return False

        def targets(add, exclude):
            """Shapes whose visible pixels the added area would cover, or None if it would show on the background."""
            owned = vis[add]
            if len(owned) == 0 or (owned < 0).mean() > 0.01:
                return None
            return set(np.unique(owned).tolist()) - set(exclude) - {-1}

        def is_surface(t):
            """A background surface (large, or holding other shapes) is never in front of a completion."""
            return regs[t]["area"] > 0.04 * H * W or len(succ[t]) >= 3

        # 1) Pieces of one shape split by an occluder: same colour, and the gap between them hidden by shapes in front.
        alive = set(range(n))
        joinable = (
            [k for k in range(n) if regs[k]["area"] >= min_area and "grad" not in regs[k]]
            if getattr(self, "do_join", True)
            else []
        )
        for i in joinable:
            for j in joinable:
                if j <= i or i not in alive or j not in alive:
                    continue
                if np.linalg.norm(lab_pal[regs[i]["color"]] - lab_pal[regs[j]["color"]]) > 8:
                    continue
                xi, yi, wi, hi = regs[i]["box"]
                xj, yj, wj, hj = regs[j]["box"]
                gx = max(0, max(xi, xj) - min(xi + wi, xj + wj))
                gy = max(0, max(yi, yj) - min(yi + hi, yj + hj))
                if np.hypot(gx, gy) > 0.25 * max(H, W):
                    continue
                union = regs[i]["full"] | regs[j]["full"]
                ys, xs = np.nonzero(union)
                hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
                hull_mask = np.zeros((H, W), np.uint8)
                cv2.fillPoly(hull_mask, [hull], 1)
                add = hull_mask.astype(bool) & ~union
                if add.sum() > 0.6 * union.sum():  # one shape with a narrow gap, not two far apart
                    continue
                covered = targets(add, (i, j))
                if (
                    covered is None
                    or any(is_surface(t) for t in covered)
                    or any(reach(t, i) or reach(t, j) for t in covered)
                ):
                    continue
                saved = [set(x) for x in succ]
                succ[i] = (succ[i] | succ[j] | covered) - {i, j}
                for u in range(n):
                    if j in succ[u]:
                        succ[u].discard(j)
                        if u != i:
                            succ[u].add(i)
                succ[j] = set()
                if nodes_on_cycles(alive - {j}):
                    succ[:] = saved
                    continue
                r = regs[i]
                r["mask"] = r["mask"] | regs[j]["mask"]
                r["full"] = union | add
                r["farea"] = int(r["full"].sum())
                r["area"] = int(r["mask"].sum())
                ys, xs = np.nonzero(r["full"])
                r["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
                r["completed"] = "joined"
                vis[regs[j]["mask"]] = i
                alive.discard(j)
                st["joined"] += 1
        # 2) Geometric completion of every sizeable shape, from what is visible, largest first.
        sizeable = (
            sorted([k for k in alive if regs[k]["area"] >= min_area], key=lambda k: -regs[k]["area"])
            if getattr(self, "do_geom", True)
            else []
        )
        for k in sizeable:
            V = regs[k]["full"]
            front = [t for t in alive if t != k and not reach(t, k) and not is_surface(t)]  # may go in front of k
            unknown = np.isin(vis, front)
            # A background surface (holds other shapes, or is large) is only completed by clean geometry.
            surface = len(succ[k]) >= 3 or regs[k]["area"] > 0.04 * H * W
            for kind, P, max_add in self._candidates(V, unknown):
                if surface and kind not in ("ellipse", "elliptic_ring", "rectangle"):
                    continue
                recall = (P & V).sum() / V.sum()
                add = P & ~V
                if recall < 0.92 or add.sum() < max(20, 0.02 * V.sum()) or add.sum() > max_add * V.sum():
                    continue
                if (add & ~unknown).sum() > 0.01 * add.sum():
                    continue
                add &= unknown
                covered = targets(add, (k,))
                if covered is None or any(reach(t, k) for t in covered):
                    continue
                regs[k]["full"] = V | add
                regs[k]["farea"] = int(regs[k]["full"].sum())
                regs[k]["completed"] = kind
                succ[k] |= covered
                st["completed"] += 1
                st["kinds"][kind] = st["kinds"].get(kind, 0) + 1
                break
        if getattr(self, "bays", False):
            self._fill_bays(regs, vis, sorted(alive, key=lambda k: -regs[k]["area"]), succ, reach, st)
        keep = sorted(alive)
        index = {k: q for q, k in enumerate(keep)}
        self._succ = {index[a]: {index[b] for b in succ[a] if b in index} for a in keep}
        return [regs[k] for k in keep]

    @staticmethod
    def _fill_bays(regs, vis, ids, succ, reach, st, inside=0.6, min_area=60, min_bay=40):
        """Continue a shape under a smaller part that sits in a bay of its outline (an arm on a shirt).

        When at least `inside` of a touching, smaller part lies within the convex hull of the shape, the shape goes on
        under it, up to the hull: a straight line between the points where the part's outline leaves the shape. In the
        SVG-Stack training split the author's shape continues there in 60 % of the files and stops at the part in
        35 %. Extends the occlusion graph `succ` and never against it.
        """
        K = np.ones((3, 3), np.uint8)
        for k in ids:
            r = regs[k]
            if r["area"] < 2.5 * min_area or "opacity" in r:
                continue
            V = r["full"]
            touching = np.unique(vis[cv2.dilate(V.astype(np.uint8), K).astype(bool) & ~V])
            near = [
                int(t)
                for t in touching
                if t >= 0 and t != k and min_area <= regs[t]["area"] <= r["area"] and "opacity" not in regs[t]
            ]
            near = [t for t in near if not reach(t, k)]
            if not near:
                continue
            ys, xs = np.nonzero(V)
            hull = np.zeros(V.shape, np.uint8)
            cv2.fillPoly(hull, [cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))], 1)
            bay = hull.astype(bool) & ~V
            if "open" in r:
                bay &= ~r["open"]
            for t in near:
                add = bay & (vis == t)
                if add.sum() < min_bay or add.sum() < inside * regs[t]["area"] or reach(t, k):
                    continue
                r["full"] = r["full"] | add
                r["farea"] = int(r["full"].sum())
                r["completed"] = r.get("completed") or "bay"
                succ[k].add(t)
                st["completed"] += 1
                st["kinds"]["bay"] = st["kinds"].get("bay", 0) + 1

    def _order(self, regs):
        """Drawing order from the occlusion graph, back to front; ties go to larger whole shapes first."""
        n = len(regs)
        if not self.complete:
            return sorted(regs, key=lambda r: -r["farea"])
        succ = self._succ
        indeg = [0] * n
        for a in range(n):
            for b in succ.get(a, ()):
                indeg[b] += 1
        heap = [(-regs[a]["farea"], a) for a in range(n) if indeg[a] == 0]
        heapq.heapify(heap)
        out = []
        while heap:
            _, a = heapq.heappop(heap)
            out.append(a)
            for b in succ.get(a, ()):
                indeg[b] -= 1
                if indeg[b] == 0:
                    heapq.heappush(heap, (-regs[b]["farea"], b))
        assert len(out) == n, "occlusion graph has a cycle"
        return [regs[a] for a in out]
