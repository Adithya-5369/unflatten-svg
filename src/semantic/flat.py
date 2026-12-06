"""
Semantic flat vectorisation: a raster becomes the vector file a designer would have drawn.

  1. flat regions     shading, highlights and texture are ignored: an exact over-segmentation is merged
                      region-by-region in Lab (closest neighbours first) until neighbours differ by more than `merge_de`;
                      smooth colour ramps become one shape with a linear gradient. Specks are absorbed.
  2. amodal shapes    every shape is completed under the shapes in front of it, re-imagined from what is visible:
                        - pieces of one shape split by an occluder are joined (a pillar seen above and below a number),
                        - geometric completion: ellipse, elliptic ring (a "0" whose bottom is behind a statue),
                          rotated rectangle, convex hull,
                      a completion may only add pixels that are hidden by shapes in front of it, so the picture is
                      unchanged, and the drawing order is re-derived from the occlusion relations (no cycles).
  3. groups           the DesignerLayering grouping (rings, text runs, illustrations, repeated, learned grouping).
"""
from __future__ import annotations
import heapq
from typing import Dict, List
import cv2
import numpy as np
from skimage.color import rgb2lab

from .designer import DesignerLayering, palette_labels
from .lineart import _fill_holes, _hex


# ---------------------------------------------------------------------------------------------------- segmentation
def _adjacency(L, step=None):
    """unique neighbour pairs, boundary length and (optionally) summed edge step along the boundary."""
    pairs, st = [], []
    for k, (a, b) in enumerate(((L[:, :-1], L[:, 1:]), (L[:-1], L[1:]))):
        m = a != b
        x, y = a[m], b[m]
        pairs.append(np.stack([np.minimum(x, y), np.maximum(x, y)], 1))
        if step is not None:
            st.append(step[k][m])
    p = np.concatenate(pairs)
    u, inv, cnt = np.unique(p, axis=0, return_inverse=True, return_counts=True)
    if step is None:
        return u, cnt, None, None
    sv = np.concatenate(st)
    return u, cnt, np.bincount(inv.ravel(), sv, len(u)), np.bincount(inv.ravel(), (sv <= 3.0).astype(float), len(u))


def flat_regions(rgb, merge_de=20.0, min_area=None, smooth=True, edge_step=5.0, free_de=8.0, small_frac=0.0015, ramp_soft=0.7, ramp_de=45.0):
    """label map of flat regions (shading merged). Returns labels 0..n-1."""
    H, W = rgb.shape[:2]
    min_area = min_area or max(16, int(0.00003 * H * W))
    src = cv2.bilateralFilter(rgb, 7, 30, 5) if smooth else rgb
    lbl, _ = palette_labels(src, tol=2.5, kmax=24, min_piece=3)
    # connected components of each palette colour = initial regions
    L = -np.ones((H, W), np.int64)
    n = 0
    for c in np.unique(lbl):
        k, cc = cv2.connectedComponents((lbl == c).astype(np.uint8), connectivity=8)
        m = cc > 0
        L[m] = cc[m] - 1 + n
        n += k - 1
    lab = rgb2lab(src).reshape(-1, 3)
    Lf = L.reshape(-1)
    area = np.bincount(Lf, minlength=n).astype(np.float64)
    s = np.stack([np.bincount(Lf, lab[:, i], minlength=n) for i in range(3)], 1)
    # crispness of every boundary: colour step across 3 px (a shading ramp changes slowly, an object edge jumps)
    L0 = rgb2lab(rgb)
    sx = np.zeros((H, W - 1)); sy = np.zeros((H - 1, W))
    P = np.pad(L0, ((1, 1), (1, 1), (0, 0)), mode="edge")
    sx[:] = np.linalg.norm(P[1:-1, 3:] - P[1:-1, :-3], axis=2)[:, : W - 1] / 2
    sy[:] = np.linalg.norm(P[3:, 1:-1] - P[:-3, 1:-1], axis=2)[: H - 1] / 2
    u, cnt, ssum, soft = _adjacency(L, (sx, sy))
    nb = [dict() for _ in range(n)]              # neighbour -> [boundary length, summed step, soft boundary pixels]
    for (a, b), c, e, q in zip(u.tolist(), cnt.tolist(), ssum.tolist(), soft.tolist()):
        nb[a][b] = [c, e, q]; nb[b][a] = [c, e, q]
    parent = list(range(n))

    def f(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a

    def de(a, b):
        return float(np.linalg.norm(s[a] / area[a] - s[b] / area[b]))

    def merge(a, b):                                              # b into a
        parent[b] = a; area[a] += area[b]; s[a] += s[b]
        for x, (c, e, q) in nb[b].items():
            if x == a:
                continue
            o = nb[a].get(x, [0, 0.0, 0.0])
            v = [o[0] + c, o[1] + e, o[2] + q]
            nb[a][x] = v; nb[x][a] = list(v)
            nb[x].pop(b, None)
        nb[a].pop(b, None); nb[b] = {}

    # 1) specks first: into the most similar neighbour
    for a in np.argsort(area):
        a = f(int(a))
        if area[a] >= min_area or not nb[a]:
            continue
        b = min(nb[a], key=lambda x: de(a, x))
        merge(b, a) if area[b] >= area[a] else merge(b, a)
    # 2) closest neighbours first, means updated as regions grow (shading and texture merge, real edges stay)
    def cost(a, b):
        d = de(a, b)
        c, e, q = nb[a][b]
        crisp = e / max(c, 1)
        # similar colours merge freely; moderately different ones only across a soft (shading) boundary
        small = min(area[a], area[b]) < small_frac * H * W        # folds, highlights, texture flecks
        if q >= ramp_soft * c and c >= 40 and d <= ramp_de:     # a long, mostly soft boundary: one surface under a colour ramp
            return min(d, merge_de)
        return d if (d <= free_de or crisp <= edge_step or small) else d + 1000.0

    heap = [(cost(a, b), a, b) for a in range(n) if parent[a] == a for b in nb[a] if a < b]
    heapq.heapify(heap)
    while heap:
        d, a, b = heapq.heappop(heap)
        if parent[a] != a or parent[b] != b or b not in nb[a]:
            continue
        d2 = cost(a, b)
        if abs(d2 - d) > 1e-6:                                    # stale entry
            heapq.heappush(heap, (d2, a, b)); continue
        if d2 > merge_de:
            break
        if area[a] < area[b]:
            a, b = b, a
        merge(a, b)
        for x in nb[a]:
            heapq.heappush(heap, (cost(a, x), min(a, x), max(a, x)))
    roots = np.array([f(i) for i in range(n)])
    _, out = np.unique(roots, return_inverse=True)
    return out[L]


class FlatSemanticLayering(DesignerLayering):
    def __init__(self, namer=None, merge_de=20.0, grad_rms=9.0, complete=True, free_de=8.0, small_frac=0.0015, edge_step=5.0, geom_first=False, target_ssim=None, translucency=True, **kw):
        super().__init__(namer=namer, grad_rms=grad_rms, **kw)
        self.geom_first = bool(geom_first)
        self.seg_kw = dict(free_de=free_de, small_frac=small_frac, edge_step=edge_step)
        self.target_ssim = target_ssim
        self.translucency = translucency
        self.merge_de, self.complete = merge_de, complete
        self.ill_min = 10 ** 9                                    # flat art: figures come from the material rule (_extra_groups)

    # ------------------------------------------------------------------------------------------ pipeline
    # (merge_de, free_de, small_frac): coarsest = most editable first, then finer
    LEVELS = [(30.0, 10.0, 0.003), (20.0, 8.0, 0.0015), (14.0, 6.0, 0.0008), (10.0, 4.0, 0.0003), (6.0, 3.0, 0.0001)]

    def generate(self, rgb: np.ndarray) -> Dict:
        """with target_ssim: progressive, rendering-aware refinement - the coarsest (most editable) level whose
        render reaches the target wins; if none does, the exact designer layering is used."""
        if self.target_ssim is None:
            return self._generate_once(rgb)
        from skimage.metrics import structural_similarity
        from .pipeline import render_svg
        H, W = rgb.shape[:2]
        tried = []
        saved = (self.merge_de, dict(self.seg_kw))
        best = None
        try:
            for lv, (mde, fde, sf) in enumerate(self.LEVELS):
                self.merge_de = mde; self.seg_kw.update(free_de=fde, small_frac=sf)
                out = self._generate_once(rgb)
                if out["stats"].get("mode") != "flat":            # line art went to its own mode
                    return out
                ren = render_svg(out["svg"], W)
                q = float(structural_similarity(ren, rgb, channel_axis=2))
                tried.append({"level": lv, "merge_de": mde, "ssim": round(q, 4), "shapes": out["stats"]["n_shapes"]})
                if best is None or q > best[0]:
                    best = (q, out)
                if q >= self.target_ssim:
                    out["stats"]["refine"] = tried
                    return out
        finally:
            self.merge_de, self.seg_kw = saved
        exact = DesignerLayering(namer=self.namer).generate(rgb)   # exact fallback with its own grouping
        ren = render_svg(exact["svg"], W)
        q = float(structural_similarity(ren, rgb, channel_axis=2))
        tried.append({"level": "exact", "ssim": round(q, 4), "shapes": exact["stats"]["n_shapes"]})
        out = exact if q > best[0] else best[1]
        out["stats"]["refine"] = tried
        return out

    def _generate_once(self, rgb: np.ndarray) -> Dict:
        from .lineart import detect_lineart, LineArtLayering
        tones = detect_lineart(rgb)
        if tones is not None:
            return LineArtLayering(namer=self.namer).generate(rgb, tones)
        regs, pal, bg, stats_c = self._build(rgb)
        out = self._emit(regs, rgb, pal, bg, mode="flat")
        out["stats"]["amodal"] = stats_c
        return out

    def _build(self, rgb: np.ndarray):
        """flat regions -> gradients -> amodal completion -> occlusion order. Returns (regs, pal, bg, stats)."""
        H, W = rgb.shape[:2]
        L = flat_regions(rgb, self.merge_de, **self.seg_kw)
        n = int(L.max()) + 1
        # background: the region owning most of the canvas border
        border = np.r_[L[0], L[-1], L[:, 0], L[:, -1]]
        bg = int(np.bincount(border, minlength=n).argmax())
        pal = np.zeros((n, 3))
        regs = []
        for c in range(n):
            m = L == c
            pal[c] = np.median(rgb[m], 0)
            if c == bg:
                continue
            ys, xs = np.nonzero(m)
            regs.append({"color": c, "mask": m, "box": (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)), "area": int(m.sum())})
        if self.gradients:
            regs = self._merge_gradients(regs, rgb, pal)
        stats_c = {"joined": 0, "completed": 0, "kinds": {}}
        if self.translucency:
            regs = self._translucency(regs, rgb, stats_c)
        vis_all = -np.ones((H, W), np.int64)
        for i, r in enumerate(regs):
            vis_all[r["mask"]] = i
        areas = np.array([r["area"] for r in regs])
        for r in regs:
            r["full"] = self._fill_inlays(r["mask"], vis_all, areas)
            if "under" in r:                                     # continues under a see-through shape
                r["full"] = r["full"] | r.pop("under")
            r["farea"] = int(r["full"].sum())
            # big surfaces under a colour ramp keep it as ONE gradient fill (light-dark-light needs several stops)
            if self.gradients and r["area"] >= 0.01 * H * W and "grad" not in r and "opacity" not in r:
                rf, rg, prm = self._profile_grad(rgb, r["mask"])
                if prm is not None and rf - rg > 3 and rg < 0.7 * rf and "opacity" not in r:
                    r["mgrad"] = prm
        regs = self._amodal(regs, pal, (H, W), stats_c) if self.complete else regs
        regs = self._order(regs)
        later = np.zeros((H, W), bool)
        K = np.ones((3, 3), np.uint8)
        for r in reversed(regs):
            r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K).astype(bool) & later)
            later |= r["mask"]
        return regs, pal, bg, stats_c

    use_learned = False          # the learned model was trained on designer-file elements, not on flat regions

    def _first_groups(self, regs, rgb, free, shape):
        """figures first (before text: the dark folds of a statue are glyph-sized)."""
        H, W = shape
        out = []
        cand = [k for k in free if regs[k]["area"] >= max(12, int(0.00005 * H * W)) and regs[k]["area"] < 0.04 * H * W]
        lab = {k: rgb2lab(np.median(rgb[regs[k]["mask"]], 0)[None, None] / 255.0)[0, 0] for k in cand}
        R = -np.ones((H, W), np.int32)
        for k in cand:
            R[regs[k]["mask"]] = k
        u, cnt, _, _ = _adjacency(R)
        touch = {(int(a), int(b)): int(c) for (a, b), c in zip(u, cnt) if a >= 0 and b >= 0}
        per = {k: max(1, int(cv2.morphologyEx(regs[k]["mask"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).sum())) for k in cand}
        parent = {k: k for k in cand}

        def f(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        # 1) a figure: touching tones of one material - only lightness differs (shading, folds), hue/chroma alike
        for (a, b), c in touch.items():
            if np.hypot(*(lab[a][1:] - lab[b][1:])) < 6 and (c >= 0.05 * min(per[a], per[b]) or c >= 15):
                parent[f(a)] = f(b)
        clusters = {}
        for k in cand:
            clusters.setdefault(f(k), []).append(k)
        n_fig = 0
        for mem in clusters.values():
            if len(mem) >= 3:
                n_fig += 1
                un = np.any([regs[k]["mask"] for k in mem], 0)
                nm = self._name(rgb, un, "figure")
                out.append({"id": f"{nm.replace(' ', '_')}_{n_fig}", "label": nm, "members": sorted(mem), "kind": "figure"})
                free -= set(mem)
        return out

    def _extra_groups(self, regs, rgb, free, shape):
        """object groups for flat regions (consumes members from `free`)."""
        H, W = shape
        out = []
        cand = [k for k in free if regs[k]["area"] >= max(12, int(0.00005 * H * W)) and regs[k]["area"] < 0.08 * H * W]
        lab = {k: rgb2lab(np.median(rgb[regs[k]["mask"]], 0)[None, None] / 255.0)[0, 0] for k in cand}
        R = -np.ones((H, W), np.int32)
        for k in cand:
            R[regs[k]["mask"]] = k
        u, cnt, _, _ = _adjacency(R)
        touch = {(int(a), int(b)): int(c) for (a, b), c in zip(u, cnt) if a >= 0 and b >= 0}
        per = {k: max(1, int(cv2.morphologyEx(regs[k]["mask"].astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).sum())) for k in cand}
        parent = {k: k for k in cand}

        def f(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        # 2) big lettering: large same-colour glyphs of one height side by side (a number, a word in display type)
        big = [k for k in free if k in lab and regs[k]["box"][3] > 0.09 * H]
        used = set()
        n_w = 0
        for i in big:
            if i in used:
                continue
            run = [i]
            for j in big:
                if j == i or j in used or j in run:
                    continue
                xi, yi, wi, hi = regs[i]["box"]; xj, yj, wj, hj = regs[j]["box"]
                if np.linalg.norm(lab[i] - lab[j]) > 10 or min(hi, hj) / max(hi, hj) < 0.8:
                    continue
                vo = max(0, min(yi + hi, yj + hj) - max(yi, yj)) / min(hi, hj)
                gap = max(0, max(xi, xj) - min(xi + wi, xj + wj))
                if vo > 0.7 and gap < 0.5 * max(hi, hj):
                    run.append(j)
            if len(run) >= 2:
                n_w += 1; used |= set(run)
                out.append({"id": f"lettering_{n_w}", "label": "lettering", "members": sorted(run), "kind": "text"})
        free -= used
        return out

    def _after_grouping(self, regs, groups):
        """a hidden part lying under members of the SAME group (one fragment of a statue under another) never shows
        when the group is edited as a whole: drop it, keep only completions under other objects."""
        H, W = regs[0]["mask"].shape if regs else (0, 0)
        K = np.ones((3, 3), np.uint8)
        changed = False
        for g in groups:
            if g.get("kind") == "figure":                       # organic figures: no guessed geometry inside them
                for k in g["members"]:
                    if regs[k].get("completed") and regs[k]["completed"] != "joined":
                        regs[k]["full"] = _fill_holes(regs[k]["mask"]); regs[k]["completed"] = None; changed = True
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
        if changed:                                              # redo the 1px seam extension
            later = np.zeros((H, W), bool)
            for r in reversed(regs):
                r["farea"] = int(r["full"].sum())
                r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K).astype(bool) & later)
                later |= r["mask"]


    @staticmethod
    def _fill_inlays(mask, vis, areas):
        """fill a shape's holes, except see-through gaps: a hole showing part of a shape that continues outside the
        hole (the "10" seen between a statue's arm and body) stays open; inlays (letter counters, painted details)
        are filled and drawn on top."""
        full = _fill_holes(mask)
        holes = full & ~mask
        if not holes.any():
            return full
        n, cc = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
        for q in range(1, n):
            h = cc == q
            own = vis[h]
            own = own[own >= 0]
            if len(own) == 0:
                continue
            ids, cnt = np.unique(own, return_counts=True)
            # shapes mostly outside this hole -> the hole is a window onto them
            through = sum(c for i, c in zip(ids, cnt) if c < 0.5 * areas[i])
            if through > 0.3 * h.sum():
                full &= ~h
        return full

    # ------------------------------------------------------------------------------------------ translucency
    def _translucency(self, regs, rgb, st):
        """a see-through shape A crossing a surface B leaves an overlap region O. With A at opacity a over G (what A
        covers elsewhere) and over B:  c(A over G) - c(O) = (1 - a) * (c(G) - c(B)).  When the colours satisfy this,
        O is folded into A (drawn once, with fill-opacity a and its true colour) and G, B continue underneath A."""
        H, W = rgb.shape[:2]
        n = len(regs)
        if n < 3:
            return regs
        vis = -np.ones((H, W), np.int64)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        u, cnt, _, _ = _adjacency(vis)
        nb = [dict() for _ in range(n)]
        for (a, b), c in zip(u.tolist(), cnt.tolist()):
            if a >= 0 and b >= 0:
                nb[a][b] = c; nb[b][a] = c
        K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        img = rgb.astype(np.float64)
        dil = {}

        def near(a, b):
            """median colour of a's pixels within 6 px of b."""
            if b not in dil:
                dil[b] = cv2.dilate(regs[b]["mask"].astype(np.uint8), K).astype(bool)
            m = regs[a]["mask"] & dil[b]
            return np.median(img[m], 0) if m.sum() >= 15 else None
        amin = max(40, int(0.0002 * H * W))
        fold = {}                                              # O -> (A, B, G, alpha, colour)
        for o in range(n):
            if regs[o]["area"] < amin or len(nb[o]) < 2:
                continue
            best = None
            for A in nb[o]:
                for B in nb[o]:
                    if A == B or regs[A]["area"] < regs[o]["area"] * 0.3 or regs[B]["area"] < regs[o]["area"] * 0.3:
                        continue
                    # an overlap is a real part of both shapes and lies along both of them; smooth ramps are not
                    # see-through shapes (their bands fit the colour model by coincidence)
                    if regs[o]["area"] < 0.04 * min(regs[A]["area"], regs[B]["area"])                             or min(nb[o][A], nb[o][B]) < 0.15 * sum(nb[o].values())                             or any(("grad" in regs[q] or "mgrad" in regs[q]) for q in (o, A, B)):
                        continue
                    common = [g for g in nb[A] if g in nb[B] and g not in (o, A, B)]
                    for G in common:
                        cAv, cO, cB, cG = near(A, o), near(o, A), near(B, o), near(G, B)
                        if any(c is None for c in (cAv, cO, cB, cG)):
                            continue
                        v1, v2 = cAv - cO, cG - cB
                        if np.linalg.norm(v2) < 12:
                            continue
                        k = float(v1 @ v2 / (v2 @ v2))
                        res = float(np.linalg.norm(v1 - k * v2))
                        if not (0.1 <= k <= 0.6) or res > 10:              # opacity >= 0.4: lower ones amplify colour noise
                            continue
                        alpha = 1 - k
                        cA = (cAv - k * cG) / alpha
                        if cA.min() < -15 or cA.max() > 270:            # the true colour must be a real colour
                            continue
                        cA = np.clip(cA, 0, 255)
                        la, lv = rgb2lab(cA[None, None] / 255.0)[0, 0], rgb2lab(cAv[None, None] / 255.0)[0, 0]
                        if np.hypot(la[1] - lv[1], la[2] - lv[2]) > 25:   # seen through, a colour keeps its hue
                            continue
                        # the hue shift in the overlap must follow the surfaces underneath (a darker band of a
                        # gradient changes lightness, not hue towards B)
                        L4 = rgb2lab(np.stack([cAv, cO, cG, cB])[None] / 255.0)[0]
                        w1, w2 = L4[0, 1:] - L4[1, 1:], L4[2, 1:] - L4[3, 1:]
                        if np.linalg.norm(w1 - k * w2) > max(6.0, 0.35 * np.linalg.norm(k * w2)):
                            continue
                        if best is None or res < best[0]:
                            best = (res, A, B, G, alpha, cA)
            if best is not None:
                fold[o] = best[1:]
        if not fold:
            return regs
        # one opacity / colour per see-through shape (median over its overlaps)
        per = {}
        for o, (A, B, G, a, c) in fold.items():
            per.setdefault(A, []).append((a, c))
        for A, lst in per.items():
            if A in fold:                                        # an overlap cannot itself be see-through
                continue
            a = float(np.median([x[0] for x in lst])); c = np.median([x[1] for x in lst], 0)
            under = regs[A]["mask"].copy()
            regs[A]["opacity"] = round(a, 2); regs[A]["solid"] = c
            regs[A].pop("grad", None); regs[A].pop("mgrad", None)
            for o, (A2, B, G, _, _) in fold.items():
                if A2 != A or o in per:
                    continue
                regs[A]["mask"] = regs[A]["mask"] | regs[o]["mask"]
                regs[B]["under"] = regs[B].get("under", np.zeros((H, W), bool)) | regs[o]["mask"]
                regs[G]["under"] = regs[G].get("under", np.zeros((H, W), bool)) | under
                regs[o]["dead"] = True
                st["translucent"] = st.get("translucent", 0) + 1
            ys, xs = np.nonzero(regs[A]["mask"])
            regs[A]["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)); regs[A]["area"] = int(regs[A]["mask"].sum())
        return [r for r in regs if not r.get("dead")]

    # ------------------------------------------------------------------------------------------ fills
    @staticmethod
    def _profile_grad(rgb, mask, knots=5):
        """colour as a piecewise-linear function along the best direction: (rms_flat, rms, (p0, p1, stops))."""
        ys, xs = np.nonzero(mask)
        if len(xs) > 8000:
            sel = np.random.default_rng(0).choice(len(xs), 8000, replace=False); ys, xs = ys[sel], xs[sel]
        C = rgb[ys, xs].astype(np.float64)
        rms_flat = float(np.sqrt(((C - np.median(C, 0)) ** 2).mean()))
        best = (1e9, None)
        for ang in np.deg2rad(np.arange(0, 180, 15)):
            d = np.array([np.cos(ang), np.sin(ang)])
            t = xs * d[0] + ys * d[1]
            t0, t1 = t.min(), t.max()
            if t1 - t0 < 4:
                continue
            u = (t - t0) / (t1 - t0)
            K = np.linspace(0, 1, knots)
            B = np.clip(1 - np.abs(u[:, None] - K[None]) * (knots - 1), 0, 1)       # hat basis = linear interpolation
            coef, *_ = np.linalg.lstsq(B, C, rcond=None)
            rms = float(np.sqrt(((B @ coef - C) ** 2).mean()))
            if rms < best[0]:
                cx, cy = xs.mean(), ys.mean(); nrm = np.array([-d[1], d[0]]); off = cx * nrm[0] + cy * nrm[1]
                p0 = d * t0 + off * nrm; p1 = d * t1 + off * nrm
                best = (rms, (tuple(p0), tuple(p1), [(float(k), np.clip(c, 0, 255)) for k, c in zip(K, coef)]))
        return rms_flat, best[0], best[1]

    def _fill(self, r, pal, defs):
        if "solid" in r:
            return _hex(r["solid"]) + (f'" fill-opacity="{r["opacity"]:.2f}' if "opacity" in r else "")
        if "mgrad" not in r:
            return super()._fill(r, pal, defs)
        if "grad_id" not in r:
            r["grad_id"] = f"grad{len(defs) + 1}"
            (x1, y1), (x2, y2), stops = r["mgrad"]
            st = "".join(f'<stop offset="{o:.2f}" stop-color="{_hex(c)}"/>' for o, c in stops)
            defs.append(f'<linearGradient id="{r["grad_id"]}" gradientUnits="userSpaceOnUse" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}">{st}</linearGradient>')
        return f'url(#{r["grad_id"]})'

    # ------------------------------------------------------------------------------------------ amodal completion
    @staticmethod
    def _ell_inliers(P, e, tol):
        cx, cy, A, B, ang = e
        t = np.deg2rad(ang); c, s = np.cos(t), np.sin(t)
        x, y = P[:, 0] - cx, P[:, 1] - cy
        u, v = x * c + y * s, -x * s + y * c
        a, b = max(A / 2, 1e-3), max(B / 2, 1e-3)
        r = np.sqrt((u / a) ** 2 + (v / b) ** 2)
        return np.abs(r - 1) * np.sqrt(a * b) < tol

    @classmethod
    def _ellipse_ransac(cls, pts, iters=300, tol=1.5, min_axis=6):
        rng = np.random.default_rng(0)
        if len(pts) < 20:
            return None, None
        P = pts.astype(np.float32)
        span = max(np.ptp(P[:, 0]), np.ptp(P[:, 1]))
        best, bin_ = None, None
        for _ in range(iters):
            sel = P[rng.choice(len(P), 5, replace=False)]
            try:
                (cx, cy), (A, B), ang = cv2.fitEllipse(sel)
            except cv2.error:
                continue
            if not (np.isfinite([cx, cy, A, B]).all() and min_axis <= min(A, B) and max(A, B) < 3 * span + 10):
                continue
            inl = cls._ell_inliers(P, (cx, cy, A, B, ang), tol)
            if best is None or inl.sum() > bin_.sum():
                best, bin_ = (cx, cy, A, B, ang), inl
        if best is None:
            return None, None
        if bin_.sum() >= 5:                                       # refine on the inliers
            try:
                (cx, cy), (A, B), ang = cv2.fitEllipse(P[bin_])
                e = (cx, cy, A, B, ang); inl = cls._ell_inliers(P, e, tol)
                if inl.sum() >= bin_.sum():
                    best, bin_ = e, inl
            except cv2.error:
                pass
        return best, bin_

    @staticmethod
    def _ell_mask(e, shape):
        m = np.zeros(shape, np.uint8)
        cx, cy, A, B, ang = e
        cv2.ellipse(m, ((float(cx), float(cy)), (float(A), float(B)), float(ang)), 1, -1)
        return m.astype(bool)

    @staticmethod
    def _mirror(V, unknown, axis):
        """mirror completion: reflect V about the axis position that agrees best with what is visible."""
        ys, xs = np.nonzero(V)
        H, W = V.shape
        known = ~unknown
        u, w_ = (ys, xs) if axis == "v" else (xs, ys)            # 'v': flip top<->bottom (reflect y)
        lim = H if axis == "v" else W
        best = None
        for sm in range(2 * u.min() + 2, 2 * u.max() - 1):
            u2 = sm - u
            ok = (u2 >= 0) & (u2 < lim)
            if ok.mean() < 0.9:
                continue
            yy, xx = (u2[ok], w_[ok]) if axis == "v" else (w_[ok], u2[ok])
            kn = known[yy, xx]
            if kn.sum() < 0.6 * len(yy):
                continue
            agree = V[yy, xx][kn].mean()
            new = (~V[yy, xx] & ~kn).sum()
            if best is None or (agree, new) > (best[0], best[1]):
                best = (agree, new, sm)
        if best is None or best[0] < 0.95:
            return None
        u2 = best[2] - u
        ok = (u2 >= 0) & (u2 < lim)
        P = V.copy()
        yy, xx = (u2[ok], w_[ok]) if axis == "v" else (w_[ok], u2[ok])
        P[yy, xx] |= unknown[yy, xx]
        return cv2.morphologyEx(P.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool) & (P | unknown)

    def _candidates(self, V, unknown):
        """re-imagined whole shapes for a visible part V, most specific first: (kind, mask, max_add_fraction)."""
        H, W = V.shape
        cnts, _ = cv2.findContours(V.astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        if not cnts:
            return []
        pts = np.concatenate([c.reshape(-1, 2) for c in cnts])
        out = []
        if len(pts) < 20:
            return out
        e1, in1 = self._ellipse_ransac(pts)
        E1 = None
        if e1 is not None and in1.mean() > 0.3:
            E1 = self._ell_mask(e1, (H, W))
            rest = pts[~in1]
            e2, in2 = self._ellipse_ransac(rest) if len(rest) >= 20 else (None, None)
            if e2 is not None and in2.sum() > 0.25 * in1.sum() and np.hypot(e2[0] - e1[0], e2[1] - e1[1]) < 0.2 * max(e1[2], e1[3])                     and max(e2[2], e2[3]) < max(e1[2], e1[3]):
                out.append(("elliptic_ring", E1 & ~self._ell_mask(e2, (H, W)), 1.0))
        for ax in ("v", "h"):
            P = self._mirror(V, unknown, ax)
            if P is not None:
                out.append((f"mirror_{ax}", P, 0.6))
        if E1 is not None:
            out.append(("ellipse", E1, 1.0))
        rect = cv2.boxPoints(cv2.minAreaRect(pts)).astype(np.int32)
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [rect], 1); out.append(("rectangle", m.astype(bool), 1.0))
        x, y, w, h = cv2.boundingRect(pts)
        k = max(5, int(0.4 * min(w, h))) | 1
        B = cv2.morphologyEx(V.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
        out.append(("bridge", V | (B & unknown), 0.5))
        hull = cv2.convexHull(pts)
        m = np.zeros((H, W), np.uint8); cv2.fillPoly(m, [hull], 1); out.append(("convex", m.astype(bool), 0.35))
        if self.geom_first:                                       # clean primitives before symmetry
            rank = {"elliptic_ring": 0, "ellipse": 1, "rectangle": 2, "mirror_v": 3, "mirror_h": 3, "bridge": 4, "convex": 5}
            out.sort(key=lambda t: rank[t[0]])
        return out

    def _amodal(self, regs, pal, shape, st):
        H, W = shape
        amin = max(60, int(0.0004 * H * W))
        n = len(regs)
        vis = -np.ones((H, W), np.int32)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        labc = rgb2lab(np.clip(pal / 255.0, 0, 1).reshape(1, -1, 3)).reshape(-1, 3)
        # occlusion graph: edge a->b (a drawn before b) when a's whole shape covers b's visible pixels
        succ = []
        for k in range(n):
            hit = np.unique(vis[regs[k]["full"] & ~regs[k]["mask"]])
            succ.append(set(int(h) for h in hit if h >= 0 and h != k))

        def residual(alive_):
            """nodes left on cycles (Kahn's algorithm)."""
            indeg = {a: 0 for a in alive_}
            for a in alive_:
                for b in succ[a]:
                    if b in indeg:
                        indeg[b] += 1
            q = [a for a in alive_ if indeg[a] == 0]; seen = 0
            while q:
                a = q.pop(); seen += 1
                for b in succ[a]:
                    if b in indeg:
                        indeg[b] -= 1
                        if indeg[b] == 0:
                            q.append(b)
            return [a for a in alive_ if indeg[a] > 0]

        # whole shapes from hole filling can interlock (spirals, merged gradients): those keep their visible shape only
        for a in residual(range(n)):
            regs[a]["full"] = regs[a]["mask"].copy(); regs[a]["farea"] = int(regs[a]["mask"].sum()); succ[a] = set()
        for a in residual(range(n)):
            succ[a] = set()

        def reach(src, dst):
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
            owned = vis[add]
            if len(owned) == 0 or (owned < 0).mean() > 0.01:       # would show on the canvas background
                return None
            return set(np.unique(owned).tolist()) - set(exclude) - {-1}

        def is_surface(t):                                       # a background surface is never in front of a completion
            return regs[t]["area"] > 0.04 * H * W or len(succ[t]) >= 3

        # 1) pieces of one shape split by an occluder: same colour, the gap between them hidden by shapes in front
        alive = set(range(n))
        big = [k for k in range(n) if regs[k]["area"] >= amin and "grad" not in regs[k]] if getattr(self, "do_join", True) else []
        for i in big:
            for j in big:
                if j <= i or i not in alive or j not in alive:
                    continue
                if np.linalg.norm(labc[regs[i]["color"]] - labc[regs[j]["color"]]) > 8:
                    continue
                xi, yi, wi, hi = regs[i]["box"]; xj, yj, wj, hj = regs[j]["box"]
                gx = max(0, max(xi, xj) - min(xi + wi, xj + wj)); gy = max(0, max(yi, yj) - min(yi + hi, yj + hj))
                if np.hypot(gx, gy) > 0.25 * max(H, W):
                    continue
                U = regs[i]["full"] | regs[j]["full"]
                ys, xs = np.nonzero(U)
                hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
                P = np.zeros((H, W), np.uint8); cv2.fillPoly(P, [hull], 1)
                add = P.astype(bool) & ~U
                if add.sum() > 0.6 * U.sum():                     # one shape with a narrow gap, not two far apart
                    continue
                T = targets(add, (i, j))
                if T is None or any(is_surface(t) for t in T) or any(reach(t, i) or reach(t, j) for t in T):
                    continue
                saved = [set(x) for x in succ]
                succ[i] = (succ[i] | succ[j] | T) - {i, j}
                for u in range(n):
                    if j in succ[u]:
                        succ[u].discard(j)
                        if u != i:
                            succ[u].add(i)
                succ[j] = set()
                if residual(alive - {j}):
                    succ[:] = saved
                    continue
                r = regs[i]
                r["mask"] = r["mask"] | regs[j]["mask"]; r["full"] = U | add; r["farea"] = int(r["full"].sum()); r["area"] = int(r["mask"].sum())
                ys, xs = np.nonzero(r["full"]); r["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
                r["completed"] = "joined"
                vis[regs[j]["mask"]] = i
                alive.discard(j)
                st["joined"] += 1
        # 2) geometric completion of every sizeable shape, from what is visible
        for k in (sorted([k for k in alive if regs[k]["area"] >= amin], key=lambda k: -regs[k]["area"]) if getattr(self, "do_geom", True) else []):
            V = regs[k]["full"]
            front = [t for t in alive if t != k and not reach(t, k) and not is_surface(t)]   # shapes that may go in front of k
            unknown = np.isin(vis, front)
            # a background surface (holds other shapes, or is large) is only completed by clean geometry
            surface = len(succ[k]) >= 3 or regs[k]["area"] > 0.04 * H * W
            for kind, P, max_add in self._candidates(V, unknown):
                if surface and kind not in ("ellipse", "elliptic_ring", "rectangle"):
                    continue
                rec = (P & V).sum() / V.sum()
                add = P & ~V
                if rec < 0.92 or add.sum() < max(20, 0.02 * V.sum()) or add.sum() > max_add * V.sum():
                    continue
                if (add & ~unknown).sum() > 0.01 * add.sum():
                    continue
                add &= unknown
                T = targets(add, (k,))
                if T is None or any(reach(t, k) for t in T):
                    continue
                regs[k]["full"] = V | add; regs[k]["farea"] = int(regs[k]["full"].sum())
                regs[k]["completed"] = kind
                succ[k] |= T
                st["completed"] += 1; st["kinds"][kind] = st["kinds"].get(kind, 0) + 1
                break
        keep = sorted(alive)
        idx = {k: q for q, k in enumerate(keep)}
        self._succ = {idx[a]: set(idx[b] for b in succ[a] if b in idx) for a in keep}
        return [regs[k] for k in keep]

    def _order(self, regs):
        """drawing order from the occlusion graph (back to front); ties: larger whole shapes first."""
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
