"""
Designer layering for ANY detailed raster (colour logos, illustrations, seals): exact detail AND designer-style groups.

Why a separate mode: the progressive primitive generator is built for flat icons (few shapes, occlusion to complete).
For detailed art it either drops detail or floods the file with detail patches. Here the picture is first made EXACT,
then organised the way a designer would organise it:

  1. palette        colours by k-means in Lab, k grown until the palette error is invisible (mean dE < tol on
                    non-edge pixels); anti-aliasing specks are absorbed into the neighbouring region.
  2. whole shapes   every connected region of one colour is traced at full resolution (sub-pixel Beziers) as a WHOLE
                    shape: its holes are filled and whatever sits in them is drawn on top (stacking by filled area).
                    This is pixel-exact, and every shape can be moved or recoloured without leaving a hole behind.
  3. grouping       rings (ink that circles the centre), text runs (chains of glyph-sized pieces of one colour),
                    repeated look-alikes, mirror-symmetric pairs, and finally the designer-grouping model learned from
                    the <g> structure of real SVG files (grouping_weights.json, trained on 816 external files).
                    Groups are made contiguous in drawing order only where that cannot change the picture.
Two-tone line art is handed to LineArtLayering (rings / text band / emblem parts).
"""
from __future__ import annotations
from typing import Dict, List
import cv2
import numpy as np
from skimage.color import rgb2lab, lab2rgb

from .lineart import _fill_holes, _hu, _ring_band, _hex, LineArtLayering


def is_detailed(rgb: np.ndarray, min_regions: int = 25) -> bool:
    """route detailed art here: many separate colour regions after a coarse quantisation."""
    lab = rgb2lab(rgb).astype(np.float32)
    small = cv2.resize(lab, (min(256, rgb.shape[1]), min(256, rgb.shape[0])), interpolation=cv2.INTER_AREA)
    Z = small.reshape(-1, 3)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 1.0)
    _, lb, _ = cv2.kmeans(Z, 8, None, crit, 1, cv2.KMEANS_PP_CENTERS)
    L = lb.reshape(small.shape[:2])
    n = 0
    for c in range(8):
        k, cc, st, _ = cv2.connectedComponentsWithStats((L == c).astype(np.uint8), connectivity=8)
        n += int((st[1:, 4] >= 6).sum())
    return n >= min_regions


def _absorb_halos(lbl, lab, cen, K, max_frac=0.02, between=6.0, near=10.0):
    """thin bands of an in-between colour along an edge (blur, upscaling, JPEG ringing) are not shapes: give each of
    their pixels to the neighbouring region whose colour it is closest to, so the edge lands in the middle of the band.
    A band is absorbed only if it has no body (3x3 erosion removes > 80% of it) AND its colour lies between two of its
    neighbours' colours (or next to one of them); a real thin stroke has its own colour and stays."""
    H, W = lbl.shape
    max_area = max(30, int(max_frac * H * W))
    for c in range(len(cen)):
        n, cc, st, _ = cv2.connectedComponentsWithStats((lbl == c).astype(np.uint8), connectivity=8)
        for q in range(1, n):
            x, y, w, h, a = st[q]
            if a > max_area:
                continue
            y0, y1, x0, x1 = max(y - 1, 0), min(y + h + 1, H), max(x - 1, 0), min(x + w + 1, W)
            sub = lbl[y0:y1, x0:x1]
            frag = cc[y0:y1, x0:x1] == q
            if cv2.erode(frag.astype(np.uint8), K).sum() > 0.2 * a:
                continue
            ring = cv2.dilate(frag.astype(np.uint8), K).astype(bool) & ~frag
            nb = np.array([k for k in np.unique(sub[ring]) if k != c])
            if not len(nb):
                continue
            col = lab[y0:y1, x0:x1][frag].mean(0)
            ok = min(np.linalg.norm(col - cen[k]) for k in nb) < near
            if not ok and len(nb) > 1:
                for i in range(len(nb)):
                    for j in range(i + 1, len(nb)):
                        a_, b_ = cen[nb[i]], cen[nb[j]]
                        v = b_ - a_
                        t = np.clip((col - a_) @ v / max(float(v @ v), 1e-9), 0, 1)
                        if np.linalg.norm(col - (a_ + t * v)) < between:
                            ok = True
                            break
                    if ok:
                        break
            if not ok:
                continue
            px = lab[y0:y1, x0:x1][frag]
            d = np.stack([np.linalg.norm(px - cen[k], axis=1) for k in nb], 1)
            sub[frag] = nb[np.argmin(d, 1)]


def palette_labels(rgb, tol=2.5, kmax=24, min_piece=6, tail=None, halo=False):
    """label map with an adaptive palette; returns (labels, palette_rgb).
    tail: max share of flat pixels allowed above 2*tol (a whole region one shade off -- e.g. a light face merged into a
    darker rim at dE 9 -- passes the mean / 99.7% tests but not this one). None = off."""
    cv2.setRNGSeed(0)                                             # deterministic k-means (reproducible results)
    H, W = rgb.shape[:2]
    lab = rgb2lab(rgb).astype(np.float32).reshape(-1, 3)
    g = cv2.Laplacian(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), cv2.CV_32F)
    flat = (np.abs(g) < 8).reshape(-1)                            # palette error is judged away from edges
    sub = lab[:: max(1, len(lab) // 60000)]
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.2)
    cen = None
    for k in range(2, kmax + 1):
        _, _, cen = cv2.kmeans(sub, k, None, crit, 2, cv2.KMEANS_PP_CENTERS)
        d = np.min(np.stack([np.linalg.norm(lab[flat] - c, axis=1) for c in cen], 1), 1)
        if d.mean() < tol and np.percentile(d, 99.7) < 4 * tol and (not tail or np.mean(d > 2 * tol) < tail):   # small details must get their own colour too
            break
    lbl = np.argmin(np.stack([np.linalg.norm(lab - c, axis=1) for c in cen], 1), 1).reshape(H, W)
    # absorb anti-aliasing specks into the neighbour they touch most
    K = np.ones((3, 3), np.uint8)
    for _ in range(3):
        changed = False
        for c in range(len(cen)):
            n, cc, st, _ = cv2.connectedComponentsWithStats((lbl == c).astype(np.uint8), connectivity=8)
            for q in np.nonzero(st[1:, 4] < min_piece)[0] + 1:
                x, y, w, h, _ = st[q]
                y0, y1, x0, x1 = max(y - 1, 0), min(y + h + 1, H), max(x - 1, 0), min(x + w + 1, W)
                frag = cc[y0:y1, x0:x1] == q
                ring = cv2.dilate(frag.astype(np.uint8), K).astype(bool) & ~frag
                if ring.any():
                    lbl[y0:y1, x0:x1][frag] = np.bincount(lbl[y0:y1, x0:x1][ring]).argmax(); changed = True
        if not changed:
            break
    if halo:
        _absorb_halos(lbl, lab.reshape(H, W, 3), cen, K)
    pal = np.clip(lab2rgb(cen.reshape(1, -1, 3).astype(np.float64)).reshape(-1, 3) * 255, 0, 255)
    # exact region colour = median of its pixels (palette centres are averages over anti-aliasing too)
    for c in range(len(cen)):
        core = cv2.erode((lbl == c).astype(np.uint8), K).astype(bool)
        if core.sum() > 20:
            pal[c] = np.median(rgb[core], 0)
    return lbl, pal


class DesignerLayering:
    def __init__(self, namer=None, tol=2.5, kmax=24, min_piece=6, group_model=None, group_thresh=None, gradients=True, grad_rms=7.0):
        self.namer, self.tol, self.kmax, self.min_piece = namer, tol, kmax, min_piece
        self.gradients, self.grad_rms = gradients, grad_rms
        self.ill_min = 15                                         # regions in a dense cluster that make an illustration
        self.group_model, self.group_thresh = group_model, group_thresh

    # ---------------------------------------------------------------- naming (optional CLIP)
    def _name(self, rgb, mask, fallback):
        if self.namer is None:
            return fallback
        try:
            lab, p = self.namer.name(rgb, mask)
            return lab if p >= 0.35 and lab not in ("shape", "icon", "circle", "button", "pattern") else fallback
        except Exception:
            return fallback

    def generate(self, rgb: np.ndarray) -> Dict:
        from .lineart import detect_lineart
        tones = detect_lineart(rgb)
        if tones is not None:
            return LineArtLayering(namer=self.namer).generate(rgb, tones)
        from .progressive import smooth_path_d
        H, W = rgb.shape[:2]
        lbl, pal = palette_labels(rgb, self.tol, self.kmax, self.min_piece)
        # background colour: the one owning most of the canvas border
        border = np.r_[lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]
        bgc = int(np.bincount(border, minlength=len(pal)).argmax())

        # regions --------------------------------------------------------------------------------
        regs = []
        for c in range(len(pal)):
            # background colour 4-connected (dual of 8-connected strokes): the inside of a thin outline stays inside
            n, cc, st, _ = cv2.connectedComponentsWithStats((lbl == c).astype(np.uint8), connectivity=4 if c == bgc else 8)
            for q in range(1, n):
                x, y, w, h, a = st[q]
                if a < self.min_piece:
                    continue
                m = cc == q
                if c == bgc and (x == 0 or y == 0 or x + w == W or y + h == H):
                    continue                                       # the canvas background itself
                regs.append({"color": c, "mask": m, "box": (x, y, w, h), "area": int(a)})
        if self.gradients:
            regs = self._merge_gradients(regs, rgb, pal)
        for r in regs:
            r["full"] = _fill_holes(r["mask"])                    # the whole shape (holes are drawn by shapes on top)
            r["farea"] = int(r["full"].sum())
        regs.sort(key=lambda r: -r["farea"])                      # big whole shapes behind, what sits in them on top
        # seam-free: each shape extends 1px under the shapes drawn after it
        later = np.zeros((H, W), bool)
        K = np.ones((3, 3), np.uint8)
        for r in reversed(regs):
            r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K).astype(bool) & later)
            later |= r["full"]

        return self._emit(regs, rgb, pal, bgc)

    use_learned = True

    def _extra_groups(self, regs, rgb, free, shape):
        return []

    def _first_groups(self, regs, rgb, free, shape):
        return []

    def _after_grouping(self, regs, groups):
        pass

    def _emit(self, regs, rgb, pal, bgc, mode="designer"):
        """group, order and write the SVG. regs must be in a render-valid drawing order (back to front), each with
        mask (visible), full (whole shape), farea, box, color, draw."""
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
        byid = {g["id"]: g for g in groups}
        taken = set(owner)

        def bbox(mem):
            b = np.array([regs[k]["box"] for k in mem]); return b[:, 0].min(), b[:, 1].min(), (b[:, 0] + b[:, 2]).max(), (b[:, 1] + b[:, 3]).max()
        merged_away = set()
        for g in sorted(groups, key=lambda g: -len(g["members"])):
            if g["id"] in merged_away:
                continue
            mem = list(g["members"])
            new = None
            for _ in range(6):
                new, bad = arrange_group(order, mem, masks)
                if new is not None:
                    break
                big = max(regs[k]["farea"] for k in mem)
                add = set()
                for k in bad:
                    o = owner.get(k)
                    if o is None:
                        # a free shape that can go neither below nor above the group is painted on it (letter hole,
                        # detail on an object): it joins the group if it is not larger than the group's largest member
                        if regs[k]["farea"] <= big:
                            add.add(k)
                    elif o != g["id"] and o not in merged_away and byid[o] not in made:
                        # another pending group interlocked with this one: merge if it lies inside this group's box
                        # or both are plain objects from the learned grouping
                        g2 = byid[o]; X0, Y0, X1, Y1 = bbox(mem); x0, y0, x1, y1 = bbox(g2["members"])
                        inside = x0 >= X0 - 2 and y0 >= Y0 - 2 and x1 <= X1 + 2 and y1 <= Y1 + 2
                        if inside or (g.get("kind") == "object" and g2.get("kind") == "object"):
                            add |= set(g2["members"]); merged_away.add(o)
                if not add:
                    break
                mem = sorted(set(mem) | add)
            if new is not None:
                g["members"] = mem
                for k in mem:
                    owner[k] = g["id"]
                taken |= set(mem)
                order = new; made.append(g)
        gid_of = {}
        for g in made:
            for k in g["members"]:
                gid_of[k] = g
        body, els, open_g, defs = [], [], None, []
        for pos, k in enumerate(order):
            r = regs[k]
            d = smooth_path_d(r["draw"])
            if not d:
                continue
            g = gid_of.get(k)
            if g is not open_g:
                if open_g is not None:
                    body.append("    </g>")
                if g is not None:
                    body.append(f'    <g id="{g["id"]}" data-role="object" data-object="{g["label"]}">')
                open_g = g
            ind = "      " if g is not None else "    "
            am = ' data-amodal="1"' if r.get("completed") else ""
            body.append(f'{ind}<path id="shape_{pos + 1}"{am} d="{d}" fill="{self._fill(r, pal, defs)}"/>')
        if open_g is not None:
            body.append("    </g>")
        bg = f'  <g id="background" data-role="stage"><rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(pal[bgc])}"/></g>'
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        dd = ["  <defs>" + "".join(defs) + "</defs>"] if defs else []
        svg = "\n".join([head, *dd, bg, '  <g id="artwork" data-role="stage">', *body, "  </g>", "</svg>"])
        # elements for the demo / benchmark: one per group, one per ungrouped shape
        for g in made:
            un = np.zeros((H, W), bool)
            for k in g["members"]:
                un |= regs[k]["draw"]
            paths = "".join(f'<path d="{smooth_path_d(regs[k]["draw"])}" fill="{self._fill(regs[k], pal, defs)}"/>' for k in sorted(g["members"], key=order.index))
            els.append({"svg": paths, "kind": g["label"], "name": g["id"], "source": mode, "completed": any(regs[k].get("completed") for k in g["members"]), "mask": un,
                        "vis": un, "fill": "#000", "background": False, "group": None})
        dropped = [g["id"] for g in groups if g not in made and g["id"] not in merged_away]
        stats = {"mode": mode, "dropped_groups": dropped, "palette": len(pal), "n_shapes": len(regs), "n_groups": len(made),
                 "grouped_shapes": int(sum(len(g["members"]) for g in made)),
                 "groups": {g["id"]: {"label": g["label"], "shapes": len(g["members"])} for g in made}}
        trace = [{"t": 0, "svg": svg}]
        return {"svg": svg, "elements": els, "segments": [], "stats": stats, "trace": trace}

    # ---------------------------------------------------------------- gradients
    @staticmethod
    def _fit_grad(rgb, mask):
        """least-squares linear colour ramp over a region: (rms, (p0, p1, c0, c1)) or (rms, None)."""
        ys, xs = np.nonzero(mask)
        if len(xs) > 6000:
            sel = np.random.default_rng(0).choice(len(xs), 6000, replace=False); ys, xs = ys[sel], xs[sel]
        C = rgb[ys, xs].astype(np.float64)
        A = np.stack([np.ones_like(xs), xs, ys], 1).astype(np.float64)
        coef, *_ = np.linalg.lstsq(A, C, rcond=None)
        G = coef[1:].T                                            # per-channel gradient (3x2)
        d = G[np.argmax(np.linalg.norm(G, axis=1))]
        if np.linalg.norm(d) < 1e-6:
            return 1e9, None
        d = d / np.linalg.norm(d)
        t = xs * d[0] + ys * d[1]
        t0, t1 = float(t.min()), float(t.max())
        if t1 - t0 < 2:
            return 1e9, None
        B = np.stack([np.ones_like(t), t], 1).astype(np.float64)
        k, *_ = np.linalg.lstsq(B, C, rcond=None)
        rms = float(np.sqrt(((B @ k - C) ** 2).mean()))
        c0, c1 = np.clip(k[0] + k[1] * t0, 0, 255), np.clip(k[0] + k[1] * t1, 0, 255)
        nrm = np.array([-d[1], d[0]]); off = float(xs.mean() * nrm[0] + ys.mean() * nrm[1])
        p0 = (d[0] * t0 + off * nrm[0], d[1] * t0 + off * nrm[1]); p1 = (d[0] * t1 + off * nrm[0], d[1] * t1 + off * nrm[1])
        return rms, (p0, p1, c0, c1)

    def _merge_gradients(self, regs, rgb, pal):
        """adjacent regions whose colours form one smooth ramp become ONE shape with a linear gradient (greedy,
        closest colours first; a merge is kept only if one ramp explains the union within grad_rms)."""
        H, W = rgb.shape[:2]
        if len(regs) < 2 or len(regs) > 1500:
            return regs
        R = -np.ones((H, W), int)
        for i, r in enumerate(regs):
            R[r["mask"]] = i
        pairs = set()
        for a_, b_ in ((R[:, :-1], R[:, 1:]), (R[:-1], R[1:])):
            m = (a_ >= 0) & (b_ >= 0) & (a_ != b_)
            for a, b in zip(a_[m].tolist(), b_[m].tolist()):
                pairs.add((min(a, b), max(a, b)))
        lab = rgb2lab(np.clip(pal / 255.0, 0, 1).reshape(1, -1, 3)).reshape(-1, 3)
        alive = {i: {"mask": r["mask"], "colors": {r["color"]}} for i, r in enumerate(regs)}
        parent = list(range(len(regs)))

        def f(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        cand = sorted(pairs, key=lambda p: np.linalg.norm(lab[regs[p[0]]["color"]] - lab[regs[p[1]]["color"]]))
        for a, b in cand:
            ra, rb = f(a), f(b)
            if ra == rb:
                continue
            if min(np.linalg.norm(lab[x] - lab[y]) for x in alive[ra]["colors"] for y in alive[rb]["colors"]) > 18:
                continue
            un = alive[ra]["mask"] | alive[rb]["mask"]
            rms, prm = self._fit_grad(rgb, un)
            if prm is None or rms > self.grad_rms:
                continue
            parent[rb] = ra
            alive[ra] = {"mask": un, "colors": alive[ra]["colors"] | alive[rb]["colors"], "grad": prm}
            del alive[rb]
        out = []
        for i, a in alive.items():
            r = dict(regs[i]); r["mask"] = a["mask"]
            ys, xs = np.nonzero(a["mask"])
            r["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)); r["area"] = int(a["mask"].sum())
            if "grad" in a:
                r["grad"] = a["grad"]
            out.append(r)
        return out

    def _fill(self, r, pal, defs):
        if "grad" not in r:
            return _hex(pal[r["color"]])
        if "grad_id" not in r:
            r["grad_id"] = f"grad{len(defs) + 1}"
            (x1, y1), (x2, y2), c0, c1 = r["grad"]
            defs.append(f'<linearGradient id="{r["grad_id"]}" gradientUnits="userSpaceOnUse" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}">'
                        f'<stop offset="0" stop-color="{_hex(c0)}"/><stop offset="1" stop-color="{_hex(c1)}"/></linearGradient>')
        return f'url(#{r["grad_id"]})'

    # ---------------------------------------------------------------- grouping
    def _group(self, regs, rgb, shape):
        H, W = shape
        n = len(regs)
        free = set(range(n))
        groups: List[Dict] = self._first_groups(regs, rgb, free, shape)
        tiny = max(12, int(0.00005 * H * W))                       # specks never form groups of their own
        c = np.array([W / 2, H / 2])
        # 1) rings
        for k in range(n):
            if regs[k]["area"] > 0.002 * H * W and _ring_band(regs[k]["mask"], c) is not None:
                groups.append({"id": f"ring_{len([g for g in groups if g['label'] == 'ring']) + 1}", "label": "ring", "members": [k], "kind": "ring"})
                free.discard(k)
        # 2) text runs: chains of glyph-sized pieces of one colour, similar height, close together
        glyph = [k for k in free if regs[k]["box"][3] <= 0.09 * H and regs[k]["farea"] < 0.01 * H * W and regs[k]["farea"] >= tiny
                 and max(regs[k]["box"][2], regs[k]["box"][3]) / max(min(regs[k]["box"][2], regs[k]["box"][3]), 1) < 5]   # no thin arcs/rules
        # a letter sits on ONE background (the region around it); posterised photo fragments border many regions
        Rm = -np.ones((H, W), np.int32)
        for k in range(n):
            Rm[regs[k]["mask"]] = k
        K5 = np.ones((5, 5), np.uint8)
        def on_one_ground(k):
            x, y, w, h = regs[k]["box"]
            y0, y1, x0, x1 = max(0, y - 3), min(H, y + h + 3), max(0, x - 3), min(W, x + w + 3)
            f_ = regs[k]["full"][y0:y1, x0:x1]
            ring = cv2.dilate(f_.astype(np.uint8), K5).astype(bool) & ~f_
            nb = Rm[y0:y1, x0:x1][ring]
            nb = nb[nb >= 0]
            return len(nb) > 0 and np.bincount(nb).max() >= 0.7 * len(nb)
        glyph = [k for k in glyph if on_one_ground(k)]
        plab = rgb2lab(np.clip(np.array([np.median(rgb[regs[k]["mask"]], 0) for k in range(n)]) / 255.0, 0, 1).reshape(1, -1, 3)).reshape(-1, 3) if n else np.zeros((0, 3))
        same_col = lambda a, b: np.linalg.norm(plab[a] - plab[b]) < 22
        parent = {k: k for k in glyph}
        def f(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for i in range(len(glyph)):
            a = glyph[i]; xa, ya, wa, ha = regs[a]["box"]
            for j in range(i + 1, len(glyph)):
                b = glyph[j]; xb, yb, wb, hb = regs[b]["box"]
                if not same_col(a, b) or min(ha, hb) / max(ha, hb) < 0.45:
                    continue
                gx = max(0, max(xa, xb) - min(xa + wa, xb + wb)); gy = max(0, max(ya, yb) - min(ya + ha, yb + hb))
                if np.hypot(gx, gy) < 0.9 * max(ha, hb):
                    parent[f(a)] = f(b)
        # second pass: letter-spaced text (ring captions) - same colour and height, within 2.5 heights
        for i in range(len(glyph)):
            a = glyph[i]; xa, ya, wa, ha = regs[a]["box"]
            for j in range(i + 1, len(glyph)):
                b = glyph[j]
                if f(a) == f(b) or not same_col(a, b):
                    continue
                xb, yb, wb, hb = regs[b]["box"]
                if min(ha, hb) / max(ha, hb) < 0.6:
                    continue
                gx = max(0, max(xa, xb) - min(xa + wa, xb + wb)); gy = max(0, max(ya, yb) - min(ya + ha, yb + hb))
                if np.hypot(gx, gy) < 2.5 * max(ha, hb):
                    parent[f(a)] = f(b)
        chains = {}
        for k in glyph:
            chains.setdefault(f(k), []).append(k)
        # words of one caption (e.g. two words on an arc) -> one text run: similar colour and height, gap < 4 heights
        size = lambda k: max(regs[k]["box"][2], regs[k]["box"][3])
        cl = [m for m in chains.values() if len(m) >= 3]
        merged = True
        while merged:
            merged = False
            for i in range(len(cl)):
                for j in range(i + 1, len(cl)):
                    A, B = cl[i], cl[j]
                    ha, hb = np.median([regs[k]["box"][3] for k in A]), np.median([regs[k]["box"][3] for k in B])
                    if min(ha, hb) / max(ha, hb) < 0.7 or np.linalg.norm(np.median(plab[A], 0) - np.median(plab[B], 0)) > 15:
                        continue
                    gap = min(np.hypot(max(0, max(regs[a]["box"][0], regs[b]["box"][0]) - min(regs[a]["box"][0] + regs[a]["box"][2], regs[b]["box"][0] + regs[b]["box"][2])),
                                       max(0, max(regs[a]["box"][1], regs[b]["box"][1]) - min(regs[a]["box"][1] + regs[a]["box"][3], regs[b]["box"][1] + regs[b]["box"][3])))
                              for a in A for b in B)
                    if gap < 4 * max(ha, hb):
                        cl[i] = A + B; del cl[j]; merged = True
                        break
                if merged:
                    break
        chains = {m[0]: m for m in cl}
        for key, mem in chains.items():
            med = np.median([size(k) for k in mem])
            chains[key] = [k for k in mem if size(k) <= 2.5 * med]       # a rule or arc caught in the run is not a letter
        t = 0
        for mem in chains.values():
            if len(mem) >= 4:
                t += 1
                groups.append({"id": f"text_{t}", "label": "text", "members": sorted(mem), "kind": "text"})
                free -= set(mem)
        # 2b) illustrations: a dense cluster of many small regions (a photo-like or textured part) is ONE object
        small = [k for k in free if regs[k]["farea"] < 0.004 * H * W]
        if len(small) >= self.ill_min:
            K5 = np.ones((5, 5), np.uint8)
            canvas = np.zeros((H, W), np.int32)
            for k in small:
                canvas[regs[k]["mask"]] = k + 1
            blob = cv2.morphologyEx((canvas > 0).astype(np.uint8), cv2.MORPH_CLOSE, K5)
            nb, bl = cv2.connectedComponents(blob, connectivity=8)
            ill = 0
            for q in range(1, nb):
                mem = sorted(set(np.unique(canvas[(bl == q) & (canvas > 0)]) - 1))
                mem = [k for k in mem if k in free]
                if len(mem) >= self.ill_min:
                    ill += 1
                    un = np.any([regs[k]["mask"] for k in mem], 0)
                    # pull in larger shapes lying inside the cluster's outline too
                    hull = _fill_holes(cv2.morphologyEx(un.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool))
                    mem += [k for k in free if k not in mem and (regs[k]["full"] & hull).sum() > 0.9 * regs[k]["farea"]]
                    lab = self._name(rgb, un, "illustration")
                    groups.append({"id": f"{lab.replace(' ', '_')}_{ill}", "label": lab, "members": sorted(set(mem)), "kind": "illustration"})
                    free -= set(mem)
        # 3) repeated look-alikes (same colour, same shape and size), not text
        fr = sorted(free)
        hu = {k: _hu(regs[k]["full"]) for k in fr}
        used = set()
        rep = 0
        for i in fr:
            if i in used or regs[i]["farea"] < max(30, tiny):
                continue
            mates = [j for j in fr if j != i and j not in used and regs[j]["color"] == regs[i]["color"]
                     and min(regs[i]["farea"], regs[j]["farea"]) / max(regs[i]["farea"], regs[j]["farea"]) > 0.8
                     and np.abs(hu[i] - hu[j]).sum() < 0.5]
            if len(mates) >= 2:
                rep += 1
                mem = [i] + mates
                used.update(mem)
                groups.append({"id": f"repeated_{rep}", "label": self._name(rgb, np.any([regs[k]["mask"] for k in mem], 0), "repeated"), "members": mem, "kind": "repeated"})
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
                col = tuple(int(v) for v in np.median(rgb[regs[k]["mask"]], 0))
                descs.append(shape_desc(regs[k]["full"], regs[k]["mask"], col, z, "visible_path"))
            o = 0
            for g in predict_groups(descs, model, self.group_thresh):
                mem = [rest[i] for i in g]
                o += 1
                un = np.any([regs[k]["mask"] for k in mem], 0)
                lab = self._name(rgb, un, "object")
                groups.append({"id": f"{lab.replace(' ', '_')}_{o}", "label": lab, "members": mem, "kind": "object"})
        return groups
