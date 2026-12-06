"""
Designer-style layers for LINE ART (two-tone logos, seals, emblems: ink on paper).

Colour segmentation cannot separate parts of line art: everything is the same ink. Here the ink is decomposed the way a
designer builds such a logo:
  1. rings        - ink that runs (almost) all the way round the centre: the outer border, the inner circle, ...
                    A ring that has content attached on its inside (the emblem touching the inner circle) is cut free.
  2. text band    - pieces between two rings: look-alike ornaments (repeated symbols) form ONE group, the remaining
                    glyphs are text, split into runs at the ornaments / large gaps, all inside one "text" group.
  3. emblem       - pieces inside the innermost ring. Large connected drawings are split into parts at their narrow
                    necks (minima rule: watershed on the distance transform of the filled silhouette), so a pot, the
                    lotus under it and the book below become separate parts. Small pieces lying inside a part (veins,
                    a wheel on the pot, lines on the book) join that part. The remaining satellites are grouped:
                    radial strokes -> "rays", spatial clusters -> parts, mirror-symmetric clusters (left/right wheat
                    ears) -> ONE group.
Every group is a <g data-role="object"> holding exact vector outlines (sub-pixel Beziers with holes) of its ink.
Line-art ink does not overlap, so group order never changes the picture: groups are ordered outside-in, top-down.
Parts are named by CLIP when a namer is given (otherwise by their structural role).
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from skimage.color import rgb2lab


# ------------------------------------------------------------------------------------------------ detection
def detect_lineart(rgb: np.ndarray, min_components: int = 25) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """(paper_rgb, ink_rgb) if the image is two-tone line art with many separate ink pieces, else None."""
    lab = rgb2lab(rgb).reshape(-1, 3).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, lbl, cen = cv2.kmeans(lab[:: max(1, len(lab) // 40000)], 2, None, crit, 2, cv2.KMEANS_PP_CENTERS)
    if np.linalg.norm(cen[0] - cen[1]) < 40:
        return None
    d = np.stack([np.linalg.norm(lab - c, axis=1) for c in cen], 1)
    near = (d.min(1) < 12).mean()
    # anti-aliased edge pixels lie on the segment between the two colours
    t = ((lab - cen[0]) @ (cen[1] - cen[0])) / float((cen[1] - cen[0]) @ (cen[1] - cen[0]))
    on_seg = np.linalg.norm(lab - (cen[0] + np.clip(t, -0.5, 1.5)[:, None] * (cen[1] - cen[0])), axis=1) < 10
    if near < 0.8 or on_seg.mean() < 0.97:
        return None
    k = np.bincount(np.argmin(d, 1), minlength=2)
    paper, ink = (0, 1) if k[0] >= k[1] else (1, 0)
    m = _ink_mask(rgb, cen[paper], cen[ink])
    if m.mean() > 0.45:
        return None
    n = cv2.connectedComponents(m.astype(np.uint8), connectivity=8)[0] - 1
    if n < min_components:
        return None
    to_rgb = lambda c: np.clip(cv2.cvtColor(c.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).ravel() * 255, 0, 255)
    return to_rgb(cen[paper]), to_rgb(cen[ink])


def _ink_mask(rgb, paper_lab, ink_lab):
    lab = rgb2lab(rgb).astype(np.float32)
    v = ink_lab - paper_lab
    t = ((lab - paper_lab) @ v) / float(v @ v)
    return t > 0.5


def _ink_cov(rgb, paper_rgb, ink_rgb):
    """per-pixel ink coverage 0..1 (anti-aliased edge pixels are a paper/ink mix)"""
    lab = rgb2lab(rgb).astype(np.float32)
    p = rgb2lab(np.asarray(paper_rgb, float).reshape(1, 1, 3) / 255.0).ravel().astype(np.float32)
    v = rgb2lab(np.asarray(ink_rgb, float).reshape(1, 1, 3) / 255.0).ravel().astype(np.float32) - p
    return np.clip(((lab - p) @ v) / float(v @ v), 0, 1)


def _hex(c):
    return "#%02x%02x%02x" % tuple(int(round(float(v))) for v in c)


# ------------------------------------------------------------------------------------------------ geometry helpers
def _polar(mask, c):
    ys, xs = np.nonzero(mask)
    r = np.hypot(xs - c[0], ys - c[1])
    a = (np.degrees(np.arctan2(xs - c[0], -(ys - c[1]))) + 360) % 360          # 0 = 12 o'clock, clockwise
    return r, a


def _ring_band(mask, c, bins=90, occ=0.85):
    """radius interval where this ink covers >= occ of all directions (a circle drawn round the centre), else None."""
    r, a = _polar(mask, c)
    if len(r) < 50:
        return None
    rmax = int(r.max()) + 2
    abin = (a / (360 / bins)).astype(int) % bins
    occ_r = np.zeros(rmax)
    for rr in range(rmax):
        sel = np.abs(r - rr) <= max(1.5, 0.012 * rr)
        if sel.sum() >= bins * 0.5:
            occ_r[rr] = len(np.unique(abin[sel])) / bins
    good = np.nonzero(occ_r >= occ)[0]
    if not len(good):
        return None
    # the strongest contiguous run of covered radii
    runs, s = [], good[0]
    for p, q in zip(good[:-1], good[1:]):
        if q != p + 1:
            runs.append((s, p)); s = q
    runs.append((s, good[-1]))
    lo, hi = max(runs, key=lambda t: occ_r[t[0]:t[1] + 1].sum())
    return float(lo) - 1.5, float(hi) + 1.5


def _hu(mask):
    m = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    h = cv2.HuMoments(m).ravel()[:4]
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)


def _elong(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return 1.0, np.array([0.0, 1.0])
    pts = np.stack([xs, ys], 1).astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
    ev, evec = np.linalg.eigh(np.cov(pts.T))
    return float(max(w, h) / max(min(w, h), 1.0)), evec[:, 1]


def _fill_holes(m):
    h, w = m.shape
    ff = np.pad(m.astype(np.uint8), 1)
    mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 2)
    return (ff[1:-1, 1:-1] != 2)


def _split_at_necks(sil, min_frac=0.05, merge_ratio=0.75):
    """parts of a filled silhouette, split at narrow necks: watershed of the distance transform, then regions whose
    shared border is wide compared with their thickness are merged back (only true necks stay cuts)."""
    from scipy import ndimage as ndi
    from skimage.segmentation import watershed
    from skimage.feature import peak_local_max
    dist = ndi.distance_transform_edt(sil)
    H, W = sil.shape
    md = max(4, int(0.06 * max(H, W)))
    pk = peak_local_max(ndi.gaussian_filter(dist, 2), min_distance=md, labels=sil.astype(int), exclude_border=False)
    if len(pk) <= 1:
        return [sil]
    mk = np.zeros(sil.shape, int)
    for i, (y, x) in enumerate(pk):
        mk[y, x] = i + 1
    lab = watershed(-dist, mk, mask=sil)
    regions = {i: lab == i for i in range(1, lab.max() + 1) if (lab == i).any()}
    thick = {i: float(dist[m].max()) for i, m in regions.items()}
    changed = True
    while changed and len(regions) > 1:
        changed = False
        keys = sorted(regions, key=lambda i: regions[i].sum())
        for i in keys:
            # neighbours and shared border length
            dil = cv2.dilate(regions[i].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            best, bj = 0.0, None
            for j in regions:
                if j == i:
                    continue
                shared = float((dil & regions[j]).sum())
                if shared == 0:
                    continue
                ratio = shared / (2 * min(thick[i], thick[j]) + 1e-6)
                small = regions[i].sum() < min_frac * sil.sum()
                if (ratio > merge_ratio or small) and ratio > best:
                    best, bj = ratio, j
            if bj is not None:
                regions[bj] = regions[bj] | regions[i]; thick[bj] = max(thick[bj], thick[i])
                del regions[i]; del thick[i]; changed = True
                break
    return list(regions.values())


# ------------------------------------------------------------------------------------------------ semantic part split
_DINO = None


def _dino_parts(mask, context, kmin=4, kmax=6, w_pos=0.6, min_frac=0.06, oversegment=False):
    """split one connected drawing into semantic parts: self-supervised DINOv2 patch features (+ position) of the drawing
    clustered with k-means, k chosen by the silhouette score; every ink pixel takes the label of its nearest centre
    (features bilinearly upsampled), and fragments smaller than min_frac go to the neighbouring part they touch most.
    Returns a list of masks (>= 1)."""
    global _DINO
    import torch, timm
    from PIL import Image
    ys, xs = np.nonzero(context)
    pad = 8
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
    S = 672
    if _DINO is None:
        _DINO = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=S).eval()
    crop = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8); crop[context[y0:y1, x0:x1]] = 0
    im = torch.tensor(np.array(Image.fromarray(crop).resize((S, S), Image.BICUBIC)) / 255., dtype=torch.float32).permute(2, 0, 1)[None]
    im = (im - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.no_grad():
        f = _DINO.forward_features(im)[0, 1:]
    g = S // 14
    f = torch.nn.functional.normalize(f, dim=-1).numpy().reshape(g, g, -1)
    mc = mask[y0:y1, x0:x1]
    cov = cv2.resize(mc.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) > 0.02
    if cov.sum() < 12:
        return [mask]
    pos = np.stack(np.nonzero(cov), 1) / g
    Z = np.hstack([f[cov], w_pos * pos]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    best = (-1.0, None, None)
    for k in range(kmin, kmax + 1):
        _, lb, cen = cv2.kmeans(Z, k, None, crit, 5, cv2.KMEANS_PP_CENTERS)
        lb = lb.ravel()
        if np.bincount(lb, minlength=k).min() < min_frac * len(lb):
            continue
        D = 1 - Z @ Z.T / (np.linalg.norm(Z, axis=1)[:, None] * np.linalg.norm(Z, axis=1)[None] + 1e-9)
        a = np.array([D[i, lb == lb[i]].mean() for i in range(len(lb))])
        b = np.array([min(D[i, lb == j].mean() for j in range(k) if j != lb[i]) for i in range(len(lb))])
        sil = float(np.mean((b - a) / np.maximum(a, b)))
        if oversegment:
            sil = k + 0.01 * sil                                  # largest valid k (parts are merged back by name)
        if sil > best[0]:
            best = (sil, k, cen)
    if best[1] is None:
        return [mask]
    k, cen = best[1], best[2]
    # per-pixel labels from bilinearly upsampled features + position
    py, px = np.nonzero(mc)
    gy, gx = py / mc.shape[0] * g - 0.5, px / mc.shape[1] * g - 0.5
    iy0, ix0 = np.clip(np.floor(gy).astype(int), 0, g - 1), np.clip(np.floor(gx).astype(int), 0, g - 1)
    iy1, ix1 = np.clip(iy0 + 1, 0, g - 1), np.clip(ix0 + 1, 0, g - 1)
    wy, wx = np.clip(gy - iy0, 0, 1)[:, None], np.clip(gx - ix0, 0, 1)[:, None]
    fp = (f[iy0, ix0] * (1 - wy) * (1 - wx) + f[iy0, ix1] * (1 - wy) * wx + f[iy1, ix0] * wy * (1 - wx) + f[iy1, ix1] * wy * wx)
    fp = fp / (np.linalg.norm(fp, axis=1, keepdims=True) + 1e-9)
    zp = np.hstack([fp, w_pos * np.stack([py / mc.shape[0], px / mc.shape[1]], 1)])
    lab = np.argmin(((zp[:, None, :] - cen[None]) ** 2).sum(-1), 1)
    L = -np.ones(mc.shape, int); L[py, px] = lab
    # clean: small fragments join the neighbouring part they touch most
    tot = mc.sum()
    for _ in range(3):
        for j in range(k):
            n, cc = cv2.connectedComponents((L == j).astype(np.uint8), connectivity=8)
            sizes = np.bincount(cc.ravel())
            big = sizes[1:].max() if n > 1 else 0
            for q in range(1, n):
                if sizes[q] >= max(0.25 * big, 0.01 * tot) and sizes[q] >= 0.02 * tot:
                    continue
                frag = cc == q
                ring = cv2.dilate(frag.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~frag & (L >= 0)
                if ring.any():
                    L[frag] = np.bincount(L[ring], minlength=k).argmax()
    out = []
    for j in range(k):
        m = np.zeros_like(mask)
        m[y0:y1, x0:x1] = L == j
        if m.sum() >= 0.01 * tot:
            out.append(m)
    return out or [mask]


# ------------------------------------------------------------------------------------------------ main
class LineArtLayering:
    VOCAB = ["pot", "vase", "lotus flower", "open book", "leaves", "wheat", "coconut", "sun rays", "wheel", "flower",
             "tree", "bird", "star", "person", "flame", "crown", "shield", "torch", "mountain", "water waves"]

    def __init__(self, namer=None, min_piece: int = 4):
        self.namer, self.min_piece = namer, min_piece

    # ---------------------------------------------------------------- naming
    def _name(self, mask, fallback, context=None, min_p=0.35):
        """CLIP name of a part. With context, the rest of the drawing is shown faintly around it (a pot neck is
        recognised as part of a pot, not as a loose stroke)."""
        if self.namer is None:
            return fallback, 0.0
        try:
            ys, xs = np.nonzero(mask if context is None else (context | mask))
            if len(xs) < 20:
                return fallback, 0.0
            pad = 6
            y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad + 1, max(xs.min() - pad, 0), xs.max() + pad + 1
            crop = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
            if context is not None:
                crop[context[y0:y1, x0:x1]] = 215
            crop[mask[y0:y1, x0:x1]] = 0
            lab, p = self._clip(crop)
            return (lab, p) if p >= min_p else (fallback, p)
        except Exception:
            return fallback, 0.0

    def _clip(self, crop):
        import torch
        from PIL import Image
        n = self.namer
        if not hasattr(self, "_txt"):
            with torch.no_grad():
                t = n.proc(text=[f"a black and white line drawing of a {v}" for v in self.VOCAB], return_tensors="pt", padding=True).to(n.device)
                self._txt = torch.nn.functional.normalize(n.model.get_text_features(**t), dim=-1)
        with torch.no_grad():
            im = n.proc(images=Image.fromarray(crop), return_tensors="pt").to(n.device)
            f = torch.nn.functional.normalize(n.model.get_image_features(**im), dim=-1)
            p = (100 * f @ self._txt.T).softmax(-1)[0].cpu().numpy()
        k = int(p.argmax())
        return self.VOCAB[k], float(p[k])

    # ---------------------------------------------------------------- pipeline
    def generate(self, rgb: np.ndarray, tones=None) -> Dict:
        from .progressive import smooth_path_d
        H, W = rgb.shape[:2]
        tones = tones or detect_lineart(rgb, min_components=1)
        paper, ink_c = tones
        ink = _ink_mask(rgb, rgb2lab(paper.reshape(1, 1, 3) / 255.0).ravel().astype(np.float32),
                        rgb2lab(ink_c.reshape(1, 1, 3) / 255.0).ravel().astype(np.float32))
        far = ~cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if far.sum() > 50:
            paper = np.median(rgb[far], 0)
        core = cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if core.sum() > 50:
            ink_c = np.median(rgb[core], 0)
        cov = _ink_cov(rgb, paper, ink_c)
        # faint hairlines never reach 50% ink on any pixel: hysteresis -- weak ink (> 12%) is kept where its connected
        # piece also has some clear ink (> 25%), so paper noise stays paper and a hairline stays one unbroken piece
        weak = (cov > 0.12).astype(np.uint8)
        nw, lw, _, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
        strong_ids = np.unique(lw[cov > 0.25])
        ink = np.isin(lw, strong_ids[strong_ids > 0])
        n, lab, st, cen = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        comps = [lab == i for i in range(1, n) if st[i, 4] >= self.min_piece]
        # centre: middle of the widest piece's box (the border of a seal), else image centre
        big = max(range(1, n), key=lambda i: st[i, 2] * st[i, 3]) if n > 1 else None
        c = np.array([st[big, 0] + st[big, 2] / 2, st[big, 1] + st[big, 3] / 2]) if big and st[big, 2] > 0.5 * W else np.array([W / 2, H / 2])
        if big and st[big, 2] > 0.5 * W:                         # refine: centroid of the area the border encloses
            ys, xs = np.nonzero(_fill_holes(lab == big))
            c = np.array([xs.mean(), ys.mean()])

        # 1) rings ------------------------------------------------------------------------------
        rings, rest = [], []
        for m in comps:
            band = _ring_band(m, c) if m.sum() > 0.002 * H * W else None
            if band is None:
                rest.append(m); continue
            r, _ = _polar(m, c)
            ys, xs = np.nonzero(m)
            tol = 0.03 * band[1]                                 # a hand-drawn / off-centre circle wobbles a little
            band = (band[0] - tol, band[1] + tol)
            inside = r < band[0]
            if inside.sum() < 0.05 * len(r):                     # nothing attached on the inside: the whole piece is a ring
                rings.append({"mask": m, "band": band}); continue
            ringm = np.zeros_like(m); keep = ~inside
            ringm[ys[keep], xs[keep]] = True
            rings.append({"mask": ringm, "band": band})
            inner = m & ~ringm
            k, l2 = cv2.connectedComponents(inner.astype(np.uint8), connectivity=8)
            rest += [l2 == i for i in range(1, k) if (l2 == i).sum() >= self.min_piece]
        keep = []
        for m in rest:                                           # arc fragments of a ring (cut off at junctions) go back to it
            r, _ = _polar(m, c)
            hit = [rg for rg in rings if ((r >= rg["band"][0]) & (r <= rg["band"][1])).mean() > 0.8]
            if hit:
                hit[0]["mask"] = hit[0]["mask"] | m
            else:
                keep.append(m)
        rest = keep
        rings.sort(key=lambda d: -d["band"][1])
        groups: List[Dict] = []
        for i, rg in enumerate(rings):
            groups.append({"id": "outer_border" if i == 0 else ("inner_ring" if i == 1 else f"ring_{i + 1}"),
                           "label": "border" if i == 0 else "ring", "role": "ring", "masks": [rg["mask"]]})
        inner_r = rings[-1]["band"][0] if rings else np.inf
        outer_r = rings[0]["band"][1] if rings else np.inf

        # 2) split pieces by region ------------------------------------------------------------
        band_p, centre_p, outside_p = [], [], []
        for m in rest:
            ys, xs = np.nonzero(m)
            rc = np.hypot(xs.mean() - c[0], ys.mean() - c[1])
            (centre_p if rc < inner_r else band_p if (len(rings) >= 2 and rc < outer_r) else outside_p).append(m)
        if len(rings) < 2:                                       # no text band without two rings
            centre_p += band_p; band_p = []

        # 3) text band: ornaments + text runs --------------------------------------------------
        if band_p:
            groups += self._text_band(band_p, c)
        # 4) emblem ------------------------------------------------------------------------------
        if centre_p:
            groups += self._emblem(centre_p, ink, (H, W))
        if outside_p:
            groups.append({"id": "outside_details", "label": "details", "role": "detail", "masks": outside_p})

        # order: rings outside-in, emblem parts top-down, then text and ornaments
        role_rank = {"ring": 0, "part": 1, "satellite": 2, "text": 3, "ornament": 4, "detail": 5}
        def cy(g):
            m = np.zeros((H, W), bool)
            for x in g["masks"]:
                m |= x
            return np.nonzero(m)[0].mean() if m.any() else 0
        rank_ring = {g["id"]: i for i, g in enumerate(groups) if g["role"] == "ring"}
        groups.sort(key=lambda g: (role_rank[g["role"]], rank_ring.get(g["id"], 0), cy(g)))
        # unique ids
        seen = {}
        for g in groups:
            base = g["id"]
            seen[base] = seen.get(base, 0) + 1
            if seen[base] > 1 or sum(1 for h in groups if h["id"] == base) > 1:
                g["id"] = f"{base}_{seen[base]}"

        # 5) SVG -------------------------------------------------------------------------------------
        from .progressive import fitted_path_d
        fill = _hex(ink_c)
        tol = max(0.6, 0.0013 * max(H, W))                       # fitting tolerance in px, relative to image size
        els, trace = [], []
        body = []
        for g in groups:
            paths = []
            for m in g["masks"]:
                d = fitted_path_d(m, cov, tol, hairline=True)
                if d:
                    paths.append(f'<path d="{d}" fill-rule="evenodd" fill="{fill}"/>')
            if not paths:
                continue
            sub = g.get("sub")
            if sub:                                              # nested groups (text runs inside "text")
                inner, k = [], 0
                for sid, idxs in sub:
                    inner.append(f'      <g id="{sid}" data-role="part">' + "".join(paths[i] for i in idxs if i < len(paths)) + "</g>")
                block = f'    <g id="{g["id"]}" data-role="object" data-object="{g["label"]}">\n' + "\n".join(inner) + "\n    </g>"
            else:
                block = f'    <g id="{g["id"]}" data-role="object" data-object="{g["label"]}">' + "".join(paths) + "</g>"
            body.append(block)
            un = np.zeros((H, W), bool)
            for m in g["masks"]:
                un |= m
            els.append({"svg": "".join(paths), "kind": g["label"], "name": g["id"], "source": "lineart", "completed": False,
                        "mask": un, "vis": un, "fill": fill, "background": False, "group": None, "n_paths": len(paths)})
        bg = f'  <g id="background" data-role="stage"><rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(paper)}"/></g>'
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        for k in range(len(body) + 1):
            trace.append({"t": k, "svg": head + bg + '<g id="artwork">' + "".join(body[:k]) + "</g></svg>"})
        svg = "\n".join([head, bg, '  <g id="artwork" data-role="stage">', *body, "  </g>", "</svg>"])
        stats = {"mode": "lineart", "n_groups": len(els), "n_paths": int(sum(e["n_paths"] for e in els)), "n_rings": len(rings),
                 "groups": {e["name"]: {"label": e["kind"], "paths": e["n_paths"]} for e in els}}
        return {"svg": svg, "elements": els, "segments": [], "stats": stats, "trace": trace}

    # ---------------------------------------------------------------- text band
    def _text_band(self, pieces, c):
        areas = np.array([m.sum() for m in pieces], float)
        med = np.median(areas)
        hu = [_hu(m) for m in pieces]
        cand = [i for i in range(len(pieces)) if areas[i] > 1.8 * med]
        orn = set()
        for i in cand:                                           # look-alike big pieces = repeated ornaments
            mates = [j for j in cand if j != i and min(areas[i], areas[j]) / max(areas[i], areas[j]) > 0.75
                     and np.abs(hu[i] - hu[j]).sum() < 0.6]
            if len(mates) >= 1:
                orn.add(i); orn.update(mates)
        groups = []
        if orn:
            groups.append({"id": "symbols", "label": "symbol", "role": "ornament", "masks": [pieces[i] for i in sorted(orn)]})
        txt = [i for i in range(len(pieces)) if i not in orn]
        if txt:
            ang = {}
            for i in range(len(pieces)):
                ys, xs = np.nonzero(pieces[i])
                ang[i] = (np.degrees(np.arctan2(xs.mean() - c[0], -(ys.mean() - c[1]))) + 360) % 360
            cuts = sorted(ang[i] for i in orn)
            order = sorted(txt, key=lambda i: ang[i])
            # runs: break at ornaments and at angular gaps > 20 deg
            runs, cur = [], [order[0]]
            for p, q in zip(order[:-1], order[1:]):
                gap = ang[q] - ang[p]
                if gap > 20 or any(ang[p] < a < ang[q] for a in cuts):
                    runs.append(cur); cur = []
                cur.append(q)
            runs.append(cur)
            if len(runs) > 1 and (ang[runs[0][0]] + 360 - ang[runs[-1][-1]]) <= 20 and not any(a > ang[runs[-1][-1]] or a < ang[runs[0][0]] for a in cuts):
                runs[0] = runs[-1] + runs[0]; runs.pop()          # the run that crosses 12 o'clock
            masks, sub = [], []
            for k, run in enumerate(runs):
                idx = list(range(len(masks), len(masks) + len(run)))
                masks += [pieces[i] for i in run]
                sub.append((f"text_{k + 1}", idx))
            groups.append({"id": "text", "label": "text", "role": "text", "masks": masks, "sub": sub})
        return groups

    # ---------------------------------------------------------------- emblem
    def _emblem(self, pieces, ink, shape):
        H, W = shape
        areas = np.array([m.sum() for m in pieces], float)
        tot = areas.sum()
        groups = []
        # large drawings -> parts split at necks
        bigs = [i for i in range(len(pieces)) if areas[i] > 0.08 * tot]
        parts = []
        context = np.zeros((H, W), bool)
        for m in pieces:
            context |= m
        for i in bigs:
            try:
                inks = _dino_parts(pieces[i], context)           # ink pixels of each semantic part
            except Exception as e:                               # no DINOv2 available: geometric necks only
                inks = [pieces[i] & r for r in _split_at_necks(_fill_holes(pieces[i]))]
            inks = [m for m in inks if m.sum() >= self.min_piece]
            # ink the part split left out (small clusters, hairlines) is never dropped: it joins the part it touches most
            left = pieces[i].copy()
            for m in inks:
                left &= ~m
            if left.any():
                if not inks:
                    inks = [left]
                else:
                    nl, ll = cv2.connectedComponents(left.astype(np.uint8), connectivity=8)
                    K7 = np.ones((7, 7), np.uint8)
                    for q in range(1, nl):
                        comp = ll == q
                        near = cv2.dilate(comp.astype(np.uint8), K7).astype(bool)
                        j = int(np.argmax([(near & m).sum() for m in inks]))
                        inks[j] = inks[j] | comp
            for pm in inks:
                if pm.sum() < self.min_piece:
                    continue
                sil = _fill_holes(cv2.morphologyEx(pm.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)).astype(bool))
                pm = pm | (cv2.dilate(pm.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & pieces[i])   # 1px overlap: no seams
                parts.append({"masks": [pm], "sil": sil})
        # small pieces inside a part's silhouette join it
        sats = []
        for i in range(len(pieces)):
            if i in bigs:
                continue
            m = pieces[i]
            host = max(parts, key=lambda p: (p["sil"] & m).sum(), default=None)
            if host is not None and (host["sil"] & m).sum() > 0.6 * m.sum():
                host["masks"].append(m)
            else:
                sats.append(m)
        for p in parts:
            p["un"] = np.zeros((H, W), bool)
            for m in p["masks"]:
                p["un"] |= m
            p["label"], p["p"] = self._name(p["un"], "emblem_part")
        ys_c = sorted(parts, key=lambda p: np.nonzero(p["un"])[0].mean())
        for k, p in enumerate(ys_c):                             # CLIP not sure: name by position, top to bottom
            if p["label"] == "emblem_part":
                p["label"] = "emblem_top" if k == 0 else "emblem_bottom" if k == len(ys_c) - 1 else f"emblem_middle_{k}"
        for p in parts:
            groups.append({"id": p["label"].replace(" ", "_"), "label": p["label"], "role": "part", "masks": p["masks"]})
        # satellites: rays, clusters, mirror pairs
        if sats:
            ys_all, xs_all = np.nonzero(np.any(np.stack([p["sil"] for p in parts]), 0)) if parts else np.nonzero(ink)
            ec = np.array([xs_all.mean(), ys_all.mean()]) if len(xs_all) else np.array([W / 2, H / 2])
            rays, other = [], []
            for m in sats:
                e, v = _elong(m)
                ys, xs = np.nonzero(m)
                d = np.array([xs.mean(), ys.mean()]) - ec
                radial = abs(float(v @ d) / (np.linalg.norm(d) + 1e-6))
                (rays if (e > 3.0 and radial > 0.9) else other).append(m)
            if len(rays) < 4:
                other += rays; rays = []
            if rays:
                groups.append({"id": "rays", "label": "rays", "role": "satellite", "masks": rays})
            clusters = self._clusters(other, 0.035 * max(H, W))
            for cl in self._mirror_merge(clusters, ec[0], W):
                un = np.zeros((H, W), bool)
                for m in cl:
                    un |= m
                mirrored = sum(1 for c0 in clusters if any(x is c0[0] for x in cl)) >= 2
                lab, pr = self._name(un, "side_ornaments" if mirrored else "ornament")
                groups.append({"id": lab.replace(" ", "_"), "label": lab, "role": "satellite", "masks": cl})
        return groups

    @staticmethod
    def _clusters(pieces, gap):
        """single-linkage clusters of pieces closer than `gap` pixels."""
        n = len(pieces)
        if n == 0:
            return []
        from scipy import ndimage as ndi
        dt = [ndi.distance_transform_edt(~m) for m in pieces]
        parent = list(range(n))
        def f(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for i in range(n):
            for j in range(i + 1, n):
                if dt[i][pieces[j]].min() < gap:
                    parent[f(i)] = f(j)
        cl = {}
        for i in range(n):
            cl.setdefault(f(i), []).append(pieces[i])
        return list(cl.values())

    @staticmethod
    def _mirror_merge(clusters, axis_x, W):
        """clusters that are mirror images about the emblem's vertical axis (left/right wheat ears) become one group."""
        un = []
        for cl in clusters:
            m = np.zeros_like(cl[0])
            for x in cl:
                m |= x
            un.append(m)
        used, out = set(), []
        for i in range(len(clusters)):
            if i in used:
                continue
            grp = list(clusters[i])
            mi = un[i]
            # mirror about axis_x: x' = 2*axis - x
            ys, xs = np.nonzero(mi)
            xm = np.clip(np.round(2 * axis_x - xs).astype(int), 0, W - 1)
            flip = np.zeros_like(mi); flip[ys, xm] = True
            flip = cv2.dilate(flip.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            for j in range(i + 1, len(clusters)):
                if j in used:
                    continue
                inter = (flip & un[j]).sum() / max(un[j].sum(), 1)
                size = min(mi.sum(), un[j].sum()) / max(mi.sum(), un[j].sum(), 1)
                if inter > 0.5 and size > 0.6:
                    grp += clusters[j]; used.add(j)
            out.append(grp)
        return out
