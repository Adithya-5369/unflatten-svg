"""
Designer-style layers for line art: two-tone logos, seals and emblems drawn in one ink on paper.

Colour segmentation cannot separate the parts of line art, because everything is the same ink. Instead the ink is
taken apart the way a designer builds such a logo:

  1. rings      ink that runs (almost) all the way round the centre: the outer border, the inner circle, ...
                A ring with content attached on its inside (an emblem touching the inner circle) is cut free.
  2. text band  pieces between two rings. Look-alike ornaments (repeated symbols) form one group; the remaining
                glyphs are text, split into runs at the ornaments and at large gaps, all inside one "text" group.
  3. emblem     pieces inside the innermost ring. Large connected drawings are split into parts: by clustering
                DINOv2 features when available, otherwise at their narrow necks (watershed on the distance transform
                of the filled silhouette), so a pot, the lotus under it and the book below become separate parts.
                Small pieces lying inside a part (veins, a wheel on the pot, lines on the book) join that part. The
                remaining satellite pieces are grouped: radial strokes become "rays", spatial clusters become
                parts, and mirror-symmetric clusters (left and right wheat ears) become one group.

Every group is a <g data-role="object"> holding exact vector outlines (sub-pixel Beziers with holes) of its ink.
Line-art ink does not overlap, so group order never changes the picture; groups are ordered outside-in, top-down.
Parts are named by CLIP when a namer is given, otherwise by their structural role.

Entry points: `detect_lineart` tells whether an image is line art, and `LineArtLayering.generate` builds the SVG.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.color import rgb2lab


# ------------------------------------------------------------------------------------------------ detection
def detect_lineart(rgb: np.ndarray, min_components: int = 25) -> tuple[np.ndarray, np.ndarray] | None:
    """Return (paper_rgb, ink_rgb) if the image is two-tone line art with many separate ink pieces, else None."""
    lab = rgb2lab(rgb).reshape(-1, 3).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.5)
    _, _, centres = cv2.kmeans(lab[:: max(1, len(lab) // 40000)], 2, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    if np.linalg.norm(centres[0] - centres[1]) < 40:
        return None
    dist = np.stack([np.linalg.norm(lab - c, axis=1) for c in centres], 1)
    near = (dist.min(1) < 12).mean()
    # anti-aliased edge pixels lie on the segment between the two colours
    axis = centres[1] - centres[0]
    t = ((lab - centres[0]) @ axis) / float(axis @ axis)
    on_segment = np.linalg.norm(lab - (centres[0] + np.clip(t, -0.5, 1.5)[:, None] * axis), axis=1) < 10
    if near < 0.8 or on_segment.mean() < 0.97:
        return None
    counts = np.bincount(np.argmin(dist, 1), minlength=2)
    paper, ink = (0, 1) if counts[0] >= counts[1] else (1, 0)
    ink_mask = _ink_mask(rgb, centres[paper], centres[ink])
    if ink_mask.mean() > 0.45:
        return None
    n = cv2.connectedComponents(ink_mask.astype(np.uint8), connectivity=8)[0] - 1
    if n < min_components:
        return None

    def to_rgb(c):
        return np.clip(cv2.cvtColor(c.reshape(1, 1, 3).astype(np.float32), cv2.COLOR_Lab2RGB).ravel() * 255, 0, 255)

    return to_rgb(centres[paper]), to_rgb(centres[ink])


def _ink_mask(rgb, paper_lab, ink_lab):
    """Pixels that are closer to the ink colour than to the paper colour (both given in Lab)."""
    lab = rgb2lab(rgb).astype(np.float32)
    direction = ink_lab - paper_lab
    t = ((lab - paper_lab) @ direction) / float(direction @ direction)
    return t > 0.5


def _ink_cov(rgb, paper_rgb, ink_rgb):
    """Per-pixel ink coverage from 0 to 1 (anti-aliased edge pixels are a mix of paper and ink)."""
    lab = rgb2lab(rgb).astype(np.float32)
    paper_lab = rgb2lab(np.asarray(paper_rgb, float).reshape(1, 1, 3) / 255.0).ravel().astype(np.float32)
    ink_lab = rgb2lab(np.asarray(ink_rgb, float).reshape(1, 1, 3) / 255.0).ravel().astype(np.float32)
    direction = ink_lab - paper_lab
    return np.clip(((lab - paper_lab) @ direction) / float(direction @ direction), 0, 1)


def _hex(c):
    """Format an RGB colour (floats allowed) as #rrggbb."""
    r, g, b = (int(round(float(v))) for v in c)
    return f"#{r:02x}{g:02x}{b:02x}"


# ------------------------------------------------------------------------------------------------ geometry helpers
def _polar(mask, c):
    """Radius and angle of every mask pixel around centre `c`; angle 0 is 12 o'clock, increasing clockwise."""
    ys, xs = np.nonzero(mask)
    r = np.hypot(xs - c[0], ys - c[1])
    a = (np.degrees(np.arctan2(xs - c[0], -(ys - c[1]))) + 360) % 360
    return r, a


def _ring_band(mask, c, bins=90, occ=0.85):
    """Return the radius interval (lo, hi) where this ink covers at least `occ` of all directions around `c`.

    That is, the ink draws a circle round the centre. Returns None when it does not.
    """
    r, a = _polar(mask, c)
    if len(r) < 50:
        return None
    rmax = int(r.max()) + 2
    angle_bin = (a / (360 / bins)).astype(int) % bins
    coverage = np.zeros(rmax)
    for radius in range(rmax):
        near = np.abs(r - radius) <= max(1.5, 0.012 * radius)
        if near.sum() >= bins * 0.5:
            coverage[radius] = len(np.unique(angle_bin[near])) / bins
    good = np.nonzero(coverage >= occ)[0]
    if not len(good):
        return None
    # the strongest contiguous run of covered radii
    runs, start = [], good[0]
    for p, q in zip(good[:-1], good[1:]):
        if q != p + 1:
            runs.append((start, p))
            start = q
    runs.append((start, good[-1]))
    lo, hi = max(runs, key=lambda run: coverage[run[0] : run[1] + 1].sum())
    return float(lo) - 1.5, float(hi) + 1.5


def _hu(mask):
    """The first four Hu moments of a mask on a log scale: a shape signature that ignores position and rotation."""
    moments = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    h = cv2.HuMoments(moments).ravel()[:4]
    return -np.sign(h) * np.log10(np.abs(h) + 1e-30)


def _elong(mask):
    """Return (elongation of the minimum-area box, main axis direction as a unit vector) of a mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 5:
        return 1.0, np.array([0.0, 1.0])
    points = np.stack([xs, ys], 1).astype(np.float32)
    _, (w, h), _ = cv2.minAreaRect(points)
    _, eigenvectors = np.linalg.eigh(np.cov(points.T))
    return float(max(w, h) / max(min(w, h), 1.0)), eigenvectors[:, 1]


def _fill_holes(m):
    """The mask with every enclosed hole filled (everything not reachable from the border)."""
    h, w = m.shape
    filled = np.pad(m.astype(np.uint8), 1)
    flood_mask = np.zeros((h + 4, w + 4), np.uint8)
    cv2.floodFill(filled, flood_mask, (0, 0), 2)
    return filled[1:-1, 1:-1] != 2


def _split_at_necks(sil, min_frac=0.05, merge_ratio=0.75):
    """Split a filled silhouette into parts at its narrow necks.

    A watershed of the distance transform makes the first regions. Regions whose shared border is wide compared
    with their thickness (ratio above `merge_ratio`), or smaller than `min_frac` of the silhouette, are merged back,
    so only true necks stay cuts. Returns a list of masks.
    """
    from scipy import ndimage as ndi
    from skimage.feature import peak_local_max
    from skimage.segmentation import watershed

    dist = ndi.distance_transform_edt(sil)
    H, W = sil.shape
    min_distance = max(4, int(0.06 * max(H, W)))
    peaks = peak_local_max(
        ndi.gaussian_filter(dist, 2), min_distance=min_distance, labels=sil.astype(int), exclude_border=False
    )
    if len(peaks) <= 1:
        return [sil]
    markers = np.zeros(sil.shape, int)
    for i, (y, x) in enumerate(peaks):
        markers[y, x] = i + 1
    labels = watershed(-dist, markers, mask=sil)
    regions = {i: labels == i for i in range(1, labels.max() + 1) if (labels == i).any()}
    thick = {i: float(dist[m].max()) for i, m in regions.items()}
    changed = True
    while changed and len(regions) > 1:
        changed = False
        by_size = sorted(regions, key=lambda i: regions[i].sum())
        for i in by_size:
            # the neighbour sharing the widest border, relative to thickness
            grown = cv2.dilate(regions[i].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
            best, best_j = 0.0, None
            for j in regions:
                if j == i:
                    continue
                shared = float((grown & regions[j]).sum())
                if shared == 0:
                    continue
                ratio = shared / (2 * min(thick[i], thick[j]) + 1e-6)
                small = regions[i].sum() < min_frac * sil.sum()
                if (ratio > merge_ratio or small) and ratio > best:
                    best, best_j = ratio, j
            if best_j is not None:
                regions[best_j] = regions[best_j] | regions[i]
                thick[best_j] = max(thick[best_j], thick[i])
                del regions[i]
                del thick[i]
                changed = True
                break
    return list(regions.values())


# ------------------------------------------------------------------------------------------------ semantic part split
_DINO = None


def _dino_parts(mask, context, kmin=4, kmax=6, w_pos=0.6, min_frac=0.06, oversegment=False):
    """Split one connected drawing into semantic parts.

    Self-supervised DINOv2 patch features of the drawing (plus patch position, weighted by `w_pos`) are clustered
    with k-means, with k from `kmin` to `kmax` chosen by the silhouette score. Every ink pixel takes the label of
    its nearest cluster centre (features bilinearly upsampled), and small fragments join the neighbouring part they
    touch most. `context` is the whole emblem, which is shown to the model around the drawing. With `oversegment`,
    the largest valid k is used (parts are merged back by name later).

    Returns a list of masks (at least one).
    """
    global _DINO
    import timm
    import torch
    from PIL import Image

    ys, xs = np.nonzero(context)
    pad = 8
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
    S = 672  # model input size in px
    if _DINO is None:
        _DINO = timm.create_model("vit_small_patch14_dinov2.lvd142m", pretrained=True, img_size=S).eval()
    crop = np.full((y1 - y0, x1 - x0, 3), 255, np.uint8)
    crop[context[y0:y1, x0:x1]] = 0
    im = torch.tensor(
        np.array(Image.fromarray(crop).resize((S, S), Image.BICUBIC)) / 255.0, dtype=torch.float32
    ).permute(2, 0, 1)[None]
    im = (im - torch.tensor([0.485, 0.456, 0.406])[:, None, None]) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    with torch.no_grad():
        features = _DINO.forward_features(im)[0, 1:]
    grid = S // 14  # patches per side
    features = torch.nn.functional.normalize(features, dim=-1).numpy().reshape(grid, grid, -1)
    crop_mask = mask[y0:y1, x0:x1]
    covered = cv2.resize(crop_mask.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA) > 0.02
    if covered.sum() < 12:
        return [mask]
    pos = np.stack(np.nonzero(covered), 1) / grid
    samples = np.hstack([features[covered], w_pos * pos]).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 1e-4)
    best = (-1.0, None, None)
    for k in range(kmin, kmax + 1):
        _, labels, centres = cv2.kmeans(samples, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)
        labels = labels.ravel()
        if np.bincount(labels, minlength=k).min() < min_frac * len(labels):
            continue
        norms = np.linalg.norm(samples, axis=1)
        dist = 1 - samples @ samples.T / (norms[:, None] * norms[None] + 1e-9)
        a = np.array([dist[i, labels == labels[i]].mean() for i in range(len(labels))])
        b = np.array([min(dist[i, labels == j].mean() for j in range(k) if j != labels[i]) for i in range(len(labels))])
        score = float(np.mean((b - a) / np.maximum(a, b)))
        if oversegment:
            score = k + 0.01 * score
        if score > best[0]:
            best = (score, k, centres)
    if best[1] is None:
        return [mask]
    k, centres = best[1], best[2]
    # per-pixel labels from bilinearly upsampled features plus position
    py, px = np.nonzero(crop_mask)
    gy, gx = py / crop_mask.shape[0] * grid - 0.5, px / crop_mask.shape[1] * grid - 0.5
    iy0, ix0 = np.clip(np.floor(gy).astype(int), 0, grid - 1), np.clip(np.floor(gx).astype(int), 0, grid - 1)
    iy1, ix1 = np.clip(iy0 + 1, 0, grid - 1), np.clip(ix0 + 1, 0, grid - 1)
    wy, wx = np.clip(gy - iy0, 0, 1)[:, None], np.clip(gx - ix0, 0, 1)[:, None]
    pixel_features = (
        features[iy0, ix0] * (1 - wy) * (1 - wx)
        + features[iy0, ix1] * (1 - wy) * wx
        + features[iy1, ix0] * wy * (1 - wx)
        + features[iy1, ix1] * wy * wx
    )
    pixel_features = pixel_features / (np.linalg.norm(pixel_features, axis=1, keepdims=True) + 1e-9)
    pixel_samples = np.hstack([pixel_features, w_pos * np.stack([py / crop_mask.shape[0], px / crop_mask.shape[1]], 1)])
    pixel_labels = np.argmin(((pixel_samples[:, None, :] - centres[None]) ** 2).sum(-1), 1)
    label_map = -np.ones(crop_mask.shape, int)
    label_map[py, px] = pixel_labels
    # clean up: small fragments join the neighbouring part they touch most
    total = crop_mask.sum()
    for _ in range(3):
        for j in range(k):
            n, components = cv2.connectedComponents((j == label_map).astype(np.uint8), connectivity=8)
            sizes = np.bincount(components.ravel())
            largest = sizes[1:].max() if n > 1 else 0
            for q in range(1, n):
                if sizes[q] >= max(0.25 * largest, 0.01 * total) and sizes[q] >= 0.02 * total:
                    continue
                fragment = components == q
                border = (
                    cv2.dilate(fragment.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                    & ~fragment
                    & (label_map >= 0)
                )
                if border.any():
                    label_map[fragment] = np.bincount(label_map[border], minlength=k).argmax()
    out = []
    for j in range(k):
        m = np.zeros_like(mask)
        m[y0:y1, x0:x1] = j == label_map
        if m.sum() >= 0.01 * total:
            out.append(m)
    return out or [mask]


# ------------------------------------------------------------------------------------------------ main
class LineArtLayering:
    """Build a layered SVG from two-tone line art: rings, a text band and emblem parts as separate groups.

    Args:
        namer: optional CLIP namer (an object with `proc`, `model` and `device`) used to name emblem parts.
        min_piece: smallest ink piece, in px, that is kept.
    """

    VOCAB = [
        "pot",
        "vase",
        "lotus flower",
        "open book",
        "leaves",
        "wheat",
        "coconut",
        "sun rays",
        "wheel",
        "flower",
        "tree",
        "bird",
        "star",
        "person",
        "flame",
        "crown",
        "shield",
        "torch",
        "mountain",
        "water waves",
    ]

    def __init__(self, namer=None, min_piece: int = 4):
        self.namer = namer
        self.min_piece = min_piece

    # ---------------------------------------------------------------- naming
    def _name(self, mask, fallback, context=None, min_p=0.35):
        """Return (CLIP name, probability) of a part, or (`fallback`, p) when CLIP is unsure or unavailable.

        With `context`, the rest of the drawing is shown faintly around the part, so a pot neck is recognised as
        part of a pot rather than as a loose stroke.
        """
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
            label, p = self._clip(crop)
            return (label, p) if p >= min_p else (fallback, p)
        except Exception:
            return fallback, 0.0

    def _clip(self, crop):
        """Classify a crop against VOCAB with CLIP; returns (best word, its probability)."""
        import torch
        from PIL import Image

        namer = self.namer
        if not hasattr(self, "_txt"):  # text features are computed once per instance
            with torch.no_grad():
                tokens = namer.proc(
                    text=[f"a black and white line drawing of a {v}" for v in self.VOCAB],
                    return_tensors="pt",
                    padding=True,
                ).to(namer.device)
                self._txt = torch.nn.functional.normalize(namer.model.get_text_features(**tokens), dim=-1)
        with torch.no_grad():
            image = namer.proc(images=Image.fromarray(crop), return_tensors="pt").to(namer.device)
            features = torch.nn.functional.normalize(namer.model.get_image_features(**image), dim=-1)
            probs = (100 * features @ self._txt.T).softmax(-1)[0].cpu().numpy()
        k = int(probs.argmax())
        return self.VOCAB[k], float(probs[k])

    # ---------------------------------------------------------------- pipeline
    def generate(self, rgb: np.ndarray, tones=None) -> dict:
        """Convert a line-art image into a layered SVG.

        Args:
            rgb: the image, H x W x 3.
            tones: (paper_rgb, ink_rgb) from `detect_lineart`; detected when not given.

        Returns a dict with "svg", "elements" (one per group), "segments" (empty), "stats" and "trace" (the SVG
        after each group is added, for a progressive build).
        """
        H, W = rgb.shape[:2]
        if tones is None:
            tones = detect_lineart(rgb, min_components=1)
        paper, ink_rgb = tones
        ink = _ink_mask(
            rgb,
            rgb2lab(paper.reshape(1, 1, 3) / 255.0).ravel().astype(np.float32),
            rgb2lab(ink_rgb.reshape(1, 1, 3) / 255.0).ravel().astype(np.float32),
        )
        # refine both colours from pixels that are clearly paper (far from ink) and clearly ink (eroded core)
        far = ~cv2.dilate(ink.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
        if far.sum() > 50:
            paper = np.median(rgb[far], 0)
        core = cv2.erode(ink.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if core.sum() > 50:
            ink_rgb = np.median(rgb[core], 0)
        cov = _ink_cov(rgb, paper, ink_rgb)
        # Faint hairlines never reach 50% ink on any pixel, so use hysteresis: weak ink (> 12%) is kept where its
        # connected piece also has some clear ink (> 25%). Paper noise stays paper and a hairline stays one piece.
        weak = (cov > 0.12).astype(np.uint8)
        _, weak_labels, _, _ = cv2.connectedComponentsWithStats(weak, connectivity=8)
        strong_ids = np.unique(weak_labels[cov > 0.25])
        ink = np.isin(weak_labels, strong_ids[strong_ids > 0])
        n, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
        comps = [labels == i for i in range(1, n) if stats[i, 4] >= self.min_piece]
        # centre: middle of the widest piece's box (the border of a seal), else the image centre
        big = max(range(1, n), key=lambda i: stats[i, 2] * stats[i, 3]) if n > 1 else None
        centre = (
            np.array([stats[big, 0] + stats[big, 2] / 2, stats[big, 1] + stats[big, 3] / 2])
            if big and stats[big, 2] > 0.5 * W
            else np.array([W / 2, H / 2])
        )
        if big and stats[big, 2] > 0.5 * W:  # refine: centroid of the area the border encloses
            ys, xs = np.nonzero(_fill_holes(labels == big))
            centre = np.array([xs.mean(), ys.mean()])

        # 1) rings ------------------------------------------------------------------------------
        rings, rest = [], []
        for m in comps:
            band = _ring_band(m, centre) if m.sum() > 0.002 * H * W else None
            if band is None:
                rest.append(m)
                continue
            r, _ = _polar(m, centre)
            ys, xs = np.nonzero(m)
            tol = 0.03 * band[1]  # a hand-drawn or off-centre circle wobbles a little
            band = (band[0] - tol, band[1] + tol)
            inside = r < band[0]
            if inside.sum() < 0.05 * len(r):  # nothing attached on the inside: the whole piece is a ring
                rings.append({"mask": m, "band": band})
                continue
            ring_mask = np.zeros_like(m)
            keep = ~inside
            ring_mask[ys[keep], xs[keep]] = True
            rings.append({"mask": ring_mask, "band": band})
            attached = m & ~ring_mask
            n_attached, attached_labels = cv2.connectedComponents(attached.astype(np.uint8), connectivity=8)
            rest += [
                attached_labels == i for i in range(1, n_attached) if (attached_labels == i).sum() >= self.min_piece
            ]
        keep = []
        for m in rest:  # arc fragments of a ring (cut off at junctions) go back to it
            r, _ = _polar(m, centre)
            hit = [ring for ring in rings if ((r >= ring["band"][0]) & (r <= ring["band"][1])).mean() > 0.8]
            if hit:
                hit[0]["mask"] = hit[0]["mask"] | m
            else:
                keep.append(m)
        rest = keep
        rings.sort(key=lambda d: -d["band"][1])
        groups: list[dict] = []
        for i, ring in enumerate(rings):
            groups.append(
                {
                    "id": "outer_border" if i == 0 else ("inner_ring" if i == 1 else f"ring_{i + 1}"),
                    "label": "border" if i == 0 else "ring",
                    "role": "ring",
                    "masks": [ring["mask"]],
                }
            )
        inner_r = rings[-1]["band"][0] if rings else np.inf
        outer_r = rings[0]["band"][1] if rings else np.inf

        # 2) split pieces by region ------------------------------------------------------------
        band_pieces, centre_pieces, outside_pieces = [], [], []
        for m in rest:
            ys, xs = np.nonzero(m)
            dist = np.hypot(xs.mean() - centre[0], ys.mean() - centre[1])
            if dist < inner_r:
                centre_pieces.append(m)
            elif len(rings) >= 2 and dist < outer_r:
                band_pieces.append(m)
            else:
                outside_pieces.append(m)
        if len(rings) < 2:  # no text band without two rings
            centre_pieces += band_pieces
            band_pieces = []

        # 3) text band: ornaments + text runs --------------------------------------------------
        if band_pieces:
            groups += self._text_band(band_pieces, centre)
        # 4) emblem ------------------------------------------------------------------------------
        if centre_pieces:
            groups += self._emblem(centre_pieces, ink, (H, W))
        if outside_pieces:
            groups.append({"id": "outside_details", "label": "details", "role": "detail", "masks": outside_pieces})

        # order: rings outside-in, emblem parts top-down, then text and ornaments
        role_rank = {"ring": 0, "part": 1, "satellite": 2, "text": 3, "ornament": 4, "detail": 5}

        def mean_y(group):
            m = np.zeros((H, W), bool)
            for x in group["masks"]:
                m |= x
            return np.nonzero(m)[0].mean() if m.any() else 0

        ring_rank = {g["id"]: i for i, g in enumerate(groups) if g["role"] == "ring"}
        groups.sort(key=lambda g: (role_rank[g["role"]], ring_rank.get(g["id"], 0), mean_y(g)))
        # make ids unique: a repeated id gets a number suffix
        seen = {}
        for g in groups:
            base = g["id"]
            seen[base] = seen.get(base, 0) + 1
            if seen[base] > 1 or sum(1 for h in groups if h["id"] == base) > 1:
                g["id"] = f"{base}_{seen[base]}"

        # 5) SVG -------------------------------------------------------------------------------------
        from .progressive import fitted_path_d

        fill = _hex(ink_rgb)
        tol = max(0.6, 0.0013 * max(H, W))  # fitting tolerance in px, relative to image size
        elements, trace = [], []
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
            if sub:  # nested groups (text runs inside "text")
                inner_blocks = []
                for sub_id, idxs in sub:
                    inner_blocks.append(
                        f'      <g id="{sub_id}" data-role="part">'
                        + "".join(paths[i] for i in idxs if i < len(paths))
                        + "</g>"
                    )
                block = (
                    f'    <g id="{g["id"]}" data-role="object" data-object="{g["label"]}">\n'
                    + "\n".join(inner_blocks)
                    + "\n    </g>"
                )
            else:
                block = (
                    f'    <g id="{g["id"]}" data-role="object" data-object="{g["label"]}">' + "".join(paths) + "</g>"
                )
            body.append(block)
            union = np.zeros((H, W), bool)
            for m in g["masks"]:
                union |= m
            elements.append(
                {
                    "svg": "".join(paths),
                    "kind": g["label"],
                    "name": g["id"],
                    "source": "lineart",
                    "completed": False,
                    "mask": union,
                    "vis": union,
                    "fill": fill,
                    "background": False,
                    "group": None,
                    "n_paths": len(paths),
                }
            )
        bg = (
            f'  <g id="background" data-role="stage">'
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(paper)}"/></g>'
        )
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        for k in range(len(body) + 1):
            trace.append({"t": k, "svg": head + bg + '<g id="artwork">' + "".join(body[:k]) + "</g></svg>"})
        svg = "\n".join([head, bg, '  <g id="artwork" data-role="stage">', *body, "  </g>", "</svg>"])
        stats = {
            "mode": "lineart",
            "n_groups": len(elements),
            "n_paths": int(sum(e["n_paths"] for e in elements)),
            "n_rings": len(rings),
            "groups": {e["name"]: {"label": e["kind"], "paths": e["n_paths"]} for e in elements},
        }
        return {"svg": svg, "elements": elements, "segments": [], "stats": stats, "trace": trace}

    # ---------------------------------------------------------------- text band
    def _text_band(self, pieces, centre):
        """Group the pieces between two rings into repeated ornaments ("symbols") and text runs ("text")."""
        areas = np.array([m.sum() for m in pieces], float)
        median_area = np.median(areas)
        hu = [_hu(m) for m in pieces]
        candidates = [i for i in range(len(pieces)) if areas[i] > 1.8 * median_area]
        ornaments = set()
        for i in candidates:  # big pieces that look alike are repeated ornaments
            mates = [
                j
                for j in candidates
                if j != i
                and min(areas[i], areas[j]) / max(areas[i], areas[j]) > 0.75
                and np.abs(hu[i] - hu[j]).sum() < 0.6
            ]
            if len(mates) >= 1:
                ornaments.add(i)
                ornaments.update(mates)
        groups = []
        if ornaments:
            groups.append(
                {
                    "id": "symbols",
                    "label": "symbol",
                    "role": "ornament",
                    "masks": [pieces[i] for i in sorted(ornaments)],
                }
            )
        text_ids = [i for i in range(len(pieces)) if i not in ornaments]
        if text_ids:
            angle = {}  # angle of each piece around the centre; 0 is 12 o'clock, clockwise
            for i in range(len(pieces)):
                ys, xs = np.nonzero(pieces[i])
                angle[i] = (np.degrees(np.arctan2(xs.mean() - centre[0], -(ys.mean() - centre[1]))) + 360) % 360
            cuts = sorted(angle[i] for i in ornaments)
            order = sorted(text_ids, key=lambda i: angle[i])
            # runs: break at ornaments and at angular gaps over 20 degrees
            runs, current = [], [order[0]]
            for p, q in zip(order[:-1], order[1:]):
                gap = angle[q] - angle[p]
                if gap > 20 or any(angle[p] < a < angle[q] for a in cuts):
                    runs.append(current)
                    current = []
                current.append(q)
            runs.append(current)
            # the last and first runs are one run when it crosses 12 o'clock
            if (
                len(runs) > 1
                and (angle[runs[0][0]] + 360 - angle[runs[-1][-1]]) <= 20
                and not any(a > angle[runs[-1][-1]] or a < angle[runs[0][0]] for a in cuts)
            ):
                runs[0] = runs[-1] + runs[0]
                runs.pop()
            masks, sub = [], []
            for k, run in enumerate(runs):
                idx = list(range(len(masks), len(masks) + len(run)))
                masks += [pieces[i] for i in run]
                sub.append((f"text_{k + 1}", idx))
            groups.append({"id": "text", "label": "text", "role": "text", "masks": masks, "sub": sub})
        return groups

    # ---------------------------------------------------------------- emblem
    def _emblem(self, pieces, ink, shape):
        """Group the pieces inside the innermost ring into named parts, rays and ornament clusters."""
        H, W = shape
        areas = np.array([m.sum() for m in pieces], float)
        total = areas.sum()
        groups = []
        # large drawings are split into parts
        bigs = [i for i in range(len(pieces)) if areas[i] > 0.08 * total]
        parts = []
        context = np.zeros((H, W), bool)
        for m in pieces:
            context |= m
        for i in bigs:
            try:
                part_inks = _dino_parts(pieces[i], context)  # ink pixels of each semantic part
            except Exception:  # no DINOv2 available: geometric necks only
                part_inks = [pieces[i] & r for r in _split_at_necks(_fill_holes(pieces[i]))]
            part_inks = [m for m in part_inks if m.sum() >= self.min_piece]
            # Ink the split left out (small clusters, hairlines) is never dropped: it joins the part it touches most.
            left = pieces[i].copy()
            for m in part_inks:
                left &= ~m
            if left.any():
                if not part_inks:
                    part_inks = [left]
                else:
                    n_left, left_labels = cv2.connectedComponents(left.astype(np.uint8), connectivity=8)
                    kernel = np.ones((7, 7), np.uint8)
                    for q in range(1, n_left):
                        comp = left_labels == q
                        near = cv2.dilate(comp.astype(np.uint8), kernel).astype(bool)
                        j = int(np.argmax([(near & m).sum() for m in part_inks]))
                        part_inks[j] = part_inks[j] | comp
            for part_mask in part_inks:
                if part_mask.sum() < self.min_piece:
                    continue
                closed = cv2.morphologyEx(part_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                sil = _fill_holes(closed.astype(bool))
                # grow 1 px into the drawing so neighbouring parts overlap and no seams show
                part_mask = part_mask | (
                    cv2.dilate(part_mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & pieces[i]
                )
                parts.append({"masks": [part_mask], "sil": sil})
        # small pieces inside a part's silhouette join it
        satellites = []
        for i in range(len(pieces)):
            if i in bigs:
                continue
            m = pieces[i]
            host = max(parts, key=lambda p: (p["sil"] & m).sum(), default=None)
            if host is not None and (host["sil"] & m).sum() > 0.6 * m.sum():
                host["masks"].append(m)
            else:
                satellites.append(m)
        for p in parts:
            p["un"] = np.zeros((H, W), bool)
            for m in p["masks"]:
                p["un"] |= m
            p["label"], p["p"] = self._name(p["un"], "emblem_part")
        top_down = sorted(parts, key=lambda p: np.nonzero(p["un"])[0].mean())
        for k, p in enumerate(top_down):  # CLIP not sure: name by position, top to bottom
            if p["label"] == "emblem_part":
                if k == 0:
                    p["label"] = "emblem_top"
                elif k == len(top_down) - 1:
                    p["label"] = "emblem_bottom"
                else:
                    p["label"] = f"emblem_middle_{k}"
        for p in parts:
            groups.append(
                {"id": p["label"].replace(" ", "_"), "label": p["label"], "role": "part", "masks": p["masks"]}
            )
        # satellites: rays, clusters, mirror pairs
        if satellites:
            if parts:
                ys_all, xs_all = np.nonzero(np.any(np.stack([p["sil"] for p in parts]), 0))
            else:
                ys_all, xs_all = np.nonzero(ink)
            emblem_centre = np.array([xs_all.mean(), ys_all.mean()]) if len(xs_all) else np.array([W / 2, H / 2])
            rays, other = [], []
            for m in satellites:
                elongation, direction = _elong(m)
                ys, xs = np.nonzero(m)
                offset = np.array([xs.mean(), ys.mean()]) - emblem_centre
                radial = abs(float(direction @ offset) / (np.linalg.norm(offset) + 1e-6))
                # long thin strokes pointing at the centre are rays
                (rays if (elongation > 3.0 and radial > 0.9) else other).append(m)
            if len(rays) < 4:
                other += rays
                rays = []
            if rays:
                groups.append({"id": "rays", "label": "rays", "role": "satellite", "masks": rays})
            clusters = self._clusters(other, 0.035 * max(H, W))
            for cluster in self._mirror_merge(clusters, emblem_centre[0], W):
                union = np.zeros((H, W), bool)
                for m in cluster:
                    union |= m
                mirrored = sum(1 for c0 in clusters if any(x is c0[0] for x in cluster)) >= 2
                label, _ = self._name(union, "side_ornaments" if mirrored else "ornament")
                groups.append({"id": label.replace(" ", "_"), "label": label, "role": "satellite", "masks": cluster})
        return groups

    @staticmethod
    def _clusters(pieces, gap):
        """Single-linkage clusters of pieces closer than `gap` px; returns a list of lists of masks."""
        n = len(pieces)
        if n == 0:
            return []
        from scipy import ndimage as ndi

        distances = [ndi.distance_transform_edt(~m) for m in pieces]
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i in range(n):
            for j in range(i + 1, n):
                if distances[i][pieces[j]].min() < gap:
                    parent[find(i)] = find(j)
        clusters = {}
        for i in range(n):
            clusters.setdefault(find(i), []).append(pieces[i])
        return list(clusters.values())

    @staticmethod
    def _mirror_merge(clusters, axis_x, W):
        """Merge clusters that are mirror images about the vertical line x = `axis_x` (left and right wheat ears)."""
        unions = []
        for cluster in clusters:
            m = np.zeros_like(cluster[0])
            for x in cluster:
                m |= x
            unions.append(m)
        used, out = set(), []
        for i in range(len(clusters)):
            if i in used:
                continue
            group = list(clusters[i])
            mask_i = unions[i]
            # mirror about axis_x: x' = 2 * axis_x - x
            ys, xs = np.nonzero(mask_i)
            xs_mirrored = np.clip(np.round(2 * axis_x - xs).astype(int), 0, W - 1)
            flip = np.zeros_like(mask_i)
            flip[ys, xs_mirrored] = True
            flip = cv2.dilate(flip.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
            for j in range(i + 1, len(clusters)):
                if j in used:
                    continue
                inter = (flip & unions[j]).sum() / max(unions[j].sum(), 1)
                size = min(mask_i.sum(), unions[j].sum()) / max(mask_i.sum(), unions[j].sum(), 1)
                if inter > 0.5 and size > 0.6:
                    group += clusters[j]
                    used.add(j)
            out.append(group)
        return out
