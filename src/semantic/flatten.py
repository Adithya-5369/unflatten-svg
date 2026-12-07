"""
Flat artwork, cleaned before it is drawn: the few real inks of a logo or icon, not the halos and shades of its pixels.

A logo saved as JPEG, upscaled or screenshotted carries light halos on every edge, in-between shades and specks.
Drawn as they are, each becomes a shape of its own (one logo came out as 524 shapes in 25 colours, 310 of them halo
specks). A designer sees four inks. This step finds them and repaints the picture with only those inks:

  1. inks    the colours of the flat interiors (pixels whose neighbourhood barely changes), grouped by colour;
  2. edges   every other pixel (halos, anti-aliasing, noise) joins the ink it belongs to by a watershed on the colour
             gradient, grown from the interiors: the boundary between two inks settles on the real edge, so thin
             strokes and small text keep their shape (no blurring);
  3. specks  bits smaller than a stroke merge into the ink around them;
  4. snap    an ink within a hair of white or black becomes exactly white or black.

It only runs when the picture really is flat: the interiors must be explained by the inks, and neighbouring inks must
meet at an edge, not fade into each other (a gradient or shading is left untouched). Training-free, deterministic.
"""
from __future__ import annotations
from typing import Dict, Optional, Tuple

import numpy as np
import cv2

MAX_INKS = 12
MIN_HALO = 0.03        # a dirty picture (halos beside its edges) is cleaned if it loses no more than 3% of its inner area
CLEAN_DAMAGE = -1.0     # a clean picture is never repainted: its own anti-aliased edges fit shapes better than any repaint


def _lab(rgb: np.ndarray) -> np.ndarray:
    return (cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) * np.float32([100 / 255, 1, 1]) - np.float32([0, 128, 128])).astype(np.float32)


def _rgb(lab: np.ndarray) -> np.ndarray:
    l8 = np.clip((lab + [0, 128, 128]) * [255 / 100, 1, 1], 0, 255).astype(np.uint8)
    return cv2.cvtColor(l8.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(lab.shape)


def _inks(px: np.ndarray, min_share: float) -> np.ndarray:
    """mode seeking on interior colours: the most common colour, everything within reach of it, its median; repeat"""
    q = np.round(px / 3).astype(np.int32)
    keys, inv, cnt = np.unique(q[:, 0] * 1_000_000 + (q[:, 1] + 200) * 1000 + (q[:, 2] + 200),
                               return_inverse=True, return_counts=True)
    left = np.ones(len(px), bool)
    inks = []
    n = len(px)
    while left.sum() > 0.01 * n and len(inks) < MAX_INKS + 4:
        c = np.bincount(inv[left], minlength=len(keys))
        seed = px[left][np.argmax(c[inv[left]])]
        near = left & (np.linalg.norm(px - seed, axis=1) < 10)
        ink = np.median(px[near], 0)
        near = left & (np.linalg.norm(px - ink, axis=1) < 10)
        if near.sum() < min_share * n:
            left &= ~near
            continue
        inks.append(np.median(px[near], 0))
        left &= ~near
    return np.array(inks, np.float32)


def flatten_inks(rgb: np.ndarray) -> Tuple[Optional[np.ndarray], Dict]:
    """rgb (H, W, 3) uint8 -> ((ink label map, ink colours) or None when the picture is not flat artwork, info)"""
    from skimage.segmentation import watershed
    H, W = rgb.shape[:2]
    lab = _lab(rgb)
    blur = cv2.GaussianBlur(lab, (0, 0), 0.8)
    g = np.zeros((H, W), np.float32)
    for c in range(3):
        gx = cv2.Sobel(blur[..., c], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur[..., c], cv2.CV_32F, 0, 1, ksize=3)
        g = np.maximum(g, np.hypot(gx, gy) / 8)
    interior = g < 1.5
    info = {"flat": False, "interior": round(float(interior.mean()), 3)}
    if interior.mean() < 0.5:
        return None, info
    ipx = lab[interior]
    if len(ipx) > 400_000:
        ipx = ipx[np.random.default_rng(0).choice(len(ipx), 400_000, replace=False)]
    inks = _inks(ipx, 0.0005)
    info["inks"] = int(len(inks))
    if len(inks) < 2 or len(inks) > MAX_INKS:
        return None, info
    d = np.stack([np.linalg.norm(lab - k, axis=2) for k in inks], 0)
    near, dmin = np.argmin(d, 0), np.min(d, 0)
    explained = float((dmin[interior] < 10).mean())
    resid = float(dmin[interior & (dmin < 10)].mean())
    info.update(explained=round(explained, 3), residual=round(resid, 2))
    if explained < 0.97 or resid > 3.5:
        return None, info
    # colours off every ink may only be thin edge bands (halos, anti-aliasing), never areas of their own (mist, shading)
    far = (dmin > 12).astype(np.uint8)
    wide = cv2.erode(far, np.ones((5, 5), np.uint8))
    if wide.mean() > 0.002 and len(inks) < MAX_INKS:
        # an ink with little flat interior of its own (thin red strokes, smeared by JPEG colour blur) still fills
        # areas wider than any halo: add the colours of those areas as inks and look again
        extra = [e for e in _inks(lab[wide > 0], 0.05) if np.linalg.norm(inks - e, axis=1).min() > 25]
        if len(extra):           # (a really different colour: JPEG blotches of a known ink are not inks)
            inks = np.concatenate([inks, extra])[:MAX_INKS]
            d = np.stack([np.linalg.norm(lab - k, axis=2) for k in inks], 0)
            near, dmin = np.argmin(d, 0), np.min(d, 0)
            far = (dmin > 12).astype(np.uint8)
            wide = cv2.erode(far, np.ones((5, 5), np.uint8))
            info["inks"] = int(len(inks))
    info["off_ink"] = round(float(far.mean()), 4)
    info["off_ink_wide"] = round(float(wide.mean()), 5)
    if wide.mean() > 0.002:
        return None, info
    # markers: flat interiors, and the cores of thin lines (any pixel already at an ink's colour)
    markers = np.zeros((H, W), np.int32)
    sure = (interior & (dmin < 10)) | (dmin < 5)
    markers[sure] = near[sure] + 1
    lbl = watershed(g, markers) - 1
    # small holes and dots (the eye of an A, the dot of an i) have no flat interior: give back any blob of pixels that
    # is clearly another ink and at least ~3 px across; halo bands (1-2 px wide) stay absorbed
    order = np.sort(d, 0)
    border = np.concatenate([near[0], near[-1], near[:, 0], near[:, -1]])
    page = int(np.bincount(border, minlength=len(inks)).argmax())
    clear = (order[0] < 0.6 * order[1]) & (order[0] < 30)
    for k in range(len(inks)):
        cand = ((near == k) & clear & (lbl != k)).astype(np.uint8)
        if not cand.any():
            continue
        n, cc, st, _ = cv2.connectedComponentsWithStats(cand, 8)
        dt = cv2.distanceTransform(cand, cv2.DIST_L2, 3)
        for j in range(1, n):
            if st[j, 4] < 4:
                continue
            x, y, w, h = st[j, :4]
            sub = cc[y:y + h, x:x + w] == j
            width = dt[y:y + h, x:x + w][sub].max()
            if width < 1.4:
                # thinner: only the page showing through (a counter, the gap between letter arms) or an ink that
                # is already right there around it
                if width < 0.9:
                    continue
                y0, x0, y1, x1 = max(0, y - 2), max(0, x - 2), min(H, y + h + 2), min(W, x + w + 2)
                blob = np.zeros((y1 - y0, x1 - x0), bool)
                blob[y - y0:y - y0 + h, x - x0:x - x0 + w] = sub
                ring = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~blob
                if k != page and (lbl[y0:y1, x0:x1][ring] == k).mean() < 0.15:
                    continue
            lbl[y:y + h, x:x + w][sub] = k
    # specks: smaller than a stroke -> the ink around them
    min_area = max(6, int(2e-5 * H * W))
    for _ in range(2):
        changed = 0
        for k in range(len(inks)):
            n, cc, st, _ = cv2.connectedComponentsWithStats((lbl == k).astype(np.uint8), 8)
            for j in np.nonzero(st[1:, 4] < min_area)[0] + 1:
                x, y, w, h = st[j, :4]
                y0, x0 = max(0, y - 1), max(0, x - 1)
                sub = cc[y0:y + h + 1, x0:x + w + 1] == j
                ring = cv2.dilate(sub.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~sub
                around = lbl[y0:y + h + 1, x0:x + w + 1][ring]
                around = around[around != k]
                if len(around):
                    lbl[y0:y + h + 1, x0:x + w + 1][sub] = np.bincount(around).argmax()
                    changed += 1
        if not changed:
            break
    # a gradient is not two inks: neighbouring inks must meet at an edge, not fade into each other
    edge = (lbl != np.roll(lbl, 1, 0)) | (lbl != np.roll(lbl, 1, 1))
    edge[0, :] = edge[:, 0] = False
    soft = float((g[edge] < 3).mean()) if edge.any() else 0.0
    info["soft_edges"] = round(soft, 3)
    if soft > 0.25:
        return None, info
    # snap near-white / near-black inks
    out = inks.copy()
    for i, (L, a, b) in enumerate(inks):
        ch = np.hypot(a, b)
        if L > 95 and ch < 4:
            out[i] = [100, 0, 0]
        elif L < 6 and ch < 4:
            out[i] = [0, 0, 0]
    cols = _rgb(out[None])[0]
    cols[(out[:, 0] == 100)] = 255                      # exactly white (Lab -> RGB rounding gives 254)
    cols[(out[:, 0] == 0) & (np.abs(out[:, 1:]).sum(1) == 0)] = 0
    info.update(flat=True, inks=int(len(inks)), palette=["#%02x%02x%02x" % tuple(int(v) for v in c) for c in cols])
    return (lbl.astype(np.uint8), cols), info


def paint(ink_map, size: Tuple[int, int], aa: bool = False) -> np.ndarray:
    """the cleaned picture at any size (w, h): each ink's area is resized smoothly and every pixel takes the strongest
    ink, so edges stay smooth curves at the new size but carry no in-between colours.
    aa: anti-aliased edges, as a clean drawing renders (drawn 3x larger, then averaged down): inks stay exact inside,
    and the shape fitting downstream sees a smooth edge, not a pixel staircase"""
    if aa:
        w, h = size
        big = paint(ink_map, (3 * w, 3 * h))
        return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    lbl, cols = ink_map
    w, h = size
    s = w / lbl.shape[1]
    best = np.full((h, w), -1.0, np.float32)
    out = np.zeros((h, w), np.uint8)
    for k in range(len(cols)):
        m = (lbl == k).astype(np.float32)
        if s < 1:
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
        else:
            m = cv2.resize(cv2.GaussianBlur(m, (0, 0), 0.7), (w, h), interpolation=cv2.INTER_CUBIC)
        win = m > best
        out[win] = k
        best[win] = m[win]
    return cols[out]


def worth_cleaning(rgb: np.ndarray, ink_map, min_halo: float = 0.03, max_damage: float = 0.03,
                   smooth: Optional[np.ndarray] = None, min_kept: float = 0.9) -> Tuple[bool, Dict]:
    """clean a dirty picture, never at the cost of a real colour; a clean one only when nothing at all is lost.
    halo:   share of the pixels just beside each edge that are far from their ink (halos, ringing, jpeg noise);
            a clean drawing has almost none (<= 0.012 on the website examples, 0.156 on an upscaled logo);
    damage: share of the inner pixels that would change colour (> 6 dE): a real tone (a page, a shadow band) that
            the inks would merge away."""
    lbl, cols = ink_map
    H, W = rgb.shape[:2]
    painted = paint(ink_map, (W, H))
    d = np.linalg.norm(_lab(rgb) - _lab(painted), axis=2)
    # damage is judged against a denoised copy when given: grain is not a tone the inks lose
    ds = d if smooth is None else np.linalg.norm(_lab(smooth) - _lab(painted), axis=2)
    if lbl.shape != (H, W):
        lbl = cv2.resize(lbl, (W, H), interpolation=cv2.INTER_NEAREST)
    k3 = np.ones((3, 3), np.uint8)
    edge1 = cv2.morphologyEx(lbl, cv2.MORPH_GRADIENT, k3) > 0
    edge = cv2.dilate(edge1.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    band = edge & ~edge1
    halo = float((d[band] > 10).mean()) if band.any() else 0.0
    damage = float((ds[~edge] > 6).mean()) if (~edge).any() else 0.0
    # kept: of the pixels that clearly belong to an ink (thin strokes included, which "damage" does not see), the
    # share that the ink still covers; the worst ink counts. A branch or a butterfly painted over drops it.
    ls, lp = _lab(rgb if smooth is None else smooth), _lab(painted)
    ck = _lab(cols[None].astype(np.uint8))[0]
    dk = np.stack([np.linalg.norm(ls - k, axis=2) for k in ck])
    dp = np.stack([np.linalg.norm(lp - k, axis=2) for k in ck]).argmin(0)
    owner, srt = dk.argmin(0), np.sort(dk, 0)
    clear = (srt[0] < 20) & (srt[1] > 2 * srt[0] + 10)
    kept = 1.0
    for k in range(len(ck)):
        own = clear & (owner == k)
        if own.sum() >= max(20, 0.0005 * H * W):
            got = cv2.dilate((dp == k).astype(np.uint8), k3) > 0
            kept = min(kept, float((own & got).sum() / own.sum()))
    ok = kept >= min_kept and ((halo >= min_halo and damage <= max_damage) or damage <= CLEAN_DAMAGE)
    return ok, {"halo": round(halo, 3), "damage": round(damage, 4), "kept": round(kept, 3)}


def prepare_flat(rgb: np.ndarray) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray]], Dict]:
    """get a dirty upload ready before anything is drawn, whatever its file type (a PNG can hold an upscaled or
    re-saved JPEG picture just as well). Tries, in order, until the picture reads as flat artwork:
      the picture as it is;  denoised (mean shift: grain and JPEG blocks settle into flat areas, edges stay);
      denoised at 1/2 and 1/3 size (a blurry upscale: its wide soft edges become sharp again at its real size).
    Returns the ink map (any of those sizes; paint() draws it back at full size) and info; info["clean"] says whether
    the picture is dirty enough to be repainted with its inks (halos beside the edges) and nothing real is lost (no
    inner area changes colour, judged against the denoised copy). The ink map is returned even when not cleaning:
    it still tells where the letters are."""
    H, W = rgb.shape[:2]
    smooth = None
    first = None
    info: Dict = {"flat": False, "clean": False}
    for s in (1, 2, 3):
        if s > 1 and min(H, W) / s < 64:
            break
        for name in (("as-is", "denoised") if s == 1 else ("denoised",)):
            if name == "denoised" and smooth is None:
                smooth = cv2.pyrMeanShiftFiltering(rgb, 6, 18)
            a = rgb if name == "as-is" else smooth
            if s > 1:
                a = cv2.resize(a, (round(W / s), round(H / s)), interpolation=cv2.INTER_AREA)
            m, info = flatten_inks(a)
            if m is None:
                continue
            if smooth is None:
                smooth = cv2.pyrMeanShiftFiltering(rgb, 6, 18)
            ok, why = worth_cleaning(rgb, m, smooth=smooth, min_halo=MIN_HALO)
            info.update(why, clean=ok, prep=name if s == 1 else f"{name} at 1/{s}")
            if ok or why["halo"] < MIN_HALO:         # cleaned; or already clean (nothing to fix): stop here
                return m, info
            if first is None:                    # dirty, but this try would lose something: try the next way
                first = (m, info)
    return first if first is not None else (None, {**info, "clean": False})
