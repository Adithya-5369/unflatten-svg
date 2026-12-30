"""
Clean flat artwork before it is vectorised: find the few real inks of a logo or icon and repaint the picture with them.

A logo saved as JPEG, upscaled or screenshotted carries light halos on every edge, in-between shades and specks.
Vectorised as they are, each of these becomes a shape of its own, while a designer sees only a handful of inks. This
module finds those inks and repaints the picture with only them:

  1. inks    the colours of the flat interiors (pixels whose neighbourhood barely changes), grouped by colour;
  2. edges   every other pixel (halos, anti-aliasing, noise) joins an ink by a watershed on the colour gradient,
             grown from the interiors, so the boundary between two inks settles on the real edge and thin strokes
             and small text keep their shape;
  3. specks  pieces smaller than a stroke merge into the ink around them;
  4. snap    an ink very close to white or black becomes exactly white or black.

The repaint only happens when the picture really is flat: the interiors must be explained by the inks, and
neighbouring inks must meet at an edge rather than fade into each other (gradients and shading are left alone).
The method needs no training and is deterministic.

Main entry points:
  prepare_flat(rgb)          tries the picture as it is, denoised, and at smaller sizes; returns an ink map and info.
  flatten_inks(rgb)          finds the inks of one picture and its ink label map.
  paint(ink_map, size)       draws an ink map back as an RGB picture at any size.
  worth_cleaning(rgb, map)   decides whether repainting helps (removes halos) without losing a real colour.
"""

from __future__ import annotations

import cv2
import numpy as np

MAX_INKS = 12
SOFT = {2: 0.66, 3: 0.58}  # a reduced copy is tried only when the edges are softer than this (see edge_sharpness)
MIN_HALO = 0.03  # a dirty picture (halos beside its edges) is cleaned if it loses no more than 3% of its inner area
MIN_GRAIN = 1.5  # grain in the flat areas (Lab units, see worth_cleaning) above which a picture counts as dirty too
CLEAN_DAMAGE = -1.0  # a clean picture is never repainted: its own anti-aliased edges fit shapes better than any repaint


def _lab(rgb: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB to float32 CIE Lab (L in 0..100, a and b centred on 0)."""
    return (
        cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32) * np.float32([100 / 255, 1, 1])
        - np.float32([0, 128, 128])
    ).astype(np.float32)


def _rgb(lab: np.ndarray) -> np.ndarray:
    """Convert CIE Lab (as produced by `_lab`) back to uint8 RGB."""
    lab8 = np.clip((lab + [0, 128, 128]) * [255 / 100, 1, 1], 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab8.reshape(-1, 1, 3), cv2.COLOR_LAB2RGB).reshape(lab.shape)


def _inks(px: np.ndarray, min_share: float) -> np.ndarray:
    """Find the main colours of a set of Lab pixels by mode seeking.

    Repeatedly takes the most common (coarsely quantised) colour among the pixels not yet assigned, gathers every
    pixel within 10 dE of it, and records the median of that group as an ink. Groups smaller than `min_share` of all
    pixels are discarded. Stops when fewer than 1% of the pixels are left or enough inks have been found.

    Returns an (n, 3) float32 array of Lab inks.
    """
    quantised = np.round(px / 3).astype(np.int32)
    keys, inverse = np.unique(
        quantised[:, 0] * 1_000_000 + (quantised[:, 1] + 200) * 1000 + (quantised[:, 2] + 200), return_inverse=True
    )
    left = np.ones(len(px), bool)
    inks = []
    n = len(px)
    while left.sum() > 0.01 * n and len(inks) < MAX_INKS + 4:
        counts = np.bincount(inverse[left], minlength=len(keys))
        seed = px[left][np.argmax(counts[inverse[left]])]
        near = left & (np.linalg.norm(px - seed, axis=1) < 10)
        ink = np.median(px[near], 0)
        near = left & (np.linalg.norm(px - ink, axis=1) < 10)
        if near.sum() < min_share * n:
            left &= ~near
            continue
        inks.append(np.median(px[near], 0))
        left &= ~near
    return np.array(inks, np.float32)


def flatten_inks(rgb: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict]:
    """Find the inks of a picture and assign every pixel to one of them.

    Args:
        rgb: (H, W, 3) uint8 picture.

    Returns:
        (ink_map, info). `ink_map` is (labels, colours): an (H, W) uint8 map of ink indices and an (n, 3) uint8 array
        of ink colours in RGB. It is None when the picture is not flat artwork. `info` holds the measurements behind
        the decision ("flat", "interior", "inks", "explained", ...) and, when flat, the "palette" as hex strings.
    """
    from skimage.segmentation import watershed

    H, W = rgb.shape[:2]
    lab = _lab(rgb)
    blur = cv2.GaussianBlur(lab, (0, 0), 0.8)
    gradient = np.zeros((H, W), np.float32)
    for channel in range(3):
        gx = cv2.Sobel(blur[..., channel], cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(blur[..., channel], cv2.CV_32F, 0, 1, ksize=3)
        gradient = np.maximum(gradient, np.hypot(gx, gy) / 8)
    interior = gradient < 1.5
    info = {"flat": False, "interior": round(float(interior.mean()), 3)}
    if interior.mean() < 0.5:
        return None, info
    interior_px = lab[interior]
    if len(interior_px) > 400_000:
        interior_px = interior_px[np.random.default_rng(0).choice(len(interior_px), 400_000, replace=False)]
    inks = _inks(interior_px, 0.0005)
    info["inks"] = int(len(inks))
    if len(inks) < 2 or len(inks) > MAX_INKS:
        return None, info
    dist = np.stack([np.linalg.norm(lab - ink, axis=2) for ink in inks], 0)
    nearest, dist_min = np.argmin(dist, 0), np.min(dist, 0)
    explained = float((dist_min[interior] < 10).mean())
    residual = float(dist_min[interior & (dist_min < 10)].mean())
    info.update(explained=round(explained, 3), residual=round(residual, 2))
    if explained < 0.97 or residual > 3.5:
        return None, info
    # Colours far from every ink may only form thin edge bands (halos, anti-aliasing), never areas of their own
    # (mist, shading).
    far = (dist_min > 12).astype(np.uint8)
    wide = cv2.erode(far, np.ones((5, 5), np.uint8))
    if wide.mean() > 0.002 and len(inks) < MAX_INKS:
        # An ink with little flat interior of its own (thin red strokes, smeared by JPEG colour blur) still fills
        # areas wider than any halo: add the colours of those areas as inks and look again. Only clearly different
        # colours count; JPEG blotches of a known ink are not inks.
        extra = [e for e in _inks(lab[wide > 0], 0.05) if np.linalg.norm(inks - e, axis=1).min() > 25]
        if len(extra):
            inks = np.concatenate([inks, extra])[:MAX_INKS]
            dist = np.stack([np.linalg.norm(lab - ink, axis=2) for ink in inks], 0)
            nearest, dist_min = np.argmin(dist, 0), np.min(dist, 0)
            far = (dist_min > 12).astype(np.uint8)
            wide = cv2.erode(far, np.ones((5, 5), np.uint8))
            info["inks"] = int(len(inks))
    info["off_ink"] = round(float(far.mean()), 4)
    info["off_ink_wide"] = round(float(wide.mean()), 5)
    if wide.mean() > 0.002:
        return None, info
    # Watershed markers: the flat interiors, and the cores of thin lines (any pixel already at an ink's colour).
    markers = np.zeros((H, W), np.int32)
    sure = (interior & (dist_min < 10)) | (dist_min < 5)
    markers[sure] = nearest[sure] + 1
    labels = watershed(gradient, markers) - 1
    # Small holes and dots (the eye of an A, the dot of an i) have no flat interior: give back any blob of pixels
    # that is clearly another ink and at least ~3 px across. Halo bands (1-2 px wide) stay absorbed.
    sorted_dist = np.sort(dist, 0)
    border = np.concatenate([nearest[0], nearest[-1], nearest[:, 0], nearest[:, -1]])
    page = int(np.bincount(border, minlength=len(inks)).argmax())
    clear = (sorted_dist[0] < 0.6 * sorted_dist[1]) & (sorted_dist[0] < 30)
    for k in range(len(inks)):
        candidates = ((nearest == k) & clear & (labels != k)).astype(np.uint8)
        if not candidates.any():
            continue
        n, cc, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
        dist_to_edge = cv2.distanceTransform(candidates, cv2.DIST_L2, 3)
        for j in range(1, n):
            if stats[j, 4] < 4:
                continue
            x, y, w, h = stats[j, :4]
            sub = cc[y : y + h, x : x + w] == j
            width = dist_to_edge[y : y + h, x : x + w][sub].max()
            if width < 1.4:
                # A thinner blob is only given back when it is the page showing through (a counter, the gap
                # between letter arms) or when the same ink already surrounds it.
                if width < 0.9:
                    continue
                y0, x0, y1, x1 = max(0, y - 2), max(0, x - 2), min(H, y + h + 2), min(W, x + w + 2)
                blob = np.zeros((y1 - y0, x1 - x0), bool)
                blob[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = sub
                ring = cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~blob
                if k != page and (labels[y0:y1, x0:x1][ring] == k).mean() < 0.15:
                    continue
            labels[y : y + h, x : x + w][sub] = k
    # Specks smaller than a stroke take the ink around them.
    min_area = max(6, int(2e-5 * H * W))
    for _ in range(2):
        changed = 0
        for k in range(len(inks)):
            n, cc, stats, _ = cv2.connectedComponentsWithStats((labels == k).astype(np.uint8), 8)
            for j in np.nonzero(stats[1:, 4] < min_area)[0] + 1:
                x, y, w, h = stats[j, :4]
                y0, x0 = max(0, y - 1), max(0, x - 1)
                sub = cc[y0 : y + h + 1, x0 : x + w + 1] == j
                ring = cv2.dilate(sub.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~sub
                around = labels[y0 : y + h + 1, x0 : x + w + 1][ring]
                around = around[around != k]
                if len(around):
                    labels[y0 : y + h + 1, x0 : x + w + 1][sub] = np.bincount(around).argmax()
                    changed += 1
        if not changed:
            break
    # A gradient is not two inks: neighbouring inks must meet at an edge, not fade into each other.
    edge = (labels != np.roll(labels, 1, 0)) | (labels != np.roll(labels, 1, 1))
    edge[0, :] = edge[:, 0] = False
    soft = float((gradient[edge] < 3).mean()) if edge.any() else 0.0
    info["soft_edges"] = round(soft, 3)
    if soft > 0.25:
        return None, info
    # Snap near-white and near-black inks to exact white and black.
    snapped = inks.copy()
    for i, (L, a, b) in enumerate(inks):
        chroma = np.hypot(a, b)
        if L > 95 and chroma < 4:
            snapped[i] = [100, 0, 0]
        elif L < 6 and chroma < 4:
            snapped[i] = [0, 0, 0]
    colours = _rgb(snapped[None])[0]
    colours[(snapped[:, 0] == 100)] = 255  # exactly white (Lab -> RGB rounding gives 254)
    colours[(snapped[:, 0] == 0) & (np.abs(snapped[:, 1:]).sum(1) == 0)] = 0
    palette = ["#" + "".join(f"{int(v):02x}" for v in colour) for colour in colours]
    info.update(flat=True, inks=int(len(inks)), palette=palette)
    return (labels.astype(np.uint8), colours), info


def paint(ink_map, size: tuple[int, int], aa: bool = False) -> np.ndarray:
    """Draw an ink map as an RGB picture of any size.

    Each ink's area is resized smoothly and every output pixel takes the strongest ink, so edges stay smooth curves
    at the new size but carry no in-between colours.

    Args:
        ink_map: (labels, colours) as returned by `flatten_inks`.
        size: output size as (width, height).
        aa: anti-alias the edges the way a clean drawing renders (drawn 3x larger, then averaged down). The inks stay
            exact inside, and the shape fitting downstream sees a smooth edge instead of a pixel staircase.

    Returns:
        (height, width, 3) uint8 picture.
    """
    if aa:
        w, h = size
        big = paint(ink_map, (3 * w, 3 * h))
        return cv2.resize(big, (w, h), interpolation=cv2.INTER_AREA)
    labels, colours = ink_map
    w, h = size
    scale = w / labels.shape[1]
    best = np.full((h, w), -1.0, np.float32)
    out = np.zeros((h, w), np.uint8)
    for k in range(len(colours)):
        weight = (labels == k).astype(np.float32)
        if scale < 1:
            weight = cv2.resize(weight, (w, h), interpolation=cv2.INTER_AREA)
        else:
            weight = cv2.resize(cv2.GaussianBlur(weight, (0, 0), 0.7), (w, h), interpolation=cv2.INTER_CUBIC)
        wins = weight > best
        out[wins] = k
        best[wins] = weight[wins]
    return colours[out]


def worth_cleaning(
    rgb: np.ndarray,
    ink_map,
    min_halo: float = 0.03,
    max_damage: float = 0.03,
    smooth: np.ndarray | None = None,
    min_kept: float = 0.9,
) -> tuple[bool, dict]:
    """Decide whether repainting a picture with its inks is an improvement.

    A dirty picture is cleaned, but never at the cost of a real colour; a clean one only when nothing at all is lost.
    Four measures are used:

    - halo: share of the pixels just beside each edge that are far from their ink (halos, ringing, JPEG noise).
      A clean drawing has almost none (<= 0.012 on the website examples, against 0.156 on an upscaled logo).
    - grain: how far a typical inner pixel is from the average of its neighbours (film grain, sensor noise). Zero in
      a clean drawing.
    - damage: share of the inner pixels that would change colour by more than 6 dE. These are real tones (a page,
      a shadow band) that the inks would merge away.
    - kept: of the pixels that clearly belong to an ink (thin strokes included, which "damage" does not see), the
      share that the ink still covers after repainting, for the worst ink.

    Args:
        rgb: (H, W, 3) uint8 picture.
        ink_map: (labels, colours) from `flatten_inks`, at this size or a smaller one.
        min_halo: halo share above which the picture counts as dirty.
        max_damage: largest damage allowed when cleaning a dirty picture.
        smooth: optional denoised copy of `rgb`; damage and kept are judged against it, since grain is not a tone
            the inks lose.
        min_kept: smallest kept share allowed.

    Returns:
        (ok, {"halo", "grain", "damage", "kept"}).
    """
    labels, colours = ink_map
    H, W = rgb.shape[:2]
    painted = paint(ink_map, (W, H))
    diff = np.linalg.norm(_lab(rgb) - _lab(painted), axis=2)
    diff_smooth = diff if smooth is None else np.linalg.norm(_lab(smooth) - _lab(painted), axis=2)
    if labels.shape != (H, W):
        labels = cv2.resize(labels, (W, H), interpolation=cv2.INTER_NEAREST)
    kernel3 = np.ones((3, 3), np.uint8)
    edge1 = cv2.morphologyEx(labels, cv2.MORPH_GRADIENT, kernel3) > 0
    edge = cv2.dilate(edge1.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    band = edge & ~edge1
    halo = float((diff[band] > 10).mean()) if band.any() else 0.0
    damage = float((diff_smooth[~edge] > 6).mean()) if (~edge).any() else 0.0
    lab = _lab(rgb)
    rough = np.linalg.norm(lab - cv2.blur(lab, (3, 3)), axis=2)
    grain = float(np.median(rough[~edge])) if (~edge).any() else 0.0
    # A branch or a butterfly painted over by a neighbouring ink drops "kept".
    lab_src, lab_painted = _lab(rgb if smooth is None else smooth), _lab(painted)
    ink_lab = _lab(colours[None].astype(np.uint8))[0]
    dist_to_ink = np.stack([np.linalg.norm(lab_src - ink, axis=2) for ink in ink_lab])
    painted_ink = np.stack([np.linalg.norm(lab_painted - ink, axis=2) for ink in ink_lab]).argmin(0)
    owner, sorted_dist = dist_to_ink.argmin(0), np.sort(dist_to_ink, 0)
    clear = (sorted_dist[0] < 20) & (sorted_dist[1] > 2 * sorted_dist[0] + 10)
    kept = 1.0
    for k in range(len(ink_lab)):
        own = clear & (owner == k)
        if own.sum() >= max(20, 0.0005 * H * W):
            covered = cv2.dilate((painted_ink == k).astype(np.uint8), kernel3) > 0
            kept = min(kept, float((own & covered).sum() / own.sum()))
    dirty = halo >= min_halo or grain >= MIN_GRAIN
    ok = kept >= min_kept and ((dirty and damage <= max_damage) or damage <= CLEAN_DAMAGE)
    return ok, {"halo": round(halo, 3), "grain": round(grain, 2), "damage": round(damage, 4), "kept": round(kept, 3)}


def edge_sharpness(rgb: np.ndarray) -> float:
    """How much of the colour step at an edge happens within two pixels (median over the strong edges).

    About 0.72 for a clean drawing at its real size, 0.6 to 0.7 for one enlarged twice and 0.5 for one enlarged three
    times. Returns 1.0 when there are too few edges to tell.
    """
    lab, steps = _lab(rgb), []
    for a in (lab, lab.transpose(1, 0, 2)):
        if a.shape[1] < 16:
            continue
        across = np.linalg.norm(a[:, 8:] - a[:, :-8], axis=2)
        within = np.linalg.norm(a[:, 5:-3] - a[:, 3:-5], axis=2)
        slope = np.linalg.norm(a[:, 4:-4] - a[:, 3:-5], axis=2)
        steepest = slope == np.max([np.roll(slope, i, 1) for i in range(-3, 4)], 0)
        strong = steepest & (across > 25)
        steps.append((within / np.maximum(across, 1))[strong])
    steps = np.concatenate(steps) if steps else np.zeros(0)
    return float(np.median(steps)) if len(steps) > 50 else 1.0


def prepare_flat(rgb: np.ndarray) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict]:
    """Get an uploaded picture ready before anything is drawn, whatever its file type.

    A PNG can hold an upscaled or re-saved JPEG picture just as well, so every upload is checked. The picture is
    tried in these forms, in order, until it reads as flat artwork:

    1. as it is;
    2. denoised (mean shift: grain and JPEG blocks settle into flat areas, edges stay);
    3. denoised at 1/2 and 1/3 size (a blurry upscale: its wide soft edges become sharp again at its real size).
       Only when the edges really are soft: the small copy of a sharp picture misses its edges, which looks like
       halos, and redrawing the picture from it would turn smooth curves into enlarged pixel steps.

    Returns:
        (ink_map, info). The ink map may be at any of those sizes; `paint` draws it back at full size. It is returned
        even when the picture is not cleaned, since it still tells where the letters are. info["clean"] says whether
        the picture is dirty enough to be repainted with its inks (halos beside the edges) while nothing real is lost
        (no inner area changes colour, judged against the denoised copy). The ink map is None when no form reads as
        flat artwork.
    """
    H, W = rgb.shape[:2]
    smooth = None
    first = None
    info: dict = {"flat": False, "clean": False}
    for scale in (1, 2, 3):
        if scale > 1 and min(H, W) / scale < 64:
            break
        if scale > 1 and edge_sharpness(rgb) >= SOFT[scale]:
            continue
        for name in ("as-is", "denoised") if scale == 1 else ("denoised",):
            if name == "denoised" and smooth is None:
                smooth = cv2.pyrMeanShiftFiltering(rgb, 6, 18)
            img = rgb if name == "as-is" else smooth
            if scale > 1:
                img = cv2.resize(img, (round(W / scale), round(H / scale)), interpolation=cv2.INTER_AREA)
            ink_map, info = flatten_inks(img)
            if ink_map is None:
                continue
            if smooth is None:
                smooth = cv2.pyrMeanShiftFiltering(rgb, 6, 18)
            ok, why = worth_cleaning(rgb, ink_map, smooth=smooth, min_halo=MIN_HALO)
            info.update(why, clean=ok, prep=name if scale == 1 else f"{name} at 1/{scale}")
            # Stop when the picture was cleaned, or when it is already clean and there is nothing to fix.
            if ok or (why["halo"] < MIN_HALO and why["grain"] < MIN_GRAIN):
                return ink_map, info
            # Dirty, but this form would lose something: remember it and try the next form.
            if first is None:
                first = (ink_map, info)
    return first if first is not None else (None, {**info, "clean": False})
