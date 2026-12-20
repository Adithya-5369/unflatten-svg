"""
Hand-drawn sketches (pen, pencil, marker on paper; scanned or photographed) redrawn as designer shapes.

A sketch is not traced. Its wobbly strokes and streaky fills are read as the shapes the person meant to draw, and
those shapes are drawn again cleanly:

  1. The paper is found and the lighting evened out, so the paper becomes white and the fills keep their true
     colours (`_prepare`).
  2. The ink is the thin strokes of one dark, low-colour pen, on paper or across a fill; its typical width becomes
     the stroke width (`_ink`). Small gaps the hand left between strokes are bridged (`_bridge`).
  3. Every area the ink closes off is one region (a roof, a window, the sun). The paper around the drawing is the
     page. Each region gets one flat colour: the middle colour of its inside, away from the ink. Areas of one colour
     that the gap closing pinched apart are joined again (`_merge_pinched`).
  4. Regions that touch each other through the ink form one object (a house: walls, roof, windows, door); big areas
     at the picture's edge (grass, sky) are the backdrop. A detector, when given, names the objects.
  5. Each region is redrawn as the simplest shape that explains it: a circle, ellipse, rectangle, triangle or
     polygon (sides fitted as straight lines, corners where they meet), else a smooth path with few points
     (`_fit_region`). A shape may run under the other parts of its own object (the wall's rectangle under the door,
     a flower's centre under its petals), never over the page or another object; the parts are then ordered so
     whatever runs under another is drawn first, and a part that would still show over an earlier one is fitted
     again. Its outline sits on the middle of the ink line, and it gets the ink as a stroke when ink runs along
     most of its visible outline.
  6. Ink no shape explains (a ground line, a stalk, a scribble) is drawn as open strokes: a straight <line> when
     it is straight, else a smooth path; straight pieces that continue each other become one line.

`detect_sketch` decides whether an image is a hand-made sketch; `build_sketch` makes the SVG.
"""

from __future__ import annotations

import numpy as np

WORK_SIDE = 1024  # the sketch is redrawn on a copy with this long side
LIGHT_SIGMA = 0.06  # paper lighting is smoothed over this share of the long side
PAPER_DE = 5.0  # a region this close to the paper colour (Lab distance) is unpainted paper
MERGE_DE = 10.0  # region colours closer than this share one swatch
MIN_REGION = 0.0005  # share of the picture a closed area needs to become a shape
BACKDROP_SHARE = 0.06  # an area at the picture's edge at least this big is backdrop (grass, sky), not an object
MISS, SPILL = 0.03, 0.03  # a fitted shape may miss / overdraw at most these shares (beyond the wobble band)
STROKE_SHARE = 0.6  # a shape gets the ink as its stroke when ink runs along this share of its visible outline
INK_HUE = 16.0  # solid dark ink lies this close (Lab a*b*) to the pen's own hue
INK_HAT = (7.0, 20.0, 40.0)  # a thin stroke stands out (Lab) by: on paper >= the first; on a fill, Otsu clipped
RULING_DE = 12.0  # ink this close (Lab) to a ruling's colour is the ruling
OFF_DARK, OFF_BUSY = 45.0, 0.12  # a part off the sheet this dark (L*) or this full of 'ink' is a desk
FILL_DE = 14.0  # colour this far (Lab) from the white paper is filled in
FILL_SPLIT = 0.6  # a fill covering less of its area than this is an area of its own
PEN_DE = 15.0  # pens closer than this (Lab) are one pen
INK_MAX = 0.012  # the thickest pen (a marker), as a share of the long side
SHADOW_C, SHADOW_SHARE = 8.0, 0.02  # a grey (chroma below), light, big 'fill' is a shadow
PAPER_L = 30.0  # a paper this dark (Lab L*, a dim photo) is still paper
PAPER_TINT = 15.0  # paper pixels lie this close (Lab a*b*) to the paper's own tint
COMPLEXITY = {"circle": 0, "ellipse": 1, "rect": 2, "polygon": 3, "path": 8}  # simpler shapes win near-ties
COVER = 0.05  # a part covering this share of another part of its object is drawn under it
NEAR_TIE = 0.03  # a simpler shape wins when its overlap is at most this much lower
GAP_SHARE = 0.025  # stroke ends this far apart (share of the long side) may be joined
MIN_ENCLOSED = 0.04  # a sketch's ink closes off at least this share of the picture (lettering, photos: less)
OPEN_PAPER, OPEN_PIECES, OPEN_UNEVEN = 0.5, 150, 2.0  # an open drawing: paper share, pieces, colour spread
MIN_FIBRE = 0.08  # paper grain (robust, Lab L*) an open drawing must show
MAX_UNEVEN = 4.0  # typical colour spread (Lab) inside a sketch's areas; shaded photos spread more
MIN_NAME_PROB = 0.2  # CLIP must give a name at least this probability, else the group is named by its colour,
LEAD_PROB, LEAD = 0.1, 1.1  # unless the name has this probability and leads the next noun by this factor
BACKDROP_NAMES = ("sky", "grass", "ground", "field", "water", "sea", "sand", "road", "wall", "floor", "hill")


# ------------------------------------------------------------------ paper, light and ink
def _lab(rgb):
    from skimage.color import rgb2lab

    lab = rgb2lab(np.clip(rgb, 0, 255).astype(np.uint8))
    return lab[..., 0], np.hypot(lab[..., 1], lab[..., 2]), lab


def _prepare(rgb):
    """Even out the paper's lighting: returns (corrected picture with white paper, paper mask, sheet mask) or None.

    The paper is the most common light tone (white, grey, cream, or a coloured sheet). Its colour is estimated
    everywhere by smoothing over the paper pixels only, and every pixel is divided by it, which also removes the
    paper's tint. The sheet is the paper's outline with what is drawn on it (its convex hull): a photo of a sheet
    lying on a desk has desk, hands and shadows outside it.
    """
    import cv2

    f = rgb.astype(np.float32)
    L, C, lab = _lab(rgb)
    floor = min(50.0, float(np.percentile(L, 50)))
    light = floor <= L
    bins = np.round(lab[..., 1:][light] / 4).astype(int)
    keys, counts = np.unique(bins, axis=0, return_counts=True)
    tone = keys[np.argmax(counts)] * 4.0
    near_tone = light & (np.linalg.norm(lab[..., 1:] - tone, axis=2) < 6)
    if near_tone.sum() > 50:
        tone = np.median(lab[..., 1:][near_tone], 0)
    grey = np.linalg.norm(lab[..., 1:] - tone, axis=2) < PAPER_TINT
    if grey.mean() < 0.2:
        return None
    ref = np.percentile(L[grey], 75)
    if ref < PAPER_L:
        return None
    cand = (grey & (L - ref > -20)).astype(np.float32)
    if cand.mean() < 0.15:
        return None
    sigma = LIGHT_SIGMA * max(rgb.shape[:2])
    weight = cv2.GaussianBlur(cand, (0, 0), sigma)
    est = np.empty_like(f)
    for c in range(3):
        global_c = float(np.median(f[..., c][cand > 0]))
        smooth = cv2.GaussianBlur(f[..., c] * cand, (0, 0), sigma) / np.maximum(weight, 1e-4)
        est[..., c] = np.where(weight > 0.05, smooth, global_c)
    out = np.clip(f / np.maximum(est, 1.0) * 255.0, 0, 255).astype(np.uint8)
    paper = cand > 0
    # the sheet: the paper with the strokes on it closed in, as one piece, and its convex hull
    k = max(3, int(0.03 * max(rgb.shape[:2]))) | 1
    disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    body = cv2.morphologyEx(paper.astype(np.uint8), cv2.MORPH_CLOSE, disc)
    cs, _ = cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sheet = np.ones(paper.shape, bool)
    if cs:
        big = max(cs, key=cv2.contourArea)
        if cv2.contourArea(big) >= 0.2 * paper.size:
            hull = np.zeros(paper.shape, np.uint8)
            cv2.drawContours(hull, [cv2.convexHull(big)], -1, 1, -1)
            sheet = hull > 0
    return out, paper, sheet


def _off_sheet(sheet, ink, w, flat=None):
    """What lies off the sheet (desk, hands): the parts outside the sheet that no drawn line borders, or that are
    dark or busy. A drawn area that runs to the frame (grass along the bottom of a scan) has ink along its border
    with the paper and is fairly light and calm; the sheet's own edge has no ink, and a desk is dark or patterned."""
    import cv2

    off = np.zeros(sheet.shape, bool)
    if sheet.all():
        return off
    n, lab = cv2.connectedComponents((~sheet).astype(np.uint8), connectivity=8)
    r = max(3, int(round(2 * w)))
    ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    along = cv2.dilate(ink.astype(np.uint8), ring) > 0
    L = _lab(flat)[0] if flat is not None else None
    for i in range(1, n):
        part = lab == i
        band = (cv2.dilate(part.astype(np.uint8), ring) > 0) & sheet
        edge = band & ~(cv2.erode(band.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
        dark = L is not None and float(np.median(L[part])) < OFF_DARK
        busy = float(ink[part].mean()) > OFF_BUSY
        if edge.sum() < 10 or along[edge].mean() < 0.4 or dark or busy:
            off |= part
    return off


def _rulings(ink, w, lab):
    """Printed rulings (lined or squared paper): three or more long, straight, parallel lines, and only the ink of
    their own colour along them (a pencil line drawn along a blue grid line stays). A single long line (a ground
    line) is drawn and stays."""
    import cv2

    H, W = ink.shape
    side = max(H, W)
    segs = cv2.HoughLinesP(
        ink.astype(np.uint8),
        1,
        np.pi / 360,
        threshold=int(0.25 * side),
        minLineLength=int(0.35 * side),
        maxLineGap=int(max(4, 4 * w)),
    )
    out = np.zeros((H, W), np.uint8)
    if segs is None:
        return out > 0
    segs = segs.reshape(-1, 4).astype(float)
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    done = np.zeros(len(segs), bool)
    for a in np.unique(np.round(ang / 2) * 2):
        pick = (np.abs(((ang - a) + 90) % 180 - 90) <= 2) & ~done
        fam = segs[pick]
        if len(fam) < 3:
            continue
        # distinct lines of the family: offsets across the direction a few stroke widths apart
        t = np.radians(a)
        offs = np.sort(-np.sin(t) * (fam[:, 0] + fam[:, 2]) / 2 + np.cos(t) * (fam[:, 1] + fam[:, 3]) / 2)
        if 1 + int((np.diff(offs) > 3 * w).sum()) < 3:
            continue
        done |= pick
        fm = np.zeros((H, W), np.uint8)
        for x0, y0, x1, y1 in fam:
            cv2.line(fm, (int(x0), int(y0)), (int(x1), int(y1)), 1, max(3, int(round(2 * w)) + 1))
        on = (fm > 0) & ink
        colour = np.median(lab[on], 0)
        out[on & (np.linalg.norm(lab - colour, axis=2) < RULING_DE)] = 1
    return out > 0


def _ink(rgb, sheet=None):
    """The ink: thin strokes that stand out from the white paper, in any pen (pencil, black or coloured).

    Returns (mask, colour) or (None, None). A pixel's strength is its distance from the white paper, by darkness or
    by colour; a top-hat filter of a few stroke widths keeps what is thin, so lines are found on paper or across a
    fill (a pencil line over a blue cup), while fills (a red dress, a brown door) are wide and stay areas. Dark,
    low-colour pen is also taken where it is solid. Printed rulings and whatever lies off the sheet are not ink.
    """
    import cv2
    from skimage.filters import threshold_otsu

    L, C, lab = _lab(rgb)
    dark = 100.0 - L
    strength = np.sqrt(dark**2 + C**2).astype(np.float32)
    side = max(L.shape)

    def tophat(k):
        disc = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        return cv2.morphologyEx(strength, cv2.MORPH_TOPHAT, disc)

    first = tophat(int(max(9, 0.015 * side)) | 1) > 20
    if first.sum() < 50:
        return None, None
    w0 = _stroke_width(first)
    hat = tophat(int(max(5, round(3 * w0 + 1), 2.5 * INK_MAX * side)) | 1)
    # on paper a line only has to stand clear of the paper's grain; inside a fill it must beat the fill's streaks
    bg = strength - hat
    on_paper = bg < 10
    calm = hat[on_paper]
    lo = max(INK_HAT[0], 3.0 * float(np.percentile(calm, 90))) if calm.size > 50 else INK_HAT[0]
    hs = hat[hat > 4]
    hi = float(np.clip(threshold_otsu(hs), *INK_HAT[1:])) if hs.size > 50 else 20.0
    thin = hat > np.where(on_paper, min(lo, hi), hi)
    # dark, low-colour pen where it is solid (a black outline wider than the filter)
    low = C < 25
    sample = dark[low & (dark > 8)]
    thr = float(np.clip(threshold_otsu(sample), 25, 55)) if sample.size > 50 else 40.0
    first_dark = (dark > thr) & low
    core = first_dark & (dark > np.percentile(dark[first_dark], 50)) if first_dark.sum() > 50 else first_dark
    hue = np.median(lab[core][:, 1:], 0) if core.sum() > 50 else np.zeros(2)
    solid = (dark > thr) & (C < 30) & (np.linalg.norm(lab[..., 1:] - hue, axis=2) < INK_HUE)
    # a thin stroke is no wider than the pens: wide pieces are fills that only look thin at their edges
    dt = cv2.distanceTransform((solid | thin).astype(np.uint8), cv2.DIST_L2, 3)
    n_t, ids = cv2.connectedComponents(thin.astype(np.uint8), connectivity=8)
    if n_t > 1:
        widest = np.zeros(n_t)
        np.maximum.at(widest, ids.ravel(), dt.ravel())
        thin &= ~(widest > max(1.5, 1.2 * w0, INK_MAX * side / 2))[ids]
    ink = cv2.medianBlur((solid | thin).astype(np.uint8), 3) > 0
    if sheet is not None and not sheet.all():
        ink &= ~_off_sheet(sheet, ink, w0, rgb)
    ink &= ~_rulings(ink, w0, lab)
    n, lab_ids, stats, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= 12
    ink = keep[lab_ids]
    if not ink.any():
        return None, None
    colour = np.median(rgb[ink & (strength > np.percentile(strength[ink], 40))], 0)
    return ink, colour


def _stroke_width(ink):
    """The typical ink width in pixels (twice the middle distance to the ink's edge along its centre line)."""
    import cv2
    from skimage.morphology import skeletonize

    dt = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 3)
    skel = skeletonize(ink)
    if not skel.any():
        return 2.0
    return float(max(1.5, 2.0 * np.median(dt[skel])))


def _bridge(ink, w):
    """Close the small gaps a hand leaves between strokes: each stroke end facing another stroke (or another end)
    a few stroke widths away is joined to it with a short straight piece of ink."""
    import cv2
    from scipy.spatial import cKDTree
    from skimage.morphology import skeletonize

    skel = skeletonize(ink)
    if skel.sum() < 10:
        return ink
    count = cv2.filter2D(skel.astype(np.uint8), -1, np.ones((3, 3), np.float32)) - 1
    ends = np.argwhere(skel & (count == 1))
    comp = cv2.connectedComponents(skel.astype(np.uint8), connectivity=8)[1]
    pts = np.argwhere(skel)
    tree = cKDTree(pts)
    is_end = np.zeros(skel.shape, bool)
    is_end[tuple(ends.T)] = True
    reach = max(12.0, 2.5 * w, GAP_SHARE * max(ink.shape))

    def spur(e):
        """A short twig off a thick stroke's centre line (it ends at a fork within a stroke width or two)."""
        prev, cur = None, tuple(e)
        for _ in range(int(2 * w) + 2):
            y, x = cur
            nxt = [
                (y + dy, x + dx)
                for dy in (-1, 0, 1)
                for dx in (-1, 0, 1)
                if (dy or dx) and 0 <= y + dy < skel.shape[0] and 0 <= x + dx < skel.shape[1] and skel[y + dy, x + dx]
            ]
            nxt = [q for q in nxt if q != prev]
            if len(nxt) != 1:
                return len(nxt) > 1
            prev, cur = cur, nxt[0]
        return False

    ends = np.array([e for e in ends if not spur(e)], dtype=int).reshape(-1, 2)
    is_end[:] = False
    is_end[tuple(ends.T)] = True

    def heading(e):
        near = pts[tree.query_ball_point(e, max(6.0, 2.5 * w))]
        near = near[comp[tuple(near.T)] == comp[tuple(e)]]
        d = e - near.mean(0)
        n = np.hypot(*d)
        return d / n if n > 1e-6 else None

    head = {tuple(e): heading(e) for e in ends}
    out = ink.astype(np.uint8).copy()
    for e in ends:
        d = head[tuple(e)]
        if d is None:
            continue
        best, best_cost = None, np.inf
        for c in pts[tree.query_ball_point(e, reach)]:
            v = c - e
            dist = np.hypot(*v)
            if dist < 2:
                continue
            facing = float(v @ d) / dist
            if is_end[tuple(c)]:
                # two ends that face each other (the same stroke's start and end too, once they are apart)
                back = head[tuple(c)]
                if back is None or facing < 0.4 or float(-v @ back) / dist < 0.4:
                    continue
                if comp[tuple(c)] == comp[tuple(e)] and dist < 2 * w:
                    continue
            elif comp[tuple(c)] == comp[tuple(e)] or facing < 0.8 or dist > 0.7 * reach:
                continue  # an end running into another stroke: straight ahead and closer
            cost = dist * (2.0 - facing)
            if cost < best_cost:
                best, best_cost = c, cost
        if best is not None:
            cv2.line(out, (int(e[1]), int(e[0])), (int(best[1]), int(best[0])), 1, max(1, int(round(w))))
    return out > 0


def _fills(flat, ink, w, min_area):
    """Colour filled in on the paper, away from the ink: solid pieces at least min_area big (marker streaks and the
    paper showing between them are smoothed over)."""
    import cv2

    L, C, _ = _lab(flat)
    coloured = np.sqrt((100.0 - L) ** 2 + C**2) > FILL_DE
    coloured &= ~(cv2.dilate(ink.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0)
    k = max(3, int(round(w))) | 1
    coloured = cv2.morphologyEx(coloured.astype(np.uint8), cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    coloured = cv2.morphologyEx(coloured, cv2.MORPH_CLOSE, np.ones((2 * k + 1, 2 * k + 1), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(coloured, connectivity=4)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= min_area
    for i in np.nonzero(keep)[0]:
        if st[i, cv2.CC_STAT_AREA] < SHADOW_SHARE * L.size:
            continue
        m = lab == i
        if float(np.median(C[m])) < SHADOW_C and float(np.median(L[m])) > 40:
            keep[i] = False  # a shadow cast over the sheet, not colour put on it
    return keep[lab]


def _areas(flat, ink, w):
    """How a drawing divides the page: (unevenness, enclosed). Unevenness is the typical colour spread inside the
    areas the ink closes off (small for flat fills and paper, large for shaded photos); enclosed is the share of the
    picture inside areas that do not reach the frame."""
    import cv2

    gap = max(3, int(round(1.2 * w)) | 1)
    closed = cv2.morphologyEx(_bridge(ink, w).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats((~closed).astype(np.uint8), connectivity=4)
    H, W = ink.shape
    N = H * W
    _, _, L = _lab(cv2.GaussianBlur(flat, (0, 0), 2))
    enclosed = spread = total = 0.0
    for i in range(1, n):
        a = st[i, 4]
        if a < 0.002 * N:
            continue
        x, y, bw, bh = st[i, :4]
        core = cv2.erode((lab == i).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if core.sum() < 20:
            continue
        v = L[core]
        spread += float(np.median(np.linalg.norm(v - np.median(v, 0), axis=1))) * a
        total += a
        if not (x == 0 or y == 0 or x + bw >= W or y + bh >= H):
            enclosed += a
    return spread / max(total, 1.0), enclosed / N


def detect_sketch(rgb, force: bool = False) -> dict | None:
    """Whether the picture is a hand-made sketch on paper; returns a short report or None.

    A sketch has a light paper covering much of the picture, thin dark strokes on it (not filled silhouettes, not
    thousands of hatching marks), and a hand-made look: grain in the paper, uneven light, or streaky fills. Clean
    digital line art and logos have none of these and keep their own routes. Its ink closes off areas (a house, a
    sun) of fairly even colour; brush lettering encloses almost nothing and photos are shaded. `force` skips the
    hand-made test.
    """
    import cv2
    from skimage.morphology import skeletonize

    prep = _prepare(rgb)
    if prep is None:
        return None
    flat, paper, sheet = prep
    ink, _ = _ink(flat, sheet)
    paper = paper & sheet
    if ink is None:
        return None
    share = float(ink.mean())
    w = _stroke_width(ink)
    skel_len = max(1, int(skeletonize(ink).sum()))
    thinness = ink.sum() / (skel_len * w)  # ~1 for strokes, large for blobs
    pieces = cv2.connectedComponents(ink.astype(np.uint8), connectivity=8)[0] - 1
    L, C, _ = _lab(rgb)
    away = cv2.distanceTransform((~ink & paper).astype(np.uint8), cv2.DIST_L2, 3) > 4
    hp = (L - cv2.GaussianBlur(L.astype(np.float32), (0, 0), 2.0))[away]
    grain = float(np.std(hp)) if hp.size else 0.0
    # the paper's own grain, robust to the edges of flat digital shapes (zero on digital art, never on paper)
    fibre = 1.4826 * float(np.median(np.abs(hp - np.median(hp)))) if hp.size else 0.0
    sig = 0.06 * max(rgb.shape[:2])
    pw = cv2.GaussianBlur(paper.astype(np.float32), (0, 0), sig)
    light = cv2.GaussianBlur((L * paper).astype(np.float32), (0, 0), sig) / np.maximum(pw, 1e-4)
    paper = paper & (pw > 0.3)
    light_range = float(np.percentile(light[paper], 95) - np.percentile(light[paper], 5)) if paper.any() else 0.0
    Lf, Cf, _ = _lab(flat)
    filled = ~ink & ~paper & (Cf > 15)
    texture = 0.0
    if filled.mean() > 0.01:
        hp = Lf - cv2.GaussianBlur(Lf.astype(np.float32), (0, 0), 2.0)
        inner = cv2.erode(filled.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
        texture = float(np.std(hp[inner])) if inner.any() else 0.0
    report = {
        "paper": round(float(paper.mean()), 3),
        "ink": round(share, 4),
        "width": round(w, 2),
        "thinness": round(float(thinness), 2),
        "pieces": int(pieces),
        "grain": round(grain, 2),
        "fibre": round(fibre, 2),
        "light_range": round(light_range, 2),
        "texture": round(texture, 2),
    }
    if not sheet.all():
        flat = flat.copy()
        flat[_off_sheet(sheet, ink, w, flat)] = 255
    uneven, enclosed = _areas(flat, ink, w)
    report["uneven"], report["enclosed"] = round(uneven, 2), round(enclosed, 3)
    drawing = (
        report["paper"] >= 0.2
        and 0.003 <= share <= 0.3
        and w <= max(4.0, 0.03 * max(rgb.shape[:2]))
        and thinness <= 2.5
        and pieces <= 80
        and enclosed >= MIN_ENCLOSED
        and uneven <= MAX_UNEVEN
    )
    handmade = grain >= 0.35 or light_range >= 4.0 or texture >= 2.5
    # an open drawing (a stick figure, a face) closes off little: it needs more paper, real paper grain and calm
    # areas instead (lettering and digital art have no grain, paintings and photos are uneven)
    open_drawing = (
        report["paper"] >= OPEN_PAPER
        and 0.003 <= share <= 0.3
        and w <= max(4.0, 0.03 * max(rgb.shape[:2]))
        and thinness <= 2.5
        and pieces <= OPEN_PIECES
        and uneven <= OPEN_UNEVEN
    )
    if (drawing and (handmade or force)) or (open_drawing and (fibre >= MIN_FIBRE or force)):
        return report
    return None


# ------------------------------------------------------------------ shapes
def _render(shape, size, off):
    """Draw a shape (in picture coordinates) into a bool mask of `size` (h, w) whose corner is `off` (x, y)."""
    import cv2

    h, w = size
    m = np.zeros((h, w), np.uint8)
    ox, oy = off
    s = 4  # sub-pixel precision for cv2's fixed-point drawing
    kind = shape["kind"]
    if kind == "circle":
        cx, cy, r = shape["cx"] - ox, shape["cy"] - oy, shape["r"]
        cv2.circle(m, (round(cx * 16), round(cy * 16)), round(r * 16), 1, -1, cv2.LINE_8, s)
    elif kind == "ellipse":
        cx, cy = shape["cx"] - ox, shape["cy"] - oy
        axes = (round(shape["rx"] * 16), round(shape["ry"] * 16))
        cv2.ellipse(m, (round(cx * 16), round(cy * 16)), axes, shape["angle"], 0, 360, 1, -1, cv2.LINE_8, s)
    else:
        pts = np.asarray(shape["points"], np.float64) - (ox, oy)
        cv2.fillPoly(m, [np.round(pts * 16).astype(np.int32).reshape(-1, 1, 2)], 1, cv2.LINE_8, s)
    return m > 0


def _outline_points(shape, step=2.0):
    """Points along a shape's outline, about `step` pixels apart."""
    kind = shape["kind"]
    if kind in ("circle", "ellipse"):
        rx = shape["r"] if kind == "circle" else shape["rx"]
        ry = shape["r"] if kind == "circle" else shape["ry"]
        n = max(24, int(2 * np.pi * max(rx, ry) / step))
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        a = np.deg2rad(shape.get("angle", 0.0))
        x, y = rx * np.cos(t), ry * np.sin(t)
        return np.stack([shape["cx"] + x * np.cos(a) - y * np.sin(a), shape["cy"] + x * np.sin(a) + y * np.cos(a)], 1)
    pts = np.asarray(shape["points"], float)
    closed = np.vstack([pts, pts[:1]])
    out = []
    for a, b in zip(closed[:-1], closed[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
    return np.vstack(out)


def _contour(mask):
    """The longest outer contour of a mask as an (n, 2) float array."""
    import cv2

    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None
    return max(cs, key=len)[:, 0, :].astype(float)


def _smooth_loop(pts, sigma):
    """Resample a closed outline evenly and smooth it (the hand's wobble goes, the intended curve stays)."""
    from scipy.ndimage import gaussian_filter1d

    closed = np.vstack([pts, pts[:1]])
    seg = np.hypot(*np.diff(closed, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    n = max(16, int(s[-1] / 2.0))
    t = np.linspace(0, s[-1], n, endpoint=False)
    even = np.stack([np.interp(t, s, closed[:, 0]), np.interp(t, s, closed[:, 1])], 1)
    if sigma > 0:
        even = gaussian_filter1d(even, sigma / 2.0, axis=0, mode="wrap")
    return even


def _fit_circle(pts):
    A = np.column_stack([2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))])
    b = (pts**2).sum(1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = np.sqrt(max(c + cx * cx + cy * cy, 1.0))
    return {"kind": "circle", "cx": cx, "cy": cy, "r": r}


def _fit_ellipse(pts):
    import cv2

    if len(pts) < 5:
        return None
    (cx, cy), (a, b), ang = cv2.fitEllipse(pts.astype(np.float32))
    return {"kind": "ellipse", "cx": cx, "cy": cy, "rx": a / 2, "ry": b / 2, "angle": ang}


def _fit_rect(pts):
    """A rectangle through the outline (robust to the wobble); square to the page when nearly so."""
    import cv2

    (cx, cy), _, ang = cv2.minAreaRect(pts.astype(np.float32))
    ang = ((ang + 45) % 90) - 45
    if abs(ang) < 6:
        ang = 0.0
    a = np.deg2rad(ang)
    R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    q = (pts - (cx, cy)) @ R.T
    x0, x1 = np.percentile(q[:, 0], [3, 97])
    y0, y1 = np.percentile(q[:, 1], [3, 97])
    corners = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]) @ R + (cx, cy)
    return {"kind": "rect", "points": corners, "angle": ang}


def _fit_polygon(pts, perimeter, w, n_max=8):
    import cv2

    for frac in (0.02, 0.035, 0.05):
        eps = max(frac * perimeter, 1.5 * w)
        poly = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :]
        if 3 <= len(poly) <= n_max:
            return {"kind": "polygon", "points": _straighten(poly.astype(float), pts)}
    return None


def _straighten(poly, pts):
    """Fit each side of a polygon as a straight line through the outline points along it, and put the corners where
    neighbouring sides meet (a roof whose eaves stick out past the walls keeps its pointed corners)."""
    n = len(poly)
    d = np.full((len(pts), n), np.inf)
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        ab = b - a
        t = np.clip(((pts - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
        d[:, k] = np.hypot(*(pts - (a + t[:, None] * ab)).T)
    side = d.argmin(1)
    lines = []
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        q = pts[side == k]
        if len(q) >= 6:
            ab = (b - a) / max(np.hypot(*(b - a)), 1e-9)
            t = (q - a) @ ab
            lo, hi = np.percentile(t, [15, 85])
            q = q[(t >= lo) & (t <= hi)]
        if len(q) < 3:
            lines.append((a, b - a))
            continue
        c = q.mean(0)
        _, _, vt = np.linalg.svd(q - c)
        lines.append((c, vt[0]))
    out = poly.copy()
    span = np.ptp(poly, axis=0).max()
    for k in range(n):
        (p1, d1), (p2, d2) = lines[k - 1], lines[k]
        A = np.array([d1, -d2]).T
        if abs(np.linalg.det(A)) < 1e-6:
            continue
        s, _ = np.linalg.solve(A, p2 - p1)
        x = p1 + s * d1
        if np.hypot(*(x - poly[k])) < 0.35 * span:
            out[k] = x
    return out


def _fit_path(pts, w):
    """A smooth closed path with few points: corners stay sharp, the rest is a curve through the points."""
    import cv2

    eps = max(1.0, 0.8 * w)
    poly = cv2.approxPolyDP(pts.astype(np.float32).reshape(-1, 1, 2), eps, True)[:, 0, :].astype(float)
    if len(poly) < 3:
        return None
    return {"kind": "path", "points": poly, "curve": _bezier_loop(poly)}


def _bezier_loop(P, corner_deg=55.0):
    """Cubic segments through the points of a closed loop (Catmull-Rom tangents, sharp at corners)."""
    n = len(P)
    tang = np.zeros_like(P)
    corner = np.zeros(n, bool)
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, v = b - a, c - b
        cosang = np.dot(u, v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-9)
        corner[i] = np.degrees(np.arccos(np.clip(cosang, -1, 1))) > corner_deg
        tang[i] = (c - a) / 2.0
    segs = []
    for i in range(n):
        a, b = P[i], P[(i + 1) % n]
        c1 = a + (tang[i] / 3.0 if not corner[i] else (b - a) / 3.0)
        j = (i + 1) % n
        c2 = b - (tang[j] / 3.0 if not corner[j] else (b - a) / 3.0)
        segs.append((a, c1, c2, b))
    return segs


def _path_points(shape, per=12):
    """Sample a path's curve (for drawing it into a mask)."""
    out = []
    for a, c1, c2, b in shape["curve"]:
        t = np.linspace(0, 1, per, endpoint=False)[:, None]
        out.append((1 - t) ** 3 * a + 3 * (1 - t) ** 2 * t * c1 + 3 * (1 - t) * t**2 * c2 + t**3 * b)
    return np.vstack(out)


def _drawable(shape):
    """A path as the polygon of its sampled curve (for drawing it into a mask); other shapes as they are."""
    if shape["kind"] == "path":
        return {"kind": "poly", "points": _path_points(shape)}
    return shape


def _candidates(pts, w, own=None):
    """Shapes to try for an outline, simplest first. Circles and ellipses are fitted to `own`, the part of the
    outline that is the area's own edge (not where another part of its object lies over it), when there is enough
    of it: a flower's centre seen between its petals is still a whole circle."""
    import cv2

    perimeter = cv2.arcLength(pts.astype(np.float32).reshape(-1, 1, 2), True)
    round_pts = own if own is not None and len(own) >= max(12, 0.2 * len(pts)) else pts
    out = [_fit_circle(round_pts), _fit_ellipse(round_pts), _fit_rect(pts)]
    if own is not None and len(own) < max(12, 0.2 * len(pts)):
        # hidden all round (a flower's centre ringed by petals): the circle around what shows
        (cx, cy), r = cv2.minEnclosingCircle(pts.astype(np.float32))
        out.append({"kind": "circle", "cx": float(cx), "cy": float(cy), "r": float(r)})
    tri = _fit_polygon(pts, perimeter, w, n_max=3)
    if tri is not None:
        out.append(tri)
    poly = _fit_polygon(pts, perimeter, w)
    if poly is not None and (tri is None or len(poly["points"]) > 3):
        out.append(poly)
    path = _fit_path(pts, w)
    if path is not None:
        out.append(path)
    return [s for s in out if s is not None]


def _fit_region(target, forbid, w, off, free=None):
    """The simplest shape that covers `target` without spilling onto `forbid` (local masks with corner `off`).

    `forbid` is what is drawn before the shape: beyond a wobble band it must not be covered. `free` is what parts of
    its own object draw later on top of it: the wall's rectangle may run under the door. A candidate's score is its
    overlap with the target, where covering free pixels costs nothing; the simplest candidate within NEAR_TIE of the
    best score wins.
    """
    import cv2

    pts = _contour(target)
    if pts is None or len(pts) < 8:
        return None
    pts = _smooth_loop(pts + off, sigma=max(2.0, 1.5 * w))
    tol = max(2, int(round(min(0.7 * w + 1, 0.12 * np.sqrt(target.sum())))))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * tol + 1, 2 * tol + 1))
    core = cv2.erode(target.astype(np.uint8), kernel) > 0
    hard = cv2.erode(forbid.astype(np.uint8), kernel) > 0
    if core.sum() < 10:
        core = target
    free = free if free is not None else np.zeros_like(target)
    scored = []
    own = None
    if free.any():
        # across the ink line that parts them (the line is no part of either)
        r_free = int(round(tol + 1.5 * w + 2))
        near_free = (
            cv2.dilate(free.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r_free + 1,) * 2)) > 0
        )
        ix = np.clip(np.round(pts[:, 0] - off[0]).astype(int), 0, target.shape[1] - 1)
        iy = np.clip(np.round(pts[:, 1] - off[1]).astype(int), 0, target.shape[0] - 1)
        own = pts[~near_free[iy, ix]]
    for shape in _candidates(pts, w, own):
        if shape["kind"] == "path":
            drawn = shape.copy()
            drawn["points"] = _path_points(shape)
            mask = _render(drawn, target.shape, off)
        else:
            mask = _render(shape, target.shape, off)
        area = max(1, int(mask.sum()))
        miss = (core & ~mask).sum() / max(1, core.sum())
        spill = (mask & hard).sum() / area
        iou = (mask & target).sum() / max(1, (target | (mask & ~free)).sum())
        if shape["kind"] == "path" or (miss <= MISS and spill <= SPILL and iou >= 0.75):
            cost = COMPLEXITY[shape["kind"]] + (1.5 * (len(shape["points"]) - 3) if shape["kind"] == "polygon" else 0)
            scored.append((iou, cost, shape))
    if not scored:
        return None
    top = max(iou for iou, _, _ in scored)
    best = min((c for c in scored if c[0] >= top - NEAR_TIE), key=lambda c: c[1])[2]
    if best["kind"] == "ellipse" and min(best["rx"], best["ry"]) / max(best["rx"], best["ry"]) > 0.92:
        best = {"kind": "circle", "cx": best["cx"], "cy": best["cy"], "r": (best["rx"] + best["ry"]) / 2}
    if best["kind"] == "polygon" and len(best["points"]) == 4:
        best["kind"] = "quad"
    return best


# ------------------------------------------------------------------ open strokes
def _trace(skel):
    """Split a one-pixel skeleton into polylines (lists of (x, y)), breaking at junctions."""
    ys, xs = np.nonzero(skel)
    on = set(zip(ys.tolist(), xs.tolist()))
    nbr = {}
    for p in on:
        y, x = p
        nbr[p] = [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if (dy or dx) and (y + dy, x + dx) in on]
    seen = set()
    lines = []

    def walk(a, b):
        line = [a, b]
        seen.add(frozenset((a, b)))
        while len(nbr[b]) == 2:
            nxt = [q for q in nbr[b] if q != line[-2]]
            if not nxt or frozenset((b, nxt[0])) in seen:
                break
            seen.add(frozenset((b, nxt[0])))
            line.append(nxt[0])
            b = nxt[0]
        return line

    starts = [p for p in on if len(nbr[p]) != 2]
    for p in starts:
        for q in nbr[p]:
            if frozenset((p, q)) not in seen:
                lines.append(walk(p, q))
    for p in on:  # closed loops with no ends
        for q in nbr[p]:
            if frozenset((p, q)) not in seen:
                lines.append(walk(p, q))
    return [np.array([(x, y) for y, x in line], float) for line in lines if len(line) >= 2]


def _open_strokes(ink, w, min_len):
    """Polylines along ink no shape explains: straight ones as lines, the rest as smooth open paths."""
    import cv2
    from scipy.ndimage import gaussian_filter1d
    from skimage.morphology import skeletonize

    out = []
    for line in _trace(skeletonize(ink)):
        seg = np.hypot(*np.diff(line, axis=0).T).sum()
        if seg < min_len:
            continue
        if len(line) > 5:
            line = gaussian_filter1d(line, max(1.0, w), axis=0, mode="nearest")
        a, b = line[0], line[-1]
        chord = b - a
        L = max(np.hypot(*chord), 1e-6)
        rel = line - a
        dev = np.abs(chord[0] * rel[:, 1] - chord[1] * rel[:, 0]) / L
        if dev.max() <= max(2.0, 0.8 * w):
            out.append({"kind": "line", "points": np.array([a, b])})
            continue
        poly = cv2.approxPolyDP(line.astype(np.float32).reshape(-1, 1, 2), max(1.0, 0.8 * w), False)[:, 0, :]
        out.append({"kind": "open", "points": poly.astype(float), "curve": _bezier_open(poly.astype(float))})
    return out


def _merge_lines(strokes, ink, w):
    """Join straight lines that continue each other, also across a stretch where other ink covers them (a ground
    line running under a house is one line)."""
    lines = [s for s in strokes if s["kind"] == "line"]
    rest = [s for s in strokes if s["kind"] != "line"]
    H, W = ink.shape
    changed = True
    while changed:
        changed = False
        for i in range(len(lines)):
            for j in range(i + 1, len(lines)):
                a0, a1 = lines[i]["points"]
                b0, b1 = lines[j]["points"]
                da, db = a1 - a0, b1 - b0
                la, lb = np.hypot(*da), np.hypot(*db)
                if la < 1 or lb < 1 or abs(np.dot(da, db)) / (la * lb) < np.cos(np.deg2rad(6)):
                    continue
                u = da / la
                off = [abs(u[0] * (p - a0)[1] - u[1] * (p - a0)[0]) for p in (b0, b1)]
                if max(off) > max(4.0, 1.5 * w):
                    continue
                ends = [a0, a1, b0, b1]
                t = [float(np.dot(p - a0, u)) for p in ends]
                lo, hi = ends[int(np.argmin(t))], ends[int(np.argmax(t))]
                # the stretch between the two lines must be ink (or the lines overlap)
                ta = sorted(t[:2])
                tb = sorted(t[2:])
                g0, g1 = (ta[1], tb[0]) if ta[1] < tb[0] else (tb[1], ta[0])
                if g1 > g0:
                    k = np.linspace(g0, g1, max(2, int(g1 - g0)))
                    q = a0 + k[:, None] * u
                    qx = np.clip(np.round(q[:, 0]).astype(int), 0, W - 1)
                    qy = np.clip(np.round(q[:, 1]).astype(int), 0, H - 1)
                    if ink[qy, qx].mean() < 0.7:
                        continue
                lines[i] = {"kind": "line", "points": np.array([lo, hi])}
                del lines[j]
                changed = True
                break
            if changed:
                break
    return lines + rest


def _bezier_open(P):
    n = len(P)
    if n == 2:
        a, b = P
        return [(a, a + (b - a) / 3, b - (b - a) / 3, b)]
    tang = np.zeros_like(P)
    for i in range(n):
        tang[i] = (P[min(i + 1, n - 1)] - P[max(i - 1, 0)]) / 2.0
    return [(P[i], P[i] + tang[i] / 3, P[i + 1] - tang[i + 1] / 3, P[i + 1]) for i in range(n - 1)]


# ------------------------------------------------------------------ SVG
def _f(v):
    s = f"{float(v):.1f}"
    return s[:-2] if s.endswith(".0") else s


def _hex(c):
    return "#{:02x}{:02x}{:02x}".format(*(int(round(float(v))) for v in c))


def _shape_svg(shape, fill, stroke, width, sid):
    paint = f'fill="{fill}"'
    if stroke:
        paint += f' stroke="{stroke}" stroke-width="{_f(width)}" stroke-linejoin="round" stroke-linecap="round"'
    kind = shape["kind"]
    if kind == "circle":
        return f'<circle id="{sid}" cx="{_f(shape["cx"])}" cy="{_f(shape["cy"])}" r="{_f(shape["r"])}" {paint}/>'
    if kind == "ellipse":
        rot = f' transform="rotate({_f(shape["angle"])} {_f(shape["cx"])} {_f(shape["cy"])})"' if shape["angle"] else ""
        return (
            f'<ellipse id="{sid}" cx="{_f(shape["cx"])}" cy="{_f(shape["cy"])}" rx="{_f(shape["rx"])}" '
            f'ry="{_f(shape["ry"])}"{rot} {paint}/>'
        )
    if kind == "rect":
        p = shape["points"]
        ang = shape["angle"]
        a = np.deg2rad(ang)
        R = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
        c = p.mean(0)
        q = (p - c) @ R.T
        x0, y0 = q.min(0) + c
        wd, ht = q.max(0) - q.min(0)
        rot = f' transform="rotate({_f(ang)} {_f(c[0])} {_f(c[1])})"' if ang else ""
        return f'<rect id="{sid}" x="{_f(x0)}" y="{_f(y0)}" width="{_f(wd)}" height="{_f(ht)}"{rot} {paint}/>'
    if kind in ("polygon", "quad"):
        pts = " ".join(f"{_f(x)},{_f(y)}" for x, y in shape["points"])
        return f'<polygon id="{sid}" points="{pts}" {paint}/>'
    if kind == "dot":
        cx, cy, r = _f(shape["cx"]), _f(shape["cy"]), _f(shape["r"])
        return f'<circle id="{sid}" cx="{cx}" cy="{cy}" r="{r}" fill="{stroke}"/>'
    if kind == "line":
        (x1, y1), (x2, y2) = shape["points"]
        return (
            f'<line id="{sid}" x1="{_f(x1)}" y1="{_f(y1)}" x2="{_f(x2)}" y2="{_f(y2)}" stroke="{stroke}" '
            f'stroke-width="{_f(width)}" stroke-linecap="round"/>'
        )
    segs = shape["curve"]
    d = f"M{_f(segs[0][0][0])} {_f(segs[0][0][1])}"
    for _, c1, c2, b in segs:
        d += f"C{_f(c1[0])} {_f(c1[1])} {_f(c2[0])} {_f(c2[1])} {_f(b[0])} {_f(b[1])}"
    if kind == "path":
        return f'<path id="{sid}" d="{d}Z" {paint}/>'
    return (
        f'<path id="{sid}" d="{d}" fill="none" stroke="{stroke}" stroke-width="{_f(width)}" '
        f'stroke-linejoin="round" stroke-linecap="round"/>'
    )


SHAPE_WORD = {
    "dot": "dot",
    "circle": "circle",
    "ellipse": "ellipse",
    "rect": "rectangle",
    "polygon": "shape",
    "quad": "shape",
    "path": "shape",
    "line": "line",
    "open": "stroke",
}


def _slug(text):
    import re

    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "shape"


def _merge_pinched(regions, ink, closed, w):
    """Join neighbouring areas of one colour that only the gap closing split (a wall pinched between a window and the
    door): the closed ink between them is mostly not real ink."""
    import cv2

    k = max(3, int(round(1.5 * w)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    open_ids = cv2.connectedComponents((~ink).astype(np.uint8), connectivity=4)[1]
    merged = True
    while merged:
        merged = False
        grown = [cv2.dilate(r["mask"].astype(np.uint8), kernel) > 0 for r in regions]
        for a in range(len(regions)):
            for b in range(a + 1, len(regions)):
                ra, rb = regions[a], regions[b]
                if ra["paper"] != rb["paper"] or np.linalg.norm(ra["lab"] - rb["lab"]) >= MERGE_DE:
                    continue
                band = grown[a] & grown[b] & closed
                if band.sum() < 4 or ra["edge"] and ra["paper"] or rb["edge"] and rb["paper"]:
                    continue
                # pinched, not divided: without the gap closing, the two are one open area
                ca = np.bincount(open_ids[ra["mask"] & ~ink]).argmax() if (ra["mask"] & ~ink).any() else -1
                cb = np.bincount(open_ids[rb["mask"] & ~ink]).argmax() if (rb["mask"] & ~ink).any() else -2
                if ca == cb and ca > 0:
                    big = ra if ra["area"] >= rb["area"] else rb
                    regions[a] = {
                        **big,
                        "mask": ra["mask"] | rb["mask"] | band,
                        "area": ra["area"] + rb["area"],
                        "edge": ra["edge"] or rb["edge"],
                    }
                    del regions[b]
                    merged = True
                    break
            if merged:
                break
    return regions


def _raster(svg, W, H):
    """Render an SVG on white as an (H, W, 3) array."""
    import io

    import cairosvg
    from PIL import Image

    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=W, output_height=H, background_color="white")
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _name_groups(groups, regions, clean, frame, detector, namer):
    """Name each group from the clean redrawing: the detector's object when its box matches the group's, else the
    noun CLIP finds likely enough (backdrop areas from a short list: sky, grass, water, ...). Unnamed groups are
    later named by their colour."""
    from .photo.objects import EXTRA_NAMES

    pad, H, W = frame
    N = H * W
    found = []
    if detector is not None:
        try:
            found = [(name, box) for name, _m, box in detector(clean)]
        except Exception:
            found = []
    for g in groups:
        if g["backdrop"]:
            continue
        gx0, gy0, gx1, gy1 = g["box"]
        garea = max(1, (gx1 - gx0) * (gy1 - gy0))
        best, best_score = None, 0.0
        for name, (x0, y0, x1, y1) in found:
            if (x1 - x0) * (y1 - y0) > 0.6 * N:
                continue
            ix = max(0, min(gx1, x1) - max(gx0, x0)) * max(0, min(gy1, y1) - max(gy0, y0))
            score = ix / max(garea, (x1 - x0) * (y1 - y0))
            if score > best_score:
                best, best_score = name, score
        if best is not None and best_score >= 0.45:
            g["name"] = best
    todo = [g for g in groups if "name" not in g]
    if namer is None or not todo:
        return
    objects = sorted(set(EXTRA_NAMES) - {"text", "letter", "label", "pattern", "stripe", "dot", "frame", "ring"})
    try:
        for g in todo:
            if g["backdrop"]:
                look, vocab = g["union"][pad : pad + H, pad : pad + W], list(BACKDROP_NAMES)
            else:
                x0, y0, x1, y1 = g["box"]
                m = int(0.08 * max(x1 - x0, y1 - y0)) + 4
                look = np.zeros((H, W), bool)
                look[max(0, y0 - m) : y1 + m, max(0, x0 - m) : x1 + m] = True
                vocab = objects
            probs = namer(clean, [look], vocab)[0]
            top, second = np.argsort(-probs)[:2]
            # sure, or less sure but clearly ahead of the next noun (a drawn sun is half a saucer to CLIP)
            if probs[top] >= MIN_NAME_PROB or (probs[top] >= LEAD_PROB and probs[top] >= LEAD * probs[second]):
                g["name"] = vocab[int(top)]
    except Exception:
        return


# ------------------------------------------------------------------ the route
def build_sketch(rgb, say=None, detector=None, namer=None) -> tuple[str, dict]:
    """Redraw a hand-drawn sketch as designer shapes; returns (svg, report).

    Args:
        rgb: the picture (any size; worked on at WORK_SIDE on the long side).
        say: optional progress callback taking one line of text.
        detector: optional (rgb) -> [(name, mask, box)] object finder, used to name the objects.
        namer: optional (rgb, masks, vocab) -> probabilities (masks x vocab), used to name backdrop areas and
            objects the detector did not name.
    """
    import cv2
    from PIL import Image

    from .tidy import colour_name

    say = say or (lambda _t: None)
    H0, W0 = rgb.shape[:2]
    scale = WORK_SIDE / max(H0, W0)
    if abs(scale - 1) > 0.02:
        rgb = np.array(Image.fromarray(rgb).resize((round(W0 * scale), round(H0 * scale)), Image.LANCZOS))
    H, W = rgb.shape[:2]
    N = H * W
    say("Sketch: evening out the paper")
    prep = _prepare(rgb)
    flat = prep[0] if prep is not None else rgb
    sheet = prep[2] if prep is not None else None
    ink, ink_colour = _ink(flat, sheet)
    if ink is None:
        raise ValueError("no ink found")
    w = _stroke_width(ink)
    if sheet is not None and not sheet.all():  # desk and hands around the sheet are left out
        flat = flat.copy()
        flat[_off_sheet(sheet, ink, w, flat)] = 255
    ink_hex = _hex(ink_colour)
    say(f"Sketch: ink {ink_hex}, strokes about {w:.1f} px wide")
    # close small gaps between strokes so every intended area is shut
    gap = max(3, int(round(1.2 * w)) | 1)
    closed = cv2.morphologyEx(_bridge(ink, w).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((gap, gap), np.uint8)) > 0
    # the picture is padded by repeating its edge, so areas and lines cut by the frame run on past it
    pad = int(0.05 * max(H, W))
    closed_p = np.pad(closed, pad, mode="edge")
    ink_p = np.pad(ink, pad, mode="edge")
    flat_p = np.pad(flat, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
    Hp, Wp = closed_p.shape
    n, labels, stats, _ = cv2.connectedComponentsWithStats((~closed_p).astype(np.uint8), connectivity=4)
    inner = np.zeros((Hp, Wp), bool)
    inner[pad : pad + H, pad : pad + W] = True
    _, _, lab_img = _lab(flat_p)
    paper_lab = np.array([100.0, 0.0, 0.0])
    regions = []
    for i in range(1, n):
        m = labels == i
        visible = int((m & inner).sum())
        if visible < MIN_REGION * N:
            continue
        x, y, bw, bh = stats[i, :4]
        edge = x == 0 or y == 0 or x + bw >= Wp or y + bh >= Hp
        core = cv2.erode(m.astype(np.uint8), np.ones((max(3, int(w)) | 1,) * 2, np.uint8)) > 0
        use = core & inner if (core & inner).sum() > 30 else m & inner
        colour = np.median(flat_p[use], 0)
        lab = np.median(lab_img[use], 0)
        paper = np.linalg.norm(lab - paper_lab) < PAPER_DE
        regions.append(
            {"mask": m, "area": visible, "edge": bool(edge), "colour": colour, "lab": lab, "paper": bool(paper)}
        )
    # a colour filled in without an outline (a dress, a blue bunny) is an area of its own inside the area around it
    fills = _fills(flat, ink, w, MIN_REGION * N)
    fills_p = np.pad(fills, pad, mode="edge")
    for r in list(regions):
        inside = fills_p & r["mask"]
        if inside.sum() < MIN_REGION * N or inside.sum() > FILL_SPLIT * r["mask"].sum():
            continue
        n2, lab2, st2, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8), connectivity=4)
        for j in range(1, n2):
            m = lab2 == j
            visible = int((m & inner).sum())
            if visible < MIN_REGION * N:
                continue
            x, y, bw, bh = st2[j, :4]
            core = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
            use = core & inner if (core & inner).sum() > 30 else m & inner
            regions.append(
                {
                    "mask": m,
                    "area": visible,
                    "edge": bool(x == 0 or y == 0 or x + bw >= Wp or y + bh >= Hp),
                    "colour": np.median(flat_p[use], 0),
                    "lab": np.median(lab_img[use], 0),
                    "paper": False,
                }
            )
            r["mask"] = r["mask"] & ~m
            r["area"] -= visible
    regions = [r for r in regions if r["area"] >= MIN_REGION * N]
    regions = _merge_pinched(regions, ink_p, closed_p, w)
    # the page: paper-coloured areas at the frame; the backdrop: big coloured areas at the frame
    page = [r for r in regions if r["edge"] and r["paper"]]
    shapes_r = [r for r in regions if not (r["edge"] and r["paper"])]
    for r in shapes_r:
        r["backdrop"] = r["edge"] and r["area"] >= BACKDROP_SHARE * N
    # one swatch per colour family
    swatches = []
    for r in sorted(shapes_r, key=lambda r: -r["area"]):
        if r["paper"]:
            r["fill"] = "#ffffff"
            continue
        for s in swatches:
            if np.linalg.norm(s["lab"] - r["lab"]) < MERGE_DE:
                r["fill"] = s["hex"]
                break
        else:
            swatches.append({"lab": r["lab"], "hex": _hex(r["colour"])})
            r["fill"] = swatches[-1]["hex"]
    say(f"Sketch: {len(shapes_r)} closed areas, {len(swatches)} colours")
    # objects: areas that touch each other through the ink (the backdrop joins nothing)
    reach = max(3, int(round(2 * w + gap)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    grown = [cv2.dilate(r["mask"].astype(np.uint8), kernel) > 0 for r in shapes_r]
    parent = list(range(len(shapes_r)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(len(shapes_r)):
        if shapes_r[a]["backdrop"]:
            continue
        for b in range(a + 1, len(shapes_r)):
            if shapes_r[b]["backdrop"]:
                continue
            touch = (grown[a] & shapes_r[b]["mask"]).sum()
            if touch >= max(2 * w, 0.02 * min(shapes_r[a]["area"], shapes_r[b]["area"]) ** 0.5 * 4):
                parent[find(b)] = find(a)
    clusters = {}
    for i, r in enumerate(shapes_r):
        key = ("backdrop", i) if r["backdrop"] else ("object", find(i))
        clusters.setdefault(key, []).append(i)
    groups = []
    for key, members in clusters.items():
        union = np.zeros((Hp, Wp), bool)
        for i in members:
            union |= shapes_r[i]["mask"]
        ys, xs = np.nonzero(union[pad : pad + H, pad : pad + W])
        box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1) if len(xs) else (0, 0, 1, 1)
        groups.append({"backdrop": key[0] == "backdrop", "members": members, "union": union, "box": box})
    for g in groups:
        g["order"] = (0 if g["backdrop"] else 1, -max(shapes_r[i]["area"] for i in g["members"]))
    groups.sort(key=lambda g: g["order"])
    # draw order: backdrop first, then objects (inside an object it is settled once the parts are fitted)
    for g in groups:
        g["members"].sort(key=lambda i: -shapes_r[i]["area"])
    say("Sketch: fitting shapes")
    page_mask = np.zeros((Hp, Wp), bool)
    for r in page:
        page_mask |= r["mask"]
    every = page_mask.copy()
    for r in shapes_r:
        every |= r["mask"]
    fitted = {}
    half = max(1, int(round(w / 2)))
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * half + 1, 2 * half + 1))
    near = cv2.dilate(ink_p.astype(np.uint8), grow) > 0
    line = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (half + int(np.ceil(w))) + 1,) * 2)
    drawn = {}
    for g in groups:
        own = np.zeros((Hp, Wp), bool)
        for i in g["members"]:
            own |= shapes_r[i]["mask"]
        # a part may run under the other parts of its own object (the sun's disc under its rays, the wall under
        # the door), never over the page or another object
        forbid = page_mask | (every & ~own)

        def fit_one(i, free_parts, extra=None, forbid=forbid):
            r = shapes_r[i]
            filled = r["mask"].astype(np.uint8)
            # holes (windows in a wall) are drawn on top, so the shape runs under them
            cs, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            solid = np.zeros_like(filled)
            cv2.drawContours(solid, cs, -1, 1, -1)
            target = cv2.dilate(solid, grow) > 0  # out to the middle of the ink line
            ys, xs = np.nonzero(target)
            m = int(4 * w + 10)
            y0, y1 = max(0, ys.min() - m), min(Hp, ys.max() + m + 1)
            x0, x1 = max(0, xs.min() - m), min(Wp, xs.max() + m + 1)
            local_t = target[y0:y1, x0:x1]
            local_f = (forbid if extra is None else forbid | extra)[y0:y1, x0:x1] & ~local_t
            others = np.zeros((y1 - y0, x1 - x0), bool)
            for j in free_parts:
                others |= shapes_r[j]["mask"][y0:y1, x0:x1]
            # the ink line between two parts of one object is drawn by the part on top, so it is free too
            free = cv2.dilate(others.astype(np.uint8), line) > 0
            return _fit_region(local_t, local_f, w, (x0, y0), free & ~local_t)

        for i in g["members"]:
            shape = fit_one(i, [j for j in g["members"] if j != i])
            if shape is None:
                continue
            fitted[i] = shape
            drawn[i] = _render(_drawable(shape), (Hp, Wp), (0, 0))
        # draw order inside the object: a part that runs under another goes first, else the bigger first
        members = [i for i in g["members"] if i in fitted]
        under = {i: set() for i in members}
        for a in members:
            for b in members:
                if a != b and (drawn[a] & shapes_r[b]["mask"]).sum() > COVER * shapes_r[b]["mask"].sum():
                    under[b].add(a)  # a is drawn before b
        ordered = []
        todo = sorted(members, key=lambda i: -shapes_r[i]["area"])
        while todo:
            ready = [i for i in todo if not (under[i] - set(ordered))] or todo[:1]
            ordered.append(ready[0])
            todo.remove(ready[0])
        # a part that still shows over a part drawn before it (both ran under each other) is fitted again, now
        # only free to run under the parts drawn after it
        for k, i in enumerate(ordered):
            before = np.zeros((Hp, Wp), bool)
            for j in ordered[:k]:
                before |= shapes_r[j]["mask"]
            after = np.zeros((Hp, Wp), bool)
            for j in ordered[k + 1 :]:
                after |= drawn[j]
            shows = drawn[i] & before & ~after
            if shows.sum() > SPILL * drawn[i].sum():
                shape = fit_one(i, ordered[k + 1 :], extra=before)
                if shape is not None:
                    fitted[i] = shape
                    drawn[i] = _render(_drawable(shape), (Hp, Wp), (0, 0))
        g["members"] = ordered + [i for i in g["members"] if i not in fitted]
        # stroke: does ink run along the part of the outline that stays visible?
        for k, i in enumerate(ordered):
            shape = fitted[i]
            covered = np.zeros((Hp, Wp), bool)
            for j in ordered[k + 1 :]:
                covered |= drawn[j]
            pts = _outline_points(_drawable(shape))
            ix = np.clip(np.round(pts[:, 0]).astype(int), 0, Wp - 1)
            iy = np.clip(np.round(pts[:, 1]).astype(int), 0, Hp - 1)
            vis = inner[iy, ix] & ~covered[iy, ix]
            share = near[iy, ix][vis].mean() if vis.sum() >= 8 else 0.0
            shape["stroke"] = bool(share >= STROKE_SHARE)
    # ink no shape explains becomes open strokes
    explained = np.zeros((Hp, Wp), np.uint8)
    band = max(2, int(round(w)) + 2)
    for s in fitted.values():
        if not s["stroke"]:
            continue
        pts = _outline_points(_drawable(s))
        cv2.polylines(explained, [np.round(pts).astype(np.int32).reshape(-1, 1, 2)], True, 1, 2 * band)
    # the closed ink, so a line drawn twice is one stroke
    left = closed_p & ~(explained > 0)
    left = cv2.morphologyEx(left.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    # nothing shorter than a couple of stroke widths, and nothing that is only the padding's repeat of the frame
    min_len = max(12.0, 2 * w)
    strokes = _merge_lines(_open_strokes(left, w, min_len=min_len), closed_p, w)
    # dots (eyes, buttons): ink blobs too short to be a stroke become small filled circles
    n_d, lab_d, st_d, cen_d = cv2.connectedComponentsWithStats(left.astype(np.uint8), connectivity=8)
    for j in range(1, n_d):
        bw, bh, area = st_d[j, 2], st_d[j, 3], st_d[j, 4]
        if max(bw, bh) < min_len and area >= 0.5 * w * w:
            c = np.asarray(cen_d[j], float)
            strokes.append({"kind": "dot", "cx": c[0], "cy": c[1], "r": max(w / 2, float(np.sqrt(area / np.pi))),
                            "points": np.array([c, c])})
    outline = cv2.dilate(explained, np.ones((int(2 * w) | 1,) * 2, np.uint8)) > 0

    def along(s):
        pts = _path_points(s) if s["kind"] == "open" else s["points"]
        steps = [a + (b - a) * np.linspace(0, 1, 20)[:, None] for a, b in zip(pts[:-1], pts[1:])]
        q = np.vstack(steps)
        return np.clip(np.round(q[:, 1]).astype(int), 0, Hp - 1), np.clip(np.round(q[:, 0]).astype(int), 0, Wp - 1)

    kept = []
    for s in strokes:
        iy, ix = along(s)
        # off the picture (only the padding's repeat of the frame), or a second pass along a shape's outline
        if inner[iy, ix].any() and outline[iy, ix].mean() < 0.6:
            kept.append(s)
    strokes = kept
    # each open stroke joins the object it lies on (else the backdrop it lies on, else its own group)
    stroke_groups = {}
    for k, s in enumerate(strokes):
        pts = _path_points(s) if s["kind"] == "open" else s["points"]
        ix = np.clip(np.round(pts[:, 0]).astype(int), 0, Wp - 1)
        iy = np.clip(np.round(pts[:, 1]).astype(int), 0, Hp - 1)
        best, best_hits = None, 0
        for g in groups:
            hits = (cv2.dilate(g["union"].astype(np.uint8), kernel) > 0)[iy, ix].mean()
            if hits > best_hits + 0.05 or (
                best is not None and hits >= best_hits - 0.05 and not g["backdrop"] and best["backdrop"] and hits > 0.3
            ):
                best, best_hits = g, hits
        stroke_groups.setdefault(id(best) if best is not None and best_hits >= 0.5 else None, []).append(k)

    # write the SVG (shapes were found on the padded picture: shift back)
    def shifted(s):
        t = dict(s)
        for key in ("cx",):
            if key in t:
                t["cx"] = t["cx"] - pad
                t["cy"] = t["cy"] - pad
        if "points" in t:
            t["points"] = np.asarray(t["points"]) - pad
        if "curve" in t:
            t["curve"] = [tuple(np.asarray(p) - pad for p in seg) for seg in t["curve"]]
        return t

    # every shape and line takes the colour of the pen it was drawn with (the ink along it), one swatch per pen
    pens = []
    ink_dark = ink_p & (np.sqrt((100.0 - lab_img[..., 0]) ** 2 + np.hypot(lab_img[..., 1], lab_img[..., 2]) ** 2) > 12)

    ink_dt = cv2.distanceTransform(ink_p.astype(np.uint8), cv2.DIST_L2, 3)

    def pen(pts):
        """(colour, width) of the ink along the points."""
        ix = np.clip(np.round(pts[:, 0]).astype(int), 0, Wp - 1)
        iy = np.clip(np.round(pts[:, 1]).astype(int), 0, Hp - 1)
        probe = np.zeros((Hp, Wp), np.uint8)
        probe[iy, ix] = 1
        probe = cv2.dilate(probe, line) > 0
        hit = probe & ink_dark
        if hit.sum() < 5:
            return ink_hex, w
        width = float(np.clip(2.0 * np.percentile(ink_dt[probe & ink_p], 85), 0.6 * w, 3.0 * w))
        lab = np.median(lab_img[hit], 0)
        for q in pens:
            if np.linalg.norm(q["lab"] - lab) < PEN_DE:
                return q["hex"], width
        pens.append({"lab": lab, "hex": _hex(np.median(flat_p[hit], 0))})
        return pens[-1]["hex"], width

    for s_ in fitted.values():
        s_["pen"], s_["width"] = pen(_outline_points(_drawable(s_))) if s_["stroke"] else (None, w)
    for s_ in strokes:
        s_["pen"], s_["width"] = pen(_path_points(s_) if s_["kind"] == "open" else s_["points"])
    # names: found on the clean redrawing, which reads like an illustration (the sketch's paper and streaks do not)
    say("Sketch: naming the objects")
    preview = "".join(
        _shape_svg(shifted(fitted[i]), shapes_r[i]["fill"], fitted[i]["pen"], fitted[i]["width"], f"p{i}")
        for g in groups
        for i in g["members"]
        if i in fitted
    ) + "".join(_shape_svg(shifted(s), "none", s["pen"], s["width"], f"s{k}") for k, s in enumerate(strokes))
    clean = _raster(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}">{preview}</svg>', W, H)
    _name_groups(groups, shapes_r, clean, (pad, H, W), detector, namer)
    used = {}
    for g in groups:
        big = shapes_r[max(g["members"], key=lambda i: shapes_r[i]["area"])]
        name = g.get("name") or (colour_name(big["colour"]) + (" area" if g["backdrop"] else " object"))
        base = _slug(name)
        used[base] = used.get(base, 0) + 1
        g["id"] = base if used[base] == 1 else f"{base}_{used[base]}"
        g["label"] = name
    body = [f'<g id="background" data-role="stage"><rect x="0" y="0" width="{W}" height="{H}" fill="#ffffff"/></g>']
    n_shapes = 0
    kinds = {}
    for g in groups:
        parts = []
        word_count = {}
        for i in g["members"]:
            if i not in fitted:
                continue
            s = fitted[i]
            fill = shapes_r[i]["fill"]
            word = ("white" if fill == "#ffffff" else colour_name(shapes_r[i]["colour"])) + " " + SHAPE_WORD[s["kind"]]
            base = _slug(word)
            word_count[base] = word_count.get(base, 0) + 1
            sid = f"{g['id']}_{base}" + (f"_{word_count[base]}" if word_count[base] > 1 else "")
            parts.append(_shape_svg(shifted(s), fill, s["pen"], s["width"], sid))
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        for k in stroke_groups.get(id(g), []):
            s = strokes[k]
            base = _slug(SHAPE_WORD[s["kind"]])
            word_count[base] = word_count.get(base, 0) + 1
            sid = f"{g['id']}_{base}" + (f"_{word_count[base]}" if word_count[base] > 1 else "")
            parts.append(_shape_svg(shifted(s), "none", s["pen"], s["width"], sid))
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        if not parts:
            continue
        n_shapes += len(parts)
        role = "backdrop" if g["backdrop"] else "object"
        g["written"] = True
        body.append(f'<g id="{g["id"]}" data-role="{role}" data-label="{g["label"]}">' + "".join(parts) + "</g>")
    loose = stroke_groups.get(None, [])
    if loose:
        parts = []
        for k in loose:
            s = strokes[k]
            sid = f"lines_{SHAPE_WORD[s['kind']]}_{len(parts) + 1}"
            parts.append(_shape_svg(shifted(s), "none", s["pen"], s["width"], sid))
            kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
        n_shapes += len(parts)
        # loose lines (a ground line) lie behind the objects, in front of the backdrop
        at = 1 + sum(1 for g in groups if g["backdrop"] and g.get("written"))
        body.insert(at, '<g id="lines" data-role="lines" data-label="lines">' + "".join(parts) + "</g>")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        + "".join(body)
        + "</svg>"
    )
    report = {
        "objects": [g["label"] for g in groups if not g["backdrop"]],
        "backdrop": [g["label"] for g in groups if g["backdrop"]],
        "shapes": n_shapes,
        "kinds": kinds,
        "stroke_width": round(w, 2),
        "ink": ink_hex,
        "pens": [q["hex"] for q in pens] or [ink_hex],
        "colours": [s["hex"] for s in swatches],
    }
    return svg, report
