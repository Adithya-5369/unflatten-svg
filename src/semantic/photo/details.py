"""Lettering pass of the photo route: words the object shapes blurred come back as sharp letter shapes.

The object layers are drawn with few, smoothed gradient shapes, which melts lettering into blobs. This pass renders
the SVG built so far, compares it with the photo (CIE Lab), and looks for text where the error is large:

1. the badly matched pixels are clustered into a few colours (k-means in Lab);
2. text lines are found among them with text.find_lines: three or more letter-sized pieces standing on one
   baseline (no OCR model, no fonts);
3. each letter piece of a line (fill and outline colours alike) becomes a flat shape, traced with light smoothing so
   letter edges stay sharp, and kept only if its colour is clearly closer to the photo than what was drawn there;
4. every line is one object group (data-role="text") on top, so a word moves, recolours or hides as one.

Only lettering is added. Other badly matched pixels are left alone: the route rebuilds objects as shapes and does not
copy the picture's texture back as loose colour patches. The seam strokes of the background are also checked
(prune_lines): a stroke group that makes the drawing match the picture worse is dropped.
"""

from __future__ import annotations

import io
import re

import cv2
import numpy as np

from .regions import hex_colour, smooth_path

DE_BAD = 12.0  # Lab distance from the photo above which a pixel counts as badly matched
MIN_GAIN = 5.0  # a letter shape must lower the mean Lab error of its pixels by at least this much
MIN_AREA = 8  # px; smaller pieces are left out
MIN_LETTER_H = 7  # px; smallest letter height that is looked for
STROKE_MAX = 0.5  # a letter's thickest stroke is at most this share of its height
CONTRAST_MIN = 20.0  # Lab distance between a letter and what surrounds it


def _render(svg: str, width: int, height: int) -> np.ndarray:
    import cairosvg
    from PIL import Image

    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=width, output_height=height, background_color="white")
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _palette(lab_px: np.ndarray, k: int) -> np.ndarray:
    """k colour centres (Lab) of the given pixels, fitted on a sample."""
    rng = np.random.default_rng(0)
    sample = lab_px if len(lab_px) <= 40000 else lab_px[rng.choice(len(lab_px), 40000, replace=False)]
    k = max(2, min(k, len(sample)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centres = cv2.kmeans(sample.astype(np.float32), k, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
    return centres


def _colour_map(lab: np.ndarray, region: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Label map of the region's pixels by nearest palette colour (-1 outside), cleaned of single-pixel speckle."""
    H, W = region.shape
    px = lab[region].astype(np.float32)
    centres = _palette(px, int(np.clip(np.sqrt(len(px)) / 10, 6, 40)))
    nearest = np.empty(len(px), np.int32)
    for s in range(0, len(px), 65536):  # in chunks: pixels x centres x 3 would not fit in memory at once
        nearest[s : s + 65536] = np.argmin(((px[s : s + 65536, None, :] - centres[None]) ** 2).sum(2), 1)
    label = np.full((H, W), -1, np.int32)
    label[region] = nearest
    votes = np.stack([cv2.blur((label == c).astype(np.float32), (3, 3)) for c in range(len(centres))], 0)
    return np.where(region, np.argmax(votes, 0), -1).astype(np.int32), centres


def _letter_like(piece: dict, lab: np.ndarray) -> bool:
    """Whether an ink piece looks like a letter rather than a spot, a petal or a highlight.

    Letters are drawn with strokes: the thickest stroke (twice the largest inner distance) is well under the letter's
    height, while a spot is about as thick as it is tall. Letters also stand out from what is around them.
    """
    x, y, w, h = piece["x"], piece["y"], piece["w"], piece["h"]
    mask = (piece["cc"][y : y + h, x : x + w] == piece["id"]).astype(np.uint8)
    fill = mask.mean()
    if fill > 0.85:  # a solid block (letters leave room around their strokes)
        return False
    stroke = 2.0 * float(cv2.distanceTransform(np.pad(mask, 1), cv2.DIST_L2, 3).max())
    if stroke > STROKE_MAX * h:
        return False
    H, W = lab.shape[:2]
    pad = max(2, int(0.15 * h))
    x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
    inside = np.zeros((y1 - y0, x1 - x0), bool)
    inside[y - y0 : y - y0 + h, x - x0 : x - x0 + w] = mask.astype(bool)
    ring = cv2.dilate(inside.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~inside
    if not ring.any():
        return False
    patch = lab[y0:y1, x0:x1]
    return float(np.linalg.norm(np.median(patch[inside], 0) - np.median(patch[ring], 0))) >= CONTRAST_MIN


def _is_text_line(line: dict, lab: np.ndarray) -> bool:
    """A text line: at least three letter-like pieces, most of them in one ink, and long for its height."""
    letters = [p for p in line["pieces"] if _letter_like(p, lab)]
    if len(letters) < 3 or len(letters) < 0.6 * len(line["pieces"]):
        return False
    inks = np.bincount([p["ink"] for p in letters])
    x0, _, x1, _ = line["box"]
    return inks.max() >= 3 and (x1 - x0) >= 2.0 * line["cap"]


def find_text(rgb: np.ndarray) -> list[dict]:
    """Text lines of the photo itself (before anything is drawn), so lettering is never treated as texture."""
    from skimage.color import rgb2lab

    from ..text import find_lines

    lab = rgb2lab(rgb)
    label, centres = _colour_map(lab, np.ones(rgb.shape[:2], bool))
    return [line for line in find_lines(label, len(centres), MIN_LETTER_H) if _is_text_line(line, lab)]


def text_mask(lines: list[dict], shape: tuple[int, int]) -> np.ndarray:
    """Where the text lines sit, each box padded by a quarter of its capital height."""
    H, W = shape
    mask = np.zeros((H, W), bool)
    for line in lines:
        x0, y0, x1, y1 = line["box"]
        pad = int(round(0.25 * line["cap"]))
        mask[max(0, y0 - pad) : min(H, y1 + pad), max(0, x0 - pad) : min(W, x1 + pad)] = True
    return mask


def _overlaps(a, b) -> bool:
    """Whether two boxes (x0, y0, x1, y1) share more than half of the smaller one."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return w * h > 0.5 * small


def lettering(rgb: np.ndarray, svg: str, known: list[dict] | None = None) -> tuple[str, dict]:
    """The text lines the SVG blurred, as one group per line (or ""), and statistics.

    `known` are text lines found on the photo before drawing (find_text); their pixels are always looked at, so a
    line the drawing covered with other shapes still comes back.
    """
    from skimage.color import rgb2lab

    from ..text import find_lines

    H, W = rgb.shape[:2]
    lab = rgb2lab(rgb)
    err = np.linalg.norm(lab - rgb2lab(_render(svg, W, H)), axis=2)
    known = known or []
    bad = err > DE_BAD
    stats = {"lines": 0, "letters": 0}
    if bad.sum() < 4 * MIN_AREA and not known:
        return "", stats
    region = cv2.dilate(bad.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) | text_mask(known, (H, W))
    label, centres = _colour_map(lab, region)
    lines = find_lines(np.where(label < 0, len(centres), label), len(centres), MIN_LETTER_H)
    lines = [line for line in lines if _is_text_line(line, lab)]
    lines += [k for k in known if not any(_overlaps(k["box"], line["box"]) for line in lines)]
    if not lines:
        return "", stats
    # where each line sits, padded so letter outlines and dots belong to it too
    boxes = []
    for line in lines:
        x0, y0, x1, y1 = line["box"]
        pad = int(round(0.25 * line["cap"]))
        boxes.append((max(0, x0 - pad), max(0, y0 - pad), min(W, x1 + pad), min(H, y1 + pad), line["cap"]))
    members: list[list] = [[] for _ in boxes]
    for c in range(len(centres)):
        n, comp, cstats, _ = cv2.connectedComponentsWithStats((label == c).astype(np.uint8), connectivity=8)
        if n <= 1:
            continue
        flat = np.linalg.norm(lab - centres[c], axis=2)
        idx = comp.ravel()
        count = np.maximum(np.bincount(idx, minlength=n), 1).astype(np.float64)
        old = np.bincount(idx, weights=err.ravel(), minlength=n) / count
        new = np.bincount(idx, weights=flat.ravel(), minlength=n) / count
        for j in range(1, n):
            x, y, w, h, area = cstats[j]
            if area < MIN_AREA or old[j] - new[j] < MIN_GAIN:
                continue
            for b, (bx0, by0, bx1, by1, cap) in enumerate(boxes):
                # a letter piece: inside the line's box and no taller than a large capital
                if bx0 <= x and x + w <= bx1 and by0 <= y and y + h <= by1 and h <= 1.8 * cap:
                    crop = comp[y : y + h, x : x + w] == j
                    members[b].append((int(area), np.median(rgb[y : y + h, x : x + w][crop], 0), x, y, crop))
                    break
    groups = []
    for pieces in members:
        if len(pieces) < 3:
            continue
        paths = []
        for _, colour, x, y, crop in sorted(pieces, key=lambda p: -p[0]):  # big pieces first, outlines under fills
            d = smooth_path(np.pad(crop, 1), sigma=0.7, eps=0.45, min_area=4, offset=(x - 1, y - 1))
            if d:
                paths.append(f'<path d="{d}" fill-rule="evenodd" fill="{hex_colour(colour)}"/>')
        if paths:
            n = len(groups) + 1
            groups.append(f'<g id="text_{n}" data-role="text" data-object="text_{n}">{"".join(paths)}</g>')
            stats["letters"] += len(paths)
    stats["lines"] = len(groups)
    return "".join(groups), stats


def prune_lines(rgb: np.ndarray, svg: str) -> tuple[str, int]:
    """Drop each group of seam strokes (data-role="lines") that does not bring the drawing closer to the photo.

    On posters and paintings the seam finder can mistake hatching or halftone for seams and continue them as long
    straight strokes across the picture; such a group is kept only if the SVG matches the photo better with it.
    """
    from skimage.color import rgb2lab

    H, W = rgb.shape[:2]
    lab = rgb2lab(rgb)

    def error(text):
        return float(np.linalg.norm(lab - rgb2lab(_render(text, W, H)), axis=2).mean())

    dropped = 0
    for match in reversed(list(re.finditer(r'<g id="[^"]*" data-role="lines">.*?</g>', svg))):
        without = svg[: match.start()] + svg[match.end() :]
        if error(without) <= error(svg):
            svg, dropped = without, dropped + 1
    return svg, dropped


def add_details(rgb: np.ndarray, svg: str, say=None, known: list[dict] | None = None) -> tuple[str, dict]:
    """Prune unhelpful seam strokes, then add the blurred lettering on top; returns the SVG and statistics."""
    say = say or (lambda text: None)
    svg, dropped = prune_lines(rgb, svg)
    say("Photo: redrawing lettering as sharp shapes")
    group, stats = lettering(rgb, svg, known)
    if group:
        svg = svg[: svg.rindex("</svg>")] + group + "</svg>"
    return svg, dict(stats, lines_dropped=dropped)
