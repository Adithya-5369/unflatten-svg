"""Does a shape go on under what is seen inside it, or does it have a real hole there?

The picture cannot show it: a blue panel drawn on a black plate and a black outline drawn around a blue panel look the
same. For editing they differ. Remove the panel and the first leaves a black plate, the second an open outline. How
designers draw such things is learned from their files: a very small network reads the geometry and the colours of one
hole and gives the probability that the surrounding shape continues under it. Trained by tools/holes/train.py.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "holes.npz")
MIN_HOLE = 12  # pixels; smaller holes say nothing and keep the default rule
_CACHE = {}


def enclosed(mask, min_area=MIN_HOLE):
    """The holes of a mask that do not reach the picture border, as a list of (H, W) bool masks."""
    H, W = mask.shape
    n, cc, st, _ = cv2.connectedComponentsWithStats((~mask).astype(np.uint8), connectivity=4)
    out = []
    for q in range(1, n):
        x, y, w, h, area = st[q]
        if area >= min_area and x > 0 and y > 0 and x + w < W and y + h < H:
            out.append(cc == q)
    return out


def hole_thickness(mask, hole, patch=None):
    """How thick a shape is around one of its holes, relative to the size of the hole.

    Small for an outline, large for a small mark on a plate. The thickness is the largest one found within one hole
    radius of the hole. `patch` is the part of the hole showing what lies behind, when other shapes sit inside (the
    dot of a radio button, the badge seen between the strokes of a drawing on it). The size is then the geometric mean
    of the hole radius and the patch radius: a thin ring around a dot stays a ring, thin strokes on a badge stay
    strokes.
    """

    def depth(m):
        return cv2.distanceTransform(np.pad(m.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]

    radius = float(depth(hole).max())
    k = int(radius) + 1
    near = cv2.dilate(hole.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
    size = radius if patch is None else np.sqrt(radius * float(depth(patch).max()))
    return float(depth(mask)[near & mask].max()) / size


def _luma(c):
    return float(np.dot(c, (0.299, 0.587, 0.114)) / 255)


def features(mask, holes, vis, areas, colors, canvas):
    """One feature row per hole of one shape.

    Args:
        mask: (H, W) bool visible pixels of the shape.
        holes: its holes, from ``enclosed``.
        vis: (H, W) int region visible at each pixel, -1 for the canvas.
        areas: visible area of every region.
        colors: (n, 3) colour of every region (0-255).
        canvas: colour of the canvas.
    """
    pal = np.vstack([np.asarray(canvas, float)[None], np.asarray(colors, float).reshape(-1, 3)])  # index region + 1
    thick = cv2.distanceTransform(np.pad(mask.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    full = mask.copy()
    for h in holes:
        full |= h
    ring = cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~full
    outside = pal[np.bincount(vis[ring] + 1).argmax()] if ring.any() else pal[0]
    own = pal[np.bincount(vis[mask] + 1).argmax()]
    rows = []
    for hole in holes:
        ys, xs = np.nonzero(hole)
        cut = (slice(ys.min() - 1, ys.max() + 2), slice(xs.min() - 1, xs.max() + 2))
        radius = float(cv2.distanceTransform(hole[cut].astype(np.uint8), cv2.DIST_L2, 5).max())
        k = int(radius) + 1
        wide = (slice(max(ys.min() - k, 0), ys.max() + k + 1), slice(max(xs.min() - k, 0), xs.max() + k + 1))
        near = cv2.dilate(hole[wide].astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)) > 0
        local = float(thick[wide][near & mask[wide]].max())
        ids, n = np.unique(vis[hole], return_counts=True)
        top, size = int(ids[n.argmax()]), float(hole.sum())
        inside = pal[top + 1]
        beyond = sum(int(c) for i, c in zip(ids, n) if i >= 0 and c < 0.5 * areas[i])  # shapes seen through the hole
        diff = float(np.abs(inside - outside).max())
        rows.append(
            [
                np.log(local / radius),
                np.log(thick.max() / radius),
                np.log(thick.max()),
                np.log(radius),
                np.log(size),
                np.log(float(mask.sum())),
                np.log(len(ids)),
                n.max() / size,
                beyond / size,
                float(top < 0),
                diff / 255,
                float(diff <= 8),
                float(np.abs(inside - pal[0]).max()) / 255,
                float(np.abs(inside - own).max()) / 255,
                _luma(own),
                _luma(inside),
                np.log(len(holes)),
            ]
        )
    return np.array(rows, np.float32)


def continues(rows):
    """Probability, per feature row, that the shape continues under the hole."""
    if "net" not in _CACHE:
        with np.load(MODEL) as z:
            _CACHE["net"] = {k: z[k] for k in z.files}
    p = _CACHE["net"]
    x = (rows - p["mean"]) / p["std"]
    x = np.tanh(x @ p["w0"].T + p["b0"])
    x = np.tanh(x @ p["w1"].T + p["b1"])
    return 1 / (1 + np.exp(-(x @ p["w2"].T + p["b2"])[:, 0]))
