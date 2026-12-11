"""Learned shape recognition: a small CNN (about 1 MB) that runs on the CPU through OpenCV, no GPU needed.

The network looks at one shape's mask and says which designer shape it is meant to be (circle, ring, star, ...)
and how many corners it has. It only proposes: every shape it suggests is still built as geometry and checked
against the picture (MUST / FORBID, render check) before it is used.

It was trained on drawn shapes dirtied like real uploads (see ``tools/shape_net``). If the model file is missing,
everything falls back to the geometric fitters.

Main entry points:
    ``recognise(mask)``: the shape kind, its probability and the corner count.
    ``fit_regular(mask, n, star)``: a regular polygon or star fitted directly to a mask.
"""

import os

import cv2
import numpy as np

CLASSES = ["circle", "ellipse", "rect", "rounded_rect", "ring", "arc", "regular_polygon", "star", "free"]
N = 64  # side of the model input, in pixels
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "shape_net.onnx")


def _model():
    """The loaded model, or None (missing, or switched off with the ``NO_SHAPE_NET`` environment variable)."""
    from .onnx_cpu import load

    return load(MODEL, ["kind", "corners"], "NO_SHAPE_NET")


def to_input(mask: np.ndarray) -> np.ndarray | None:
    """Turn a mask into the model input: cropped to its box, padded square, reduced to N x N (soft values).

    Must match ``to_input`` in ``tools/shape_net/data.py``, which prepared the training data.
    Returns None for a mask with fewer than 8 pixels.
    """
    ys, xs = np.nonzero(mask)
    if len(xs) < 8:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(max(x1 - x0, y1 - y0) * 1.1) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    square = np.zeros((side, side), np.float32)
    sx0, sy0 = cx - side // 2, cy - side // 2
    # the part of the square that lies on the mask (the square may stick out past its edges)
    a0x, a0y = max(sx0, 0), max(sy0, 0)
    a1x, a1y = min(sx0 + side, mask.shape[1]), min(sy0 + side, mask.shape[0])
    square[a0y - sy0 : a1y - sy0, a0x - sx0 : a1x - sx0] = mask[a0y:a1y, a0x:a1x]
    interp = cv2.INTER_AREA if side >= N else cv2.INTER_LINEAR
    return cv2.resize(square, (N, N), interpolation=interp)


def recognise(mask: np.ndarray) -> dict | None:
    """Name the designer shape a mask is meant to be.

    Returns:
        ``{"kind", "p", "corners", "probs"}``: the most likely class from ``CLASSES``, its probability, the predicted
        corner count, and the probability of every class. None when there is no model or the mask is empty.
    """
    model = _model()
    if model is None:
        return None
    x = to_input(np.asarray(mask, bool))
    if x is None:
        return None
    # averaged over the four mirror images: steadier on borderline shapes
    batch = np.stack([x, x[:, ::-1], x[::-1], x.T])[:, None].astype(np.float32)
    out = model.run("mask", batch)
    kind_logits, corner_logits = out["kind"], out["corners"]

    def mean_softmax(z):
        z = z - z.max(1, keepdims=True)
        e = np.exp(z)
        return (e / e.sum(1, keepdims=True)).mean(0)

    p, c = mean_softmax(kind_logits), mean_softmax(corner_logits)
    k = int(p.argmax())
    return {
        "kind": CLASSES[k],
        "p": float(p[k]),
        "corners": int(c.argmax()),
        "probs": {name: float(v) for name, v in zip(CLASSES, p)},
    }


def fit_regular(mask: np.ndarray, n: int, star: bool, ignore: np.ndarray | None = None) -> dict | None:
    """Fit a regular polygon (n corners) or star (n tips) straight to a mask by maximising overlap.

    The parameters are centre, radius, inner radius (stars only) and turn. Used when the model says what the shape
    is but the outline is too ragged (JPEG, grain) for the corner finder to see its true corners.

    Args:
        mask: Bool mask of the shape; only its largest connected part is used.
        n: Number of corners (or tips, for a star).
        star: Fit a star instead of a regular polygon.
        ignore: Pixels that do not count either way (hidden behind a shape in front), so a partly covered star is
            fitted to its visible tips alone.

    Returns:
        A candidate dict ``{"kind", "tag", "nodes", "err"}`` with a ``<polygon>`` tag, or None.
    """
    from scipy.optimize import minimize

    if n < 3:
        return None
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask, np.uint8), 8)
    if n_labels < 2:
        return None
    mask = labels == 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())  # the shape itself, not specks of grain
    ys, xs = np.nonzero(mask)
    if len(xs) < 30:
        return None
    if ignore is not None:  # the window includes the hidden part
        yi, xi = np.nonzero(ignore | mask)
        ys, xs = np.r_[ys, yi], np.r_[xs, xi]
    x0, y0 = xs.min(), ys.min()
    sub = mask[y0 : ys.max() + 1, x0 : xs.max() + 1].astype(np.float32)
    care = np.ones_like(sub) if ignore is None else (~ignore[y0 : ys.max() + 1, x0 : xs.max() + 1]).astype(np.float32)
    pad = 6

    def corner_points(v):
        """Corner coordinates for parameters v = (cx, cy, radius, turn[, inner radius ratio])."""
        cx, cy, R, t0 = v[:4]
        if star:
            k = np.arange(2 * n)
            radii = np.where(k % 2 == 0, R, R * v[4])
            t = t0 + np.pi * k / n
        else:
            radii = R
            t = t0 + 2 * np.pi * np.arange(n) / n
        return np.c_[cx + radii * np.cos(t), cy + radii * np.sin(t)]

    def stage(side):
        """The overlap loss at a working size of about ``side`` pixels, for parameters in sub-image coordinates."""
        scale = min(1.0, side / max(sub.shape))

        def prepare(a):
            resized = cv2.resize(a, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else a
            return np.pad(resized, pad, constant_values=1.0 if a is care else 0.0)

        target, weight = prepare(sub), prepare(care)
        H, W = target.shape

        def loss(v):
            if v[2] <= 2 or (star and not 0.15 < v[4] < 0.95):
                return 1e12
            q = (corner_points(v) + 0.5) * scale - 0.5 + pad  # sub-image coords -> working coords
            # drawn at 4x the working size with 4 fractional bits, then reduced: an anti-aliased polygon
            canvas = np.zeros((H * 4, W * 4), np.uint8)
            cv2.fillPoly(canvas, [np.round(q * 64 + 24).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
            coverage = cv2.resize(canvas.astype(np.float32), (W, H), interpolation=cv2.INTER_AREA)
            return float((np.abs(coverage - target) * weight).sum()) / (scale * scale)

        return loss

    yy, xx = np.nonzero(sub > 0.5)
    if ignore is not None:  # centre guess: the visible part and what covers it
        yy, xx = np.nonzero((sub > 0.5) | (care < 0.5))
    cx0, cy0 = xx.mean(), yy.mean()
    R0 = float(np.percentile(np.sqrt((xx - cx0) ** 2 + (yy - cy0) ** 2), 99.5))
    coarse = stage(120)
    best = None
    for t0 in np.linspace(0, 2 * np.pi / n, 16, endpoint=False):
        for inner in (0.3, 0.42, 0.55, 0.7) if star else (None,):
            for r_scale in (0.97, 1.03):
                v = [cx0, cy0, R0 * r_scale, t0] + ([inner] if star else [])
                L = coarse(v)
                if best is None or best[0] > L:
                    best = (L, v)
    v = minimize(coarse, best[1], method="Nelder-Mead", options={"xatol": 0.05, "fatol": 1.0, "maxiter": 800}).x
    # refine at a finer working size, starting from a small simplex round the coarse answer
    fine = stage(420)
    d = np.array([R0 * 0.01, R0 * 0.01, R0 * 0.01, 0.01] + ([0.01] if star else []))
    simplex = np.vstack([v] + [v + np.eye(len(v))[j] * d[j] for j in range(len(v))])
    res = minimize(
        fine,
        v,
        method="Nelder-Mead",
        options={"initial_simplex": simplex, "xatol": 0.01, "fatol": 0.2, "maxiter": 1500},
    )
    P = corner_points(res.x) + np.array([x0, y0])  # back to the mask's pixel coordinates
    tag = '<polygon points="' + " ".join(f"{px + 0.5:.1f},{py + 0.5:.1f}" for px, py in P) + '"'
    return {"kind": "star" if star else "regular_polygon", "tag": tag, "nodes": len(P), "err": float(res.fun)}
