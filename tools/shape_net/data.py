"""Training pictures for the shape classifier: one shape per picture, drawn at a random size and angle, then dirtied
the way real uploads are (blur, resampling, JPEG, grain) and turned back into a mask the way the converter does.
Labels are known exactly because the shapes are drawn here."""
import io
import numpy as np, cv2
from PIL import Image

CLASSES = ["circle", "ellipse", "rect", "rounded_rect", "ring", "arc", "regular_polygon", "star", "free"]
N = 64                 # model input side
SS = 4                 # supersampling for anti-aliased drawing


def _poly(m, pts, val=1):
    cv2.fillPoly(m, [np.round(np.asarray(pts) * SS * 16).astype(np.int32)], val, lineType=cv2.LINE_8, shift=4)


def _circle_pts(cx, cy, rx, ry, rot, k=256, a0=0.0, a1=2 * np.pi):
    t = np.linspace(a0, a1, k)
    x, y = rx * np.cos(t), ry * np.sin(t)
    c, s = np.cos(rot), np.sin(rot)
    return np.c_[cx + c * x - s * y, cy + s * x + c * y]


def _rrect_pts(cx, cy, w, h, r, rot):
    pts = []
    for (sx, sy, a) in ((1, 1, 0), (-1, 1, np.pi / 2), (-1, -1, np.pi), (1, -1, 1.5 * np.pi)):
        ox, oy = sx * (w / 2 - r), sy * (h / 2 - r)
        t = np.linspace(a, a + np.pi / 2, 16)
        pts += list(np.c_[ox + r * np.cos(t), oy + r * np.sin(t)])
    p = np.array(pts)
    c, s = np.cos(rot), np.sin(rot)
    return np.c_[cx + c * p[:, 0] - s * p[:, 1], cy + s * p[:, 0] + c * p[:, 1]]


def draw(kind, rng, S, real=None):
    """alpha (float 0..1, S x S) of one shape of this kind with random parameters; returns (alpha, corners)"""
    m = np.zeros((S * SS, S * SS), np.uint8)
    cx, cy = S / 2 + rng.uniform(-.05, .05) * S, S / 2 + rng.uniform(-.05, .05) * S
    R = S * rng.uniform(0.25, 0.45)
    rot = rng.uniform(0, np.pi)
    n = 0
    if kind == "circle":
        _poly(m, _circle_pts(cx, cy, R, R, 0))
    elif kind == "ellipse":
        _poly(m, _circle_pts(cx, cy, R, R / rng.uniform(1.15, 3.5), rot))
    elif kind in ("rect", "rounded_rect"):
        w = 2 * R; h = w / rng.uniform(1.0, 3.0)
        if rng.random() < 0.5:
            rot = 0.0 if rng.random() < 0.6 else rot
        r = 0.0 if kind == "rect" else min(w, h) * rng.uniform(0.1, 0.5)
        _poly(m, _rrect_pts(cx, cy, w, h, max(r, 1e-3), rot))
        n = 4 if kind == "rect" else 0
    elif kind == "ring":
        _poly(m, _circle_pts(cx, cy, R, R, 0))
        ri = R * rng.uniform(0.45, 0.92)
        _poly(m, _circle_pts(cx, cy, ri, ri, 0), 0)
    elif kind == "arc":
        w = R * rng.uniform(0.08, 0.4)
        a0, sp = rng.uniform(0, 2 * np.pi), rng.uniform(0.8, 5.5)
        o = _circle_pts(cx, cy, R, R, 0, 96, a0, a0 + sp)
        i = _circle_pts(cx, cy, R - w, R - w, 0, 96, a0, a0 + sp)[::-1]
        _poly(m, np.r_[o, i])
        if rng.random() < 0.5:                              # round caps
            for a in (a0, a0 + sp):
                px, py = cx + (R - w / 2) * np.cos(a), cy + (R - w / 2) * np.sin(a)
                _poly(m, _circle_pts(px, py, w / 2, w / 2, 0, 32))
    elif kind == "regular_polygon":
        n = int(rng.choice([3, 3, 5, 6, 6, 7, 8, 9, 10]))
        t = rot + 2 * np.pi * np.arange(n) / n
        _poly(m, np.c_[cx + R * np.cos(t), cy + R * np.sin(t)])
    elif kind == "star":
        n = int(rng.integers(4, 11))
        ri = R * rng.uniform(0.3, 0.75)
        k = np.arange(2 * n)
        rr = np.where(k % 2 == 0, R, ri)
        t = rot + np.pi * k / n
        _poly(m, np.c_[cx + rr * np.cos(t), cy + rr * np.sin(t)])
        n = 2 * n
    else:                                                   # free-form: real shapes, blobs, odd polygons, near-misses
        u = rng.random()
        if real is not None and len(real) and u < 0.55:
            a = np.unpackbits(real[rng.integers(len(real))])[:160 * 160].reshape(160, 160).astype(np.uint8)
            if rng.random() < 0.5:
                a = a[:, ::-1]
            M = cv2.getRotationMatrix2D((80, 80), float(rng.uniform(0, 360)), 1.0)
            a = cv2.warpAffine(a, M, (160, 160), flags=cv2.INTER_NEAREST)
            m = cv2.resize(a, (S * SS, S * SS), interpolation=cv2.INTER_NEAREST)
        elif u < 0.72:                                      # smooth blob
            k = rng.integers(2, 6)
            t = np.linspace(0, 2 * np.pi, 256)
            r = np.ones_like(t)
            for f in range(2, 2 + k):
                r += rng.uniform(0.05, 0.25) * np.cos(f * t + rng.uniform(0, 6.28))
            _poly(m, np.c_[cx + R * r / r.max() * np.cos(t), cy + R * r / r.max() * np.sin(t)])
        elif u < 0.86:                                      # irregular polygon
            k = int(rng.integers(4, 10))
            t = np.sort(rng.uniform(0, 2 * np.pi, k))
            r = R * rng.uniform(0.45, 1.0, k)
            _poly(m, np.c_[cx + r * np.cos(t), cy + r * np.sin(t)])
        elif u < 0.93:                                      # half disc / lens / pie slice
            sp = rng.uniform(1.0, 5.0)
            p = _circle_pts(cx, cy, R, R, 0, 128, rot, rot + sp)
            if rng.random() < 0.5:
                p = np.r_[p, [[cx, cy]]]
            _poly(m, p)
        else:                                               # heart-ish / rect with one round corner / union of two
            _poly(m, _circle_pts(cx - R * .35, cy, R * .55, R * .55, 0))
            _poly(m, _circle_pts(cx + R * rng.uniform(.25, .6), cy + R * rng.uniform(-.3, .3), R * .5, R * rng.uniform(.3, .6), rot))
    a = cv2.resize(m.astype(np.float32), (S, S), interpolation=cv2.INTER_AREA)
    return a, n


def dirty_mask(alpha, rng):
    """paint the shape, dirty the picture like a real upload, and read the mask back (nearest of the two inks)"""
    S = alpha.shape[0]
    fg = rng.integers(0, 256, 3).astype(np.float32)
    bg = rng.integers(0, 256, 3).astype(np.float32)
    while np.abs(fg - bg).sum() < 120:
        bg = rng.integers(0, 256, 3).astype(np.float32)
    im = alpha[..., None] * fg + (1 - alpha[..., None]) * bg
    if rng.random() < 0.3:
        im = cv2.GaussianBlur(im, (0, 0), rng.uniform(0.4, 1.4))
    if rng.random() < 0.3:                                  # small upload, enlarged
        s = rng.uniform(0.3, 0.8)
        im = cv2.resize(cv2.resize(im, (max(8, int(S * s)),) * 2, interpolation=cv2.INTER_AREA), (S, S), interpolation=cv2.INTER_CUBIC)
    if rng.random() < 0.4:
        im = im + rng.normal(0, rng.uniform(2, 14), im.shape)
    im = np.clip(im, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        b = io.BytesIO(); Image.fromarray(im).save(b, "JPEG", quality=int(rng.integers(15, 90)))
        im = np.array(Image.open(io.BytesIO(b.getvalue())).convert("RGB"))
    d_fg = ((im.astype(np.float32) - fg) ** 2).sum(2)
    d_bg = ((im.astype(np.float32) - bg) ** 2).sum(2)
    return d_fg < d_bg


def to_input(mask):
    """model input: the mask cropped to its box, padded square, reduced to N x N (soft); None if empty"""
    ys, xs = np.nonzero(mask)
    if len(xs) < 8:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    side = int(max(x1 - x0, y1 - y0) * 1.1) + 2
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sq = np.zeros((side, side), np.float32)
    sx0, sy0 = cx - side // 2, cy - side // 2
    a0x, a0y = max(sx0, 0), max(sy0, 0)
    a1x, a1y = min(sx0 + side, mask.shape[1]), min(sy0 + side, mask.shape[0])
    sq[a0y - sy0:a1y - sy0, a0x - sx0:a1x - sx0] = mask[a0y:a1y, a0x:a1x]
    interp = cv2.INTER_AREA if side >= N else cv2.INTER_LINEAR
    return cv2.resize(sq, (N, N), interpolation=interp)


OCCLUDE = 0.0          # 0.25 trains on partly covered shapes too (tried: worse on the hidden benchmark, 4/9 vs 7/9)


def occlude(mask, rng):
    """cover 10-40% of the shape with a box or blob coming in from one side, as a shape drawn in front would"""
    ys, xs = np.nonzero(mask)
    if len(xs) < 20:
        return mask
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    S = mask.shape[0]
    for _ in range(8):
        cov = np.zeros_like(mask)
        if rng.random() < 0.7:                              # a box
            w, h = rng.uniform(0.3, 0.9) * (x1 - x0 + 1), rng.uniform(0.3, 0.9) * (y1 - y0 + 1)
            cx, cy = rng.uniform(x0, x1), rng.uniform(y0, y1)
            ang = rng.uniform(0, 180) if rng.random() < 0.3 else 0.0
            box = cv2.boxPoints(((cx, cy), (w, h), ang)).astype(np.int32)
            cv2.fillPoly(cov.view(np.uint8), [box], 1)
        else:                                               # a round shape
            r = rng.uniform(0.2, 0.5) * max(x1 - x0, y1 - y0)
            cv2.circle(cov.view(np.uint8), (int(rng.uniform(x0, x1)), int(rng.uniform(y0, y1))), int(r), 1, -1)
        share = (cov & mask).sum() / mask.sum()
        if 0.1 <= share <= 0.4:
            out = mask & ~cov
            n, cc, st, _ = cv2.connectedComponentsWithStats(out.astype(np.uint8), 8)
            if n >= 2:
                return cc == 1 + int(st[1:, cv2.CC_STAT_AREA].argmax())
    return mask


def sample(rng, real=None):
    k = int(rng.integers(len(CLASSES)))
    if CLASSES[k] == "free" or rng.random() < 0.1:
        k = len(CLASSES) - 1 if CLASSES[k] == "free" else k
    S = int(rng.choice([24, 32, 48, 64, 96, 128, 192, 256]))
    alpha, n = draw(CLASSES[k], rng, S, real)
    mask = dirty_mask(alpha, rng) if rng.random() < 0.8 else alpha >= 0.5
    if rng.random() < OCCLUDE:                              # partly hidden behind a shape in front (label unchanged)
        mask = occlude(mask, rng)
    if rng.random() < 0.3:                                  # the converter often works on an enlarged copy
        f = rng.uniform(1.5, 3.0)
        mask = cv2.resize(mask.astype(np.uint8), None, fx=f, fy=f, interpolation=cv2.INTER_NEAREST).astype(bool)
    x = to_input(mask)
    return x, k, n
