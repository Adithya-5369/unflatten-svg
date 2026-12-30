"""Shape-set prediction: which whole shapes did the designer draw to make this visible region?

A colour region of a flat picture is not always one shape. Three touching circles of one colour are one region but
three shapes; an arrow is a bar and a head; a ring round a page-coloured hole is a ring, not a disc with a patch on it.
Layered image generators answer this kind of question by predicting an unordered set of whole layers, and they decide
which pixel belongs to which layer before any detail. This module does the same on a small scale: a small network sees
one region with its surroundings (N x N px) and returns up to K whole shapes, hidden parts included, each with a
confidence (its expected IoU).

The network only proposes. Exact outlines come later, from shape synthesis, which keeps to what the picture allows.

Runs on the CPU through ``onnx_cpu``; setting ``UNFLATTEN_NO_SHAPE_SET`` switches it off.
"""

from __future__ import annotations

import os

import cv2
import numpy as np

N = 96  # network input size
K = 6  # shapes predicted per region
CHANNELS = 9
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "shape_set.onnx")


def window(box, scale=2.0, pad=12):
    """Square crop (x0, y0, side) around a region box (x, y, w, h), with room for hidden parts."""
    x, y, w, h = box
    side = max(scale * max(w, h) + pad, 40.0)
    return x + w / 2 - side / 2, y + h / 2 - side / 2, side


def _warp(img, win, fill=0, size=N):
    """Resample the crop `win` of `img` to size x size, averaging when it shrinks; outside pixels get `fill`."""
    x0, y0, side = win
    k = max(1, int(np.ceil(side / size)))  # supersample by k, then average: no thin line is lost
    big = size * k
    step = side / big
    m = np.array([[step, 0, x0 + 0.5 * step - 0.5], [0, step, y0 + 0.5 * step - 0.5]])
    flags = cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
    out = cv2.warpAffine(img, m, (big, big), flags=flags, borderMode=cv2.BORDER_CONSTANT, borderValue=[fill] * 4)
    return out if k == 1 else cv2.resize(out, (size, size), interpolation=cv2.INTER_AREA)


def unwarp(img, win, shape):
    """Bring a square network map back to the picture (bilinear, 0 outside the crop)."""
    x0, y0, side = win
    s = img.shape[0] / side
    m = np.array([[s, 0, (0.5 - x0) * s - 0.5], [0, s, (0.5 - y0) * s - 0.5]])
    return cv2.warpAffine(img, m, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderValue=0)


def layers_of(region, colors, canvas):
    """Pictures shared by every crop of one scene: flat colours (H, W, 3) and region borders (H, W), both uint8."""
    canvas = np.asarray(canvas, np.uint8).reshape(1, 3)
    table = np.concatenate([canvas, np.asarray(colors, np.uint8).reshape(-1, 3)])
    flat = table[region + 1]
    edge = np.zeros(region.shape, np.uint8)
    edge[:, 1:] |= region[:, 1:] != region[:, :-1]
    edge[1:] |= region[1:] != region[:-1]
    return flat, edge * 255


def crop(region, colors, flat, edge, j, win):
    """The raw uint8 crop (N, N, 7) for region `j`: own mask, flat RGB, same colour elsewhere, bare canvas, borders.

    Outside the canvas the flat colour is 0 and the bare-canvas channel is 128.
    """
    own = (region == j).astype(np.uint8) * 255
    close = np.abs(np.asarray(colors, np.int16) - np.asarray(colors[j], np.int16)).max(1) <= 4
    twin = (np.r_[False, close][region + 1] & (region != j)).astype(np.uint8) * 255
    bare = _warp((region < 0).astype(np.uint8) * 255, win, 128)
    return np.dstack([_warp(np.dstack([own, flat]), win), _warp(twin, win), bare, _warp(edge, win)])


def features(raw, side):
    """Network input (n, 9, N, N) float32 from raw crops (n, N, N, 7) and the crop sides in pixels."""
    raw = np.asarray(raw, np.float32) / 255.0
    own = raw[..., :1]
    colour = (raw[..., 1:4] * own).sum((1, 2), keepdims=True) / np.maximum(own.sum((1, 2), keepdims=True), 1e-3)
    outside = (np.abs(raw[..., 5:6] - 128 / 255) < 0.004) & (raw[..., 1:4].sum(-1, keepdims=True) == 0)
    scale = np.log2(np.asarray(side, np.float32) / 64.0).reshape(-1, 1, 1, 1) / 3.0
    parts = [
        own,
        raw[..., 1:4] - colour,
        raw[..., 4:5],
        raw[..., 5:6] * ~outside,
        raw[..., 6:7],
        outside,
        np.broadcast_to(scale, own.shape),
    ]
    return np.concatenate(parts, -1).astype(np.float32).transpose(0, 3, 1, 2)


def predict(region, colors, canvas, which):
    """Whole-shape proposals for the regions `which` of a picture.

    The network runs once per region. OpenCV 5.1 crashes the whole process when the batch size of a loaded model
    changes between calls, and on the CPU larger batches are not faster.

    Args:
        region: (H, W) int map of the region visible at each pixel, -1 for the bare canvas.
        colors: (n, 3) colour of every region.
        canvas: colour of the bare canvas.
        which: region indices to predict.

    Returns:
        {region index: [(confidence, (H, W) float32 probability map), ...]}, most confident first, or None when the
        model is missing or switched off.
    """
    from . import onnx_cpu

    model = onnx_cpu.load(MODEL, ["mask", "conf"], "UNFLATTEN_NO_SHAPE_SET")
    if model is None or not len(which):
        return None if model is None else {}
    flat, edge = layers_of(region, colors, canvas)
    out = {}
    for j in which:
        win = window(cv2.boundingRect((region == j).astype(np.uint8)))
        res = model.run("x", features(crop(region, colors, flat, edge, j, win)[None], [win[2]]))
        mask, conf = res["mask"][0], res["conf"][0]
        order = np.argsort(-conf)
        out[int(j)] = [(float(conf[q]), unwarp(mask[q], win, region.shape)) for q in order if conf[q] > 0.05]
    return out


def _iou(a, b):
    return float((a & b).sum()) / max(1, int((a | b).sum()))


def decide(own, proposals, conf_min=0.5, part_min=0.03, same=0.7, cover_min=0.9):
    """Turn the proposals for one region into its parts.

    Args:
        own: (H, W) bool visible pixels of the region.
        proposals: [(confidence, (H, W) probability map), ...], most confident first.
        conf_min: proposals below this confidence are ignored (the best one is always kept).
        part_min: least share of the region a part must own (and at least 12 px).
        same: proposals overlapping more than this IoU are the same shape.
        cover_min: least share of the region the confident proposals must cover together to be trusted as a split.

    Returns:
        [(visible bool mask, probability map), ...], a partition of `own`; empty when there is nothing to say.
    """
    if not proposals:
        return []
    kept = []
    for conf, prob in proposals:
        if kept and conf < conf_min:
            break
        shape = prob > 0.5
        if (shape & own).sum() < 12 or any(_iou(shape, k[0]) > same for k in kept):
            continue
        kept.append((shape, prob))
    if not kept:
        return [(own, proposals[0][1])]
    area = int(own.sum())
    if (np.any([k[0] for k in kept], 0) & own).sum() < cover_min * area:
        kept = kept[:1]  # part of the region is unexplained: do not cut it up
    kept.sort(key=lambda k: -int(k[0].sum()))
    while len(kept) > 1:
        # every visible pixel goes to the smallest shape holding it (small parts lie on top of big ones)
        label = np.argmax([k[1] for k in kept], 0)
        for q, (shape, _) in enumerate(kept):
            label[shape] = q
        label[~own] = -1
        size = np.bincount(label[own], minlength=len(kept))
        weak = int(size.argmin())
        if size[weak] >= max(12, part_min * area):
            return [(label == q, k[1]) for q, k in enumerate(kept)]
        kept.pop(weak)
    return [(own, kept[0][1])]


def hidden_area(prob, own, rule, vis, n, prior=2.0, whole=0.85):
    """Pixels of other regions this shape continues under, decided region by region.

    Two opinions are added up as log-odds: the network's mean probability over the neighbouring region, and the
    hole-filling rule, worth `prior` for or against. So the rule stands unless the network is sure of the opposite
    (prior 2: beyond 88 %); prior 0 leaves it all to the network. A region the network covers only partly is covered
    partly, one covered (almost) entirely is covered entirely. Bare canvas is never covered.

    Args:
        prob: (H, W) network probability of the whole shape.
        own: (H, W) bool visible pixels of the shape.
        rule: (H, W) bool whole shape according to the rule.
        vis: (H, W) int region visible at each pixel, -1 for bare canvas.
        n: number of regions.

    Returns:
        (bool mask, {region: strength of the decision}).
    """
    other = ~own & (vis >= 0)
    inside = (prob > 0.5) & other
    rule = rule & other
    add, votes = np.zeros_like(own), {}
    for t in np.flatnonzero(np.bincount(vis[inside | rule], minlength=n)):
        area = (vis == t) & ~own
        size = int(area.sum())
        hit, ruled = int((inside & area).sum()), int((rule & area).sum())
        full = hit >= whole * size
        # judge the part in question: what the network covers, or the whole region
        part = area if full or 2 * ruled > size else inside & area
        p = float(np.clip(prob[part].mean(), 0.001, 0.999))
        if part is not area and part.sum() < max(0.1 * size, 40):
            continue  # the soft edge of the prediction
        score = np.log(p / (1 - p)) + (prior if 2 * ruled > size else -prior)
        if score > 0:
            add |= part
            votes[int(t)] = float(score)
    return add, votes


def order_free_of_cycles(votes):
    """Keep the strongest "a lies under b" votes that together allow a drawing order.

    Votes are added from the most certain down; one that would close a cycle is dropped (of two shapes each said to
    lie under the other, the surer one wins).

    Args:
        votes: {(a, b): strength} meaning a continues under b.

    Returns:
        The set of kept (a, b) pairs.
    """
    after, kept = {}, set()

    def reaches(src, dst):
        stack, seen = [src], set()
        while stack:
            u = stack.pop()
            if u == dst:
                return True
            if u not in seen:
                seen.add(u)
                stack.extend(after.get(u, ()))
        return False

    for (a, b), _ in sorted(votes.items(), key=lambda t: (-t[1], t[0])):
        if not reaches(b, a):
            after.setdefault(a, set()).add(b)
            kept.add((a, b))
    return kept
