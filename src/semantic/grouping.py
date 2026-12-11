"""
Designer-style object grouping: decide which shapes form one object (a tree is trunk plus crown; a row of identical
dots is one set).

The grouping is learned, not hand-written. A small pairwise model answers "do shapes i and j belong to the same
designer group?". It is trained on the <g> structure that the original designers left in real SVG-Stack files
(see train_grouping.py). Those files show what designers actually do:

  * shapes drawn one after another are grouped much more often than shapes that merely touch;
  * repeated look-alike shapes (dots, flags, bars) are grouped even when they do not touch;
  * a large container or background plate is almost never grouped with what sits on it.

The pair features below encode these cues. Groups are formed by average-linkage clustering on the predicted
probabilities. A group is only accepted if its members can be made contiguous in drawing order without changing the
picture (members may move past shapes they do not overlap), so grouping never alters the render.

Main entry points:
  shape_desc / pair_features / predict_groups   describe shapes, score pairs, cluster them into groups
  arrange_group / make_contiguous               reorder the drawing so a group's members are adjacent
  load_weights                                  load the trained model (grouping_weights.json)
  ClipNamer                                     optional CLIP zero-shot naming of a group ("tree", "house", ...)
  svg_groups / pairwise_group_f1                evaluation helpers that read groups back from an SVG
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence

import cv2
import numpy as np
from skimage.color import rgb2lab

# Names of the values returned by pair_features, in order. Stored with the trained model.
FEATURES = [
    "bias",
    "touch",
    "contain",
    "container",
    "cdist",
    "size_sim",
    "z_adj",
    "z_gap",
    "dist",
    "same_kind",
    "shape_sim",
    "aligned",
    "both_small",
    "same_color",
    # layout features: row / column structure, gaps, box overlap, size likeness
    "same_row",
    "same_col",
    "gap",
    "box_iou",
    "box_in",
    "h_sim",
    "w_sim",
    "log_area_ratio",
    "exact_color",
    "both_large",
    "dx",
    "dy",
]
WEIGHTS = os.path.join(os.path.dirname(__file__), "grouping_weights.json")


def shape_desc(full: np.ndarray, vis: np.ndarray, color_rgb, z: int, kind: str = "") -> dict:
    """Describe one shape for the pairwise model.

    Args:
        full: boolean mask of the whole shape (including parts hidden by other shapes).
        vis: boolean mask of the visible part.
        color_rgb: fill colour as an RGB triple (0-255).
        z: drawing-order index (0 = back).
        kind: element kind, e.g. "rect" or "visible_path"; used by the "same_kind" feature.

    Returns:
        A dict with the masks, Lab colour, z, kind, relative area, normalised centre and size, and the first four
        log-scaled Hu moments of the whole shape.
    """
    H, W = full.shape
    ys, xs = np.nonzero(full) if full.any() else (np.array([0]), np.array([0]))
    moments = cv2.moments(full.astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(moments).ravel() if moments["m00"] > 0 else np.zeros(7)
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    lab = rgb2lab(np.array(color_rgb, np.float32).reshape(1, 1, 3) / 255.0)[0, 0]
    return {
        "full": full,
        "vis": vis,
        "lab": lab,
        "z": int(z),
        "kind": kind,
        "area": float(full.sum()) / (H * W),
        "c": np.array([xs.mean() / W, ys.mean() / H]),
        "wh": np.array([np.ptp(xs) / W, np.ptp(ys) / H]),
        "hu": hu[:4],
    }


def pair_features(a: dict, b: dict, n: int) -> np.ndarray:
    """Feature vector for a pair of shape descriptors (see FEATURES for the order).

    `n` is the number of shapes in the picture; it normalises the drawing-order gap.
    """
    kernel = np.ones((5, 5), np.uint8)
    touch = float((cv2.dilate(a["vis"].astype(np.uint8), kernel).astype(bool) & b["vis"]).any())
    inter = float((a["full"] & b["full"]).sum())
    area_a, area_b = max(a["full"].sum(), 1), max(b["full"].sum(), 1)
    contain = inter / min(area_a, area_b)
    container = float(contain > 0.9 and max(a["area"], b["area"]) > 0.25)  # a plate holding the other
    color_dist = float(np.linalg.norm(a["lab"] - b["lab"])) / 100.0
    size_sim = min(a["area"], b["area"]) / max(a["area"], b["area"], 1e-9)
    z_gap = abs(a["z"] - b["z"])
    dist = float(np.linalg.norm(a["c"] - b["c"]))
    same_kind = float(bool(a["kind"]) and a["kind"] == b["kind"])
    shape_sim = float(np.exp(-np.abs(a["hu"] - b["hu"]).sum()))
    aligned = float(min(abs(a["c"][0] - b["c"][0]), abs(a["c"][1] - b["c"][1])) < 0.02)
    both_small = float(max(a["area"], b["area"]) < 0.05)
    same_color = float(color_dist < 0.05)
    (ax, ay), (aw, ah) = a["c"], a["wh"]
    (bx, by), (bw, bh) = b["c"], b["wh"]
    dx, dy = abs(ax - bx), abs(ay - by)
    same_row = float(dy < 0.5 * max(min(ah, bh), 0.01))
    same_col = float(dx < 0.5 * max(min(aw, bw), 0.01))
    gap_x, gap_y = max(0.0, dx - (aw + bw) / 2), max(0.0, dy - (ah + bh) / 2)
    gap = float(np.hypot(gap_x, gap_y))
    inter_w = max(0.0, min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2))
    inter_h = max(0.0, min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
    box_inter = inter_w * inter_h
    box_iou = box_inter / max(aw * ah + bw * bh - box_inter, 1e-9)
    box_in = box_inter / max(min(aw * ah, bw * bh), 1e-9)
    h_sim = min(ah, bh) / max(ah, bh, 1e-9)
    w_sim = min(aw, bw) / max(aw, bw, 1e-9)
    log_area_ratio = abs(np.log((a["area"] + 1e-6) / (b["area"] + 1e-6)))
    return np.array(
        [
            1.0,
            touch,
            contain,
            container,
            color_dist,
            size_sim,
            float(z_gap == 1),
            z_gap / max(n, 1),
            dist,
            same_kind,
            shape_sim,
            aligned,
            both_small,
            same_color,
            same_row,
            same_col,
            gap,
            box_iou,
            min(box_in, 1.0),
            h_sim,
            w_sim,
            log_area_ratio,
            float(color_dist < 0.01),
            float(min(a["area"], b["area"]) > 0.1),
            dx,
            dy,
        ]
    )


# ------------------------------------------------------------------------------------------------ pairwise models
def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 4000, lr: float = 0.5) -> np.ndarray:
    """Fit a class-balanced logistic regression by gradient descent (numpy only).

    The bias (first column of X) is not regularised. Returns the weight vector.
    """
    w = np.zeros(X.shape[1])
    pos_rate = max(y.mean(), 1e-3)
    sample_weight = np.where(y > 0, 0.5 / pos_rate, 0.5 / (1 - pos_rate))  # class-balanced
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        grad = X.T @ (sample_weight * (p - y)) / len(y) + l2 * np.r_[0, w[1:]]
        w -= lr * grad
    return w


def fit_mlp(X: np.ndarray, y: np.ndarray, hidden: int = 64, epochs: int = 600, seed: int = 0) -> dict:
    """Train a tiny two-layer MLP with class-balanced binary cross-entropy.

    Training uses torch, but the result is stored as plain lists (with the input normalisation) so that inference
    in pair_prob needs only numpy.
    """
    import torch

    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    mu[0], sd[0] = 0.0, 1.0  # leave the bias column as it is
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    pos_weight = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3))
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt).squeeze(-1), yt, pos_weight=pos_weight)
        loss.backward()
        opt.step()
    W1, b1, W2, b2 = [p.detach().numpy().tolist() for p in net.parameters()]
    return {"type": "mlp", "mu": mu.tolist(), "sd": sd.tolist(), "W1": W1, "b1": b1, "W2": W2, "b2": b2}


def pair_prob(f: np.ndarray, model: dict) -> float:
    """Probability that a pair with features `f` belongs to one group, under a logistic or MLP model."""
    # A model trained on fewer features uses only the leading ones.
    if model.get("type") == "mlp":
        f = f[: len(model["mu"])]
    else:
        f = f[: len(model["w"])]
    if model.get("type") == "mlp":
        x = (f - np.array(model["mu"])) / np.array(model["sd"])
        hidden = np.maximum(np.array(model["W1"]) @ x + np.array(model["b1"]), 0)
        z = float((np.array(model["W2"]) @ hidden + np.array(model["b2"])).ravel()[0])
    else:
        z = float(f @ np.array(model["w"]))
    return 1 / (1 + np.exp(-z))


def load_weights(path: str | None = None) -> dict | None:
    """Load a trained grouping model from JSON, or return None if the file does not exist.

    The path defaults to the GROUP_WEIGHTS environment variable, then to the bundled grouping_weights.json.
    """
    path = path or os.environ.get("GROUP_WEIGHTS") or WEIGHTS
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        return json.load(fh)


# ------------------------------------------------------------------------------------------------ grouping
def predict_groups(descs: list[dict], model: dict, thresh: float | None = None) -> list[list[int]]:
    """Cluster shapes by average linkage on P(same group).

    Clusters keep merging while the best average pair probability between two clusters exceeds the threshold
    (`thresh`, else the model's "thresh", else 0.5). Returns the groups with at least two members, each a sorted
    list of indices into `descs`.
    """
    n = len(descs)
    if n < 2:
        return []
    threshold = model.get("thresh", 0.5) if thresh is None else thresh
    prob = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            prob[i, j] = prob[j, i] = pair_prob(pair_features(descs[i], descs[j], n), model)
    clusters = [[i] for i in range(n)]
    while True:
        best, best_i, best_j = threshold, -1, -1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                score = np.mean([prob[a, b] for a in clusters[i] for b in clusters[j]])
                if score > best:
                    best, best_i, best_j = score, i, j
        if best_i < 0:
            break
        clusters[best_i] = clusters[best_i] + clusters[best_j]
        del clusters[best_j]
    return [sorted(c) for c in clusters if len(c) >= 2]


def _box(mask):
    """Inclusive bounding box (y0, x0, y1, x1) of a mask; (0, 0, -1, -1) if it is empty."""
    ys = np.flatnonzero(mask.any(1))
    xs = np.flatnonzero(mask.any(0))
    return (0, 0, -1, -1) if len(ys) == 0 else (ys[0], xs[0], ys[-1], xs[-1])


def _overlap(masks, boxes, a, b):
    """True if masks[a] and masks[b] share a pixel. `boxes(k)` returns the (cached) box of masks[k]."""
    box_a, box_b = boxes(a), boxes(b)
    y0, x0 = max(box_a[0], box_b[0]), max(box_a[1], box_b[1])
    y1, x1 = min(box_a[2], box_b[2]), min(box_a[3], box_b[3])
    return (
        y0 <= y1 and x0 <= x1 and bool((masks[a][y0 : y1 + 1, x0 : x1 + 1] & masks[b][y0 : y1 + 1, x0 : x1 + 1]).any())
    )


def arrange_group(order: list[int], group: Sequence[int], masks: list[np.ndarray]):
    """Make the members of `group` contiguous in drawing order without changing the render.

    Every non-member lying between the first and last member goes either below the run (allowed if it overlaps no
    member drawn before it) or above it (allowed if it overlaps no member drawn after it). Non-members that overlap
    each other keep their relative order.

    Returns:
        (new_order, []) on success, or (None, blockers) where blockers are the shapes that can go neither way.
    """
    box_cache = {}

    def boxes(k):
        return box_cache[k] if k in box_cache else box_cache.setdefault(k, _box(masks[k]))

    group_set = set(group)
    pos = {e: i for i, e in enumerate(order)}
    members = sorted(group, key=pos.get)
    lo, hi = pos[members[0]], pos[members[-1]]
    between = [x for x in order[lo : hi + 1] if x not in group_set]
    can_below, can_above, blockers = {}, {}, []
    for x in between:
        can_below[x] = not any(_overlap(masks, boxes, x, m) for m in members if pos[m] < pos[x])
        can_above[x] = not any(_overlap(masks, boxes, x, m) for m in members if pos[m] > pos[x])
        if not (can_below[x] or can_above[x]):
            blockers.append(x)
    if blockers:
        return None, blockers
    side = {x: ("B" if can_below[x] else "A") for x in between}
    # If x goes above and a later y goes below but they overlap, their order would flip: move one of them.
    for _ in range(len(between) + 1):
        changed = False
        for i, x in enumerate(between):
            if side[x] != "A":
                continue
            for y in between[i + 1 :]:
                if side[y] == "B" and _overlap(masks, boxes, x, y):
                    if can_above[y]:
                        side[y] = "A"
                    elif can_below[x]:
                        side[x] = "B"
                    else:
                        return None, [y]
                    changed = True
                    break
        if not changed:
            break
    below = [x for x in between if side[x] == "B"]
    above = [x for x in between if side[x] == "A"]
    new_order = order[:lo] + below + members + above + order[hi + 1 :]
    return new_order, []


def make_contiguous(order: list[int], group: Sequence[int], masks: list[np.ndarray]) -> list[int] | None:
    """Move group members next to each other in drawing order without changing the render.

    See arrange_group. Returns the new order, or None if it is impossible.
    """
    return arrange_group(order, group, masks)[0]


class ClipNamer:
    """Name an object group by CLIP zero-shot classification over a designer vocabulary.

    Uses the (cached) openai/clip-vit-base-patch32 model by default.
    """

    VOCAB = [
        "tree",
        "flower",
        "leaf",
        "plant",
        "house",
        "building",
        "sun",
        "moon",
        "star",
        "cloud",
        "mountain",
        "water",
        "person",
        "face",
        "animal",
        "bird",
        "car",
        "heart",
        "arrow",
        "text",
        "letter",
        "number",
        "circle",
        "shield",
        "badge",
        "flag",
        "phone",
        "screen",
        "computer",
        "document",
        "folder",
        "envelope",
        "gear",
        "lock",
        "key",
        "cup",
        "food",
        "fruit",
        "chart",
        "graph",
        "map pin",
        "light bulb",
        "bell",
        "camera",
        "music note",
        "book",
        "pencil",
        "cross",
        "check mark",
        "button",
        "icon",
        "shape",
    ]

    def __init__(self, model="openai/clip-vit-base-patch32", device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model)
        with torch.no_grad():
            tokens = self.proc(
                text=[f"a flat vector icon of a {v}" for v in self.VOCAB], return_tensors="pt", padding=True
            ).to(self.device)
            self.txt = torch.nn.functional.normalize(self.model.get_text_features(**tokens), dim=-1)

    def name(self, rgb: np.ndarray, mask: np.ndarray):
        """Return (label, probability) for the object under `mask`, or ("shape", 0.0) if the mask is empty."""
        from PIL import Image

        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return "shape", 0.0
        pad = 6
        y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad + 1, max(xs.min() - pad, 0), xs.max() + pad + 1
        crop = rgb[y0:y1, x0:x1].copy()
        crop[~mask[y0:y1, x0:x1]] = 255  # the object alone, on white
        with self.torch.no_grad():
            inputs = self.proc(images=Image.fromarray(crop), return_tensors="pt").to(self.device)
            feat = self.torch.nn.functional.normalize(self.model.get_image_features(**inputs), dim=-1)
            probs = (100 * feat @ self.txt.T).softmax(-1)[0].cpu().numpy()
        best = int(probs.argmax())
        return self.VOCAB[best], float(probs[best])


# ------------------------------------------------------------------------------------------------ evaluation helpers
def svg_groups(svg_text: str) -> list[int]:
    """Return a group key for each drawable leaf of an SVG, in document order.

    A leaf's key identifies its lowest ancestor (not the root and not a data-role="stage" wrapper) that holds
    between 2 and n-1 of the n leaves. A leaf without such an ancestor gets a unique negative key. The same
    definition is used for ground truth and predictions.
    """
    from lxml import etree

    NS = "{http://www.w3.org/2000/svg}"
    DRAW = ("rect", "circle", "ellipse", "polygon", "path")
    root = etree.fromstring(svg_text.encode("utf-8"))
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
    n = len(leaves)
    leaf_count: dict = {}
    for e in leaves:
        parent = e.getparent()
        while parent is not None and parent is not root:
            leaf_count[parent] = leaf_count.get(parent, 0) + 1
            parent = parent.getparent()
    out = []
    for k, e in enumerate(leaves):
        parent, key = e.getparent(), -k - 1
        while parent is not None and parent is not root:
            if parent.get("data-role") != "stage" and 2 <= leaf_count[parent] <= n - 1:
                key = id(parent)
                break
            parent = parent.getparent()
        out.append(key)
    return out


def pairwise_group_f1(gt_keys: list[int], pred_keys_for_gt: list[int | None]):
    """Count (tp, fp, fn) over ground-truth shape pairs, with "same group" as the positive class.

    Only pairs whose two members are both matched to a predicted element (key not None) are counted.
    """
    tp = fp = fn = 0
    n = len(gt_keys)
    for i in range(n):
        for j in range(i + 1, n):
            if pred_keys_for_gt[i] is None or pred_keys_for_gt[j] is None:
                continue
            same_gt = gt_keys[i] == gt_keys[j]
            same_pred = pred_keys_for_gt[i] == pred_keys_for_gt[j]
            tp += same_gt and same_pred
            fp += (not same_gt) and same_pred
            fn += same_gt and (not same_pred)
    return tp, fp, fn
