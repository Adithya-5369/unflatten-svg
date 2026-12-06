"""
Designer-style object grouping: which shapes form ONE object (a tree = trunk + crown; a row of identical dots = one set).

Learned, not hand-made: a pairwise logistic model "do shapes i and j belong to the same designer group?" trained on the
<g> structure that the ORIGINAL designers left in real SVG-Stack files (tune split only, see train_grouping.py).
Analysis of those files (54 of 200 have non-trivial groups) showed what designers actually do:
  * shapes drawn one after another are grouped far more often (65 %) than touching shapes (10-45 %);
  * repeated look-alike shapes (dots, flags, bars) are grouped although they do not touch;
  * a large container / background plate is almost never grouped with what sits on it (5 %).
Features below encode exactly these cues. Groups are formed by average-linkage on the predicted probabilities and are
only accepted if they can be made contiguous in drawing order WITHOUT changing the picture (members may move past
shapes they do not overlap), so grouping never alters the render.
Optional: CLIP names each group ("tree", "house", ...) for readable layer ids.
"""
from __future__ import annotations
import json, os
from typing import Dict, List, Optional, Sequence
import cv2
import numpy as np
from skimage.color import rgb2lab

FEATURES = ["bias", "touch", "contain", "container", "cdist", "size_sim", "z_adj", "z_gap", "dist", "same_kind", "shape_sim",
            "aligned", "both_small", "same_color",
            # v3 layout features (row / column structure, gaps, box overlap, size likeness)
            "same_row", "same_col", "gap", "box_iou", "box_in", "h_sim", "w_sim", "log_area_ratio", "exact_color", "both_large",
            "dx", "dy"]
N_FEAT_V2 = 14
WEIGHTS = os.path.join(os.path.dirname(__file__), "grouping_weights.json")


def shape_desc(full: np.ndarray, vis: np.ndarray, color_rgb, z: int, kind: str = "") -> Dict:
    H, W = full.shape
    ys, xs = np.nonzero(full) if full.any() else (np.array([0]), np.array([0]))
    m = cv2.moments(full.astype(np.uint8), binaryImage=True)
    hu = cv2.HuMoments(m).ravel() if m["m00"] > 0 else np.zeros(7)
    hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    lab = rgb2lab(np.array(color_rgb, np.float32).reshape(1, 1, 3) / 255.0)[0, 0]
    return {"full": full, "vis": vis, "lab": lab, "z": int(z), "kind": kind, "area": float(full.sum()) / (H * W),
            "c": np.array([xs.mean() / W, ys.mean() / H]), "wh": np.array([np.ptp(xs) / W, np.ptp(ys) / H]), "hu": hu[:4]}


def pair_features(a: Dict, b: Dict, n: int) -> np.ndarray:
    K = np.ones((5, 5), np.uint8)
    touch = float((cv2.dilate(a["vis"].astype(np.uint8), K).astype(bool) & b["vis"]).any())
    inter = float((a["full"] & b["full"]).sum())
    sa, sb = max(a["full"].sum(), 1), max(b["full"].sum(), 1)
    contain = inter / min(sa, sb)
    container = float(contain > 0.9 and max(a["area"], b["area"]) > 0.25)       # a plate holding the other
    cd = float(np.linalg.norm(a["lab"] - b["lab"])) / 100.0
    size_sim = min(a["area"], b["area"]) / max(a["area"], b["area"], 1e-9)
    zg = abs(a["z"] - b["z"])
    dist = float(np.linalg.norm(a["c"] - b["c"]))
    same_kind = float(bool(a["kind"]) and a["kind"] == b["kind"])
    shape_sim = float(np.exp(-np.abs(a["hu"] - b["hu"]).sum()))
    aligned = float(min(abs(a["c"][0] - b["c"][0]), abs(a["c"][1] - b["c"][1])) < 0.02)
    both_small = float(max(a["area"], b["area"]) < 0.05)
    same_color = float(cd < 0.05)
    (ax, ay), (aw, ah) = a["c"], a["wh"]
    (bx, by), (bw, bh) = b["c"], b["wh"]
    dx, dy = abs(ax - bx), abs(ay - by)
    same_row = float(dy < 0.5 * max(min(ah, bh), 0.01))
    same_col = float(dx < 0.5 * max(min(aw, bw), 0.01))
    gx, gy = max(0.0, dx - (aw + bw) / 2), max(0.0, dy - (ah + bh) / 2)
    gap = float(np.hypot(gx, gy))
    ix = max(0.0, min(ax + aw / 2, bx + bw / 2) - max(ax - aw / 2, bx - bw / 2))
    iy = max(0.0, min(ay + ah / 2, by + bh / 2) - max(ay - ah / 2, by - bh / 2))
    ib = ix * iy
    box_iou = ib / max(aw * ah + bw * bh - ib, 1e-9)
    box_in = ib / max(min(aw * ah, bw * bh), 1e-9)
    h_sim = min(ah, bh) / max(ah, bh, 1e-9)
    w_sim = min(aw, bw) / max(aw, bw, 1e-9)
    lar = abs(np.log((a["area"] + 1e-6) / (b["area"] + 1e-6)))
    return np.array([1.0, touch, contain, container, cd, size_sim, float(zg == 1), zg / max(n, 1), dist, same_kind, shape_sim,
                     aligned, both_small, same_color,
                     same_row, same_col, gap, box_iou, min(box_in, 1.0), h_sim, w_sim, lar, float(cd < 0.01),
                     float(min(a["area"], b["area"]) > 0.1), dx, dy])


# ------------------------------------------------------------------------------------------------ logistic model (numpy)
def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1e-2, iters: int = 4000, lr: float = 0.5) -> np.ndarray:
    w = np.zeros(X.shape[1])
    pos = max(y.mean(), 1e-3)
    sw = np.where(y > 0, 0.5 / pos, 0.5 / (1 - pos))                    # class-balanced
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (sw * (p - y)) / len(y) + l2 * np.r_[0, w[1:]]
        w -= lr * g
    return w


def fit_mlp(X: np.ndarray, y: np.ndarray, hidden: int = 64, epochs: int = 600, seed: int = 0) -> Dict:
    """tiny 2-layer MLP (class-balanced BCE). Stored as plain lists so inference needs only numpy."""
    import torch
    torch.manual_seed(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6; mu[0], sd[0] = 0.0, 1.0
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32); yt = torch.tensor(y, dtype=torch.float32)
    net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 1))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2, weight_decay=1e-3)
    pw = torch.tensor((1 - y.mean()) / max(y.mean(), 1e-3))
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(net(Xt).squeeze(-1), yt, pos_weight=pw)
        loss.backward(); opt.step()
    W1, b1, W2, b2 = [p.detach().numpy().tolist() for p in net.parameters()]
    return {"type": "mlp", "mu": mu.tolist(), "sd": sd.tolist(), "W1": W1, "b1": b1, "W2": W2, "b2": b2}


def pair_prob(f: np.ndarray, model: Dict) -> float:
    f = f[: len(model["mu"])] if model.get("type") == "mlp" else f[: len(model["w"])]   # models trained on fewer features
    if model.get("type") == "mlp":
        x = (f - np.array(model["mu"])) / np.array(model["sd"])
        h = np.maximum(np.array(model["W1"]) @ x + np.array(model["b1"]), 0)
        z = float((np.array(model["W2"]) @ h + np.array(model["b2"])).ravel()[0])
    else:
        z = float(f @ np.array(model["w"]))
    return 1 / (1 + np.exp(-z))


def load_weights(path: Optional[str] = None) -> Optional[Dict]:
    path = path or os.environ.get("GROUP_WEIGHTS") or WEIGHTS          # env override for A/B tests of trained models
    if not os.path.exists(path):
        return None
    return json.load(open(path))


# ------------------------------------------------------------------------------------------------ grouping
def predict_groups(descs: List[Dict], model: Dict, thresh: Optional[float] = None) -> List[List[int]]:
    """average-linkage agglomeration on P(same group). Returns list of groups (lists of indices, >= 2 members)."""
    n = len(descs)
    if n < 2:
        return []
    t = model.get("thresh", 0.5) if thresh is None else thresh
    P = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            P[i, j] = P[j, i] = pair_prob(pair_features(descs[i], descs[j], n), model)
    clusters = [[i] for i in range(n)]
    while True:
        best, bi, bj = t, -1, -1
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                s = np.mean([P[a, b] for a in clusters[i] for b in clusters[j]])
                if s > best:
                    best, bi, bj = s, i, j
        if bi < 0:
            break
        clusters[bi] = clusters[bi] + clusters[bj]; del clusters[bj]
    return [sorted(c) for c in clusters if len(c) >= 2]


def _box(m):
    ys = np.flatnonzero(m.any(1)); xs = np.flatnonzero(m.any(0))
    return (0, 0, -1, -1) if len(ys) == 0 else (ys[0], xs[0], ys[-1], xs[-1])


def _overlap(masks, boxes, a, b):
    ba, bb = boxes(a), boxes(b)
    y0, x0, y1, x1 = max(ba[0], bb[0]), max(ba[1], bb[1]), min(ba[2], bb[2]), min(ba[3], bb[3])
    return y0 <= y1 and x0 <= x1 and bool((masks[a][y0:y1 + 1, x0:x1 + 1] & masks[b][y0:y1 + 1, x0:x1 + 1]).any())


def arrange_group(order: List[int], group: Sequence[int], masks: List[np.ndarray]):
    """Make group members contiguous in drawing order without changing the render. Every non-member lying between
    the first and last member goes either BELOW the run (allowed if it overlaps no member drawn before it) or ABOVE it
    (allowed if it overlaps no member drawn after it); overlapping non-members keep their relative order.
    Returns (new_order or None, blockers that can go neither way)."""
    cache = {}
    boxes = lambda k: cache[k] if k in cache else cache.setdefault(k, _box(masks[k]))
    gset = set(group)
    pos = {e: i for i, e in enumerate(order)}
    mem = sorted(group, key=pos.get)
    lo, hi = pos[mem[0]], pos[mem[-1]]
    non = [x for x in order[lo:hi + 1] if x not in gset]
    canB, canA, bad = {}, {}, []
    for x in non:
        canB[x] = not any(_overlap(masks, boxes, x, m) for m in mem if pos[m] < pos[x])
        canA[x] = not any(_overlap(masks, boxes, x, m) for m in mem if pos[m] > pos[x])
        if not (canB[x] or canA[x]):
            bad.append(x)
    if bad:
        return None, bad
    side = {x: ("B" if canB[x] else "A") for x in non}
    for _ in range(len(non) + 1):                                    # x above, y below, x drawn first and overlapping -> fix
        changed = False
        for i, x in enumerate(non):
            if side[x] != "A":
                continue
            for y in non[i + 1:]:
                if side[y] == "B" and _overlap(masks, boxes, x, y):
                    if canA[y]:
                        side[y] = "A"
                    elif canB[x]:
                        side[x] = "B"
                    else:
                        return None, [y]
                    changed = True
                    break
        if not changed:
            break
    new = order[:lo] + [x for x in non if side[x] == "B"] + mem + [x for x in non if side[x] == "A"] + order[hi + 1:]
    return new, []


def make_contiguous(order: List[int], group: Sequence[int], masks: List[np.ndarray]) -> Optional[List[int]]:
    """Move group members next to each other in drawing order without changing the render (see arrange_group).
    Returns the new order or None if impossible."""
    return arrange_group(order, group, masks)[0]


class ClipNamer:
    """names an object group with CLIP zero-shot over a designer vocabulary (cached openai/clip-vit-base-patch32)."""
    VOCAB = ["tree", "flower", "leaf", "plant", "house", "building", "sun", "moon", "star", "cloud", "mountain", "water", "person",
             "face", "animal", "bird", "car", "heart", "arrow", "text", "letter", "number", "circle", "shield", "badge", "flag",
             "phone", "screen", "computer", "document", "folder", "envelope", "gear", "lock", "key", "cup", "food", "fruit",
             "chart", "graph", "map pin", "light bulb", "bell", "camera", "music note", "book", "pencil", "cross", "check mark",
             "button", "icon", "shape"]

    def __init__(self, model="openai/clip-vit-base-patch32", device=None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model)
        with torch.no_grad():
            t = self.proc(text=[f"a flat vector icon of a {v}" for v in self.VOCAB], return_tensors="pt", padding=True).to(self.device)
            self.txt = torch.nn.functional.normalize(self.model.get_text_features(**t), dim=-1)

    def name(self, rgb: np.ndarray, mask: np.ndarray):
        from PIL import Image
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return "shape", 0.0
        pad = 6
        y0, y1, x0, x1 = max(ys.min() - pad, 0), ys.max() + pad + 1, max(xs.min() - pad, 0), xs.max() + pad + 1
        crop = rgb[y0:y1, x0:x1].copy()
        crop[~mask[y0:y1, x0:x1]] = 255                                  # the object alone, on white
        with self.torch.no_grad():
            im = self.proc(images=Image.fromarray(crop), return_tensors="pt").to(self.device)
            f = self.torch.nn.functional.normalize(self.model.get_image_features(**im), dim=-1)
            p = (100 * f @ self.txt.T).softmax(-1)[0].cpu().numpy()
        k = int(p.argmax())
        return self.VOCAB[k], float(p[k])


# ------------------------------------------------------------------------------------------------ evaluation helpers
def svg_groups(svg_text: str) -> List[int]:
    """group key per drawable leaf (document order): the lowest ancestor (not the root, not a data-role="stage" wrapper)
    holding between 2 and n-1 leaves; otherwise a unique singleton key. Same definition for GT and predictions."""
    from lxml import etree
    NS = "{http://www.w3.org/2000/svg}"
    DRAW = ("rect", "circle", "ellipse", "polygon", "path")
    root = etree.fromstring(svg_text.encode("utf-8"))
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
    n = len(leaves)
    cnt: Dict = {}
    for e in leaves:
        p = e.getparent()
        while p is not None and p is not root:
            cnt[p] = cnt.get(p, 0) + 1
            p = p.getparent()
    out = []
    for k, e in enumerate(leaves):
        p, key = e.getparent(), -k - 1
        while p is not None and p is not root:
            if p.get("data-role") != "stage" and 2 <= cnt[p] <= n - 1:
                key = id(p); break
            p = p.getparent()
        out.append(key)
    return out


def pairwise_group_f1(gt_keys: List[int], pred_keys_for_gt: List[Optional[int]]):
    """over GT shape pairs whose both members are matched to a predicted element: 'same group' as the positive class."""
    tp = fp = fn = 0
    n = len(gt_keys)
    for i in range(n):
        for j in range(i + 1, n):
            if pred_keys_for_gt[i] is None or pred_keys_for_gt[j] is None:
                continue
            g = gt_keys[i] == gt_keys[j]; p = pred_keys_for_gt[i] == pred_keys_for_gt[j]
            tp += g and p; fp += (not g) and p; fn += g and (not p)
    return tp, fp, fn
