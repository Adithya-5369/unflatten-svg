"""
Segmenter + z-order inference  (the "brain", part 1: WHAT regions exist and WHO is on top).

Two backends, same output (a list of non-overlapping *visible* Segments):
  * classical_segments : Lab palette clustering + connected components. Dependency-free,
                         works for flat/icon/logo art (SVG-Stack style). Tested.
  * sam_segments       : SAM / MobileSAM automatic masks -> visible partition. For richer images.
                         (needs `segment_anything` + a checkpoint; NOT exercised in the sandbox.)

Z-order (who occludes whom) is inferred from geometry only (v2: hybrid evidence, see infer_z_order):
  - background  = big region touching most of the border  -> bottom
  - enclosed    = region whose only neighbour is X          -> on top of X (it sits in X's hole)
  - convexity   = of two touching regions, the one whose outline is MORE convex owns the shared
                  boundary (the occluded one has a 'bite' = concave notch at the contact).
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.color import rgb2lab


@dataclass
class Segment:
    id: int
    mask: np.ndarray                      # bool HxW, VISIBLE pixels only
    color: Tuple[int, int, int]
    area: int
    bbox: Tuple[int, int, int, int]       # x0,y0,x1,y1
    z: int = 0
    is_background: bool = False
    label: Optional[str] = None
    scores: Dict[str, float] = field(default_factory=dict)
    occluders: List[int] = field(default_factory=list)   # ids of segments drawn directly above


def _make_segment(i: int, mask: np.ndarray, rgb: np.ndarray) -> Segment:
    ys, xs = np.nonzero(mask)
    er = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    px = rgb[er] if er.sum() >= 10 else rgb[mask]
    col = tuple(int(v) for v in np.median(px, axis=0))
    return Segment(i, mask, col, int(mask.sum()), (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))


def _majority_filter(lab: np.ndarray, k: int, size: int = 3) -> np.ndarray:
    best, arg = None, None
    for c in range(k):
        s = ndi.uniform_filter((lab == c).astype(np.float32), size=size)
        if best is None:
            best, arg = s, np.zeros(lab.shape, np.int32)
        else:
            m = s > best
            best[m] = s[m]; arg[m] = c
    return arg


def classical_segments(rgb: np.ndarray, merge_de: float = 14.0, min_area_frac: float = 4e-4,
                       max_colors: int = 24, merge_bands: bool = True, step_de: float = 5.0,
                       w_sol: float = 1.0, w_area: float = 2.0, sliver_frac: float = 0.001) -> List[Segment]:
    H, W = rgb.shape[:2]
    lab = rgb2lab(rgb.astype(np.float32) / 255.0)
    q = (rgb >> 3).astype(np.int32)
    key = (q[..., 0] << 10) | (q[..., 1] << 5) | q[..., 2]
    uk, inv, cnt = np.unique(key.ravel(), return_inverse=True, return_counts=True)
    order = np.argsort(-cnt)
    pal_lab: List[np.ndarray] = []
    for j in order:
        if cnt[j] < H * W * 5e-5 and pal_lab:
            break
        m = inv == j
        c = lab.reshape(-1, 3)[m].mean(0)
        if all(np.linalg.norm(c - p) > merge_de for p in pal_lab):
            pal_lab.append(c)
        if len(pal_lab) >= max_colors:
            break
    P = np.stack(pal_lab)                                         # k x 3
    d = np.linalg.norm(lab.reshape(-1, 1, 3) - P[None], axis=2)   # N x k
    lbl = d.argmin(1).reshape(H, W).astype(np.int32)
    lbl = _majority_filter(lbl, len(P), 3)                        # kills 1-px anti-alias slivers

    comp_id = -np.ones((H, W), np.int32)
    comps = []
    for c in range(len(P)):
        n, cc = cv2.connectedComponents((lbl == c).astype(np.uint8), connectivity=4)
        for r in range(1, n):
            comps.append(cc == r)
    min_area = max(12, int(min_area_frac * H * W))
    keep = [m for m in comps if m.sum() >= min_area]
    if not keep:
        keep = [np.ones((H, W), bool)]
    for i, m in enumerate(keep):
        comp_id[m] = i
    if (comp_id < 0).any():                                       # fill dropped pixels from nearest kept region
        _, (iy, ix) = ndi.distance_transform_edt(comp_id < 0, return_indices=True)
        comp_id = comp_id[iy, ix]
    segs = [_make_segment(i, comp_id == i, rgb) for i in range(len(keep))]
    if merge_bands:
        segs = merge_gradient_bands(segs, rgb, step_de)
    if sliver_frac > 0:
        segs = absorb_slivers(segs, rgb, int(sliver_frac * H * W))
    _mark_background(segs, H, W)
    infer_z_order(segs, w_sol=w_sol, w_area=w_area)
    return segs


def sam_segments(rgb: np.ndarray, checkpoint: str, model_type: str = "vit_b",
                 min_area_frac: float = 4e-4) -> List[Segment]:
    """SAM automatic masks -> non-overlapping visible partition (smaller masks painted on top)."""
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry  # lazy
    sam = sam_model_registry[model_type](checkpoint=checkpoint)
    masks = SamAutomaticMaskGenerator(sam, min_mask_region_area=int(min_area_frac * rgb.shape[0] * rgb.shape[1])).generate(rgb)
    masks = sorted(masks, key=lambda m: -m["area"])
    H, W = rgb.shape[:2]
    owner = -np.ones((H, W), np.int32)
    for i, m in enumerate(masks):
        owner[m["segmentation"]] = i
    segs, k = [], 0
    for i in range(len(masks)):
        vis = owner == i
        if vis.sum() >= max(12, min_area_frac * H * W):
            segs.append(_make_segment(k, vis, rgb)); k += 1
    _mark_background(segs, H, W)
    infer_z_order(segs)
    return segs


def merge_gradient_bands(segs: List[Segment], rgb: np.ndarray, step_de: float = 5.0, min_contact: int = 6) -> List[Segment]:
    """Palette clustering cuts a smooth gradient into colour BANDS (one shape -> several segments = fragmentation).
    A band boundary has no real colour step across it (adjacent pixels differ by ~1-2 dE); a true shape edge does (>>5 dE).
    Merge touching segments whose mean 1-pixel step across their shared boundary is below `step_de`."""
    if len(segs) < 2:
        return segs
    H, W = segs[0].mask.shape
    lab = rgb2lab(rgb.astype(np.float32) / 255.0)
    lm = -np.ones((H, W), np.int32)
    for i, sg in enumerate(segs):
        lm[sg.mask] = i
    parent = list(range(len(segs)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x

    sums: Dict[Tuple[int, int], List[float]] = {}
    for dy, dx in ((0, 1), (1, 0)):                       # right and down neighbours cover every adjacent pixel pair once
        a = lm[: H - dy, : W - dx]; b = lm[dy:, dx:]
        sel = (a != b) & (a >= 0) & (b >= 0)
        ys, xs = np.nonzero(sel)
        if len(ys) == 0:
            continue
        la, lb = a[ys, xs], b[ys, xs]
        dE = np.linalg.norm(lab[ys, xs] - lab[ys + dy, xs + dx], axis=1)
        for u, v, d in zip(la.tolist(), lb.tolist(), dE.tolist()):
            k = (u, v) if u < v else (v, u)
            e = sums.setdefault(k, [0.0, 0])
            e[0] += d; e[1] += 1
    for (u, v), (tot, n) in sums.items():
        if n >= min_contact and tot / n < step_de:
            parent[find(u)] = find(v)
    groups: Dict[int, np.ndarray] = {}
    for i, sg in enumerate(segs):
        r = find(i)
        groups[r] = groups[r] | sg.mask if r in groups else sg.mask.copy()
    return [_make_segment(k, m, rgb) for k, m in enumerate(groups.values())]


def absorb_slivers(segs: List[Segment], rgb: np.ndarray, min_px: int) -> List[Segment]:
    """Fragmentation fix: regions smaller than `min_px` (anti-alias debris, shading specks) are absorbed into the neighbour
    they share the longest boundary with. Smallest first. Costs a few pixels of detail, saves one element each."""
    if len(segs) < 2 or min_px <= 1:
        return segs
    H, W = segs[0].mask.shape
    masks = [s.mask.copy() for s in segs]
    alive = [True] * len(segs)
    lm = -np.ones((H, W), np.int32)
    for i, m in enumerate(masks):
        lm[m] = i
    for i in sorted(range(len(segs)), key=lambda k: masks[k].sum()):
        if not alive[i] or masks[i].sum() >= min_px or masks[i].sum() == 0:
            continue
        ring = cv2.dilate(masks[i].astype(np.uint8), np.ones((3, 3), np.uint8), iterations=1).astype(bool) & ~masks[i]
        ids, cnt = np.unique(lm[ring], return_counts=True)
        ok = [(c, j) for j, c in zip(ids.tolist(), cnt.tolist()) if j >= 0 and j != i and alive[j]]
        if not ok:
            continue
        _, j = max(ok)
        masks[j] |= masks[i]; lm[masks[i]] = j; alive[i] = False; masks[i] = np.zeros_like(masks[i])
    out = [m for m, a in zip(masks, alive) if a]
    return [_make_segment(k, m, rgb) for k, m in enumerate(out)]


def _mark_background(segs: List[Segment], H: int, W: int):
    border = np.zeros((H, W), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    best, best_touch = None, 0.0
    for s in segs:
        touch = (s.mask & border).sum() / border.sum()
        if touch > best_touch:
            best, best_touch = s, touch
    if best is not None and best_touch >= 0.4:
        best.is_background = True


def _solidity(m: np.ndarray) -> float:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return 1.0
    pts = np.concatenate(cs)
    ha = cv2.contourArea(cv2.convexHull(pts))
    return float(m.sum() / ha) if ha > 0 else 1.0


def _hull_mask(m: np.ndarray) -> np.ndarray:
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    h = np.zeros(m.shape, np.uint8)
    for c in cs:                                   # per component: a dent is local, never bridge separate blobs
        if len(c) >= 3:
            cv2.fillPoly(h, [cv2.convexHull(c)], 1)
    return h.astype(bool)


def infer_z_order(segs: List[Segment], w_sol: float = 1.0, w_area: float = 2.0,
                  sol_scale: float = 0.08, margin: float = 0.25, w_dent: float = 0.0) -> None:
    """Fills seg.z (0 = bottom) and seg.occluders (direct occluders) in place."""
    n = len(segs)
    H, W = segs[0].mask.shape
    lm = -np.ones((H, W), np.int32)
    for s in segs:
        lm[s.mask] = s.id
    idx = {s.id: s for s in segs}
    nb: Dict[int, set] = {}
    for s in segs:
        ring = cv2.dilate(s.mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool) & ~s.mask
        nb[s.id] = set(int(v) for v in np.unique(lm[ring]) if v >= 0)
    sol = {s.id: _solidity(s.mask) for s in segs}
    dent = {s.id: (_hull_mask(s.mask) & ~s.mask) for s in segs} if w_dent > 0 else {}
    over: Dict[int, set] = {s.id: set() for s in segs}      # over[a] = ids that a is ABOVE
    for a in segs:
        for b_id in nb[a.id]:
            b = idx[b_id]
            if a.id >= b.id:
                continue
            if a.is_background:   top, bot = b, a
            elif b.is_background: top, bot = a, b
            elif nb[a.id] == {b.id}:  top, bot = a, b        # a enclosed by b
            elif nb[b.id] == {a.id}:  top, bot = b, a
            else:
                # evidence that A is ABOVE B: convexity (occluded region has a bite) + area prior (artists draw big shapes first)
                e = (w_sol * float(np.clip((sol[a.id] - sol[b.id]) / sol_scale, -1, 1))
                     + w_area * float(np.clip(np.log(max(b.area, 1) / max(a.area, 1)) / np.log(4.0), -1, 1)))
                if w_dent > 0:
                    # BITE cue: the shape behind has a dent where the front shape sits (a trunk's top edge curves around the crown)
                    a_in_b = float((dent[b.id] & a.mask).sum()); b_in_a = float((dent[a.id] & b.mask).sum())
                    e += w_dent * (a_in_b - b_in_a) / (a_in_b + b_in_a + 4.0)
                if abs(e) < margin:
                    continue
                top, bot = (a, b) if e > 0 else (b, a)
            over[top.id].add(bot.id)
    # topological order, bottom first; ties / cycles -> larger area lower
    indeg = {s.id: 0 for s in segs}
    for t, bots in over.items():
        for b in bots:
            indeg[t] += 1                                      # t needs b drawn first
    ready = sorted([i for i in indeg if indeg[i] == 0], key=lambda i: -idx[i].area)
    z, placed = 0, set()
    while len(placed) < n:
        if not ready:                                          # cycle: break by area
            rest = sorted([i for i in indeg if i not in placed], key=lambda i: -idx[i].area)
            ready = [rest[0]]
        cur = ready.pop(0)
        if cur in placed:
            continue
        idx[cur].z = z; z += 1; placed.add(cur)
        for t, bots in over.items():
            if cur in bots and t not in placed:
                indeg[t] -= 1
                if indeg[t] <= 0 and t not in ready:
                    ready.append(t)
        ready.sort(key=lambda i: -idx[i].area)
    # INVARIANT: the background is emitted as a full-canvas rect, so it MUST be drawn first. (v2 bug: a background that touches no
    # shape was left unordered and could be painted OVER them -> large L1/SSIM loss on real files.)
    order = sorted(segs, key=lambda q: (not q.is_background, q.z))
    for k, q in enumerate(order):
        q.z = k
    for s in segs:
        s.occluders = [t for t, bots in over.items() if s.id in bots]
