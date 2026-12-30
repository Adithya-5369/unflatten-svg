"""Where does a method lose shape IoU? Assign every missed ground-truth shape to one cause.

For each recoverable ground-truth shape (at least 25 % visible) the best one-to-one matched element is looked up.
A shape matched at IoU >= 0.9 is "ok". Otherwise the cause is, in this order:

  merged   the output element owning most of the shape's visible pixels also owns many visible pixels of other
           ground-truth shapes (touching parts of the same colour, or a shape over a copy of its own colour)
  split    the visible part is spread over several output elements
  over     the right element exists, but its full shape covers too much (a filled hole, a wrong completion)
  under    the right element exists, but its full shape misses part of the hidden area
  taken    the right element exists and fits, but the one-to-one matching gave it to another shape

    python -m src.evaluation.error_analysis --cache <x.pkl> --out <dir> [--variant ours_pro] [--limit N]

Generated SVGs are kept in <dir>/<variant>/ so later runs only re-score.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

CAUSES = ("ok", "merged", "split", "over", "under", "taken")


def causes(svg, masks):
    """List of (cause, iou, visible fraction, oracle iou) for the recoverable ground-truth shapes of one file.

    The oracle IoU is what the shape would score if the element owning its visible pixels were completed perfectly:
    1 when that element belongs to this shape alone, else the matched IoU (it cannot be fixed by completion).
    """
    from scipy.optimize import linear_sum_assignment

    from src.evaluation.layer_benchmark import element_masks, gt_info

    full, vf = gt_info(("masks", masks))
    pred = element_masks(svg)
    if not pred:
        return [("split", 0.0, v, 0.0) for v in vf if v >= 0.25]
    F = np.array(full).reshape(len(full), -1)
    P = np.array(pred).reshape(len(pred), -1)
    inter = F.astype(np.float32) @ P.astype(np.float32).T
    iou = inter / np.maximum(F.sum(1)[:, None] + P.sum(1)[None] - inter, 1)
    own_g = -np.ones(F.shape[1], int)
    own_p = -np.ones(F.shape[1], int)
    for i, m in enumerate(F):
        own_g[m] = i
    for j, m in enumerate(P):
        own_p[m] = j
    rec = [i for i in range(len(full)) if vf[i] >= 0.25]
    r, c = linear_sum_assignment(-iou[rec])
    match = {rec[a]: int(b) for a, b in zip(r, c)}
    out = []
    for i in rec:
        best = float(iou[i, match[i]]) if i in match else 0.0
        vis = own_g == i
        owners = np.bincount(own_p[vis] + 1, minlength=len(pred) + 1)
        j = int(owners[1:].argmax())
        cover = owners[j + 1] / max(vis.sum(), 1)
        seen_j = own_p == j
        purity = owners[j + 1] / max(seen_j.sum(), 1)
        if best >= 0.9:
            cause = "ok"
        elif purity < 0.8:
            cause = "merged"
        elif cover < 0.8:
            cause = "split"
        elif iou[i, j] >= 0.9:
            cause = "taken"
        else:
            extra = (P[j] & ~F[i]).sum()
            miss = (F[i] & ~P[j]).sum()
            cause = "over" if extra >= miss else "under"
        out.append((cause, best, float(vf[i]), 1.0 if cause in ("ok", "over", "under", "taken") else best))
    return out


def _one(job):
    name, rgb, masks, variant, folder = job
    from src.evaluation.dev_bench import _external_svg, make_generator, normalize_svg

    path = os.path.join(folder, name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as fh:
                svg = fh.read()
        else:
            ext = _external_svg(variant, name, rgb)
            svg = normalize_svg(ext) if ext is not None else make_generator(variant).generate(rgb)["svg"]
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(svg)
        return name, causes(svg, masks)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="ours_pro")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    with open(a.cache, "rb") as fh:
        items = pickle.load(fh)["items"]
    if a.limit:
        items = items[: a.limit]
    folder = os.path.join(a.out, re.sub(r"[^\w=.-]+", "_", a.variant))
    os.makedirs(folder, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool:
        res = dict(pool.map(_one, [(n, rgb, m, a.variant, folder) for n, rgb, m in items], chunksize=1))
    rows = [r for v in res.values() for r in v]
    for label, keep in (("all recoverable", lambda v: True), ("partly hidden", lambda v: v < 0.9)):
        sel = [r for r in rows if keep(r[2])]
        lost = sum(1 - r[1] for r in sel)
        print(f"\n{a.variant}: {label}, {len(sel)} shapes, mean IoU {1 - lost / len(sel):.3f}")
        by = defaultdict(list)
        for r in sel:
            by[r[0]].append(1 - r[1])
        for cause in CAUSES:
            v = by.get(cause, [])
            print(f"  {cause:7s} {len(v) / len(sel):6.1%} of shapes  {sum(v) / max(lost, 1e-9):6.1%} of the lost IoU")
        print(f"  oracle: perfect completion of the found shapes gives {np.mean([r[3] for r in sel]):.3f}")
    with open(folder + "_causes.json", "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()
