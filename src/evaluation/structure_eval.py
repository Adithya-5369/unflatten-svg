"""Score the layer structure alone: which shapes, how whole, in which order, before any outline is fitted.

About 20 times faster than dev_bench, for work on the region and completion steps. The predicted layers are the "full"
masks of ``DesignerPro._build`` in drawing order, plus the canvas; they are matched to the authored shapes exactly as
in ``layer_benchmark.evaluate``.

    python -m src.evaluation.structure_eval --cache <x.pkl> --variants "ours_pro:sets=0;ours_pro"
"""

from __future__ import annotations

import argparse
import pickle
import time
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

KEYS = ("iou_hidden", "iou_all", "rec90", "z_acc", "shapes")


def score(layers, masks):
    """Hidden IoU, IoU over all recoverable shapes, share at IoU >= 0.9, order accuracy and layer count."""
    from scipy.optimize import linear_sum_assignment

    from src.evaluation.layer_benchmark import gt_info

    full, vf = gt_info(("masks", masks))
    vf = np.array(vf)
    F = np.array(full).reshape(len(full), -1).astype(np.float32)
    P = np.array(layers).reshape(len(layers), -1).astype(np.float32)
    inter = F @ P.T
    iou = inter / np.maximum(F.sum(1)[:, None] + P.sum(1)[None] - inter, 1)
    rec = np.flatnonzero(vf >= 0.25)
    if not len(rec):
        return dict.fromkeys(KEYS, np.nan)
    r, c = linear_sum_assignment(-iou[rec])
    best, match = np.zeros(len(full)), {}
    for a, b in zip(rec[r], c):
        best[a], match[a] = iou[a, b], b
    hid = rec[vf[rec] < 0.9]
    good = n = 0
    for x, a in enumerate(rec):
        for b in rec[x + 1 :]:
            if (full[a] & full[b]).sum() > 20 and best[a] > 0.5 and best[b] > 0.5:
                n += 1
                good += match[b] > match[a]
    return {
        "iou_hidden": best[hid].mean() if len(hid) else np.nan,
        "iou_all": best[rec].mean(),
        "rec90": (best[rec] >= 0.9).mean(),
        "z_acc": good / n if n else np.nan,
        "shapes": len(layers),
    }


def _one(job):
    name, rgb, masks, variants = job
    import cv2

    cv2.setNumThreads(1)
    from src.evaluation.dev_bench import make_generator

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for v in variants:
            t0 = time.time()
            regs = make_generator(v)._build(rgb)[0]
            sec = time.time() - t0
            layers = [np.ones(rgb.shape[:2], bool)] + [q["full"] for q in regs]
            out[v] = {**score(layers, masks), "sec": sec}
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--variants", required=True, help="separated by ';', the first one is the baseline")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    with open(a.cache, "rb") as fh:
        items = pickle.load(fh)["items"]
    items = items[: a.limit] if a.limit else items
    variants = a.variants.split(";")
    with ProcessPoolExecutor(a.workers) as pool:
        res = dict(pool.map(_one, [(*it[:3], variants) for it in items], chunksize=2))
    base = {k: np.array([r[variants[0]][k] for r in res.values()], float) for k in KEYS}
    for v in variants:
        cols = []
        for k in KEYS:
            x = np.array([r[v][k] for r in res.values()], float)
            d = x - base[k]
            cols.append(f"{k} {np.nanmean(x):.3f} ({np.nanmean(d):+.3f}, {(d > 1e-3).sum()}W {(d < -1e-3).sum()}L)")
        print(f"{v}\n    " + "  ".join(cols) + f"  {np.mean([r[v]['sec'] for r in res.values()]):.2f}s")


if __name__ == "__main__":
    main()
