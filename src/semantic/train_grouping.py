"""
Train the designer-grouping model on the <g> groups that real designers left in SVG-Stack files.

Training uses the tune split (plus optional extra files from mine_grouped_svgs.py); the test split is held out.
Shapes are the ground-truth elements of each file, so this measures grouping alone, not segmentation.
Writes src/semantic/grouping_weights.json and prints pairwise group F1 on tune (fit) and test (held out).

    python -m src.semantic.train_grouping --cache real200.pkl --svg-dir data/raw/real_occ_svgs
"""

import argparse
import json
import os
import sys

import numpy as np
from lxml import etree

from src.semantic.grouping import (
    FEATURES,
    WEIGHTS,
    fit_logistic,
    fit_mlp,
    pair_features,
    predict_groups,
    shape_desc,
    svg_groups,
)

NS = "{http://www.w3.org/2000/svg}"
DRAW = ("rect", "circle", "ellipse", "polygon", "path")


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _load_pickle(path):
    import pickle

    with open(path, "rb") as fh:
        return pickle.load(fh)


def gt_scene(svg_text, rgb, masks):
    """Build shape descriptors and designer group keys for a ground-truth SVG.

    Args:
        svg_text: the SVG source.
        rgb: its rendered image.
        masks: one boolean mask per drawable element, in document order.

    Returns:
        (descs, keys): one shape_desc per element and the svg_groups key of each element.
    """
    root = etree.fromstring(svg_text.encode("utf-8"))
    tags = [e.tag.replace(NS, "") for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
    kinds = ["visible_path" if t in ("path", "polygon") else t for t in tags]
    owner = -np.ones(rgb.shape[:2], int)
    for i, mask in enumerate(masks):
        owner[mask] = i
    descs = []
    for i, mask in enumerate(masks):
        vis = owner == i
        color = np.median(rgb[vis], 0) if vis.any() else np.array([255, 255, 255])
        descs.append(shape_desc(mask, vis, color, i, kinds[i]))
    return descs, svg_groups(svg_text)


def pairs(descs, keys):
    """Pair features and same-group labels for all pairs of shapes with at least 10 pixels."""
    X, y = [], []
    n = len(descs)
    for i in range(n):
        for j in range(i + 1, n):
            if descs[i]["full"].sum() < 10 or descs[j]["full"].sum() < 10:
                continue
            X.append(pair_features(descs[i], descs[j], n))
            y.append(float(keys[i] == keys[j]))
    return X, y


def f1_groups(descs, keys, model, t):
    """Pairwise (tp, fp, fn) of the predicted groups at threshold `t` against the designer group keys."""
    groups = predict_groups(descs, model, t)
    pred = list(range(-1, -len(descs) - 1, -1))  # ungrouped shapes get unique keys
    for g, members in enumerate(groups):
        for k in members:
            pred[k] = g
    tp = fp = fn = 0
    for i in range(len(descs)):
        for j in range(i + 1, len(descs)):
            same_gt, same_pred = keys[i] == keys[j], pred[i] == pred[j]
            tp += same_gt and same_pred
            fp += (not same_gt) and same_pred
            fn += same_gt and (not same_pred)
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--svg-dir", default="data/raw/real_occ_svgs")
    ap.add_argument("--model", default="mlp", choices=["mlp", "logistic"])
    ap.add_argument("--extra", default=None, help="pickle of (svg, rgb, masks) from mine_grouped_svgs.py")
    ap.add_argument(
        "--no-bench", action="store_true", help="train on --extra only (benchmark tune AND test stay out-of-sample)"
    )
    ap.add_argument(
        "--thresh",
        type=float,
        default=None,
        help="fixed clustering threshold (e.g. chosen by end-to-end CV on --extra)",
    )
    args = ap.parse_args()
    cache = _load_pickle(args.cache)
    items = {name: (rgb, masks) for name, rgb, masks in cache["items"]}
    data = {}
    for split in ("tune", "test"):
        data[split] = []
        for name in cache["split"][split]:
            txt = _read_text(os.path.join(args.svg_dir, name))
            descs, keys = gt_scene(txt, *items[name])
            if len(set(k for k in keys if k >= 0)) == 0 and not any(keys.count(k) > 1 for k in keys):
                continue  # file without designer groups: no supervision either way
            data[split].append((name, descs, keys))
    if args.extra:  # extra designer-grouped SVGs from rows NOT used by the benchmark
        extra = _load_pickle(args.extra)
        bench = set(_read_text(os.path.join(args.svg_dir, name)) for name in items)
        for svg_text, rgb, masks in extra:
            if svg_text in bench:
                continue
            descs, keys = gt_scene(svg_text, rgb, masks)
            # with --no-bench, ungrouped files are kept as real negatives (representative prior)
            if args.no_bench or any(keys.count(k) > 1 for k in keys):
                data["tune"].append(("extra", descs, keys))
    if args.no_bench:
        data["tune"] = [t for t in data["tune"] if t[0] == "extra"]
    X, y = [], []
    for _, descs, keys in data["tune"]:
        file_X, file_y = pairs(descs, keys)
        X += file_X
        y += file_y
    X, y = np.array(X), np.array(y)
    w = fit_logistic(X, y)
    print(f"train pairs {len(y)}  positive {y.mean():.3f}  files tune={len(data['tune'])} test={len(data['test'])}")
    print("weights:", {f: round(v, 2) for f, v in zip(FEATURES, w)})
    model = {"w": w.tolist(), "features": FEATURES}
    if args.model == "mlp":
        model = fit_mlp(X, y)
        model["features"] = FEATURES

    # choose the clustering threshold by F1 on the tune split
    best = None
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        tp = fp = fn = 0
        for _, descs, keys in data["tune"]:
            d_tp, d_fp, d_fn = f1_groups(descs, keys, model, t)
            tp += d_tp
            fp += d_fp
            fn += d_fn
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        print(f"  tune thresh={t}: P={tp / max(tp + fp, 1):.3f} R={tp / max(tp + fn, 1):.3f} F1={f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, t)
    model["thresh"] = best[1] if args.thresh is None else args.thresh

    tp = fp = fn = 0
    for _, descs, keys in data["test"]:
        d_tp, d_fp, d_fn = f1_groups(descs, keys, model, best[1])
        tp += d_tp
        fp += d_fp
        fn += d_fn
    precision = f"{tp / max(tp + fp, 1):.3f}"
    recall = f"{tp / max(tp + fn, 1):.3f}"
    f1 = f"{2 * tp / max(2 * tp + fp + fn, 1):.3f}"
    print(f"HELD-OUT test (GT shapes, thresh={best[1]}): P={precision} R={recall} F1={f1}")

    # simple reference rules on the same held-out pairs (indices into FEATURES)
    for name, rule in (
        ("touching", lambda f: f[1] > 0 and f[3] == 0),
        ("drawn consecutively", lambda f: f[6] > 0 and f[3] == 0),
        ("look-alike (same kind & size)", lambda f: f[9] > 0 and f[5] > 0.7),
    ):
        tp = fp = fn = 0
        for _, descs, keys in data["test"]:
            n = len(descs)
            for i in range(n):
                for j in range(i + 1, n):
                    same_gt = keys[i] == keys[j]
                    same_pred = bool(rule(pair_features(descs[i], descs[j], n)))
                    tp += same_gt and same_pred
                    fp += (not same_gt) and same_pred
                    fn += same_gt and (not same_pred)
        print(f"  rule '{name}' (pairwise, no clustering): F1={2 * tp / max(2 * tp + fp + fn, 1):.3f}")
    with open(WEIGHTS, "w") as fh:
        json.dump(model, fh, indent=1)
    print("saved", WEIGHTS)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
