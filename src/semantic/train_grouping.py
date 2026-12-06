"""
Train the designer-grouping model on the <g> groups real designers left in SVG-Stack files (TUNE split only).
    python -m src.semantic.train_grouping --cache real200.pkl --svg-dir data/raw/real_occ_svgs
Writes src/semantic/grouping_weights.json and prints pairwise group F1 on tune (fit) and test (held out, GT shapes).
"""
import argparse, json, os, sys
import numpy as np
from lxml import etree
from src.semantic.grouping import FEATURES, WEIGHTS, fit_logistic, fit_mlp, pair_features, predict_groups, shape_desc, svg_groups

NS = "{http://www.w3.org/2000/svg}"
DRAW = ("rect", "circle", "ellipse", "polygon", "path")


def gt_scene(svg_text, rgb, masks):
    root = etree.fromstring(svg_text.encode("utf-8"))
    tags = [e.tag.replace(NS, "") for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
    kinds = ["visible_path" if t in ("path", "polygon") else t for t in tags]
    owner = -np.ones(rgb.shape[:2], int)
    for i, m in enumerate(masks):
        owner[m] = i
    descs = []
    for i, m in enumerate(masks):
        vis = owner == i
        col = np.median(rgb[vis], 0) if vis.any() else np.array([255, 255, 255])
        descs.append(shape_desc(m, vis, col, i, kinds[i]))
    return descs, svg_groups(svg_text)


def pairs(descs, keys):
    X, y = [], []
    n = len(descs)
    for i in range(n):
        for j in range(i + 1, n):
            if descs[i]["full"].sum() < 10 or descs[j]["full"].sum() < 10:
                continue
            X.append(pair_features(descs[i], descs[j], n)); y.append(float(keys[i] == keys[j]))
    return X, y


def f1_groups(descs, keys, model, t):
    groups = predict_groups(descs, model, t)
    pred = list(range(-1, -len(descs) - 1, -1))
    for g, mem in enumerate(groups):
        for m in mem:
            pred[m] = g
    tp = fp = fn = 0
    for i in range(len(descs)):
        for j in range(i + 1, len(descs)):
            G, P = keys[i] == keys[j], pred[i] == pred[j]
            tp += G and P; fp += (not G) and P; fn += G and (not P)
    return tp, fp, fn


def main():
    import pickle
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--svg-dir", default="data/raw/real_occ_svgs")
    ap.add_argument("--model", default="mlp", choices=["mlp", "logistic"])
    ap.add_argument("--extra", default=None, help="pickle of (svg, rgb, masks) from mine_grouped_svgs.py")
    ap.add_argument("--no-bench", action="store_true", help="train on --extra only (benchmark tune AND test stay out-of-sample)")
    ap.add_argument("--thresh", type=float, default=None, help="fixed clustering threshold (e.g. chosen by end-to-end CV on --extra)")
    a = ap.parse_args()
    D = pickle.load(open(a.cache, "rb"))
    items = {n: (r, m) for n, r, m in D["items"]}
    data = {}
    for split in ("tune", "test"):
        data[split] = []
        for n in D["split"][split]:
            txt = open(os.path.join(a.svg_dir, n), encoding="utf-8", errors="replace").read()
            descs, keys = gt_scene(txt, *items[n])
            if len(set(k for k in keys if k >= 0)) == 0 and not any(keys.count(k) > 1 for k in keys):
                continue                                         # file without designer groups: no supervision either way
            data[split].append((n, descs, keys))
    if a.extra:                                                  # extra designer-grouped SVGs from rows NOT used by the benchmark
        ex = pickle.load(open(a.extra, "rb"))
        bench = set(open(os.path.join(a.svg_dir, n), encoding="utf-8", errors="replace").read() for n in items)
        for svg_text, rgb, masks in ex:
            if svg_text in bench:
                continue
            descs, keys = gt_scene(svg_text, rgb, masks)
            if a.no_bench or any(keys.count(k) > 1 for k in keys):   # ungrouped files are real negatives (representative prior)
                data["tune"].append(("extra", descs, keys))
    if a.no_bench:
        data["tune"] = [t for t in data["tune"] if t[0] == "extra"]
    X, y = [], []
    for _, d, k in data["tune"]:
        a_, b_ = pairs(d, k); X += a_; y += b_
    X, y = np.array(X), np.array(y)
    w = fit_logistic(X, y)
    print(f"train pairs {len(y)}  positive {y.mean():.3f}  files tune={len(data['tune'])} test={len(data['test'])}")
    print("weights:", {f: round(v, 2) for f, v in zip(FEATURES, w)})
    model = {"w": w.tolist(), "features": FEATURES}
    if a.model == "mlp":
        model = fit_mlp(X, y); model["features"] = FEATURES
    best = None
    for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        tp = fp = fn = 0
        for _, d, k in data["tune"]:
            a_, b_, c_ = f1_groups(d, k, model, t); tp += a_; fp += b_; fn += c_
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        print(f"  tune thresh={t}: P={tp / max(tp + fp, 1):.3f} R={tp / max(tp + fn, 1):.3f} F1={f1:.3f}")
        if best is None or f1 > best[0]:
            best = (f1, t)
    model["thresh"] = best[1] if a.thresh is None else a.thresh
    tp = fp = fn = 0
    for _, d, k in data["test"]:
        a_, b_, c_ = f1_groups(d, k, model, best[1]); tp += a_; fp += b_; fn += c_
    print(f"HELD-OUT test (GT shapes, thresh={best[1]}): P={tp / max(tp + fp, 1):.3f} R={tp / max(tp + fn, 1):.3f} F1={2 * tp / max(2 * tp + fp + fn, 1):.3f}")
    # simple reference rules on the same held-out pairs
    for name, rule in (("touching", lambda f: f[1] > 0 and f[3] == 0), ("drawn consecutively", lambda f: f[6] > 0 and f[3] == 0),
                       ("look-alike (same kind & size)", lambda f: f[9] > 0 and f[5] > 0.7)):
        tp = fp = fn = 0
        for _, d, k in data["test"]:
            n = len(d)
            for i in range(n):
                for j in range(i + 1, n):
                    G = k[i] == k[j]; P = bool(rule(pair_features(d[i], d[j], n)))
                    tp += G and P; fp += (not G) and P; fn += G and (not P)
        print(f"  rule '{name}' (pairwise, no clustering): F1={2 * tp / max(2 * tp + fp + fn, 1):.3f}")
    json.dump(model, open(WEIGHTS, "w"), indent=1)
    print("saved", WEIGHTS)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
