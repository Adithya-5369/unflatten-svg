"""
Designer-likeness of the emitted shapes (same idea as ShapeAR's shape-quality table: convexity, symmetry), plus
editability counts.  Per element (rendered alone, area >= 30 px):
    convexity  = area / convex-hull area                         (ShapeAR C_conv)
    symmetry   = best IoU of the mask with its mirror about its principal axes through the centroid   (ShapeAR S_sym)
    primitive  = element is <circle|ellipse|rect|polygon> or a path made only of straight segments
    points     = coordinate numbers per element
The designer GT SVG of each scene is scored the same way as the reference row.
    python -m src.evaluation.shape_quality --cache <real200.pkl> --svg-dir data/raw/real_occ_svgs --variants vtracer,ours_pro,ours_pro:shape_synth=1
"""
from __future__ import annotations
import argparse, json, os, pickle, re, sys, warnings
from multiprocessing import Pool
import numpy as np
import cv2

NS = "{http://www.w3.org/2000/svg}"


def _sym(m):
    ys, xs = np.nonzero(m)
    if len(xs) < 10:
        return np.nan
    P = np.c_[xs, ys].astype(np.float64)
    c = P.mean(0)
    _, vecs = np.linalg.eigh(np.cov((P - c).T))
    best = 0.0
    H, W = m.shape
    for v in vecs.T:                                          # mirror across the line through c with direction v
        n = np.array([-v[1], v[0]])
        d = (P - c) @ n
        Q = np.round(P - 2 * d[:, None] * n).astype(int)
        ok = (Q[:, 0] >= 0) & (Q[:, 0] < W) & (Q[:, 1] >= 0) & (Q[:, 1] < H)
        R = np.zeros_like(m)
        R[Q[ok, 1], Q[ok, 0]] = True
        R = cv2.morphologyEx(R.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
        best = max(best, (R & m).sum() / max((R | m).sum(), 1))
    return best


def _conv(m):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return np.nan
    hull = cv2.convexHull(np.concatenate(cs))
    ha = cv2.contourArea(hull)
    return float(m.sum() / ha) if ha > 0 else np.nan


def _is_primitive(e):
    tag = e.tag.replace(NS, "")
    if tag in ("circle", "ellipse", "rect", "polygon"):
        return True
    if tag == "path":
        d = e.get("d") or ""
        return not re.search(r"[CcQqSsTtAa]", d)
    return False


def score_svg(svg):
    from lxml import etree
    from src.evaluation.layer_benchmark import element_masks
    root = etree.fromstring(svg.encode("utf-8"))
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in ("rect", "circle", "ellipse", "polygon", "path") and not len(e)]
    masks = element_masks(svg)
    conv, sym, prim, pts = [], [], [], []
    for e, m in zip(leaves, masks):
        if m.sum() < 30 or m.mean() > 0.97:                   # skip specks and the full-canvas background
            continue
        conv.append(_conv(m)); sym.append(_sym(m)); prim.append(_is_primitive(e))
        n = 0
        for k in ("d", "points", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry"):
            v = e.get(k)
            if v:
                n += len(re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:e[-+]?[0-9]+)?", v))
        pts.append(n)
    if not conv:
        return None
    return {"n": len(conv), "convexity": float(np.nanmean(conv)), "symmetry": float(np.nanmean(sym)),
            "primitive_share": float(np.mean(prim)), "points_per_shape": float(np.mean(pts))}


def _one(args):
    name, rgb, gt_svg, variants = args
    from src.evaluation.dev_bench import make_generator, _external_svg, normalize_svg
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["designer_gt"] = score_svg(normalize_svg(gt_svg))
        except Exception as e:
            out["designer_gt"] = None
        for v in variants:
            try:
                ext = _external_svg(v, name, rgb)
                svg = normalize_svg(ext) if ext is not None else make_generator(v).generate(rgb)["svg"]
                out[v] = score_svg(svg)
            except Exception as e:
                out[v] = None
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache"); ap.add_argument("--svg-dir"); ap.add_argument("--variants", default="vtracer,ours_pro")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--workers", type=int, default=10); ap.add_argument("--out")
    a = ap.parse_args()
    d = pickle.load(open(a.cache, "rb"))
    items = d["items"][: a.limit or None]
    variants = a.variants.split(",")
    jobs = [(n, rgb, open(os.path.join(a.svg_dir, n), encoding="utf-8", errors="replace").read(), variants) for n, rgb, _ in items]
    with Pool(a.workers) as p:
        res = dict(p.imap_unordered(_one, jobs))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    keys = ["convexity", "symmetry", "primitive_share", "points_per_shape"]
    print(f"{'variant':28s} files  shapes/img  " + "  ".join(f"{k:>16s}" for k in keys))
    for v in ["designer_gt"] + variants:
        rows = [r[v] for r in res.values() if r.get(v)]
        if not rows:
            continue
        # shape-weighted means
        w = np.array([r["n"] for r in rows], float)
        vals = []
        for k in keys:                                        # skip files whose metric is undefined (nan)
            x = np.array([r[k] for r in rows], float); ok = np.isfinite(x)
            vals.append(np.average(x[ok], weights=w[ok]) if ok.any() else np.nan)
        print(f"{v:28s} {len(rows):5d}  {w.mean():10.1f}  " + "  ".join(f"{x:16.3f}" for x in vals))


if __name__ == "__main__":
    main()
