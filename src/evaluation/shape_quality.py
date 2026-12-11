"""Designer-likeness of the emitted shapes, plus editability counts.

Follows the idea of ShapeAR's shape-quality table (convexity, symmetry). Each element is rendered alone and
scored if its mask has at least 30 pixels and does not fill the canvas:

    convexity  = area / convex-hull area                                          (ShapeAR C_conv)
    symmetry   = best IoU of the mask with its mirror image about one of its principal axes through the
                 centroid                                                         (ShapeAR S_sym)
    primitive  = the element is a <circle|ellipse|rect|polygon>, or a path made only of straight segments
    points     = coordinate numbers per element

The designer's ground-truth SVG of each scene is scored the same way, as the reference row.

    python -m src.evaluation.shape_quality --cache <real200.pkl> --svg-dir data/raw/real_occ_svgs
        --variants vtracer,ours_pro,ours_pro:shape_synth=1
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import warnings
from multiprocessing import Pool

import cv2
import numpy as np

NS = "{http://www.w3.org/2000/svg}"


def _symmetry(mask):
    """Best IoU between the mask and its reflection across either principal axis (NaN for tiny masks)."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 10:
        return np.nan
    points = np.c_[xs, ys].astype(np.float64)
    centroid = points.mean(0)
    _, axes = np.linalg.eigh(np.cov((points - centroid).T))
    best = 0.0
    H, W = mask.shape
    for axis in axes.T:  # mirror across the line through the centroid with this direction
        normal = np.array([-axis[1], axis[0]])
        dist = (points - centroid) @ normal
        mirrored = np.round(points - 2 * dist[:, None] * normal).astype(int)
        inside = (mirrored[:, 0] >= 0) & (mirrored[:, 0] < W) & (mirrored[:, 1] >= 0) & (mirrored[:, 1] < H)
        reflection = np.zeros_like(mask)
        reflection[mirrored[inside, 1], mirrored[inside, 0]] = True
        # Close the pinholes left by rounding the mirrored pixel positions.
        reflection = cv2.morphologyEx(reflection.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(
            bool
        )
        best = max(best, (reflection & mask).sum() / max((reflection | mask).sum(), 1))
    return best


def _convexity(mask):
    """Mask area divided by the area of the convex hull of all its outer contours (NaN if empty)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.nan
    hull = cv2.convexHull(np.concatenate(contours))
    hull_area = cv2.contourArea(hull)
    return float(mask.sum() / hull_area) if hull_area > 0 else np.nan


def _is_primitive(e):
    """True for circle, ellipse, rect and polygon elements and for paths without curve or arc commands."""
    tag = e.tag.replace(NS, "")
    if tag in ("circle", "ellipse", "rect", "polygon"):
        return True
    if tag == "path":
        d = e.get("d") or ""
        return not re.search(r"[CcQqSsTtAa]", d)
    return False


def score_svg(svg) -> dict | None:
    """Average shape-quality scores over the scored elements of an SVG, or None if no element qualifies."""
    from lxml import etree

    from src.evaluation.layer_benchmark import element_masks

    root = etree.fromstring(svg.encode("utf-8"))
    leaves = [
        e
        for e in root.iter()
        if isinstance(e.tag, str)
        and e.tag.replace(NS, "") in ("rect", "circle", "ellipse", "polygon", "path")
        and not len(e)
    ]
    masks = element_masks(svg)
    convexity, symmetry, primitive, points = [], [], [], []
    for e, mask in zip(leaves, masks):
        if mask.sum() < 30 or mask.mean() > 0.97:  # skip specks and the full-canvas background
            continue
        convexity.append(_convexity(mask))
        symmetry.append(_symmetry(mask))
        primitive.append(_is_primitive(e))
        n_numbers = 0
        for attr in ("d", "points", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry"):
            value = e.get(attr)
            if value:
                n_numbers += len(re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:e[-+]?[0-9]+)?", value))
        points.append(n_numbers)
    if not convexity:
        return None
    return {
        "n": len(convexity),
        "convexity": float(np.nanmean(convexity)),
        "symmetry": float(np.nanmean(symmetry)),
        "primitive_share": float(np.mean(primitive)),
        "points_per_shape": float(np.mean(points)),
    }


def _one(args):
    """Score the designer's SVG and every variant on one scene. Runs in a worker process."""
    name, rgb, gt_svg, variants = args
    from src.evaluation.dev_bench import _external_svg, make_generator, normalize_svg

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            out["designer_gt"] = score_svg(normalize_svg(gt_svg))
        except Exception:
            out["designer_gt"] = None
        for variant in variants:
            try:
                external = _external_svg(variant, name, rgb)
                svg = normalize_svg(external) if external is not None else make_generator(variant).generate(rgb)["svg"]
                out[variant] = score_svg(svg)
            except Exception:
                out[variant] = None
    return name, out


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--svg-dir")
    ap.add_argument("--variants", default="vtracer,ours_pro")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out")
    args = ap.parse_args()
    with open(args.cache, "rb") as fh:
        cache = pickle.load(fh)
    items = cache["items"][: args.limit or None]
    variants = args.variants.split(",")
    jobs = [(n, rgb, _read_text(os.path.join(args.svg_dir, n)), variants) for n, rgb, _ in items]
    with Pool(args.workers) as pool:
        res = dict(pool.imap_unordered(_one, jobs))
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=1)
    keys = ["convexity", "symmetry", "primitive_share", "points_per_shape"]
    print(f"{'variant':28s} files  shapes/img  " + "  ".join(f"{k:>16s}" for k in keys))
    for variant in ["designer_gt"] + variants:
        rows = [r[variant] for r in res.values() if r.get(variant)]
        if not rows:
            continue
        # Means are weighted by the number of scored shapes in each file.
        weights = np.array([r["n"] for r in rows], float)
        means = []
        for k in keys:  # skip files whose metric is undefined (NaN)
            x = np.array([r[k] for r in rows], float)
            finite = np.isfinite(x)
            means.append(np.average(x[finite], weights=weights[finite]) if finite.any() else np.nan)
        print(f"{variant:28s} {len(rows):5d}  {weights.mean():10.1f}  " + "  ".join(f"{x:16.3f}" for x in means))


if __name__ == "__main__":
    main()
