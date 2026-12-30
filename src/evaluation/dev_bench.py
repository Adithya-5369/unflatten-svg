"""Fast development benchmark on cached ground-truth scenes from real SVG-Stack files.

Each scene is an SVG whose drawable elements are the ground-truth layers (see ``real_benchmark.gt_layers``).
The cache holds the rendered scenes and a fixed tune / test split: the scenes are shuffled with seed 0 and the
first half is "tune", the rest "test". Variants run in parallel; each is scored with ``layer_benchmark.evaluate``
plus size counts and designer-group agreement, and compared to a baseline with paired statistics.

    python -m src.evaluation.dev_bench --cache <real200.pkl> --split tune --variants trace_bgrect,ours_full,ours_prog

Build the cache once with:

    python -m src.evaluation.dev_bench --build-cache <real200.pkl> --svg-dir data/raw/real_occ_svgs

This is for iterating on the method. Final numbers come from real_benchmark.py (all files, all variants).

Variant names: ``trace_bgrect`` / ``visible_trace`` (baselines), ``vtracer``, ``openvec[:<colours>]``,
``file:<dir>`` (pre-generated SVGs) and the ``ours_*`` generators built by ``make_generator``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

METRICS = [
    "recon_ssim",
    "recon_l1",
    "full_iou_all",
    "full_iou_occluded",
    "full_iou_occluded_rm",
    "recovered_at_0_9",
    "fragmentation",
    "z_acc",
    "n_coords",
]

# DesignerPro options given as numbers in an "ours_pro:key=value,..." variant; every other option is a 0/1 flag.
_DESIGNER_PRO_FLOAT_KEYS = (
    "detail_de",
    "tol",
    "grad_rms",
    "simplify_de",
    "simplify_budget",
    "detail_gain",
    "guard_de",
    "palette_tail",
    "sets_conf",
    "sets_prior",
    "canvas_rule",
    "see_through",
)


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def build_cache(path, svg_dir):
    """Ground-truth every SVG in ``svg_dir`` and pickle the scenes plus a seeded 50/50 tune / test split."""
    from src.evaluation.real_benchmark import gt_layers

    items = []
    for f in sorted(glob.glob(os.path.join(svg_dir, "*.svg"))):
        try:
            gt = gt_layers(_read_text(f))
        except Exception:
            gt = None
        if gt:
            items.append((os.path.basename(f), gt[0], gt[1]))
    rng = np.random.default_rng(0)
    order = rng.permutation(len(items))
    half = len(items) // 2
    split = {"tune": [items[i][0] for i in order[:half]], "test": [items[i][0] for i in order[half:]]}
    with open(path, "wb") as fh:
        pickle.dump({"items": items, "split": split}, fh)
    print(f"cached {len(items)} scenes -> {path}")


_NAMER = None


def _parse_options(name):
    """Split the "key=value,key=value" part after the first ':' of a variant name into (key, value) pairs."""
    if ":" not in name:
        return []
    return [kv.split("=") for kv in name.split(":", 1)[1].split(",")]


def make_generator(name):
    """Build the generator for an ``ours_*`` variant name.

    Options follow a colon, e.g. ``ours_prog:use_designer=0``. ``ours_prog`` also accepts
    ``name_objects=1``, which attaches a CLIP object namer (loaded once per worker process, on CPU).
    """
    import functools

    from src.semantic import SemanticLayeredGenerator, classical_segments
    from src.semantic.progressive import ProgressiveLayeredGenerator

    seg = functools.partial(classical_segments)
    if name == "ours_full":
        return SemanticLayeredGenerator(segmenter=seg)
    if name == "ours_progressive_v1":
        return SemanticLayeredGenerator(segmenter=seg, progressive=True)
    if name == "ours_pro" or name.startswith("ours_pro:"):
        from src.semantic.designer_pro import DesignerPro

        kw = {}
        for key, value in _parse_options(name):
            kw[key] = float(value) if key in _DESIGNER_PRO_FLOAT_KEYS else (value == "1")
        return DesignerPro(**kw)
    if name.startswith("ours_layered"):
        from src.semantic.layered import ProgressiveDesignerLayering

        return ProgressiveDesignerLayering()
    if name.startswith("ours_flat"):
        from src.semantic.flat import FlatSemanticLayering

        kw = {}
        for key, value in _parse_options(name):
            kw[key] = (value == "1") if key == "complete" else float(value)
        return FlatSemanticLayering(**kw)
    if name.startswith("ours_designer"):
        from src.semantic.designer import DesignerLayering

        return DesignerLayering()
    if name.startswith("ours_prog"):
        kw = {}
        for key, value in _parse_options(name):
            kw[key] = (value == "1") if value in ("0", "1") and key.startswith("use_") else float(value)
        if kw.pop("name_objects", 0):
            global _NAMER
            if _NAMER is None:
                from src.semantic.grouping import ClipNamer

                _NAMER = ClipNamer(device="cpu")
            kw["namer"] = _NAMER
        return ProgressiveLayeredGenerator(**kw)
    raise ValueError(name)


def normalize_svg(svg: str, S: int = 256) -> str:
    """Put any external SVG (VTracer, StarVector, ...) on the benchmark canvas.

    The result has ``viewBox="0 0 S S"`` with the original content scaled into it. Unparseable or empty output
    becomes an empty SVG, so it is scored as a failed render instead of being skipped.
    """
    import re

    from lxml import etree

    empty = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}"></svg>'
    try:
        root = etree.fromstring(
            re.sub(r"^<\?xml[^>]*>", "", svg.strip()).encode("utf-8"),
            etree.XMLParser(recover=True, remove_comments=True),
        )
    except Exception:
        return empty
    if root is None:
        return empty
    view_box = root.get("viewBox")

    def first_number(value):
        if value and re.findall(r"[-+]?[0-9]*\.?[0-9]+", value):
            return float(re.findall(r"[-+]?[0-9]*\.?[0-9]+", value)[0])
        return None

    if view_box:
        x0, y0, w, h = [float(t) for t in re.split(r"[ ,]+", view_box.strip())[:4]]
    else:
        x0, y0, w, h = 0.0, 0.0, first_number(root.get("width")) or S, first_number(root.get("height")) or S
    inner = "".join(etree.tostring(c, encoding="unicode") for c in root)
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
        f'viewBox="0 0 {S} {S}" width="{S}" height="{S}">'
        f'<g transform="scale({S / max(w, 1e-6)} {S / max(h, 1e-6)}) translate({-x0} {-y0})">{inner}</g></svg>'
    )


def compactness(svg: str) -> dict:
    """Designer-facing size of an SVG: drawable elements, coordinate numbers and bytes."""
    import re

    from lxml import etree

    NS = "{http://www.w3.org/2000/svg}"
    root = etree.fromstring(svg.encode("utf-8"))
    leaves = [
        e
        for e in root.iter()
        if isinstance(e.tag, str) and e.tag.replace(NS, "") in ("rect", "circle", "ellipse", "polygon", "path")
    ]
    n_numbers = 0
    for e in leaves:
        for attr in ("d", "points", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry"):
            value = e.get(attr)
            if value:
                n_numbers += len(re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:e[-+]?[0-9]+)?", value))
    return {"n_elements_out": len(leaves), "n_coords": n_numbers, "bytes": len(svg.encode("utf-8"))}


def group_counts(svg_pred: str, gt_svg: str, masks):
    """Pairwise designer-group agreement between a predicted SVG and the ground-truth SVG.

    Ground-truth shapes are matched one-to-one to predicted elements (Hungarian matching on IoU, kept when
    IoU > 0.5). Returns (tp, fp, fn) over pairs of matched shapes; (0, 0, 0) if nothing can be compared.
    """
    from scipy.optimize import linear_sum_assignment

    from src.evaluation.layer_benchmark import element_masks
    from src.semantic.grouping import pairwise_group_f1, svg_groups

    gt_keys = svg_groups(gt_svg)
    pred = element_masks(svg_pred)
    pred_keys = svg_groups(svg_pred)
    if not pred or len(gt_keys) != len(masks):
        return 0, 0, 0
    iou = np.array([[(m & p).sum() / max((m | p).sum(), 1) for p in pred] for m in masks])
    rows, cols = linear_sum_assignment(-iou)
    pred_key_for_gt = [None] * len(masks)
    for i, j in zip(rows, cols):
        if iou[i, j] > 0.5:
            pred_key_for_gt[i] = pred_keys[j] if j < len(pred_keys) else None
    return pairwise_group_f1(gt_keys, pred_key_for_gt)


def _external_svg(variant, name, rgb):
    """Return the SVG text an external tool produces for ``rgb``, or None if ``variant`` is not an external tool.

    ``vtracer`` runs VTracer; ``openvec[:<colours>]`` runs the Open Vectorizer CLI (external/ovcli.exe, sub-pixel
    primitives, planar output); ``file:<dir>`` reads a pre-generated SVG named after the scene ("" if missing).
    """
    if variant == "vtracer":
        import io

        import vtracer
        from PIL import Image

        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, "PNG")
        return vtracer.convert_bytes(buf.getvalue())
    if variant == "openvec" or variant.startswith("openvec:"):
        import subprocess
        import tempfile

        from PIL import Image

        exe = os.path.join(os.getcwd(), "external", "ovcli.exe")
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "in"))
            Image.fromarray(rgb).save(os.path.join(td, "in", "x.png"))
            subprocess.run(
                [
                    exe,
                    os.path.join(td, "in"),
                    os.path.join(td, "out"),
                    variant.split(":")[1] if ":" in variant else "16",
                ],
                check=True,
                capture_output=True,
                timeout=120,
            )
            with open(os.path.join(td, "out", "x.svg"), encoding="utf-8") as fh:
                return fh.read()
    if variant.startswith("file:"):
        path = os.path.join(variant[5:], name)
        return _read_text(path) if os.path.exists(path) else ""
    return None


def _run_one(args):
    """Score every variant on one cached scene. Runs in a worker process.

    ``args`` is (name, rgb, masks, variants) with an optional fifth item, the ground-truth SVG text, which
    enables the group-agreement counts.
    """
    name, rgb, masks, variants = args[:4]
    gt_svg = args[4] if len(args) > 4 else None
    from src.evaluation.layer_benchmark import evaluate, visible_trace_svg

    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for variant in variants:
            t0 = time.time()
            try:
                external = _external_svg(variant, name, rgb)
                if external is not None:
                    svg = normalize_svg(external)
                elif variant == "trace_bgrect":
                    svg = visible_trace_svg(rgb, bg_rect=True)
                elif variant == "visible_trace":
                    svg = visible_trace_svg(rgb)
                else:
                    svg = make_generator(variant).generate(rgb)["svg"]
                sec = time.time() - t0
                scores = evaluate(svg, rgb, ("masks", masks))
                scores["sec"] = sec
                scores.update(compactness(svg))
                if gt_svg is not None:
                    scores["grp_tp"], scores["grp_fp"], scores["grp_fn"] = group_counts(svg, gt_svg, masks)
            except Exception as e:  # a crash is a result too: count it, score it as missing
                scores = {"error": f"{type(e).__name__}: {e}"[:200]}
            out[variant] = scores
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache")
    ap.add_argument("--build-cache")
    ap.add_argument("--svg-dir", default="data/raw/real_occ_svgs")
    ap.add_argument("--split", default="tune", choices=["tune", "test", "all"])
    ap.add_argument("--variants", default="trace_bgrect,ours_full")
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.build_cache:
        return build_cache(args.build_cache, args.svg_dir)
    with open(args.cache, "rb") as fh:
        cache = pickle.load(fh)
    names = [n for n, _, _ in cache["items"]] if args.split == "all" else cache["split"][args.split]
    if args.limit:
        names = names[: args.limit]
    items = {n: (rgb, masks) for n, rgb, masks in cache["items"]}
    # Variants are separated by ';' when any variant carries comma-separated options, otherwise by ','.
    variants = [v for v in args.variants.split(";" if ";" in args.variants else ",") if v]
    jobs = [(n, items[n][0], items[n][1], variants, _read_text(os.path.join(args.svg_dir, n))) for n in names]
    t0 = time.time()
    with Pool(args.workers) as pool:
        res = dict(pool.map(_run_one, jobs, chunksize=1))
    from src.evaluation.stats import paired_report

    print(f"split={args.split} n={len(names)}  ({time.time() - t0:.0f}s)")
    errors = {v: sum("error" in res[n][v] for n in names) for v in variants}
    for variant in variants:
        ok = [res[n][variant] for n in names if "error" not in res[n][variant]]
        print(
            f"{variant:40s} "
            + " ".join(f"{m}={np.nanmean([r[m] for r in ok]):.3f}" for m in METRICS)
            + f" sec={np.mean([r['sec'] for r in ok]):.2f} err={errors[variant]}"
        )
        tp, fp, fn = (sum(r.get(k, 0) for r in ok) for k in ("grp_tp", "grp_fp", "grp_fn"))
        print(
            f"{'':40s} group P={tp / max(tp + fp, 1):.3f} R={tp / max(tp + fn, 1):.3f} "
            f"F1={2 * tp / max(2 * tp + fp + fn, 1):.3f}  "
            f"elements={np.mean([r['n_elements_out'] for r in ok]):.1f} "
            f"coords={np.mean([r['n_coords'] for r in ok]):.0f} bytes={np.mean([r['bytes'] for r in ok]):.0f}"
        )
    base = args.baseline or variants[0]
    for variant in variants:
        if variant == base:
            continue
        print(f"\n{variant} vs {base}")
        for metric in METRICS:
            method_scores = [res[n][variant].get(metric, np.nan) for n in names]
            base_scores = [res[n][base].get(metric, np.nan) for n in names]
            r = paired_report(method_scores, base_scores, metric)
            print(
                f"  {metric:18s} diff={r['diff']:+.4f} CI=({r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}) "
                f"p={r['wilcoxon_p']:.2g} W/T/L={r['win']}/{r['tie']}/{r['loss']}"
            )
    for variant in variants:
        failed = [(n, res[n][variant]["error"]) for n in names if "error" in res[n][variant]]
        if failed:
            print(f"\nerrors in {variant}: {failed[:3]}")
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(res, fh, indent=0)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
