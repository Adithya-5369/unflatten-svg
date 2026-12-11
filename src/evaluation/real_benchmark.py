"""Real-data benchmark: SVG files whose drawable elements serve as ground-truth layers.

Each drawable element of an SVG is rendered alone to get its full mask (document order = z-order). Files with
strokes, text, images, masks, clip paths or filters, or whose elements do not account for everything drawn, are
skipped. Every variant vectorises the rendered file and is scored with ``layer_benchmark.evaluate``.

    python -m src.evaluation.real_benchmark --svg-dir data/raw/real_occ_svgs [--config <config.json>]

Variants: ``visible_trace`` and ``trace_bgrect`` (tracer baselines), ``ours_*`` (SemanticLayeredGenerator and its
ablations) and ``prog_v3`` (ProgressiveLayeredGenerator, with ablations ``no_decompose``, ``no_hullfill`` and
``no_detail``). The report holds per-variant means and paired comparisons: against the baselines, each ablation
(including the amodal-completion effect, also split by the number of ground-truth elements) and an attribution
chain from segmentation to primitives to completion.

RuntimeWarnings are turned into errors, so a numeric overflow becomes a logged per-file skip instead of silently
corrupting a mean; skip reasons are counted in the report.
"""

import argparse
import copy
import functools
import glob
import io
import json
import os
import traceback
import warnings

import numpy as np
from lxml import etree
from PIL import Image

from src.evaluation.layer_benchmark import S, _render, evaluate, visible_trace_svg
from src.evaluation.stats import paired_report
from src.semantic import SemanticLayeredGenerator, classical_segments
from src.semantic.progressive import ProgressiveLayeredGenerator

NS = "{http://www.w3.org/2000/svg}"
DRAW = ("rect", "circle", "ellipse", "polygon", "path")
DEFAULT_CFG = {
    "w_sol": 1.0,
    "w_area": 2.0,
    "step_de": 5.0,
    "vis_iou_free": 0.985,
    "sliver_frac": 0.001,
    "contrast_budget": 0.0005,
}


def gt_layers(svg_text: str, max_elems: int = 14):
    """Ground-truth layers of an SVG: each drawable element rendered alone at S x S.

    Returns (rendered RGB of the whole file, list of element masks in document order, share of the canvas covered
    by any element), or None if the file is unusable: fewer than 2 or more than ``max_elems`` drawable elements,
    any stroke, line, polyline, text, image, use, mask, clip path or filter, or more than 1% of the canvas drawn
    outside every element mask.
    """
    import cairosvg

    root = etree.fromstring(svg_text.encode("utf-8"))
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
    if not (2 <= len(leaves) <= max_elems):
        return None
    other = [
        e
        for e in root.iter()
        if isinstance(e.tag, str)
        and e.tag.replace(NS, "") in ("line", "polyline", "text", "image", "use", "mask", "clipPath", "filter")
    ]
    if other or any(
        e.get("stroke") not in (None, "none") or "stroke:" in (e.get("style") or "").replace("stroke:none", "")
        for e in leaves
    ):
        return None
    masks = []
    for k in range(len(leaves)):
        single = copy.deepcopy(root)
        single_leaves = [e for e in single.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
        for q, e in enumerate(single_leaves):
            if q != k:
                e.getparent().remove(e)
        png = cairosvg.svg2png(bytestring=etree.tostring(single), output_width=S, output_height=S)
        masks.append(np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 127)
    full = _render(svg_text)
    covered = np.zeros((S, S), bool)
    for m in masks:
        covered |= m
    # Ground truth incomplete: something is drawn that no element mask accounts for.
    if (((full < 250).any(-1)) & ~covered).mean() > 0.01:
        return None
    return full, masks, float(covered.mean())


def build_generators(cfg):
    """Build every generator variant of the benchmark, keyed by variant name, from a config dict."""

    def mk(**extra):
        return functools.partial(
            classical_segments,
            w_sol=cfg["w_sol"],
            w_area=cfg["w_area"],
            step_de=cfg["step_de"],
            sliver_frac=cfg["sliver_frac"],
            **extra,
        )

    kw = dict(vis_iou_free=cfg["vis_iou_free"], contrast_budget=cfg["contrast_budget"])
    return {
        "ours_full": SemanticLayeredGenerator(segmenter=mk(), **kw),
        "ours_progressive": SemanticLayeredGenerator(segmenter=mk(), progressive=True, **kw),
        "ours_no_amodal": SemanticLayeredGenerator(segmenter=mk(), amodal=False, **kw),
        "ours_paths_only": SemanticLayeredGenerator(
            segmenter=mk(), amodal=False, primitives=False, gradients=False, **kw
        ),
        "ours_no_grad": SemanticLayeredGenerator(segmenter=mk(), gradients=False, **kw),
        "ours_no_bands": SemanticLayeredGenerator(segmenter=mk(merge_bands=False), **kw),
        "ours_no_sliver": SemanticLayeredGenerator(
            segmenter=functools.partial(
                classical_segments, w_sol=cfg["w_sol"], w_area=cfg["w_area"], step_de=cfg["step_de"], sliver_frac=0.0
            ),
            **kw,
        ),
        # Progressive primitive peeling + hull completion + render-feedback detail passes (src/semantic/progressive.py)
        "prog_v3": ProgressiveLayeredGenerator(),
        "prog_v3_no_decompose": ProgressiveLayeredGenerator(use_decompose=False),
        "prog_v3_no_hullfill": ProgressiveLayeredGenerator(use_hullfill=False),
        "prog_v3_no_detail": ProgressiveLayeredGenerator(detail_passes=0),
    }


def _one_file(job):
    """Score every variant on one SVG file. Runs in a worker process.

    Returns (file, "ok", (results, n_masks, shares_ours_full, shares_prog_v3)) or (file, "skip", (key, message)).
    """
    f, cfg = job
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)  # an overflow becomes a visible, located skip
            with open(f, encoding="utf-8", errors="replace") as fh:
                gt = gt_layers(fh.read())
            if gt is None:
                return f, "skip", ("no_usable_gt", "")
            rgb, masks, _ = gt
            gens = build_generators(cfg)
            res = {
                "visible_trace": evaluate(visible_trace_svg(rgb), rgb, ("masks", masks)),
                "trace_bgrect": evaluate(visible_trace_svg(rgb, bg_rect=True), rgb, ("masks", masks)),
            }
            full_shares = prog_shares = None
            for k, gen in gens.items():
                r = gen.generate(rgb)
                res[k] = evaluate(r["svg"], rgb, ("masks", masks))
                if k == "ours_full":
                    full_shares = {
                        m: r["stats"][m]
                        for m in ("primitive_share", "path_share", "neural_share", "n_gradients", "completed")
                    }
                if k == "prog_v3":
                    prog_shares = {
                        m: r["stats"].get(m, 0)
                        for m in (
                            "primitive_share",
                            "path_share",
                            "detail_share",
                            "n_gradients",
                            "completed",
                            "decomposed_segments",
                        )
                    }
            return f, "ok", (res, len(masks), full_shares, prog_shares)
    except Exception as e:
        frames = traceback.extract_tb(e.__traceback__)
        mine = [fr for fr in frames if os.sep + "src" + os.sep in fr.filename or "/src/" in fr.filename]
        fr = mine[-1] if mine else frames[-1]  # deepest frame inside this repo, not numpy internals
        return f, "skip", (f"{type(e).__name__}@{os.path.basename(fr.filename)}:{fr.lineno}", str(e)[:80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg-dir", required=True)
    ap.add_argument("--out", default="data/results/real_benchmark")
    ap.add_argument("--config", default=None, help="JSON file of config values that override the defaults")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes (files are independent)")
    for k in DEFAULT_CFG:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cfg = dict(DEFAULT_CFG)
    if args.config:
        with open(args.config) as fh:
            cfg.update(json.load(fh))
    for k in DEFAULT_CFG:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    print("config:", cfg)
    gens = build_generators(cfg)
    names = ["visible_trace", "trace_bgrect"] + list(gens)
    rows = {k: [] for k in names}
    n_masks_per_file = []
    used = []
    skipped = {}
    shares = []
    shares_v3 = []
    files = sorted(glob.glob(os.path.join(args.svg_dir, "*.svg")))
    jobs = [(f, cfg) for f in files]
    if args.workers > 1:
        from multiprocessing import Pool

        with Pool(args.workers) as pool:
            results = pool.map(_one_file, jobs, chunksize=1)
    else:
        results = [_one_file(j) for j in jobs]
    for f, status, payload in results:
        if status == "skip":
            key, msg = payload
            skipped[key] = skipped.get(key, 0) + 1
            if skipped[key] == 1 and msg:
                print("skip", os.path.basename(f), key, msg)
            continue
        res, masks_n, full_shares, prog_shares = payload
        if full_shares is not None:
            shares.append(full_shares)
        if prog_shares is not None:
            shares_v3.append(prog_shares)
        for k in names:
            rows[k].append(res[k])
        n_masks_per_file.append(masks_n)
        used.append(os.path.basename(f))
    metrics = [
        "recon_ssim",
        "recon_l1",
        "full_iou_all",
        "full_iou_occluded",
        "recovered_at_0_9",
        "fragmentation",
        "z_acc",
    ]

    def P(x, y, m, idx=None):
        """Paired report of variant x against variant y on metric m, optionally on a subset of file indices."""
        return paired_report(
            [r[m] for j, r in enumerate(rows[x]) if idx is None or j in idx],
            [r[m] for j, r in enumerate(rows[y]) if idx is None or j in idx],
            m,
        )

    strata = {
        "<=4 elems": [j for j, n in enumerate(n_masks_per_file) if n <= 4],
        "5-9 elems": [j for j, n in enumerate(n_masks_per_file) if 5 <= n <= 9],
        ">=10 elems": [j for j, n in enumerate(n_masks_per_file) if n >= 10],
    }
    out = {
        "n_files": len(used),
        "skipped": skipped,
        "config": cfg,
        "mean": {k: {m: float(np.nanmean([r[m] for r in v])) for m in metrics} for k, v in rows.items()},
        "output_provenance_ours_full": {k: float(np.mean([s[k] for s in shares])) for k in shares[0]} if shares else {},
        "output_provenance_prog_v3": {k: float(np.mean([s[k] for s in shares_v3])) for k in shares_v3[0]}
        if shares_v3
        else {},
        "paired_full_vs_trace": {m: P("ours_full", "visible_trace", m) for m in metrics},
        "FAIR_full_vs_trace_bgrect": {m: P("ours_full", "trace_bgrect", m) for m in metrics},
        "FAIR_paths_only_vs_trace_bgrect": {m: P("ours_paths_only", "trace_bgrect", m) for m in metrics},
        "PROGRESSIVE_vs_single_pass": {m: P("ours_progressive", "ours_full", m) for m in metrics},
        "V3_vs_trace_bgrect": {m: P("prog_v3", "trace_bgrect", m) for m in metrics},
        "V3_vs_ours_full": {m: P("prog_v3", "ours_full", m) for m in metrics},
        "V3_ABL_decompose(v3_vs_no_decompose)": {m: P("prog_v3", "prog_v3_no_decompose", m) for m in metrics},
        "V3_ABL_hullfill(v3_vs_no_hullfill)": {m: P("prog_v3", "prog_v3_no_hullfill", m) for m in metrics},
        "V3_ABL_detail(v3_vs_no_detail)": {m: P("prog_v3", "prog_v3_no_detail", m) for m in metrics},
        "paired_AMODAL_EFFECT_full_vs_no_amodal": {m: P("ours_full", "ours_no_amodal", m) for m in metrics},
        "paired_full_vs_no_grad": {m: P("ours_full", "ours_no_grad", m) for m in metrics},
        "paired_full_vs_no_bands": {m: P("ours_full", "ours_no_bands", m) for m in metrics},
        "paired_full_vs_no_sliver": {m: P("ours_full", "ours_no_sliver", m) for m in metrics},
        "ATTRIB_1_segmentation_only(paths_only_vs_trace)": {
            m: P("ours_paths_only", "visible_trace", m) for m in metrics
        },
        "ATTRIB_2_primitives(no_amodal_vs_paths_only)": {m: P("ours_no_amodal", "ours_paths_only", m) for m in metrics},
        "ATTRIB_3_completion(full_vs_no_amodal)": {m: P("ours_full", "ours_no_amodal", m) for m in metrics},
        "amodal_effect_by_size": {
            n: {
                m: P("ours_full", "ours_no_amodal", m, set(ix)) for m in ("full_iou_occluded", "recovered_at_0_9") if ix
            }
            for n, ix in strata.items()
        },
    }
    with open(f"{args.out}/report.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nn = {len(used)} | skipped: {skipped}")
    print("provenance of ours_full outputs:", {k: round(v, 3) for k, v in out["output_provenance_ours_full"].items()})
    for k in names:
        print(f"{k:15s}", {m: round(out["mean"][k][m], 3) for m in metrics})
    for sec in (
        "V3_vs_trace_bgrect",
        "V3_vs_ours_full",
        "V3_ABL_decompose(v3_vs_no_decompose)",
        "V3_ABL_hullfill(v3_vs_no_hullfill)",
        "V3_ABL_detail(v3_vs_no_detail)",
        "paired_full_vs_trace",
        "PROGRESSIVE_vs_single_pass",
        "FAIR_full_vs_trace_bgrect",
        "FAIR_paths_only_vs_trace_bgrect",
        "ATTRIB_1_segmentation_only(paths_only_vs_trace)",
        "ATTRIB_2_primitives(no_amodal_vs_paths_only)",
        "ATTRIB_3_completion(full_vs_no_amodal)",
        "paired_full_vs_no_grad",
        "paired_full_vs_no_bands",
        "paired_full_vs_no_sliver",
    ):
        print("\n" + sec)
        for m, v in out[sec].items():
            if v.get("n"):
                print(
                    f"  {m:18s} n={v['n']:3d} diff={v['diff']:+.3f} CI=({v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}) "
                    f"p={v['wilcoxon_p']:.2g} W/T/L={v['win']}/{v['tie']}/{v['loss']}"
                )


if __name__ == "__main__":
    main()
