"""
REAL-DATA benchmark (v2). Ground-truth layers = each drawable element of an SVG rendered ALONE (document order = z-order).
    python -m src.evaluation.real_benchmark --svg-dir data/raw/real_occ_svgs [--config data/results/best_config.json]
Variants:  visible_trace | trace_bgrect | ours_* (v2 semantic) | prog_v3 (+ ablations: no_decompose, no_hullfill, no_detail)
Paired reports: ours_full vs trace, vs no_amodal (the AMODAL EFFECT), vs no_grad, vs no_bands; amodal effect by #GT elements.
v2 fixes: UTF-8 reading, <defs> kept when rendering single elements (v1 under-counted gradient-filled elements of OUR output),
RuntimeWarnings turned into logged per-file skips (so a numeric overflow can never silently corrupt a mean), skip reasons reported.
"""
import argparse, copy, functools, glob, io, json, os, traceback, warnings
import numpy as np
from lxml import etree
from PIL import Image
from src.evaluation.layer_benchmark import S, evaluate, visible_trace_svg, _render
from src.evaluation.stats import paired_report
from src.semantic import SemanticLayeredGenerator, classical_segments
from src.semantic.progressive import ProgressiveLayeredGenerator

NS = "{http://www.w3.org/2000/svg}"
DRAW = ("rect", "circle", "ellipse", "polygon", "path")
DEFAULT_CFG = {"w_sol": 1.0, "w_area": 2.0, "step_de": 5.0, "vis_iou_free": 0.985, "sliver_frac": 0.001, "contrast_budget": 0.0005}


def gt_layers(svg_text: str, max_elems: int = 14):
    import cairosvg
    root = etree.fromstring(svg_text.encode("utf-8"))
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
    if not (2 <= len(leaves) <= max_elems):
        return None
    other = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in ("line", "polyline", "text", "image", "use", "mask", "clipPath", "filter")]
    if other or any(e.get("stroke") not in (None, "none") or "stroke:" in (e.get("style") or "").replace("stroke:none", "") for e in leaves):
        return None
    masks = []
    for k in range(len(leaves)):
        r = copy.deepcopy(root); rl = [e for e in r.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
        for q, e in enumerate(rl):
            if q != k: e.getparent().remove(e)
        png = cairosvg.svg2png(bytestring=etree.tostring(r), output_width=S, output_height=S)
        masks.append(np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] > 127)
    full = _render(svg_text)
    owner = np.zeros((S, S), bool)
    for m in masks: owner |= m
    if (((full < 250).any(-1)) & ~owner).mean() > 0.01:       # GT incomplete (something drawn we did not account for)
        return None
    return full, masks, float(owner.mean())


def build_generators(cfg):
    mk = lambda **k: functools.partial(classical_segments, w_sol=cfg["w_sol"], w_area=cfg["w_area"], step_de=cfg["step_de"],
                                       sliver_frac=cfg["sliver_frac"], **k)
    kw = dict(vis_iou_free=cfg["vis_iou_free"], contrast_budget=cfg["contrast_budget"])
    return {"ours_full": SemanticLayeredGenerator(segmenter=mk(), **kw),
            "ours_progressive": SemanticLayeredGenerator(segmenter=mk(), progressive=True, **kw),
            "ours_no_amodal": SemanticLayeredGenerator(segmenter=mk(), amodal=False, **kw),
            "ours_paths_only": SemanticLayeredGenerator(segmenter=mk(), amodal=False, primitives=False, gradients=False, **kw),
            "ours_no_grad": SemanticLayeredGenerator(segmenter=mk(), gradients=False, **kw),
            "ours_no_bands": SemanticLayeredGenerator(segmenter=mk(merge_bands=False), **kw),
            "ours_no_sliver": SemanticLayeredGenerator(segmenter=functools.partial(classical_segments, w_sol=cfg["w_sol"], w_area=cfg["w_area"], step_de=cfg["step_de"], sliver_frac=0.0), **kw),
            # v3: progressive primitive peeling + hull completion + render-feedback detail passes (src/semantic/progressive.py)
            "prog_v3": ProgressiveLayeredGenerator(),
            "prog_v3_no_decompose": ProgressiveLayeredGenerator(use_decompose=False),
            "prog_v3_no_hullfill": ProgressiveLayeredGenerator(use_hullfill=False),
            "prog_v3_no_detail": ProgressiveLayeredGenerator(detail_passes=0)}


def _one_file(job):
    """one SVG -> (file, 'ok', (res, n_masks, shares_full, shares_v3)) or (file, 'skip', (key, message)). Runs in a worker process."""
    f, cfg = job
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)         # an overflow becomes a visible, located skip
            g = gt_layers(open(f, encoding="utf-8", errors="replace").read())
            if g is None:
                return f, "skip", ("no_usable_gt", "")
            rgb, masks, _ = g
            gens = build_generators(cfg)
            res = {"visible_trace": evaluate(visible_trace_svg(rgb), rgb, ("masks", masks)),
                   "trace_bgrect": evaluate(visible_trace_svg(rgb, bg_rect=True), rgb, ("masks", masks))}
            sh = sh3 = None
            for k, gen in gens.items():
                r = gen.generate(rgb); res[k] = evaluate(r["svg"], rgb, ("masks", masks))
                if k == "ours_full": sh = {m: r["stats"][m] for m in ("primitive_share", "path_share", "neural_share", "n_gradients", "completed")}
                if k == "prog_v3": sh3 = {m: r["stats"].get(m, 0) for m in ("primitive_share", "path_share", "detail_share", "n_gradients", "completed", "decomposed_segments")}
            return f, "ok", (res, len(masks), sh, sh3)
    except Exception as e:
        frames = traceback.extract_tb(e.__traceback__)
        mine = [fr for fr in frames if os.sep + "src" + os.sep in fr.filename or "/src/" in fr.filename]
        fr = mine[-1] if mine else frames[-1]               # deepest frame INSIDE this repo, not numpy internals
        return f, "skip", (f"{type(e).__name__}@{os.path.basename(fr.filename)}:{fr.lineno}", str(e)[:80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg-dir", required=True); ap.add_argument("--out", default="data/results/real_benchmark")
    ap.add_argument("--config", default=None, help="json from sweep_real.py (best config)")
    ap.add_argument("--workers", type=int, default=1, help="parallel worker processes (files are independent)")
    for k, v in DEFAULT_CFG.items(): ap.add_argument("--" + k.replace("_", "-"), type=float, default=None)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    cfg = dict(DEFAULT_CFG)
    if a.config: cfg.update(json.load(open(a.config)))
    for k in DEFAULT_CFG:
        if getattr(a, k) is not None: cfg[k] = getattr(a, k)
    print("config:", cfg)
    gens = build_generators(cfg)
    names = ["visible_trace", "trace_bgrect"] + list(gens)
    rows = {k: [] for k in names}; meta = []; used = []; skipped = {}; shares = []; shares_v3 = []
    files = sorted(glob.glob(os.path.join(a.svg_dir, "*.svg")))
    jobs = [(f, cfg) for f in files]
    if a.workers > 1:
        from multiprocessing import Pool
        with Pool(a.workers) as pool:
            results = pool.map(_one_file, jobs, chunksize=1)
    else:
        results = [_one_file(j) for j in jobs]
    for f, status, payload in results:
        if status == "skip":
            key, msg = payload
            skipped[key] = skipped.get(key, 0) + 1
            if skipped[key] == 1 and msg: print("skip", os.path.basename(f), key, msg)
            continue
        res, masks_n, sh, sh3 = payload
        if sh is not None: shares.append(sh)
        if sh3 is not None: shares_v3.append(sh3)
        for k in names: rows[k].append(res[k])
        meta.append(masks_n); used.append(os.path.basename(f))
    metrics = ["recon_ssim", "recon_l1", "full_iou_all", "full_iou_occluded", "recovered_at_0_9", "fragmentation", "z_acc"]
    P = lambda x, y, m, idx=None: paired_report([r[m] for j, r in enumerate(rows[x]) if idx is None or j in idx], [r[m] for j, r in enumerate(rows[y]) if idx is None or j in idx], m)
    strata = {"<=4 elems": [j for j, n in enumerate(meta) if n <= 4], "5-9 elems": [j for j, n in enumerate(meta) if 5 <= n <= 9], ">=10 elems": [j for j, n in enumerate(meta) if n >= 10]}
    out = {"n_files": len(used), "skipped": skipped, "config": cfg,
           "mean": {k: {m: float(np.nanmean([r[m] for r in v])) for m in metrics} for k, v in rows.items()},
           "output_provenance_ours_full": {k: float(np.mean([s[k] for s in shares])) for k in shares[0]} if shares else {},
           "output_provenance_prog_v3": {k: float(np.mean([s[k] for s in shares_v3])) for k in shares_v3[0]} if shares_v3 else {},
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
           "ATTRIB_1_segmentation_only(paths_only_vs_trace)": {m: P("ours_paths_only", "visible_trace", m) for m in metrics},
           "ATTRIB_2_primitives(no_amodal_vs_paths_only)": {m: P("ours_no_amodal", "ours_paths_only", m) for m in metrics},
           "ATTRIB_3_completion(full_vs_no_amodal)": {m: P("ours_full", "ours_no_amodal", m) for m in metrics},
           "amodal_effect_by_size": {n: {m: P("ours_full", "ours_no_amodal", m, set(ix)) for m in ("full_iou_occluded", "recovered_at_0_9") if ix} for n, ix in strata.items()}}
    json.dump({k: v for k, v in out.items()}, open(f"{a.out}/report.json", "w"), indent=1)
    print(f"\nn = {len(used)} | skipped: {skipped}")
    print("provenance of ours_full outputs:", {k: round(v, 3) for k, v in out["output_provenance_ours_full"].items()})
    for k in names: print(f"{k:15s}", {m: round(out['mean'][k][m], 3) for m in metrics})
    for sec in ("V3_vs_trace_bgrect", "V3_vs_ours_full", "V3_ABL_decompose(v3_vs_no_decompose)", "V3_ABL_hullfill(v3_vs_no_hullfill)", "V3_ABL_detail(v3_vs_no_detail)", "paired_full_vs_trace", "PROGRESSIVE_vs_single_pass", "FAIR_full_vs_trace_bgrect", "FAIR_paths_only_vs_trace_bgrect", "ATTRIB_1_segmentation_only(paths_only_vs_trace)", "ATTRIB_2_primitives(no_amodal_vs_paths_only)", "ATTRIB_3_completion(full_vs_no_amodal)", "paired_full_vs_no_grad", "paired_full_vs_no_bands", "paired_full_vs_no_sliver"):
        print("\n" + sec)
        for m, v in out[sec].items():
            if v.get("n"): print(f"  {m:18s} n={v['n']:3d} diff={v['diff']:+.3f} CI=({v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}) p={v['wilcoxon_p']:.2g} W/T/L={v['win']}/{v['tie']}/{v['loss']}")


if __name__ == "__main__":
    main()
