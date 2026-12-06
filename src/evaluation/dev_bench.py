"""
Fast development benchmark on the cached real SVG-Stack GT scenes (parallel, tune/test split identical to sweep_real.py).
    python -m src.evaluation.dev_bench --cache <real200.pkl> --split tune --variants trace_bgrect,ours_full,ours_prog
Build the cache once with:  python -m src.evaluation.dev_bench --build-cache <real200.pkl> --svg-dir data/raw/real_occ_svgs
Only for iterating on the method. Final numbers must come from real_benchmark.py (all files, all variants).
"""
from __future__ import annotations
import argparse, glob, json, os, pickle, sys, time, warnings
from multiprocessing import Pool
import numpy as np

METRICS = ["recon_ssim", "recon_l1", "full_iou_all", "full_iou_occluded", "full_iou_occluded_rm", "recovered_at_0_9", "fragmentation", "z_acc", "n_coords"]


def build_cache(path, svg_dir):
    from src.evaluation.real_benchmark import gt_layers
    items = []
    for f in sorted(glob.glob(os.path.join(svg_dir, "*.svg"))):
        try:
            g = gt_layers(open(f, encoding="utf-8", errors="replace").read())
        except Exception:
            g = None
        if g:
            items.append((os.path.basename(f), g[0], g[1]))
    rng = np.random.default_rng(0); idx = rng.permutation(len(items)); half = len(items) // 2
    split = {"tune": [items[i][0] for i in idx[:half]], "test": [items[i][0] for i in idx[half:]]}
    pickle.dump({"items": items, "split": split}, open(path, "wb"))
    print(f"cached {len(items)} scenes -> {path}")


_NAMER = None


def make_generator(name):
    from src.semantic import SemanticLayeredGenerator, classical_segments
    from src.semantic.progressive import ProgressiveLayeredGenerator
    import functools
    seg = functools.partial(classical_segments)
    if name == "ours_full":
        return SemanticLayeredGenerator(segmenter=seg)
    if name == "ours_progressive_v1":
        return SemanticLayeredGenerator(segmenter=seg, progressive=True)
    if name == "ours_pro" or name.startswith("ours_pro:"):
        from src.semantic.designer_pro import DesignerPro
        kw = {}
        if ":" in name:
            for kv in name.split(":", 1)[1].split(","):
                k, v = kv.split("=")
                kw[k] = float(v) if k in ("detail_de", "tol", "grad_rms", "simplify_de", "simplify_budget", "detail_gain", "guard_de", "palette_tail") else (v == "1")
        return DesignerPro(**kw)
    if name.startswith("ours_layered"):
        from src.semantic.layered import ProgressiveDesignerLayering
        return ProgressiveDesignerLayering()
    if name.startswith("ours_flat"):
        from src.semantic.flat import FlatSemanticLayering
        kw = {}
        if ":" in name:
            for kv in name.split(":", 1)[1].split(","):
                k, v = kv.split("="); kw[k] = (v == "1") if k == "complete" else float(v)
        return FlatSemanticLayering(**kw)
    if name.startswith("ours_designer"):
        from src.semantic.designer import DesignerLayering
        return DesignerLayering()
    if name.startswith("ours_prog"):
        # ours_prog[:key=val,key=val]
        kw = {}
        if ":" in name:
            for kv in name.split(":", 1)[1].split(","):
                k, v = kv.split("=")
                kw[k] = (v == "1") if v in ("0", "1") and k.startswith("use_") else float(v)
        if kw.pop("name_objects", 0):                                 # CLIP namer, loaded once per worker process (CPU)
            global _NAMER
            if _NAMER is None:
                from src.semantic.grouping import ClipNamer
                _NAMER = ClipNamer(device="cpu")
            kw["namer"] = _NAMER
        return ProgressiveLayeredGenerator(**kw)
    raise ValueError(name)


def normalize_svg(svg: str, S: int = 256) -> str:
    """put any external SVG (VTracer, StarVector, ...) on the benchmark canvas: viewBox 0 0 S S, content scaled into it.
    Unparseable / empty output becomes an empty SVG (scored as a failed render, not skipped)."""
    import re
    from lxml import etree
    empty = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}"></svg>'
    try:
        root = etree.fromstring(re.sub(r"^<\?xml[^>]*>", "", svg.strip()).encode("utf-8"), etree.XMLParser(recover=True, remove_comments=True))
    except Exception:
        return empty
    if root is None:
        return empty
    vb = root.get("viewBox")
    num = lambda v: float(re.findall(r"[-+]?[0-9]*\.?[0-9]+", v)[0]) if v and re.findall(r"[-+]?[0-9]*\.?[0-9]+", v) else None
    if vb:
        x0, y0, w, h = [float(t) for t in re.split(r"[ ,]+", vb.strip())[:4]]
    else:
        x0, y0, w, h = 0.0, 0.0, num(root.get("width")) or S, num(root.get("height")) or S
    inner = "".join(etree.tostring(c, encoding="unicode") for c in root)
    return (f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" viewBox="0 0 {S} {S}" width="{S}" height="{S}">'
            f'<g transform="scale({S / max(w, 1e-6)} {S / max(h, 1e-6)}) translate({-x0} {-y0})">{inner}</g></svg>')


def compactness(svg: str):
    """designer-facing size: drawable elements, coordinate numbers, bytes."""
    import re
    from lxml import etree
    NS = "{http://www.w3.org/2000/svg}"
    root = etree.fromstring(svg.encode("utf-8"))
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in ("rect", "circle", "ellipse", "polygon", "path")]
    nums = 0
    for e in leaves:
        for k in ("d", "points", "x", "y", "width", "height", "cx", "cy", "r", "rx", "ry"):
            v = e.get(k)
            if v:
                nums += len(re.findall(r"[-+]?[0-9]*\.?[0-9]+(?:e[-+]?[0-9]+)?", v))
    return {"n_elements_out": len(leaves), "n_coords": nums, "bytes": len(svg.encode("utf-8"))}


def group_counts(svg_pred: str, gt_svg: str, masks):
    """pairwise designer-group agreement (tp, fp, fn) over GT shapes matched (IoU > 0.5) to predicted elements."""
    from scipy.optimize import linear_sum_assignment
    from src.evaluation.layer_benchmark import element_masks
    from src.semantic.grouping import svg_groups, pairwise_group_f1
    gk = svg_groups(gt_svg)
    pred = element_masks(svg_pred)
    pk = svg_groups(svg_pred)
    if not pred or len(gk) != len(masks):
        return 0, 0, 0
    I = np.array([[(m & p).sum() / max((m | p).sum(), 1) for p in pred] for m in masks])
    r, c = linear_sum_assignment(-I)
    mp = [None] * len(masks)
    for i, j in zip(r, c):
        if I[i, j] > 0.5:
            mp[i] = pk[j] if j < len(pk) else None
    return pairwise_group_f1(gk, mp)


def _external_svg(variant, name, rgb):
    if variant == "vtracer":
        import io, vtracer
        from PIL import Image
        b = io.BytesIO(); Image.fromarray(rgb).save(b, "PNG")
        return vtracer.convert_bytes(b.getvalue())
    if variant == "openvec" or variant.startswith("openvec:"):          # Open Vectorizer (sub-pixel primitives, planar)
        import subprocess, tempfile
        from PIL import Image
        exe = os.path.join(os.getcwd(), "external", "ovcli.exe")
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "in"))
            Image.fromarray(rgb).save(os.path.join(td, "in", "x.png"))
            subprocess.run([exe, os.path.join(td, "in"), os.path.join(td, "out"), variant.split(":")[1] if ":" in variant else "16"],
                           check=True, capture_output=True, timeout=120)
            return open(os.path.join(td, "out", "x.svg"), encoding="utf-8").read()
    if variant.startswith("file:"):                                 # file:<dir> -> pre-generated SVG with the scene's name
        p = os.path.join(variant[5:], name)
        return open(p, encoding="utf-8", errors="replace").read() if os.path.exists(p) else ""
    return None


def _run_one(args):
    name, rgb, masks, variants = args[:4]
    gt_svg = args[4] if len(args) > 4 else None
    from src.evaluation.layer_benchmark import evaluate, visible_trace_svg
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for v in variants:
            t0 = time.time()
            try:
                ext = _external_svg(v, name, rgb)
                if ext is not None:
                    svg = normalize_svg(ext)
                elif v == "trace_bgrect":
                    svg = visible_trace_svg(rgb, bg_rect=True)
                elif v == "visible_trace":
                    svg = visible_trace_svg(rgb)
                else:
                    svg = make_generator(v).generate(rgb)["svg"]
                sec = time.time() - t0
                r = evaluate(svg, rgb, ("masks", masks)); r["sec"] = sec
                r.update(compactness(svg))
                if gt_svg is not None:
                    r["grp_tp"], r["grp_fp"], r["grp_fn"] = group_counts(svg, gt_svg, masks)
            except Exception as e:  # a crash is a result too: count it, score it as missing
                r = {"error": f"{type(e).__name__}: {e}"[:200]}
            out[v] = r
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache"); ap.add_argument("--build-cache"); ap.add_argument("--svg-dir", default="data/raw/real_occ_svgs")
    ap.add_argument("--split", default="tune", choices=["tune", "test", "all"])
    ap.add_argument("--variants", default="trace_bgrect,ours_full"); ap.add_argument("--baseline", default=None)
    ap.add_argument("--workers", type=int, default=12); ap.add_argument("--out", default=None); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.build_cache:
        return build_cache(a.build_cache, a.svg_dir)
    D = pickle.load(open(a.cache, "rb"))
    names = [n for n, _, _ in D["items"]] if a.split == "all" else D["split"][a.split]
    if a.limit:
        names = names[: a.limit]
    items = {n: (r, m) for n, r, m in D["items"]}
    variants = [v for v in a.variants.split(";" if ";" in a.variants else ",") if v]
    jobs = [(n, items[n][0], items[n][1], variants, open(os.path.join(a.svg_dir, n), encoding="utf-8", errors="replace").read()) for n in names]
    t0 = time.time()
    with Pool(a.workers) as p:
        res = dict(p.map(_run_one, jobs, chunksize=1))
    from src.evaluation.stats import paired_report
    print(f"split={a.split} n={len(names)}  ({time.time() - t0:.0f}s)")
    errs = {v: sum("error" in res[n][v] for n in names) for v in variants}
    for v in variants:
        ok = [res[n][v] for n in names if "error" not in res[n][v]]
        print(f"{v:40s} " + " ".join(f"{m}={np.nanmean([r[m] for r in ok]):.3f}" for m in METRICS) + f" sec={np.mean([r['sec'] for r in ok]):.2f} err={errs[v]}")
        tp, fp, fn = (sum(r.get(k, 0) for r in ok) for k in ("grp_tp", "grp_fp", "grp_fn"))
        print(f"{'':40s} group P={tp / max(tp + fp, 1):.3f} R={tp / max(tp + fn, 1):.3f} F1={2 * tp / max(2 * tp + fp + fn, 1):.3f}  "
              f"elements={np.mean([r['n_elements_out'] for r in ok]):.1f} coords={np.mean([r['n_coords'] for r in ok]):.0f} bytes={np.mean([r['bytes'] for r in ok]):.0f}")
    base = a.baseline or variants[0]
    for v in variants:
        if v == base:
            continue
        print(f"\n{v} vs {base}")
        for m in METRICS:
            A = [res[n][v].get(m, np.nan) for n in names]; B = [res[n][base].get(m, np.nan) for n in names]
            r = paired_report(A, B, m)
            print(f"  {m:18s} diff={r['diff']:+.4f} CI=({r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}) p={r['wilcoxon_p']:.2g} W/T/L={r['win']}/{r['tie']}/{r['loss']}")
    for v in variants:
        e = [(n, res[n][v]["error"]) for n in names if "error" in res[n][v]]
        if e:
            print(f"\nerrors in {v}: {e[:3]}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=0)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
