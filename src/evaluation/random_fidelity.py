"""Fidelity test on arbitrary SVG-Stack images, with no ground-truth shapes needed.

Picks N random SVG-Stack files (rows below 2100 that are not in the 200-file benchmark folder; anything goes:
strokes, text, gradients, many elements), renders each to a raster image and vectorises it with every method.
Each output is scored on what needs no ground-truth shapes: SSIM, L1, drawable elements, coordinate numbers,
bytes and seconds, with paired statistics against the first variant.

    python -m src.evaluation.random_fidelity --parquet <svg-stack test parquet> --n 150 --size 256
"""

import argparse
import io
import json
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

BENCH_DIR = "data/raw/real_occ_svgs"


def render(svg, S) -> np.ndarray:
    """Render SVG text to an S x S RGB array on a white background."""
    import cairosvg
    from PIL import Image

    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=S, output_height=S, background_color="white")
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _job(args):
    """Score every variant on one SVG. Returns (name, {variant: scores}), or (name, None) if the render is unusable."""
    name, svg, S, variants = args
    warnings.simplefilter("ignore")
    from skimage.metrics import structural_similarity

    from src.evaluation.dev_bench import compactness, make_generator, normalize_svg
    from src.semantic.pipeline import render_svg

    try:
        rgb = render(svg, S)
    except Exception:
        return name, None
    if rgb.std() < 2:  # blank render
        return name, None
    out = {}
    for variant in variants:
        t0 = time.time()
        try:
            if variant == "vtracer":
                import vtracer
                from PIL import Image

                buf = io.BytesIO()
                Image.fromarray(rgb).save(buf, "PNG")
                out_svg = normalize_svg(vtracer.convert_bytes(buf.getvalue()), S)
            else:
                out_svg = make_generator(variant).generate(rgb)["svg"]
            sec = time.time() - t0
            rendered = render_svg(out_svg, S)
            scores = {
                "ssim": float(structural_similarity(rendered, rgb, channel_axis=2)),
                "l1": float(np.abs(rendered.astype(float) - rgb).mean() / 255),
                "sec": sec,
            }
            scores.update(compactness(out_svg))
            scores["groups"] = out_svg.count('data-role="object"')
        except Exception as e:
            scores = {"error": f"{type(e).__name__}: {e}"[:160]}
        out[variant] = scores
    return name, out


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--variants", default="vtracer;ours_prog:use_designer=0;ours_designer;ours_prog")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="data/results/real_benchmark/random_fidelity.json")
    args = ap.parse_args()
    import pyarrow.parquet as pq

    svgs = pq.read_table(args.parquet).column("Svg").to_pylist()[:2100]
    bench = set(_read_text(os.path.join(BENCH_DIR, f)) for f in os.listdir(BENCH_DIR))
    rng = np.random.default_rng(7)
    picked = [i for i in rng.permutation(len(svgs)) if svgs[i] not in bench and len(svgs[i]) < 150000][: args.n]
    variants = args.variants.split(";")
    with Pool(args.workers) as pool:
        res = {
            name: scores
            for name, scores in pool.map(
                _job, [(f"row_{i}", svgs[i], args.size, variants) for i in picked], chunksize=1
            )
            if scores is not None
        }
    with open(args.out, "w") as fh:
        json.dump(res, fh, indent=0)
    from src.evaluation.stats import paired_report

    names = sorted(res)
    print(f"random images n={len(names)} at {args.size}px")
    for variant in variants:
        ok = [res[n][variant] for n in names if "error" not in res[n][variant]]
        print(
            f"{variant:28s} ssim={np.mean([r['ssim'] for r in ok]):.4f} l1={np.mean([r['l1'] for r in ok]):.4f} "
            f"elements={np.mean([r['n_elements_out'] for r in ok]):.1f} "
            f"coords={np.mean([r['n_coords'] for r in ok]):.0f} bytes={np.mean([r['bytes'] for r in ok]):.0f} "
            f"groups={np.mean([r['groups'] for r in ok]):.1f} "
            f"sec={np.mean([r['sec'] for r in ok]):.2f} err={len(names) - len(ok)}"
        )
    base = variants[0]
    for variant in variants[1:]:
        print(f"\n{variant} vs {base}")
        for metric in ("ssim", "l1", "n_coords", "bytes"):
            method_scores = [res[n][variant].get(metric, np.nan) for n in names]
            base_scores = [res[n][base].get(metric, np.nan) for n in names]
            r = paired_report(method_scores, base_scores, metric)
            print(
                f"  {metric:9s} diff={r['diff']:+.4f} CI=({r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}) "
                f"p={r['wilcoxon_p']:.2g} W/T/L={r['win']}/{r['tie']}/{r['loss']}"
            )


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
