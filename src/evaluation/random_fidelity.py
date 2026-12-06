"""
"Any random image" test: N random SVG-Stack files (rows < 2100 that are NOT in the 200-file benchmark; anything goes:
strokes, text, gradients, many elements) are rendered to raster and vectorised by each method.
Scored on what needs no ground-truth shapes: SSIM, L1, drawable elements, coordinates, bytes, seconds (paired stats).
    python -m src.evaluation.random_fidelity --parquet <svg-stack test parquet> --n 150 --size 256
"""
import argparse, io, json, os, sys, time, warnings
from multiprocessing import Pool
import numpy as np

BENCH_DIR = "data/raw/real_occ_svgs"


def render(svg, S):
    import cairosvg
    from PIL import Image
    png = cairosvg.svg2png(bytestring=svg.encode("utf-8"), output_width=S, output_height=S, background_color="white")
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))


def _job(args):
    name, svg, S, variants = args
    warnings.simplefilter("ignore")
    from skimage.metrics import structural_similarity
    from src.evaluation.dev_bench import compactness, normalize_svg, make_generator
    from src.semantic.pipeline import render_svg
    try:
        rgb = render(svg, S)
    except Exception:
        return name, None
    if rgb.std() < 2:                                             # blank render
        return name, None
    out = {}
    for v in variants:
        t0 = time.time()
        try:
            if v == "vtracer":
                import vtracer
                from PIL import Image
                b = io.BytesIO(); Image.fromarray(rgb).save(b, "PNG")
                s = normalize_svg(vtracer.convert_bytes(b.getvalue()), S)
            else:
                s = make_generator(v).generate(rgb)["svg"]
            sec = time.time() - t0
            ren = render_svg(s, S)
            r = {"ssim": float(structural_similarity(ren, rgb, channel_axis=2)), "l1": float(np.abs(ren.astype(float) - rgb).mean() / 255), "sec": sec}
            r.update(compactness(s))
            r["groups"] = s.count('data-role="object"')
        except Exception as e:
            r = {"error": f"{type(e).__name__}: {e}"[:160]}
        out[v] = r
    return name, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True); ap.add_argument("--n", type=int, default=150); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--variants", default="vtracer;ours_prog:use_designer=0;ours_designer;ours_prog")
    ap.add_argument("--workers", type=int, default=8); ap.add_argument("--out", default="data/results/real_benchmark/random_fidelity.json")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    svgs = pq.read_table(a.parquet).column("Svg").to_pylist()[:2100]
    bench = set(open(os.path.join(BENCH_DIR, f), encoding="utf-8", errors="replace").read() for f in os.listdir(BENCH_DIR))
    rng = np.random.default_rng(7)
    pick = [i for i in rng.permutation(len(svgs)) if svgs[i] not in bench and len(svgs[i]) < 150000][: a.n]
    variants = a.variants.split(";")
    with Pool(a.workers) as p:
        res = {n: o for n, o in p.map(_job, [(f"row_{i}", svgs[i], a.size, variants) for i in pick], chunksize=1) if o is not None}
    json.dump(res, open(a.out, "w"), indent=0)
    from src.evaluation.stats import paired_report
    names = sorted(res)
    print(f"random images n={len(names)} at {a.size}px")
    for v in variants:
        ok = [res[n][v] for n in names if "error" not in res[n][v]]
        print(f"{v:28s} ssim={np.mean([r['ssim'] for r in ok]):.4f} l1={np.mean([r['l1'] for r in ok]):.4f} elements={np.mean([r['n_elements_out'] for r in ok]):.1f} "
              f"coords={np.mean([r['n_coords'] for r in ok]):.0f} bytes={np.mean([r['bytes'] for r in ok]):.0f} groups={np.mean([r['groups'] for r in ok]):.1f} "
              f"sec={np.mean([r['sec'] for r in ok]):.2f} err={len(names) - len(ok)}")
    base = variants[0]
    for v in variants[1:]:
        print(f"\n{v} vs {base}")
        for m in ("ssim", "l1", "n_coords", "bytes"):
            A = [res[n][v].get(m, np.nan) for n in names]; B = [res[n][base].get(m, np.nan) for n in names]
            r = paired_report(A, B, m)
            print(f"  {m:9s} diff={r['diff']:+.4f} CI=({r['ci95'][0]:+.4f},{r['ci95'][1]:+.4f}) p={r['wilcoxon_p']:.2g} W/T/L={r['win']}/{r['tie']}/{r['loss']}")


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
