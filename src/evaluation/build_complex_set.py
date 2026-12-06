"""
Random held-out set of COMPLEX designer SVGs (25..120 drawable elements) for the "any image" test.
Rows >= 2100 of the SVG-Stack test parquet (the 200-file benchmark used rows < 2100); the grouping model's training files
were mined from the same rows but ONLY with <= 24 elements, so this set is disjoint from training by construction.
    python -m src.evaluation.build_complex_set --parquet <svg-stack test parquet> --n 60
Writes data/raw/complex_svgs/*.svg and a dev_bench cache (all files in split 'test').
"""
import argparse, os, pickle, sys
from multiprocessing import Pool
import numpy as np


def _one(svg):
    try:
        if len(svg) > 120000:
            return None
        from src.evaluation.real_benchmark import gt_layers
        from src.semantic.grouping import svg_groups
        g = gt_layers(svg, max_elems=120)
        if g is None or len(g[1]) < 25:
            return None
        if len(svg_groups(svg)) != len(g[1]):
            return None
        return (svg, g[0], g[1])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True); ap.add_argument("--n", type=int, default=60); ap.add_argument("--start", type=int, default=2100); ap.add_argument("--end", type=int, default=None)
    ap.add_argument("--out-dir", default="data/raw/complex_svgs"); ap.add_argument("--cache", required=True); ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    svgs = pq.read_table(a.parquet).column("Svg").to_pylist()[a.start:a.end]
    rng = np.random.default_rng(1)
    with Pool(a.workers) as p:
        res = [r for r in p.map(_one, [svgs[i] for i in rng.permutation(len(svgs))], chunksize=4) if r is not None]
    res = res[: a.n]
    os.makedirs(a.out_dir, exist_ok=True)
    items = []
    for k, (svg, rgb, masks) in enumerate(res):
        name = f"{os.path.basename(a.out_dir.rstrip('/'))}_{k:03d}.svg"
        open(os.path.join(a.out_dir, name), "w", encoding="utf-8").write(svg)
        items.append((name, rgb, masks))
    names = [n for n, _, _ in items]
    pickle.dump({"items": items, "split": {"tune": [], "test": names}}, open(a.cache, "wb"))
    print(f"{len(items)} complex scenes (elements {min(len(m) for _, _, m in items)}..{max(len(m) for _, _, m in items)}) -> {a.out_dir}")


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
