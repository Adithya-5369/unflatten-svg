"""
Collect designer-grouped SVGs for TRAINING the grouping model from SVG-Stack rows that the benchmark never used
(the benchmark scanned rows 0..2055 of the test split; we start at --start 2100).
    python -m src.semantic.mine_grouped_svgs --parquet <svg-stack test parquet> --out grouped_train.pkl
"""
import argparse, os, pickle, sys
from multiprocessing import Pool


def _one(svg, keep_ungrouped=False):
    try:
        from src.evaluation.real_benchmark import gt_layers
        from src.semantic.grouping import svg_groups
        if len(svg) > 30000:
            return None
        g = gt_layers(svg, max_elems=24)
        if g is None:
            return None
        keys = svg_groups(svg)
        if not keep_ungrouped and not any(keys.count(k) > 1 for k in keys):
            return None
        return (svg, g[0], g[1])
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--parquet", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=2100); ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="rows to scan after --start (0 = all)")
    ap.add_argument("--keep-ungrouped", action="store_true", help="also keep files without designer groups (representative prior)")
    a = ap.parse_args()
    import pyarrow.parquet as pq
    svgs = pq.read_table(a.parquet, columns=["Svg"]).column("Svg").to_pylist()[a.start:]
    if a.limit:
        svgs = svgs[: a.limit]
    with Pool(a.workers) as p:
        import functools
        res = [r for r in p.map(functools.partial(_one, keep_ungrouped=a.keep_ungrouped), svgs, chunksize=8) if r is not None]
    pickle.dump(res, open(a.out, "wb"))
    print(f"{len(res)} grouped training SVGs from {len(svgs)} rows -> {a.out}")


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
