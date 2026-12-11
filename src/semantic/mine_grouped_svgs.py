"""
Collect designer-grouped SVGs from SVG-Stack for training the grouping model (see train_grouping.py).

Only rows the benchmark never used are read: the benchmark scanned rows 0..2055 of the test split, so scanning
starts at --start 2100 by default. Each kept file is stored as (svg_text, rgb, masks), the ground-truth render and
per-element masks from real_benchmark.gt_layers.

    python -m src.semantic.mine_grouped_svgs --parquet <svg-stack test parquet> --out grouped_train.pkl
"""

import argparse
import os
import pickle
import sys
from multiprocessing import Pool


def _mine_one(svg, keep_ungrouped=False):
    """Return (svg, rgb, masks) for a usable SVG, or None.

    A file is skipped if it is too large, cannot be rendered into ground-truth layers, or (unless `keep_ungrouped`)
    has no designer group with at least two leaves.
    """
    try:
        from src.evaluation.real_benchmark import gt_layers
        from src.semantic.grouping import svg_groups

        if len(svg) > 30000:
            return None
        layers = gt_layers(svg, max_elems=24)
        if layers is None:
            return None
        keys = svg_groups(svg)
        if not keep_ungrouped and not any(keys.count(k) > 1 for k in keys):
            return None
        return (svg, layers[0], layers[1])
    except Exception:
        return None


def main():
    import functools

    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=2100)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="rows to scan after --start (0 = all)")
    ap.add_argument(
        "--keep-ungrouped", action="store_true", help="also keep files without designer groups (representative prior)"
    )
    args = ap.parse_args()
    import pyarrow.parquet as pq

    svgs = pq.read_table(args.parquet, columns=["Svg"]).column("Svg").to_pylist()[args.start :]
    if args.limit:
        svgs = svgs[: args.limit]
    mine = functools.partial(_mine_one, keep_ungrouped=args.keep_ungrouped)
    with Pool(args.workers) as pool:
        results = [r for r in pool.map(mine, svgs, chunksize=8) if r is not None]
    with open(args.out, "wb") as fh:
        pickle.dump(results, fh)
    print(f"{len(results)} grouped training SVGs from {len(svgs)} rows -> {args.out}")


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
