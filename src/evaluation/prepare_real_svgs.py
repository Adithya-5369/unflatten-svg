"""Build the real-data benchmark folder from the SVG-Stack dataset.

Keeps SVG files whose layers can be ground-truthed (see ``real_benchmark.gt_layers``) and that contain occlusion:
at least one shape must be partly hidden but still recoverable (25% to 90% of it visible).

    pip install datasets
    python -m src.evaluation.prepare_real_svgs --n 200 --out data/raw/real_occ_svgs
        [--dataset starvector/svg-stack --split test]

Then: python -m src.evaluation.real_benchmark --svg-dir data/raw/real_occ_svgs

The dataset id and column name were not checked against the live Hugging Face dataset. The script uses the first
string column that contains '<svg', so check these if it fails.
"""

import argparse
import os

from src.evaluation.layer_benchmark import gt_info
from src.evaluation.real_benchmark import gt_layers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default="data/raw/real_occ_svgs")
    ap.add_argument("--dataset", default="starvector/svg-stack")
    ap.add_argument("--split", default="test")
    ap.add_argument("--scan", type=int, default=20000)
    ap.add_argument("--start", type=int, default=0, help="first row to read; rows before it are skipped unread")
    ap.add_argument("--parquet", default=None, help="read this local parquet file instead of the hub dataset")
    ap.add_argument("--prefix", default="occ", help="file name prefix; files are named <prefix>_<row>.svg")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.parquet:
        import pyarrow.parquet as pq

        col = pq.read_table(args.parquet, columns=["Svg"]).column("Svg").to_pylist()
        ds = ({"Svg": v} for v in col[args.start :])
    else:
        from datasets import load_dataset

        ds = load_dataset(args.dataset, split=args.split, streaming=True)
        if args.start:
            ds = ds.skip(args.start)
    kept = 0
    for i, row in enumerate(ds, start=args.start):
        if kept >= args.n or i >= args.start + args.scan:
            break
        svg = next((v for v in row.values() if isinstance(v, str) and "<svg" in v), None)
        if not svg or len(svg) > 20000:
            continue
        try:
            gt = gt_layers(svg)
            if gt is None:
                continue
            _, masks, _ = gt
            _, visible_fracs = gt_info(("masks", masks))
            if not any(0.25 <= v < 0.9 for v in visible_fracs):
                continue  # need at least one genuinely occluded, still-recoverable shape
        except Exception:
            continue
        with open(os.path.join(args.out, f"{args.prefix}_{i:06d}.svg"), "w", encoding="utf-8") as fh:
            fh.write(svg)
        kept += 1
    print(f"kept {kept} of rows {args.start}..{i} -> {args.out}")


if __name__ == "__main__":
    main()
