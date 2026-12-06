"""
Build a REAL benchmark folder: SVG-Stack files whose layers can be ground-truthed AND that contain occlusion.
    pip install datasets
    python -m src.evaluation.prepare_real_svgs --n 200 --out data/raw/real_occ_svgs [--dataset starvector/svg-stack --split test]
Then: python -m src.evaluation.real_benchmark --svg-dir data/raw/real_occ_svgs
NOTE: written without HF access in the authoring sandbox. Check the dataset id / column name if it errors (the script
looks for any string column containing '<svg').
"""
import argparse, os
import numpy as np
from src.evaluation.real_benchmark import gt_layers
from src.evaluation.layer_benchmark import gt_info


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=200); ap.add_argument("--out", default="data/raw/real_occ_svgs")
    ap.add_argument("--dataset", default="starvector/svg-stack"); ap.add_argument("--split", default="test"); ap.add_argument("--scan", type=int, default=20000)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    from datasets import load_dataset
    ds = load_dataset(a.dataset, split=a.split, streaming=True)
    kept = 0
    for i, row in enumerate(ds):
        if kept >= a.n or i >= a.scan: break
        svg = next((v for v in row.values() if isinstance(v, str) and "<svg" in v), None)
        if not svg or len(svg) > 20000: continue
        try:
            g = gt_layers(svg)
            if g is None: continue
            _, masks, _ = g
            _, vis = gt_info(("masks", masks))
            if not any(0.25 <= v < 0.9 for v in vis): continue          # need at least one genuinely occluded, still-recoverable shape
        except Exception:
            continue
        open(os.path.join(a.out, f"occ_{kept:04d}.svg"), "w", encoding="utf-8").write(svg); kept += 1
    print(f"kept {kept} of {i+1} scanned -> {a.out}")


if __name__ == "__main__":
    main()
