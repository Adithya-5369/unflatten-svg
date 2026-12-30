"""Mine training data for the shape-set network from the SVG-Stack training split.

Every file is rendered at 256 x 256 px and cut into visible colour regions by the converter's own front end
(DesignerPro._regions). Each region is paired with the authored shapes whose visible pixels it holds: one shape in the
simple case, several when touching shapes share a colour. The authored whole shapes, hidden parts included, are the
target. Files the benchmark filter rejects (strokes, text, images, clips) are skipped.

    python tools/shape_set/mine.py --parquet <train-00000.parquet> --out <folder> [--start 0] [--rows 60000]

Writes one pickle per 2,000 rows: a list of zlib-compressed scenes, see ``pack``.
"""

import argparse
import os
import pickle
import sys
import time
import warnings
import zlib
from multiprocessing import Pool

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)


def assign(regs, masks, min_part=0.5):
    """For each region, the indices of the authored shapes it shows.

    A shape belongs to the region holding most (`min_part`) of its visible pixels; shapes less than 10 % visible, or
    with fewer than 12 visible pixels, are left out because nothing in the image speaks for them.
    """
    owner = np.full(masks[0].shape, -1, np.int32)
    for i, m in enumerate(masks):
        owner[m] = i
    region = np.full(masks[0].shape, -1, np.int32)
    for j, r in enumerate(regs):
        region[r["mask"]] = j
    sets = [[] for _ in regs]
    for i, m in enumerate(masks):
        vis = owner == i
        n = int(vis.sum())
        if n < 12 or n < 0.1 * m.sum():
            continue
        hit = np.bincount(region[vis] + 1, minlength=len(regs) + 1)
        j = int(hit[1:].argmax()) if len(regs) else -1
        if j >= 0 and hit[j + 1] >= min_part * n:
            sets[j].append(i)
    return region, sets


def colours(rgb, regs):
    """Median colour of every region (uint8, one row per region)."""
    return np.array([np.median(rgb[r["mask"]], 0) for r in regs], np.uint8).reshape(-1, 3)


def pack(rgb, regs, masks, row):
    """A scene as a small zlib blob: region map, region colours, canvas colour, authored masks, shape sets."""
    region, sets = assign(regs, masks)
    if not any(sets):
        return None
    bare = region < 0
    canvas = np.median(rgb[bare], 0).astype(np.uint8) if bare.any() else np.array([255, 255, 255], np.uint8)
    small = rgb[::16, ::16].mean(-1).astype(np.uint8)  # fingerprint, to drop near-duplicates of evaluation files
    return zlib.compress(
        pickle.dumps(
            {
                "row": row,
                "region": region.astype(np.int16),
                "colors": colours(rgb, regs),
                "canvas": canvas,
                "masks": np.packbits(np.array(masks), axis=None),
                "n": len(masks),
                "sets": sets,
                "print": small,
            }
        ),
        6,
    )


def one(job):
    row, svg = job
    from src.evaluation.real_benchmark import gt_layers
    from src.semantic.designer_pro import DesignerPro

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gt = gt_layers(svg)
            if gt is None:
                return None
            regs = DesignerPro()._regions(gt[0])[0]
            if not regs or len(regs) > 150:
                return None
            return pack(gt[0], regs, gt[1], row)
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--rows", type=int, default=60000)
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    import pyarrow.parquet as pq

    os.makedirs(a.out, exist_ok=True)
    col = pq.read_table(a.parquet, columns=["Svg"]).column("Svg")
    t0, kept = time.time(), 0
    with Pool(a.workers) as pool:
        for lo in range(a.start, min(a.start + a.rows, len(col)), 2000):
            path = os.path.join(a.out, f"scenes_{lo:06d}.pkl")
            if os.path.exists(path):
                continue
            jobs = [(lo + q, v) for q, v in enumerate(col[lo : lo + 2000].to_pylist()) if v and len(v) <= 20000]
            got = [r for r in pool.imap_unordered(one, jobs, chunksize=8) if r]
            with open(path, "wb") as fh:
                pickle.dump(got, fh)
            kept += len(got)
            print(f"rows {lo}-{lo + 2000}: {len(got)} scenes, {kept} in total, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
