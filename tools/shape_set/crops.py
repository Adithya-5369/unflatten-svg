"""Turn mined scenes into fixed-size training crops, stored as memory-mapped arrays.

    python tools/shape_set/crops.py --scenes <folder> --out <folder> [--exclude <dev_bench cache> ...]

Scenes whose 16 x 16 fingerprint nearly matches an evaluation picture are dropped. Every region gives one crop; regions
showing several shapes, or hiding part of a shape, give more (they are the point of the network and rarer). Outputs
x.npy (n, N, N, 7) uint8, y.npy (n, K, N, N / 8) packed bits, meta.npy (n, 3): crop side, number of shapes, scene row.
"""

import argparse
import glob
import os
import pickle
import sys
import zlib
from multiprocessing import Pool

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from src.semantic.shape_set import K, N, _warp, crop, layers_of, window  # noqa: E402

PRINTS = None


def _init(prints):
    global PRINTS
    PRINTS = prints


def unpack(blob):
    """The scene dict of one mined blob, with "region" as int32 and "masks" as a bool array."""
    s = pickle.loads(zlib.decompress(blob))
    shape = s["region"].shape
    s["region"] = s["region"].astype(np.int32)
    bits = np.unpackbits(s["masks"])[: s["n"] * shape[0] * shape[1]]
    s["masks"] = bits.reshape(s["n"], *shape).astype(bool)
    return s


def scene_crops(s, rng, max_plain=7):
    """Crops (x, y bits, side, number of shapes) of one scene."""
    region, masks = s["region"], s["masks"]
    flat, edge = layers_of(region, s["colors"], s["canvas"])
    out, regs = [], [j for j, v in enumerate(s["sets"]) if v]
    rng.shuffle(regs)
    n_plain = 0
    for j in regs[:60]:
        own = region == j
        gt = sorted(s["sets"][j], key=lambda i: -masks[i].sum())[:K]
        hidden = sum(int((masks[i] & ~own).sum()) for i in gt) > 0.05 * own.sum()
        special = len(gt) > 1 or hidden
        if not special:
            n_plain += 1
            if n_plain > max_plain:
                continue
        ys, xs = np.nonzero(own)
        box = (xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1)
        for _ in range((3 if len(gt) > 1 else 2) if special else 1):
            win = window(box, scale=rng.uniform(1.7, 2.4), pad=rng.uniform(8, 18))
            y = [_warp(masks[i].astype(np.uint8) * 255, win) > 127 for i in gt]
            y = [m for m in y if m.any()]
            full = np.zeros((K, N, N), np.uint8)
            for q, m in enumerate(y):
                full[q] = m
            out.append((crop(region, s["colors"], flat, edge, j, win), np.packbits(full, -1), win[2], len(y)))
    return out


def _file(job):
    path, seed = job
    rng = np.random.default_rng(seed)
    res, dropped = [], 0
    with open(path, "rb") as fh:
        blobs = pickle.load(fh)
    for b in blobs:
        s = unpack(b)
        if PRINTS is not None and (np.abs(PRINTS - s["print"].astype(np.int16)[None]).mean((1, 2)) < 1.5).any():
            dropped += 1
            continue
        res += [(*c, s["row"]) for c in scene_crops(s, rng)]
    if not res:
        return None, dropped
    x, y, side, n, row = zip(*res)
    return (np.array(x), np.array(y), np.array([side, n, row], np.float32).T), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", nargs="*", default=[], help="dev_bench caches of every evaluation set")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    prints = []
    for f in a.exclude:
        with open(f, "rb") as fh:
            prints += [it[1][::16, ::16].mean(-1).astype(np.uint8).astype(np.int16) for it in pickle.load(fh)["items"]]
    prints = np.array(prints) if prints else None
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.scenes, "scenes_*.pkl")))
    parts, n, dropped = [], 0, 0
    keys = (("x", "x"), ("y", "y"), ("meta", "m"))
    with Pool(a.workers, initializer=_init, initargs=(prints,)) as pool:
        for q, (got, d) in enumerate(pool.imap(_file, [(f, i) for i, f in enumerate(files)])):
            dropped += d
            if got is None:
                continue
            for (_, key), v in zip(keys, got):
                np.save(os.path.join(a.out, f"part_{q:03d}_{key}.npy"), v)
            parts.append((q, len(got[0])))
            n += len(got[0])
    for name, key in keys:
        first = np.load(os.path.join(a.out, f"part_{parts[0][0]:03d}_{key}.npy"))
        big = np.lib.format.open_memmap(os.path.join(a.out, name + ".npy"), "w+", first.dtype, (n, *first.shape[1:]))
        at = 0
        for q, c in parts:
            path = os.path.join(a.out, f"part_{q:03d}_{key}.npy")
            big[at : at + c] = np.load(path)
            os.remove(path)
            at += c
        big.flush()
        del big
    meta = np.load(os.path.join(a.out, "meta.npy"))
    per_region = np.bincount(meta[:, 1].astype(int))
    print(f"{n} crops, {dropped} near-duplicate scenes dropped, shapes per region: {per_region}")


if __name__ == "__main__":
    main()
