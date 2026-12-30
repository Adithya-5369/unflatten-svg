"""Train the hole decision (src/semantic/holes.py) on scenes mined by tools/shape_set/mine.py.

Every hole of a region that shows exactly one authored shape is one example: filled when that shape covers at least
80 % of the hole, open when at most 20 %; holes in between are left out. Files count equally, however many holes they
have. Scenes that nearly match an evaluation picture are dropped. Runs on the CPU in a few minutes. The scene and cache
files are pickles written by our own tools; never point this at pickles from anywhere else.

    python tools/holes/train.py --scenes <folder> --drop <evaluation cache.pkl> [...] --out holes.npz
"""

import argparse
import glob
import os
import pickle
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

N_FEATURES = 17


def fingerprint(rgb):
    return rgb[::16, ::16].mean(-1).astype(np.uint8).astype(np.int16)


def examples(job):
    path, prints = job
    from src.semantic.holes import enclosed, features

    out, dropped = [], 0
    with open(path, "rb") as fh:
        scenes = pickle.load(fh)
    for blob in scenes:
        d = pickle.loads(zlib.decompress(blob))
        if (np.abs(prints - d["print"].astype(np.int16)[None]).mean((1, 2)) < 1.5).any():
            dropped += 1
            continue
        vis = d["region"].astype(int)
        masks = np.unpackbits(d["masks"], count=d["n"] * vis.size).reshape(d["n"], *vis.shape).astype(bool)
        areas = np.bincount(vis[vis >= 0], minlength=len(d["sets"]))
        for j, shapes in enumerate(d["sets"]):
            if len(shapes) != 1 or areas[j] < 30:
                continue
            m = vis == j
            holes = enclosed(m)
            if not holes:
                continue
            cover = np.array([(masks[shapes[0]] & h).sum() / h.sum() for h in holes])
            clear = (cover <= 0.2) | (cover >= 0.8)
            if clear.any():
                x = features(m, holes, vis, areas, d["colors"], d["canvas"])[clear]
                out.append(np.c_[np.full(len(x), d["row"]), cover[clear] >= 0.8, x])
    return (np.concatenate(out) if out else np.zeros((0, 2 + N_FEATURES))), dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--drop", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import torch

    prints = []
    for f in a.drop:
        with open(f, "rb") as fh:
            prints += [fingerprint(it[1]) for it in pickle.load(fh)["items"]]
    jobs = [(f, np.array(prints)) for f in sorted(glob.glob(os.path.join(a.scenes, "*.pkl")))]
    with ProcessPoolExecutor(a.workers) as pool:
        got = list(pool.map(examples, jobs))
    data = np.concatenate([g[0] for g in got])
    row, y, x = data[:, 0].astype(int), data[:, 1].astype(np.float32), data[:, 2:].astype(np.float32)
    _, inv, count = np.unique(row, return_inverse=True, return_counts=True)
    w = (1 / count[inv]).astype(np.float32)
    print(f"{len(y)} holes, {len(count)} files, {sum(g[1] for g in got)} near-duplicates dropped")
    order = np.random.default_rng(0).permutation(np.unique(row))
    check = np.isin(row, order[: len(order) // 5])
    fit = ~check
    mean, std = x[fit].mean(0), x[fit].std(0) + 1e-6
    X, Y, C = torch.tensor((x - mean) / std), torch.tensor(y), torch.tensor(w)
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(N_FEATURES, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 32),
        torch.nn.Tanh(),
        torch.nn.Linear(32, 1),
    )
    epochs = 40
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    ids = torch.tensor(np.flatnonzero(fit))
    for _ in range(epochs):
        for q in ids[torch.randperm(len(ids))].split(512):
            loss = torch.nn.functional.binary_cross_entropy_with_logits(net(X[q])[:, 0], Y[q], reduction="none")
            opt.zero_grad()
            ((loss * C[q]).sum() / C[q].sum()).backward()
            opt.step()
        sched.step()
    p = [v.detach().numpy() for v in net.state_dict().values()]
    np.savez(a.out, mean=mean, std=std, w0=p[0], b0=p[1], w1=p[2], b1=p[3], w2=p[4], b2=p[5])
    from src.semantic.holes import continues

    prob = continues(x)
    same = (x[:, 11] > 0.5) & (x[:, 7] >= 0.6)
    rule = (~same & (x[:, 8] <= 0.3)).astype(float)

    def accuracy(v, k):
        return np.average((v[k] > 0.5) == (y[k] > 0.5), weights=w[k])

    for name, k in (("fitted files", fit), ("checking files", check)):
        full = accuracy(np.ones(len(y)), k)
        print(f"{name}: network {accuracy(prob, k):.3f}, rules {accuracy(rule, k):.3f}, always fill {full:.3f}")
    for lo in np.arange(0, 1, 0.1):
        k = check & (prob >= lo) & (prob < lo + 0.1)
        print(f"  predicted {lo:.1f}-{lo + 0.1:.1f}: filled {np.average(y[k], weights=w[k]):.2f} ({k.sum()} holes)")


if __name__ == "__main__":
    main()
