"""Train the shape-set network and export it to ONNX for the CPU.

A small U-Net reads one region crop (see src/semantic/shape_set.py) and returns K whole-shape masks with K
confidences. The K outputs are an unordered set: each training step first matches outputs to authored shapes
(Hungarian matching, as in DETR and in layered image generators), then applies mask losses to matched outputs and
teaches the confidence to equal the mask's IoU (0 for unmatched outputs).

    python tools/shape_set/train.py --data <crops folder> --out <folder> [--minutes 90]
"""

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, ROOT)
from src.semantic.shape_set import CHANNELS, K, N  # noqa: E402


def conv(i, o, k=3, d=1):
    return nn.Sequential(nn.Conv2d(i, o, k, padding=d * (k // 2), dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU())


class Res(nn.Module):
    """Residual block of two convolutions."""

    def __init__(self, c, d=1):
        super().__init__()
        self.a = conv(c, c, 3, d)
        self.b = nn.Sequential(nn.Conv2d(c, c, 3, padding=1, bias=False), nn.BatchNorm2d(c))

    def forward(self, x):
        return F.relu(x + self.b(self.a(x)))


class ShapeSetNet(nn.Module):
    """U-Net with K mask logits and K confidence logits."""

    def __init__(self, w=(24, 40, 72, 112, 160)):
        super().__init__()
        self.stem = conv(CHANNELS, w[0])
        self.enc = nn.ModuleList([nn.Sequential(Res(c), Res(c)) for c in w])
        self.down = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(w[i], w[i + 1], 2, 2, bias=False), nn.BatchNorm2d(w[i + 1]), nn.ReLU())
                for i in range(4)
            ]
        )
        self.mid = nn.Sequential(Res(w[4], 2), Res(w[4]))
        self.up = nn.ModuleList([conv(w[i + 1], w[i], 1) for i in range(4)])
        self.dec = nn.ModuleList([nn.Sequential(conv(2 * w[i], w[i]), Res(w[i])) for i in range(4)])
        self.mask = nn.Conv2d(w[0], K, 1)
        self.conf = nn.Sequential(nn.Linear(w[4] + w[0], 128), nn.ReLU(), nn.Linear(128, K))

    def forward(self, x):
        x = self.stem(x)
        skips = []
        for i in range(5):
            x = self.enc[i](x)
            if i < 4:
                skips.append(x)
                x = self.down[i](x)
        x = self.mid(x)
        deep = x.mean((2, 3))
        for i in (3, 2, 1, 0):
            x = F.interpolate(self.up[i](x), scale_factor=2.0, mode="nearest")
            x = self.dec[i](torch.cat([x, skips[i]], 1))
        return self.mask(x), self.conf(torch.cat([deep, x.mean((2, 3))], 1))


class Export(nn.Module):
    """The network with probabilities as outputs, for ONNX."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        m, c = self.net(x)
        return torch.sigmoid(m), torch.sigmoid(c)


def features(raw, side):
    """Same as shape_set.features, on the GPU. raw: (n, N, N, 7) uint8 tensor."""
    raw = raw.float() / 255.0
    own = raw[..., :1]
    colour = (raw[..., 1:4] * own).sum((1, 2), keepdim=True) / own.sum((1, 2), keepdim=True).clamp(min=1e-3)
    outside = (((raw[..., 5:6] - 128 / 255).abs() < 0.004) & (raw[..., 1:4].sum(-1, keepdim=True) == 0)).float()
    scale = (torch.log2(side / 64.0) / 3.0).view(-1, 1, 1, 1).expand_as(own)
    parts = [own, raw[..., 1:4] - colour, raw[..., 4:5], raw[..., 5:6] * (1 - outside), raw[..., 6:7], outside, scale]
    return torch.cat(parts, -1).permute(0, 3, 1, 2)


def augment(x, y):
    """Random flips, quarter turns and colour changes (channel order, sign, strength) for a whole batch."""
    if torch.rand(()) < 0.5:
        x, y = x.flip(3), y.flip(3)
    r = int(torch.randint(0, 4, ()))
    if r:
        x, y = torch.rot90(x, r, (2, 3)), torch.rot90(y, r, (2, 3))
    n = len(x)
    colour = x[:, 1:4][:, torch.randperm(3)]
    sign = torch.randint(0, 2, (n, 1, 1, 1), device=x.device) * 2 - 1
    gain = (0.6 + 0.8 * torch.rand(n, 1, 1, 1, device=x.device)) * sign
    return torch.cat([x[:, :1], (colour * gain).clamp(-1, 1), x[:, 4:]], 1), y


def match(logits, conf, y):
    """Hungarian matching. Returns (batch index, output index, target index) of matched pairs."""
    p = logits.detach().float().sigmoid().flatten(2)
    t = y.flatten(2)
    area = p.sum(2)[:, :, None] + t.sum(2)[:, None]
    dice = 1 - (2 * p @ t.transpose(1, 2) + 1) / (area + 1)
    l1 = (p.sum(2)[:, :, None] + t.sum(2)[:, None] - 2 * p @ t.transpose(1, 2)) / p.shape[2]
    cost = (dice + 2 * l1 - 0.3 * conf.detach().float().sigmoid()[:, :, None]).cpu().numpy()
    count = (t.sum(2) > 0).sum(1).cpu().numpy()  # shapes are stored first, empty slots last
    b, o, g = [], [], []
    for i, c in enumerate(cost):
        r, q = linear_sum_assignment(c[:, : count[i]])
        b += [i] * len(r)
        o += r.tolist()
        g += q.tolist()
    return b, o, g


def losses(logits, conf, y, weight):
    b, o, g = match(logits, conf, y)
    m, t = logits[b, o].float(), y[b, g]
    w = weight[b]
    bce = (F.binary_cross_entropy_with_logits(m, t, reduction="none") * w).sum((1, 2)) / w.sum((1, 2)).clamp(min=1)
    p = m.sigmoid() * w
    t = t * w
    dice = 1 - (2 * (p * t).sum((1, 2)) + 1) / (p.sum((1, 2)) + t.sum((1, 2)) + 1)
    hard = p > 0.5
    iou = ((hard & (t > 0.5)).sum((1, 2)) / (hard | (t > 0.5)).sum((1, 2)).clamp(min=1)).float()
    target = torch.zeros_like(conf, dtype=torch.float32)
    target[b, o] = iou
    conf_loss = F.binary_cross_entropy_with_logits(conf.float(), target)
    return (2 * bce + dice).mean() + conf_loss, iou, torch.tensor(b, device=iou.device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--minutes", type=float, default=90)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--init", default=None)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    X = np.load(os.path.join(a.data, "x.npy"), mmap_mode="r")
    Y = np.load(os.path.join(a.data, "y.npy"), mmap_mode="r")
    meta = np.load(os.path.join(a.data, "meta.npy"))
    meta = meta[: len(X)]
    row = meta[:, 2].astype(int)
    val = np.flatnonzero(row % 50 == 0)  # held back by file, never trained on
    train = np.flatnonzero(row % 50 != 0)
    p = np.where(meta[train, 1] > 1, 3.0, 1.0)  # regions with several shapes are rare and matter most
    cum = np.cumsum(p / p.sum())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = ShapeSetNet().to(dev)
    if a.init:
        net.load_state_dict(torch.load(a.init, map_location=dev, weights_only=True))
    ema = ShapeSetNet().to(dev)
    ema.load_state_dict(net.state_dict())
    weights = sum(q.numel() for q in net.parameters()) / 1e6
    print(f"{len(train)} training and {len(val)} check crops, {weights:.2f} M weights")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    scaler = torch.amp.GradScaler(dev)

    import queue
    import threading

    q = queue.Queue(12)
    stop = threading.Event()

    def feed(seed):
        r = np.random.default_rng(seed)
        while not stop.is_set():
            idx = np.sort(train[np.searchsorted(cum, r.random(a.batch)).clip(0, len(train) - 1)])
            x = torch.from_numpy(X[idx]).pin_memory()
            y = torch.from_numpy(np.unpackbits(Y[idx], axis=-1)).pin_memory()
            try:
                q.put((x, y, torch.from_numpy(meta[idx, 0])), timeout=30)
            except queue.Full:
                continue

    for s in range(4):
        threading.Thread(target=feed, args=(s,), daemon=True).start()

    def check(model):
        model.eval()
        ious, n_ok, total = [], 0, 0
        sel = val if len(val) <= 6000 else np.sort(rng.choice(val, 6000, replace=False))
        multi = []
        with torch.no_grad():
            for at in range(0, len(sel), 128):
                idx = sel[at : at + 128]
                x = features(torch.from_numpy(X[idx]).to(dev), torch.from_numpy(meta[idx, 0]).to(dev))
                y = torch.from_numpy(np.unpackbits(Y[idx], axis=-1)).to(dev).float()
                with torch.autocast(dev, dtype=torch.float16):
                    m, c = model(x)
                _, iou, b = losses(m, c, y, 1 - x[:, 7].float())
                ious.append(iou.cpu())
                multi.append(torch.from_numpy(meta[idx, 1]).to(dev)[b].cpu() > 1)
                n = (c.float().sigmoid() > 0.5).sum(1).cpu().numpy()
                n_ok += int((n == meta[idx, 1]).sum())
                total += len(idx)
        i, mu = torch.cat(ious), torch.cat(multi)
        model.train()
        return float(i.mean()), float(i[mu].mean()), float((i > 0.9).float().mean()), n_ok / total

    t0, step, run = time.time(), 0, 0.0
    end = a.minutes * 60
    best = 0.0
    next_check = 300
    while time.time() - t0 < end:
        frac = (time.time() - t0) / end
        lr = a.lr * min(1, (step + 1) / 500) * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        x, y, side = q.get()
        x = features(x.to(dev, non_blocking=True), side.to(dev))
        y = y.to(dev, non_blocking=True).float()
        x, y = augment(x, y)
        with torch.autocast(dev, dtype=torch.float16):
            m, c = net(x)
        loss, _, _ = losses(m, c, y, 1 - x[:, 7].float())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        run = 0.99 * run + 0.01 * float(loss.detach()) if step > 1 else float(loss.detach())
        with torch.no_grad():
            d = min(0.999, step / (step + 100))
            for e, v in zip(ema.state_dict().values(), net.state_dict().values()):
                if e.dtype.is_floating_point:
                    e.lerp_(v, 1 - d)
                else:
                    e.copy_(v)
        if time.time() - t0 > next_check or time.time() - t0 >= end:
            next_check += 300
            iou, multi, good, count = check(ema)
            print(
                f"{(time.time() - t0) / 60:5.1f} min step {step} loss {run:.3f} | check: IoU {iou:.3f}, "
                f"in shared regions {multi:.3f}, share over 0.9 {good:.3f}, right count {count:.3f}",
                flush=True,
            )
            if iou >= best:
                best = iou
                torch.save(ema.state_dict(), os.path.join(a.out, "shape_set.pt"))
    stop.set()
    ema.load_state_dict(torch.load(os.path.join(a.out, "shape_set.pt"), map_location=dev, weights_only=True))
    export(ema.cpu().eval(), os.path.join(a.out, "shape_set.onnx"))
    print("exported", flush=True)
    os._exit(0)


def export(net, path):
    """Write the network with probability outputs to ONNX (batch size free)."""
    torch.onnx.export(
        Export(net).eval(),
        (torch.zeros(2, CHANNELS, N, N),),
        path,
        input_names=["x"],
        output_names=["mask", "conf"],
        dynamic_axes={"x": {0: "n"}, "mask": {0: "n"}, "conf": {0: "n"}},
        opset_version=13,
    )


if __name__ == "__main__":
    main()
