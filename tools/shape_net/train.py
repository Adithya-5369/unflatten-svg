"""Train the small shape classifier and export it to ONNX for CPU / browser use.

The network predicts the shape class (see ``data.CLASSES``) and the corner count from an N x N mask. Training data
is generated on the fly by ``data.sample``; it uses a GPU if present and takes a few minutes. Writes
src/semantic/models/shape_net.onnx and a PyTorch state dict (shape_net.pt) next to this script.

usage: python train.py [n_train] [epochs]
"""

import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import CLASSES, N, sample  # noqa: E402  (data.py lives next to this script)

OUT = os.path.join(HERE, "..", "..", "src", "semantic", "models")
NC = 21  # corner count 0..20 (stars count both tips and dents)


def _gen(args):
    """Generate ``count`` examples from one seed. Returns (inputs as uint8, class labels, corner labels)."""
    seed, count = args
    rng = np.random.default_rng(seed)
    real_path = os.path.join(HERE, "real_free.npy")
    real = np.load(real_path) if os.path.exists(real_path) else None
    inputs, labels, corners = [], [], []
    while len(inputs) < count:
        x, y, c = sample(rng, real)
        if x is None:
            continue
        inputs.append((x * 255).astype(np.uint8))
        labels.append(y)
        corners.append(min(c, NC - 1))
    return np.array(inputs), np.array(labels), np.array(corners)


def make(n, seed0):
    """Generate about ``n`` examples in 32 seeded chunks (seeds seed0 .. seed0 + 31) on a process pool."""
    chunks = [(seed0 + i, n // 32) for i in range(32)]
    with Pool(min(12, os.cpu_count() or 4)) as pool:
        parts = pool.map(_gen, chunks)
    return [np.concatenate([part[i] for part in parts]) for i in range(3)]


class Net(nn.Module):
    """Small CNN with two heads: shape class logits and corner-count logits."""

    def __init__(self):
        super().__init__()

        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        # The attribute names (f, cls, cor) are the keys of the saved state dict; keep them.
        self.f = nn.Sequential(
            blk(1, 24),
            blk(24, 24),
            nn.MaxPool2d(2),
            blk(24, 48),
            blk(48, 48),
            nn.MaxPool2d(2),
            blk(48, 96),
            blk(96, 96),
            nn.MaxPool2d(2),
            blk(96, 128),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        self.cls = nn.Linear(128, len(CLASSES))
        self.cor = nn.Linear(128, NC)

    def forward(self, x):
        h = self.f(x)
        return self.cls(h), self.cor(h)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120000
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    t = time.time()
    X_train, Y_train, C_train = make(n, 1000)
    X_val, Y_val, C_val = make(n // 10, 900000)
    print("data", X_train.shape, np.bincount(Y_train), round(time.time() - t), "s", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (n // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    X_train_t = torch.tensor(X_train).float().div(255).unsqueeze(1)
    Y_train_t = torch.tensor(Y_train)
    C_train_t = torch.tensor(C_train)
    X_val_t = torch.tensor(X_val).float().div(255).unsqueeze(1).to(dev)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n - 255, 256):
            idx = perm[i : i + 256]
            x = X_train_t[idx].to(dev)
            # Random flips and transposes: shape classes and corner counts do not depend on orientation.
            if torch.rand(1).item() < 0.5:
                x = x.flip(3)
            if torch.rand(1).item() < 0.5:
                x = x.transpose(2, 3)
            class_logits, corner_logits = net(x)
            loss = ce(class_logits, Y_train_t[idx].to(dev)) + 0.5 * ce(corner_logits, C_train_t[idx].to(dev))
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        net.eval()
        with torch.no_grad():
            pred_class, pred_corners = [], []
            for i in range(0, len(X_val_t), 1024):
                class_logits, corner_logits = net(X_val_t[i : i + 1024])
                pred_class.append(class_logits.argmax(1).cpu())
                pred_corners.append(corner_logits.argmax(1).cpu())
            pred_class, pred_corners = torch.cat(pred_class).numpy(), torch.cat(pred_corners).numpy()
        acc = (pred_class == Y_val).mean()
        corner_acc = (pred_corners == C_val)[C_val > 0].mean()
        per_class = {CLASSES[k]: round(float((pred_class[Y_val == k] == k).mean()), 3) for k in range(len(CLASSES))}
        print(f"epoch {ep} loss {loss.item():.3f} val acc {acc:.4f} corners {corner_acc:.3f} {per_class}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    net.cpu().eval()
    torch.onnx.export(
        net,
        torch.zeros(1, 1, N, N),
        os.path.join(OUT, "shape_net.onnx"),
        input_names=["mask"],
        output_names=["kind", "corners"],
        dynamic_axes={"mask": {0: "b"}, "kind": {0: "b"}, "corners": {0: "b"}},
        opset_version=17,
        dynamo=False,
    )
    torch.save(net.state_dict(), os.path.join(HERE, "shape_net.pt"))
    print("saved", os.path.getsize(os.path.join(OUT, "shape_net.onnx")) // 1024, "KB")


if __name__ == "__main__":
    main()
