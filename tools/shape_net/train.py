"""Train the small shape classifier (GPU if present, a few minutes), export it to ONNX for CPU / browser use.
usage: python train.py [n_train] [epochs]"""
import os, sys, time
import numpy as np, torch, torch.nn as nn
from multiprocessing import Pool
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from data import CLASSES, N, sample

OUT = os.path.join(HERE, "..", "..", "src", "semantic", "models")
NC = 21                                                     # corner count 0..20 (stars count both tips and dents)


def _gen(args):
    seed, k = args
    rng = np.random.default_rng(seed)
    real = np.load(os.path.join(HERE, "real_free.npy")) if os.path.exists(os.path.join(HERE, "real_free.npy")) else None
    X, Y, C = [], [], []
    while len(X) < k:
        x, y, c = sample(rng, real)
        if x is None:
            continue
        X.append((x * 255).astype(np.uint8)); Y.append(y); C.append(min(c, NC - 1))
    return np.array(X), np.array(Y), np.array(C)


def make(n, seed0):
    chunks = [(seed0 + i, n // 32) for i in range(32)]
    with Pool(min(12, os.cpu_count() or 4)) as p:
        parts = p.map(_gen, chunks)
    return [np.concatenate([q[i] for q in parts]) for i in range(3)]


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))
        self.f = nn.Sequential(blk(1, 24), blk(24, 24), nn.MaxPool2d(2), blk(24, 48), blk(48, 48), nn.MaxPool2d(2),
                               blk(48, 96), blk(96, 96), nn.MaxPool2d(2), blk(96, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.cls = nn.Linear(128, len(CLASSES))
        self.cor = nn.Linear(128, NC)

    def forward(self, x):
        h = self.f(x)
        return self.cls(h), self.cor(h)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 120000
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    t = time.time()
    Xtr, Ytr, Ctr = make(n, 1000)
    Xva, Yva, Cva = make(n // 10, 900000)
    print("data", Xtr.shape, np.bincount(Ytr), round(time.time() - t), "s", flush=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    net = Net().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (n // 256)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    Xt = torch.tensor(Xtr).float().div(255).unsqueeze(1); Yt = torch.tensor(Ytr); Ct = torch.tensor(Ctr)
    Xv = torch.tensor(Xva).float().div(255).unsqueeze(1).to(dev)
    ce = nn.CrossEntropyLoss(label_smoothing=0.05)
    for ep in range(epochs):
        net.train(); perm = torch.randperm(n)
        for i in range(0, n - 255, 256):
            idx = perm[i:i + 256]
            x = Xt[idx].to(dev)
            if torch.rand(1).item() < 0.5:
                x = x.flip(3)
            if torch.rand(1).item() < 0.5:
                x = x.transpose(2, 3)
            a, b = net(x)
            loss = ce(a, Yt[idx].to(dev)) + 0.5 * ce(b, Ct[idx].to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            pa, pb = [], []
            for i in range(0, len(Xv), 1024):
                a, b = net(Xv[i:i + 1024]); pa.append(a.argmax(1).cpu()); pb.append(b.argmax(1).cpu())
            pa, pb = torch.cat(pa).numpy(), torch.cat(pb).numpy()
        acc = (pa == Yva).mean(); cacc = (pb == Cva)[Cva > 0].mean()
        per = {CLASSES[k]: round(float((pa[Yva == k] == k).mean()), 3) for k in range(len(CLASSES))}
        print(f"epoch {ep} loss {loss.item():.3f} val acc {acc:.4f} corners {cacc:.3f} {per}", flush=True)
    os.makedirs(OUT, exist_ok=True)
    net.cpu().eval()
    torch.onnx.export(net, torch.zeros(1, 1, N, N), os.path.join(OUT, "shape_net.onnx"), input_names=["mask"],
                      output_names=["kind", "corners"], dynamic_axes={"mask": {0: "b"}, "kind": {0: "b"}, "corners": {0: "b"}},
                      opset_version=17, dynamo=False)
    torch.save(net.state_dict(), os.path.join(HERE, "shape_net.pt"))  # (cuda memory is shared with other runs)
    print("saved", os.path.getsize(os.path.join(OUT, "shape_net.onnx")) // 1024, "KB")


if __name__ == "__main__":
    main()
