"""
Tune the few knobs on HALF of your real files, report on the OTHER half (never tune and test on the same files).
    python -m src.evaluation.sweep_real --svg-dir data/raw/real_occ_svgs
Stage 1 (fast, segmentation only): depth weights (w_sol, w_area) -> depth accuracy.
Stage 2 (renders): step_de x vis_iou_free -> SSIM / fragmentation / occluded IoU.
Writes data/results/best_config.json; then:  python -m src.evaluation.real_benchmark --svg-dir ... --config data/results/best_config.json
"""
import argparse, functools, glob, json, os
import numpy as np
from src.evaluation.real_benchmark import gt_layers, DEFAULT_CFG
from src.evaluation.layer_benchmark import evaluate, gt_info
from src.semantic import SemanticLayeredGenerator, classical_segments


def depth_counts(rgb, masks, w_sol, w_area):
    segs = classical_segments(rgb, w_sol=w_sol, w_area=w_area)
    full, vf = gt_info(("masks", masks))
    H, W = rgb.shape[:2]
    owner = -np.ones((H, W), int)
    for i, m in enumerate(masks): owner[m] = i
    lbl = -np.ones((H, W), int)
    for s in segs: lbl[s.mask] = s.id
    z = {s.id: s.z for s in segs}; match = {}
    for i in range(len(masks)):
        v = owner == i
        if v.sum() < 30 or vf[i] < 0.25: continue
        ids, cnt = np.unique(lbl[v], return_counts=True)
        if cnt.max() / v.sum() > 0.6: match[i] = int(ids[cnt.argmax()])
    ok = tot = 0
    for a in range(len(masks)):
        for b in range(a + 1, len(masks)):
            if a in match and b in match and match[a] != match[b] and (full[a] & full[b]).sum() > 20:
                tot += 1; ok += int(z[match[b]] > z[match[a]])
    return ok, tot


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--svg-dir", required=True); ap.add_argument("--out", default="data/results"); a = ap.parse_args()
    items = []
    for f in sorted(glob.glob(os.path.join(a.svg_dir, "*.svg"))):
        try:
            g = gt_layers(open(f, encoding="utf-8", errors="replace").read())
            if g: items.append((g[0], g[1]))
        except Exception:
            pass
    rng = np.random.default_rng(0); idx = rng.permutation(len(items)); half = len(items) // 2
    tune = [items[i] for i in idx[:half]]; test = [items[i] for i in idx[half:]]
    print(f"{len(items)} usable files -> tune {len(tune)} / test {len(test)}")
    # ---- stage 1: depth
    def depth_acc(data, ws, wa):
        o = t = 0
        for rgb, masks in data:
            a_, b_ = depth_counts(rgb, masks, ws, wa); o += a_; t += b_
        return o / max(t, 1), t
    grid = [(ws, wa) for ws in (0.0, 1.0, 2.0) for wa in (0.0, 0.5, 1.0, 2.0, 4.0) if ws + wa > 0]
    res = {g: depth_acc(tune, *g)[0] for g in grid}
    for g, v in sorted(res.items(), key=lambda kv: -kv[1])[:6]: print(f"  depth w_sol={g[0]} w_area={g[1]} -> {v:.3f}")
    ws, wa = max(res, key=res.get)
    # ---- stage 2: fidelity knobs (uses the chosen depth weights)
    def fid(data, step, vf_):
        gen = SemanticLayeredGenerator(segmenter=functools.partial(classical_segments, w_sol=ws, w_area=wa, step_de=step), vis_iou_free=vf_)
        rows = [evaluate(gen.generate(r)["svg"], r, ("masks", m)) for r, m in data]
        return {k: float(np.nanmean([x[k] for x in rows])) for k in ("recon_ssim", "fragmentation", "full_iou_occluded")}
    best, best_score = None, -1e9
    for step in (3.0, 5.0, 8.0):
        for vf_ in (0.97, 0.985, 0.995, 0.999):
            m = fid(tune, step, vf_)
            score = m["recon_ssim"] + 0.5 * m["full_iou_occluded"] - 0.05 * m["fragmentation"]
            print(f"  step_de={step} vis_iou_free={vf_} -> {m}  score={score:.4f}")
            if score > best_score: best, best_score = {"step_de": step, "vis_iou_free": vf_}, score
    cfg = {"w_sol": ws, "w_area": wa, **best}
    print("\nchosen on TUNE half:", cfg)
    print("TEST half, chosen :", fid(test, cfg["step_de"], cfg["vis_iou_free"]), "depth", depth_acc(test, ws, wa))
    print("TEST half, default:", fid(test, DEFAULT_CFG["step_de"], DEFAULT_CFG["vis_iou_free"]), "depth", depth_acc(test, DEFAULT_CFG["w_sol"], DEFAULT_CFG["w_area"]))
    os.makedirs(a.out, exist_ok=True); json.dump(cfg, open(os.path.join(a.out, "best_config.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
