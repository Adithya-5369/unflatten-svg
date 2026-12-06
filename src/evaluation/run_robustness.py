"""python -m src.evaluation.run_robustness --n 60
Three synthetic regimes that mimic real data: random z-order, ARTIST z-order (big first), GRADIENT fills.
Compares: visible_trace | ours_v1 (old settings) | ours_v2 (hybrid depth + band merge + fidelity guard)."""
import argparse, functools, json
import numpy as np
from src.evaluation.layer_benchmark import random_scene, artist_scene, gradient_scene, draw_scene, evaluate, visible_trace_svg
from src.semantic import SemanticLayeredGenerator, classical_segments

MODES = {"random_order": random_scene, "artist_order": artist_scene, "gradient_fills": gradient_scene}


def gens():
    v1 = SemanticLayeredGenerator(segmenter=functools.partial(classical_segments, merge_bands=False, w_sol=2.0, w_area=0.0), vis_iou_free=0.965, gradients=True)
    v2 = SemanticLayeredGenerator()
    return {"ours_v1": v1, "ours_v2": v2}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=60); ap.add_argument("--seed", type=int, default=11); a = ap.parse_args()
    G = gens(); out = {}
    for mode, fn in MODES.items():
        rng = np.random.default_rng(a.seed); rows = {"visible_trace": [], "ours_v1": [], "ours_v2": []}
        for _ in range(a.n):
            shapes = fn(rng, int(rng.integers(3, 7))); rgb = draw_scene(shapes)
            rows["visible_trace"].append(evaluate(visible_trace_svg(rgb), rgb, shapes))
            for k, g in G.items(): rows[k].append(evaluate(g.generate(rgb)["svg"], rgb, shapes))
        out[mode] = {k: {m: round(float(np.nanmean([r[m] for r in v])), 3) for m in ("recon_ssim", "full_iou_occluded", "z_acc", "fragmentation")} for k, v in rows.items()}
        print(f"\n== {mode} (n={a.n})"); [print(f"  {k:14s}", v) for k, v in out[mode].items()]
    json.dump(out, open("data/results/robustness.json", "w"), indent=1)


if __name__ == "__main__":
    main()
