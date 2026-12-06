"""python -m src.evaluation.run_layer_benchmark --n 100 --out data/results/layer_benchmark"""
import argparse, json, os
import numpy as np
from src.evaluation.layer_benchmark import random_scene, tree_scene, draw_scene, evaluate, visible_trace_svg, reveal_eval
from src.evaluation.stats import paired_report
from src.semantic import SemanticLayeredGenerator, StubLabeler


def tree_rule(seg, rgb):
    r, g, b = seg.color
    green = g > r + 25 and g > b + 25 and g < 150          # dark-green crown (the lighter flat ground must NOT match)
    brown = r > 90 and 60 < g < 110 and b < 70
    return {"tree": 0.95 if (green or brown) else 0.05}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=100); ap.add_argument("--out", default="data/results/layer_benchmark"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(7)
    full, noam = SemanticLayeredGenerator(amodal=True), SemanticLayeredGenerator(amodal=False)
    rows = {"visible_trace": [], "ours_no_amodal": [], "ours_full": []}
    for i in range(a.n):
        shapes = random_scene(rng, int(rng.integers(3, 7)))
        rgb = draw_scene(shapes)
        tr = visible_trace_svg(rgb); na = noam.generate(rgb)["svg"]; r = full.generate(rgb)
        rows["visible_trace"].append({**evaluate(tr, rgb, shapes), **reveal_eval(tr, shapes)})
        rows["ours_no_amodal"].append({**evaluate(na, rgb, shapes), **reveal_eval(na, shapes)})
        rows["ours_full"].append({**evaluate(r["svg"], rgb, shapes), **reveal_eval(r["svg"], shapes)})
        if i == 0:
            open(f"{a.out}/example_ours.svg", "w").write(r["svg"]); open(f"{a.out}/example_trace.svg", "w").write(visible_trace_svg(rgb))
    metrics = ["recon_l1", "recon_ssim", "full_iou_all", "full_iou_occluded", "recovered_at_0_9", "fragmentation", "z_acc", "iou_vis25_50", "iou_vis50_90", "iou_vis90_100", "reveal_l1"]
    rep = {}
    for base in ("visible_trace", "ours_no_amodal"):
        for m in metrics:
            rep[f"ours_full_vs_{base}:{m}"] = paired_report([r[m] for r in rows["ours_full"]], [r[m] for r in rows[base]], m)
    # tree-or-not test (stub labeler => verifies plumbing only; CLIP path needs HF weights)
    tg = SemanticLayeredGenerator(labeler=StubLabeler(tree_rule), queries=["tree"]); ok = tot = 0
    for _ in range(30):
        shapes = tree_scene(rng); rgb = draw_scene(shapes); r = tg.generate(rgb)
        g = [x for x in r["groups"] if x["query"] == "tree"]; tot += 1
        ok += int(len(g) == 1 and len(g[0]["member_ids"]) == 2 and 'data-object="tree"' in r["svg"])      # trunk + crown + fruit? -> see doc
    rep["tree_grouping_exact"] = f"{ok}/{tot}"
    json.dump({"per_method_mean": {k: {m: float(np.nanmean([r[m] for r in v])) for m in metrics} for k, v in rows.items()}, "paired": rep}, open(f"{a.out}/report.json", "w"), indent=1)
    print(json.dumps({k: {m: round(float(np.nanmean([r[m] for r in v])), 3) for m in metrics} for k, v in rows.items()}, indent=1))
    for k, v in rep.items():
        if isinstance(v, dict) and k.startswith("ours_full_vs_visible_trace") and v["metric"] in ("full_iou_occluded", "full_iou_all", "recovered_at_0_9", "fragmentation", "z_acc", "recon_ssim", "iou_vis25_50", "iou_vis50_90", "reveal_l1"):
            print(k, "diff=%.3f CI=(%.3f,%.3f) p=%.2g W/T/L=%d/%d/%d n=%d" % (v["diff"], *v["ci95"], v["wilcoxon_p"], v["win"], v["tie"], v["loss"], v["n"]))
    print("tree grouping:", rep["tree_grouping_exact"])


if __name__ == "__main__":
    main()
