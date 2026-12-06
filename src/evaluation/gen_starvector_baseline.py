"""
Generate frozen StarVector-1B SVGs for every cached real GT scene (same settings as benchmark_closed_loop.py baseline:
temperature 0.8, 2048 new tokens, 1 sample). Resumable: existing outputs are skipped.
    python -m src.evaluation.gen_starvector_baseline --cache real200.pkl --out data/results/baselines/starvector
"""
import argparse, json, os, pickle, sys, time
import numpy as np
from PIL import Image


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True); ap.add_argument("--out", default="data/results/baselines/starvector")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    import torch
    torch.manual_seed(a.seed)
    from src.models.starvector_wrapper import StarVectorWrapper
    D = pickle.load(open(a.cache, "rb"))
    sv = StarVectorWrapper(); sv.load()
    times = {}
    for name, rgb, _ in D["items"]:
        dst = os.path.join(a.out, name)
        if os.path.exists(dst):
            continue
        t0 = time.time()
        try:
            svg = sv.generate_svg(Image.fromarray(rgb), temperature=0.8, max_new_tokens=2048, num_samples=1)[0]
        except Exception as e:  # keep going; an empty SVG is scored as a failed render
            svg = ""
            print("fail", name, type(e).__name__, str(e)[:80])
        open(dst, "w", encoding="utf-8").write(svg)
        times[name] = time.time() - t0
        print(f"{name} {times[name]:.1f}s", flush=True)
    json.dump(times, open(os.path.join(a.out, "_times.json"), "a"), indent=0)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
