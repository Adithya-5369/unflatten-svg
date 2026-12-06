"""
python -m src.models.run_semantic_demo --image path.png --queries tree person --out data/results/sem_demo [--neural] [--sam-ckpt sam_vit_b.pth]

Runs the semantic layered pipeline on ONE image. Needs: opencv, scipy, scikit-image, cairosvg (always);
transformers (for CLIP "tree or not"); segment_anything (optional); the StarVector wrapper (only with --neural).
NOT executed in the authoring sandbox for CLIP / SAM / StarVector (no HF / checkpoint access) -> run it once locally and eyeball.
"""
import argparse, json, os
import numpy as np
from PIL import Image
from src.semantic import SemanticLayeredGenerator, ClipLabeler, classical_segments, render_svg
from src.semantic.segmenter import sam_segments


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True); ap.add_argument("--queries", nargs="*", default=[])
    ap.add_argument("--out", default="data/results/sem_demo"); ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--neural", action="store_true"); ap.add_argument("--no-amodal", action="store_true")
    ap.add_argument("--sam-ckpt", default=None); ap.add_argument("--thresh", type=float, default=0.8); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from src.utils.rendering import load_raster_target                 # keeps the transparent-PNG fix
    rgb = np.array(load_raster_target(a.image).resize((a.size, a.size), Image.LANCZOS).convert("RGB"))
    seg = (lambda im: sam_segments(im, a.sam_ckpt)) if a.sam_ckpt else classical_segments
    labeler = ClipLabeler() if a.queries else None
    neural_fn = None
    if a.neural:
        from src.models.starvector_wrapper import StarVectorWrapper
        sv = StarVectorWrapper(); sv.load()
        neural_fn = lambda crop: sv.generate_svg(crop, temperature=0.6, num_samples=1)[0]
    gen = SemanticLayeredGenerator(segmenter=seg, labeler=labeler, queries=a.queries, amodal=not a.no_amodal, thresh=a.thresh, neural_fn=neural_fn)
    r = gen.generate(rgb)
    open(f"{a.out}/result.svg", "w").write(r["svg"])
    Image.fromarray(np.hstack([rgb, render_svg(r["svg"], a.size)])).save(f"{a.out}/target_vs_render.png")
    json.dump({"stats": r["stats"], "groups": r["groups"]}, open(f"{a.out}/stats.json", "w"), indent=1)
    print(json.dumps(r["stats"], indent=1))


if __name__ == "__main__":
    main()
