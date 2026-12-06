"""
WHERE does the fidelity loss and the fragmentation come from?   python -m src.evaluation.diagnose_fidelity --svg-dir data/raw/real_occ_svgs
Per element of OUR output: absolute pixel error inside its visible region, grouped by emitted kind (circle/ellipse/rect/hull/path) and by
fill type (flat/gradient); plus the worst files and the 'orphan' elements (output elements matching no ground-truth shape).
"""
import argparse, glob, json, os
import numpy as np
from src.evaluation.real_benchmark import gt_layers, DEFAULT_CFG, build_generators
from src.evaluation.layer_benchmark import visible_trace_svg, _render


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--svg-dir", required=True); ap.add_argument("--top", type=int, default=10); a = ap.parse_args()
    gen = build_generators(DEFAULT_CFG)["ours_full"]
    kind_err, kind_n, grad_err, per_file, orph_area = {}, {}, [0.0, 0.0], [], []
    for f in sorted(glob.glob(os.path.join(a.svg_dir, "*.svg"))):
        try:
            g = gt_layers(open(f, encoding="utf-8", errors="replace").read())
            if g is None: continue
            rgb, masks, _ = g; r = gen.generate(rgb)
            out = _render(r["svg"]).astype(float); tr = _render(visible_trace_svg(rgb)).astype(float); tgt = rgb.astype(float)
            err_o, err_t = np.abs(out - tgt).mean() / 255, np.abs(tr - tgt).mean() / 255
            seg = {s.id: s for s in r["segments"]}
            for e in r["elements"]:
                m = seg[e["id"]].mask
                err = np.abs(out[m] - tgt[m]).sum() / (255.0 * 3) / out.shape[0] / out.shape[1]      # contribution to image-mean L1
                k = e["kind"] + ("+grad" if "url(#" in e["svg"] else "")
                kind_err[k] = kind_err.get(k, 0.0) + err; kind_n[k] = kind_n.get(k, 0) + 1
                best = max((m_ & e["mask"]).sum() / max((m_ | e["mask"]).sum(), 1) for m_ in masks)
                if best < 0.3: orph_area.append(int(m.sum()))
            per_file.append((err_o - err_t, os.path.basename(f), len(masks), len(r["elements"])))
        except Exception as ex:
            print("skip", os.path.basename(f), type(ex).__name__)
    tot = sum(kind_err.values()) or 1
    print("\nL1 mass by emitted element kind (share of total error | elements | error per element x1e4):")
    for k, v in sorted(kind_err.items(), key=lambda kv: -kv[1]): print(f"  {k:16s} {v/tot:6.1%} | {kind_n[k]:5d} | {1e4*v/kind_n[k]:7.2f}")
    print(f"\norphan elements (match no GT shape, IoU<0.3): {len(orph_area)}  median area {int(np.median(orph_area)) if orph_area else 0} px, "
          f"{sum(1 for x in orph_area if x < 150)} are < 150 px (slivers)")
    per_file.sort(reverse=True)
    print(f"\nworst {a.top} files (our L1 minus trace L1 | GT shapes | our elements):")
    for d, n, ng, ne in per_file[:a.top]: print(f"  {n:16s} {d:+.4f} | {ng:2d} | {ne:2d}")
    print(f"\nfiles where we are worse by > 0.02 L1: {sum(1 for d,*_ in per_file if d > 0.02)} of {len(per_file)}; they contribute "
          f"{sum(d for d,*_ in per_file if d > 0.02)/max(sum(max(d,0) for d,*_ in per_file),1e-9):.0%} of the total excess L1")


if __name__ == "__main__":
    main()
