"""Amodal benchmark following the Underdraw protocol (arXiv 2611.36075).

Underdraw released neither code nor data, so this is a re-implementation from the paper's description.

Protocol:
  * 200 flat icons / emoji sampled from Twemoji 75, FXEmoji 61, EmojiOne (2.x) 42, Fluent Emoji (flat) 20,
    Noto 2. Each SVG element is one ground-truth layer (document order = z); closed opaque fills only.
  * A target is a ground-truth layer i with a hidden part. T = its full mask, O = union of the layers above it,
    V = T \\ O (visible footprint), H = T & O (hidden part).
  * Matching: each predicted element j has a visible footprint PV_j (its mask minus later predicted elements).
    Target i is matched to the j with IoU(PV_j, V) >= 0.5 (unique, because visible footprints are disjoint).
  * hIoU   = |P & T & O| / |(P | T) & O|
    p-hIoU = IoU(P \\ V, H)                (also penalises completion that spills outside O)
    hBIoU  = Boundary IoU (Cheng et al. 2021, inner band d = 2% of the image diagonal) between P minus V and H.
             This is our reading of "V removed": many targets have no hidden outline of T, so restricting
             T's outline would fail.
  * Unmatched targets score 0; scores are averaged over targets; comparisons use a paired, image-clustered
    bootstrap (10,000 draws, seed 0).
Deviation from the paper: images are rasterised at 256^2 (Underdraw uses 1024^2); masks are alpha > 127.

    python -m src.evaluation.underdraw_protocol prepare     # sample the 200 icons -> data/raw/underdraw_like/svgs
    python -m src.evaluation.underdraw_protocol flags       # ground truth only: flag same-colour-ambiguous targets
    python -m src.evaluation.underdraw_protocol run --variants ours_pro,vtracer,openvec --out <json>
    python -m src.evaluation.underdraw_protocol report <json> [--base ours_pro]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

ROOT = "data/raw/underdraw_like"
LIBS = {  # name: (glob relative to ROOT/src, quota)
    "twemoji": ("twemoji/assets/svg/*.svg", 75),
    "fxemoji": ("fxemoji/svgs/FirefoxEmoji/*.svg", 61),
    "emojione": ("emojione/assets/svg/*.svg", 42),
    "fluent": ("fluent/assets/*/Flat/*.svg", 20),
    "noto": ("noto/2D/svg/*.svg", 2),
}
# A target needs a hidden part of at least 30 px and 5% of the shape, and at least 30 visible pixels.
MIN_HID_PX, MIN_HID_FRAC, MIN_VIS_PX = 30, 0.05, 30


def _read_text(path):
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def _load_manifest():
    with open(os.path.join(ROOT, "manifest.json")) as fh:
        return json.load(fh)


def _save_manifest(manifest):
    with open(os.path.join(ROOT, "manifest.json"), "w") as fh:
        json.dump(manifest, fh, indent=1)


def _opaque(svg_text):
    """True if no element of the SVG sets opacity or fill-opacity below 1 (as an attribute or inline style)."""
    from lxml import etree

    root = etree.fromstring(svg_text.encode("utf-8"))
    for e in root.iter():
        if not isinstance(e.tag, str):
            continue
        style = (e.get("style") or "").replace(" ", "")
        for attr in ("opacity", "fill-opacity"):
            value = e.get(attr)
            if value is None and f"{attr}:" in style:
                value = style.split(f"{attr}:")[1].split(";")[0]
            try:
                if value is not None and float(value) < 0.999:
                    return False
            except ValueError:
                return False
    return True


def targets(masks):
    """Return (i, T, O, V, H) for every ground-truth layer with a real hidden part, in layer order.

    T is the layer's full mask, O the union of the layers above it, V = T minus O and H = T & O.
    """
    out, above = [], np.zeros_like(masks[0])
    for i in range(len(masks) - 1, -1, -1):
        full = masks[i]
        occluder = above.copy()
        hidden = full & occluder
        visible = full & ~occluder
        if (
            hidden.sum() >= MIN_HID_PX
            and hidden.sum() >= MIN_HID_FRAC * max(full.sum(), 1)
            and visible.sum() >= MIN_VIS_PX
        ):
            out.append((i, full, occluder, visible, hidden))
        above |= full
    return out[::-1]


def prepare(max_elems=40, seed=0):
    """Sample the icons from each library (up to its quota) into ROOT/svgs and write ROOT/manifest.json.

    An icon is kept if it is fully opaque, can be ground-truthed and has at least one target.
    """
    from src.evaluation.real_benchmark import gt_layers

    dst = os.path.join(ROOT, "svgs")
    os.makedirs(dst, exist_ok=True)
    rng = np.random.default_rng(seed)
    manifest = {}
    for lib, (pattern, quota) in LIBS.items():
        files = sorted(f for f in glob.glob(os.path.join(ROOT, "src", pattern)) if "layer" not in os.path.basename(f))
        files = [files[i] for i in rng.permutation(len(files))]
        got, tried = 0, 0
        for f in files:
            if got >= quota:
                break
            tried += 1
            try:
                svg_text = _read_text(f)
                if not _opaque(svg_text):
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gt = gt_layers(svg_text, max_elems=max_elems)
            except Exception:
                continue
            if not gt or not targets(gt[1]):
                continue
            name = f"{lib}_{os.path.basename(f)}"
            shutil.copy(f, os.path.join(dst, name))
            manifest[name] = {
                "lib": lib,
                "src": os.path.relpath(f, ROOT).replace("\\", "/"),
                "n_layers": len(gt[1]),
                "n_targets": len(targets(gt[1])),
            }
            got += 1
        print(f"{lib}: {got}/{quota} (tried {tried} of {len(files)})")
    _save_manifest(manifest)
    print(f"{len(manifest)} icons, {sum(m['n_targets'] for m in manifest.values())} targets")


def _flag_one(name):
    """Flag the ambiguous targets of one icon, using the ground truth only.

    A target is ambiguous when its visible footprint touches the visible footprint of another layer of (nearly)
    the same colour, so no pixel evidence separates the two layers.
    """
    import cv2

    from src.evaluation.real_benchmark import gt_layers

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb, masks, _ = gt_layers(_read_text(os.path.join(ROOT, "svgs", name)), max_elems=40)
    owner = -np.ones(masks[0].shape, int)
    for i, m in enumerate(masks):
        owner[m] = i

    def median_color(m):
        return np.median(rgb[m].astype(float), 0) if m.any() else np.full(3, -999.0)

    kernel = np.ones((5, 5), np.uint8)
    out = []
    for i, _, _, visible, _ in targets(masks):
        ring = cv2.dilate(visible.astype(np.uint8), kernel).astype(bool) & ~visible
        target_color = median_color(visible)
        ambiguous = False
        for j in set(np.unique(owner[ring])) - {-1, i}:
            if np.linalg.norm(median_color(owner == j) - target_color) < 12:
                ambiguous = True
                break
        out.append(ambiguous)
    return name, out


def flags(workers=6):
    """Add an "ambiguous" flag list (one per target) to every manifest entry."""
    manifest = _load_manifest()
    with Pool(workers) as pool:
        for name, flag_list in pool.map(_flag_one, sorted(manifest)):
            manifest[name]["ambiguous"] = flag_list
    _save_manifest(manifest)
    all_flags = [x for m in manifest.values() for x in m["ambiguous"]]
    print(f"ambiguous targets: {sum(all_flags)}/{len(all_flags)}")


def _iou(a, b):
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def _band(m, d):
    """Inner boundary band of mask ``m``, ``d`` pixels wide."""
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    return m & ~cv2.erode(m.astype(np.uint8), kernel).astype(bool)


def score(pred_masks, gt_masks):
    """Score each target: a list of dicts with layer, matched, vis_iou, hiou, phiou and hbiou."""
    S = gt_masks[0].shape[0]
    d = max(1, int(round(0.02 * np.hypot(S, S))))
    pred_visible, above = [None] * len(pred_masks), np.zeros((S, S), bool)
    for j in range(len(pred_masks) - 1, -1, -1):
        pred_visible[j] = pred_masks[j] & ~above
        above |= pred_masks[j]
    res = []
    for i, full, occluder, visible, hidden in targets(gt_masks):
        best, best_j = 0.0, None
        for j in range(len(pred_masks)):
            if pred_visible[j].any():
                v = _iou(pred_visible[j], visible)
                if v > best:
                    best, best_j = v, j
        if best_j is None or best < 0.5:
            res.append({"layer": i, "matched": 0, "vis_iou": best, "hiou": 0.0, "phiou": 0.0, "hbiou": 0.0})
            continue
        pred = pred_masks[best_j]
        union = ((pred | full) & occluder).sum()
        hiou = float((pred & full & occluder).sum() / union) if union else 0.0
        phiou = _iou(pred & ~visible, hidden)
        hbiou = _iou(_band(pred & ~visible, d), _band(hidden, d))  # Boundary IoU of the V-removed masks
        res.append({"layer": i, "matched": 1, "vis_iou": best, "hiou": hiou, "phiou": phiou, "hbiou": hbiou})
    return res


def _run_one(args):
    """Run and score every variant on one icon. Runs in a worker process."""
    name, svg_text, variants = args
    from skimage.metrics import structural_similarity

    from src.evaluation.dev_bench import _external_svg, make_generator, normalize_svg
    from src.evaluation.layer_benchmark import _render, element_masks
    from src.evaluation.real_benchmark import gt_layers

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb, masks, _ = gt_layers(svg_text, max_elems=40)
        out = {}
        for variant in variants:
            t0 = time.time()
            try:
                external = _external_svg(variant, name, rgb)
                svg = normalize_svg(external) if external is not None else make_generator(variant).generate(rgb)["svg"]
                sec = time.time() - t0
                pred_masks = element_masks(svg)
                out[variant] = {
                    "targets": score(pred_masks, masks),
                    "sec": sec,
                    "n_elements": len(pred_masks),
                    "ssim": float(structural_similarity(_render(svg), rgb, channel_axis=2)),
                }
            except Exception as e:
                out[variant] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return name, out


def run(variants, out, workers=6, limit=0):
    """Run every variant on the prepared icons, write the per-icon results to ``out`` and print the report."""
    manifest = _load_manifest()
    names = sorted(manifest)[: limit or None]
    jobs = [(n, _read_text(os.path.join(ROOT, "svgs", n)), variants) for n in names]
    t0 = time.time()
    with Pool(workers) as pool:
        res = dict(pool.map(_run_one, jobs, chunksize=1))
    with open(out, "w") as fh:
        json.dump(res, fh, indent=0)
    print(f"{len(names)} icons in {time.time() - t0:.0f}s -> {out}")
    report(out)


def _per_image(res, variant, key):
    """{image: [target scores]}; a failed run scores 0 for each target (count taken from any other variant)."""
    per_image = {}
    for name, r in res.items():
        if "error" in r[variant]:
            n_targets = next((len(r[w]["targets"]) for w in r if "targets" in r[w]), 0)
            per_image[name] = [0.0] * n_targets
        else:
            per_image[name] = [t[key] for t in r[variant]["targets"]]
    return per_image


def _boot(scores_a, scores_b=None, n=10000, seed=0):
    """Image-clustered bootstrap of the per-target mean (or of the difference a - b if ``scores_b`` is given).

    Returns (mean, 95% interval, share of bootstrap draws with difference <= 0).
    """
    names = sorted(scores_a)
    rng = np.random.default_rng(seed)
    sums_a = np.array([sum(scores_a[k]) for k in names])
    counts = np.array([len(scores_a[k]) for k in names])
    sums_b = np.array([sum(scores_b[k]) for k in names]) if scores_b else np.zeros(len(names))
    idx = rng.integers(0, len(names), (n, len(names)))
    diff = (sums_a[idx].sum(1) - sums_b[idx].sum(1)) / np.maximum(counts[idx].sum(1), 1)
    return (
        float((sums_a.sum() - sums_b.sum()) / max(counts.sum(), 1)),
        np.percentile(diff, [2.5, 97.5]),
        float((diff <= 0).mean()),
    )


def report(path, base=None):
    """Print the benchmark table, per-library hIoU, distinguishable-target scores and paired differences."""
    with open(path) as fh:
        res = json.load(fh)
    variants = list(next(iter(res.values())).keys())
    base = base or variants[0]
    manifest = _load_manifest()
    n_targets = sum(len(_per_image(res, base, "hiou")[n]) for n in res)
    print(f"icons={len(res)} targets={n_targets}")
    print(f"{'variant':34s} {'hIoU':>14s} {'p-hIoU':>14s} {'hBIoU':>14s} match  SSIM   elems  sec  err")
    for variant in variants:
        row = []
        for key in ("hiou", "phiou", "hbiou"):
            mean, ci, _ = _boot(_per_image(res, variant, key))
            row.append(f"{mean:.3f}({ci[0]:.2f}-{ci[1]:.2f})")
        ok = [r[variant] for r in res.values() if "error" not in r[variant]]
        match_rate = np.mean([t["matched"] for r in ok for t in r["targets"]])
        print(
            f"{variant:34s} {row[0]:>14s} {row[1]:>14s} {row[2]:>14s} {match_rate:.3f} "
            f"{np.mean([r['ssim'] for r in ok]):.3f} "
            f"{np.mean([r['n_elements'] for r in ok]):5.1f} {np.mean([r['sec'] for r in ok]):4.1f} {len(res) - len(ok)}"
        )
    for lib in LIBS:
        sub = {n: r for n, r in res.items() if manifest.get(n, {}).get("lib") == lib}
        if sub:
            print(
                f"  {lib:9s} "
                + "  ".join(f"{v}={_boot({n: _per_image(sub, v, 'hiou')[n] for n in sub})[0]:.3f}" for v in variants)
            )
    if all("ambiguous" in manifest.get(n, {}) for n in res):  # targets that the pixels can actually separate
        sub = {
            n: {
                v: (
                    r[v]
                    if "error" in r[v]
                    else {**r[v], "targets": [t for t, a in zip(r[v]["targets"], manifest[n]["ambiguous"]) if not a]}
                )
                for v in variants
            }
            for n, r in res.items()
        }
        n_targets = sum(1 for n in sub for t in sub[n][base].get("targets", []))
        print(f"distinguishable targets only (no same-colour touching layer): {n_targets}")
        for variant in variants:
            ok = [t for r in sub.values() if "targets" in r[variant] for t in r[variant]["targets"]]
            print(
                f"  {variant:32s} "
                + " ".join(f"{k}={_boot(_per_image(sub, variant, k))[0]:.3f}" for k in ("hiou", "phiou", "hbiou"))
                + f" match={np.mean([t['matched'] for t in ok]):.3f}"
            )
        for variant in variants:
            if variant != base:
                mean, ci, p = _boot(_per_image(sub, base, "hiou"), _per_image(sub, variant, "hiou"))
                print(f"  {base} - {variant}: hiou diff={mean:+.3f} CI=({ci[0]:+.3f},{ci[1]:+.3f}) p(diff<=0)={p:.4f}")
    for variant in variants:
        if variant == base:
            continue
        for key in ("hiou", "phiou", "hbiou"):
            mean, ci, p = _boot(_per_image(res, base, key), _per_image(res, variant, key))
            print(f"{base} - {variant}: {key} diff={mean:+.3f} CI=({ci[0]:+.3f},{ci[1]:+.3f}) p(diff<=0)={p:.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "flags", "run", "report"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--variants", default="ours_pro,vtracer,openvec")
    ap.add_argument("--out", default="data/results/real_benchmark/underdraw_protocol.json")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--base")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "flags":
        flags(args.workers)
    elif args.cmd == "run":
        run([v for v in args.variants.split(",") if v], args.out, args.workers, args.limit)
    else:
        report(args.path or args.out, args.base)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
