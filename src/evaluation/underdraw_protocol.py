"""
Underdraw-protocol amodal benchmark (re-implementation; Underdraw, arXiv 2611.36075, released neither code nor data).

Protocol (as described in the paper):
  * 200 flat icons / emoji sampled from Twemoji 75, FXEmoji 61, EmojiOne(2.x) 42, Fluent Emoji (flat) 20, Noto 2;
    each SVG element = one GT layer (document order = z), closed opaque fills only.
  * target  = GT layer i with a hidden part.  T = full mask, O = union of the layers above it,
    V = T \\ O (visible footprint), H = T & O (hidden part).
  * matching: predicted element j with visible footprint PV_j (its mask minus later predicted elements);
    target i is matched to the j with IoU(PV_j, V) >= 0.5 (unique, because visible footprints are disjoint).
  * hIoU   = |P & T & O| / |(P | T) & O|
    p-hIoU = IoU(P \\ V, H)                (also penalises completion that spills outside O)
    hBIoU  = Boundary IoU (Cheng et al. 2021, inner band d = 2% of the image diagonal) between P minus V and H
             (our reading of 'V removed'; many targets have no hidden *outline* of T, so restricting T's outline fails)
  * unmatched targets score 0; mean over targets; paired, image-clustered bootstrap (10,000 draws, seed 0).
Deviation: we rasterise at 256^2 (Underdraw feeds 1024^2); masks are alpha > 127.

    python -m src.evaluation.underdraw_protocol prepare            # sample the 200 icons -> data/raw/underdraw_like/svgs
    python -m src.evaluation.underdraw_protocol flags              # GT-only: mark same-colour-ambiguous targets
    python -m src.evaluation.underdraw_protocol run --variants ours_pro,vtracer,openvec --out <json>
    python -m src.evaluation.underdraw_protocol report <json> [--base ours_pro]
"""
from __future__ import annotations
import argparse, glob, json, os, shutil, sys, time, warnings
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
MIN_HID_PX, MIN_HID_FRAC, MIN_VIS_PX = 30, 0.05, 30


def _opaque(svg_text):
    from lxml import etree
    root = etree.fromstring(svg_text.encode("utf-8"))
    for e in root.iter():
        if not isinstance(e.tag, str):
            continue
        st = (e.get("style") or "").replace(" ", "")
        for k in ("opacity", "fill-opacity"):
            v = e.get(k)
            if v is None and f"{k}:" in st:
                v = st.split(f"{k}:")[1].split(";")[0]
            try:
                if v is not None and float(v) < 0.999:
                    return False
            except ValueError:
                return False
    return True


def targets(masks):
    """-> list of (i, T, O, V, H) for GT layers with a real hidden part."""
    out, above = [], np.zeros_like(masks[0])
    for i in range(len(masks) - 1, -1, -1):
        T = masks[i]; O = above.copy(); H = T & O; V = T & ~O
        if H.sum() >= MIN_HID_PX and H.sum() >= MIN_HID_FRAC * max(T.sum(), 1) and V.sum() >= MIN_VIS_PX:
            out.append((i, T, O, V, H))
        above |= T
    return out[::-1]


def prepare(max_elems=40, seed=0):
    from src.evaluation.real_benchmark import gt_layers
    dst = os.path.join(ROOT, "svgs"); os.makedirs(dst, exist_ok=True)
    rng = np.random.default_rng(seed); manifest = {}
    for lib, (pat, quota) in LIBS.items():
        files = sorted(f for f in glob.glob(os.path.join(ROOT, "src", pat)) if "layer" not in os.path.basename(f))
        files = [files[i] for i in rng.permutation(len(files))]
        got, tried = 0, 0
        for f in files:
            if got >= quota:
                break
            tried += 1
            try:
                s = open(f, encoding="utf-8", errors="replace").read()
                if not _opaque(s):
                    continue
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    g = gt_layers(s, max_elems=max_elems)
            except Exception:
                continue
            if not g or not targets(g[1]):
                continue
            name = f"{lib}_{os.path.basename(f)}"
            shutil.copy(f, os.path.join(dst, name))
            manifest[name] = {"lib": lib, "src": os.path.relpath(f, ROOT).replace("\\", "/"), "n_layers": len(g[1]), "n_targets": len(targets(g[1]))}
            got += 1
        print(f"{lib}: {got}/{quota} (tried {tried} of {len(files)})")
    json.dump(manifest, open(os.path.join(ROOT, "manifest.json"), "w"), indent=1)
    print(f"{len(manifest)} icons, {sum(m['n_targets'] for m in manifest.values())} targets")


def _flag_one(name):
    """GT-only: a target is AMBIGUOUS when its visible footprint touches the visible footprint of another layer of
    (near) the same colour, i.e. no pixel evidence separates the two layers."""
    import cv2
    from src.evaluation.real_benchmark import gt_layers
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb, masks, _ = gt_layers(open(os.path.join(ROOT, "svgs", name), encoding="utf-8", errors="replace").read(), max_elems=40)
    owner = -np.ones(masks[0].shape, int)
    for i, m in enumerate(masks):
        owner[m] = i
    col = lambda m: np.median(rgb[m].astype(float), 0) if m.any() else np.full(3, -999.0)
    k = np.ones((5, 5), np.uint8); out = []
    for i, T, O, V, H in targets(masks):
        ring = cv2.dilate(V.astype(np.uint8), k).astype(bool) & ~V
        ci = col(V); amb = False
        for j in set(np.unique(owner[ring])) - {-1, i}:
            if np.linalg.norm(col(owner == j) - ci) < 12:
                amb = True; break
        out.append(amb)
    return name, out


def flags(workers=6):
    man = json.load(open(os.path.join(ROOT, "manifest.json")))
    with Pool(workers) as p:
        for n, f in p.map(_flag_one, sorted(man)):
            man[n]["ambiguous"] = f
    json.dump(man, open(os.path.join(ROOT, "manifest.json"), "w"), indent=1)
    a = [x for m in man.values() for x in m["ambiguous"]]
    print(f"ambiguous targets: {sum(a)}/{len(a)}")


def _iou(a, b):
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def _band(m, d):
    import cv2
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    return m & ~cv2.erode(m.astype(np.uint8), k).astype(bool)


def score(pred_masks, gt_masks):
    """per-target dicts: matched, hiou, phiou, hbiou."""
    S = gt_masks[0].shape[0]; d = max(1, int(round(0.02 * np.hypot(S, S))))
    pv, above = [None] * len(pred_masks), np.zeros((S, S), bool)
    for j in range(len(pred_masks) - 1, -1, -1):
        pv[j] = pred_masks[j] & ~above; above |= pred_masks[j]
    res = []
    for i, T, O, V, H in targets(gt_masks):
        best, bj = 0.0, None
        for j in range(len(pred_masks)):
            if pv[j].any():
                v = _iou(pv[j], V)
                if v > best:
                    best, bj = v, j
        if bj is None or best < 0.5:
            res.append({"layer": i, "matched": 0, "vis_iou": best, "hiou": 0.0, "phiou": 0.0, "hbiou": 0.0}); continue
        P = pred_masks[bj]
        u = ((P | T) & O).sum()
        hiou = float((P & T & O).sum() / u) if u else 0.0
        phiou = _iou(P & ~V, H)
        hbiou = _iou(_band(P & ~V, d), _band(H, d))         # Boundary IoU (Cheng et al. 2021) of the V-removed masks
        res.append({"layer": i, "matched": 1, "vis_iou": best, "hiou": hiou, "phiou": phiou, "hbiou": hbiou})
    return res


def _run_one(args):
    name, svg_text, variants = args
    from src.evaluation.real_benchmark import gt_layers
    from src.evaluation.layer_benchmark import element_masks, _render
    from src.evaluation.dev_bench import _external_svg, make_generator, normalize_svg
    from skimage.metrics import structural_similarity
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rgb, masks, _ = gt_layers(svg_text, max_elems=40)
        out = {}
        for v in variants:
            t0 = time.time()
            try:
                ext = _external_svg(v, name, rgb)
                svg = normalize_svg(ext) if ext is not None else make_generator(v).generate(rgb)["svg"]
                sec = time.time() - t0
                pm = element_masks(svg)
                out[v] = {"targets": score(pm, masks), "sec": sec, "n_elements": len(pm),
                          "ssim": float(structural_similarity(_render(svg), rgb, channel_axis=2))}
            except Exception as e:
                out[v] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return name, out


def run(variants, out, workers=6, limit=0):
    man = json.load(open(os.path.join(ROOT, "manifest.json")))
    names = sorted(man)[: limit or None]
    jobs = [(n, open(os.path.join(ROOT, "svgs", n), encoding="utf-8", errors="replace").read(), variants) for n in names]
    t0 = time.time()
    with Pool(workers) as p:
        res = dict(p.map(_run_one, jobs, chunksize=1))
    json.dump(res, open(out, "w"), indent=0)
    print(f"{len(names)} icons in {time.time() - t0:.0f}s -> {out}")
    report(out)


def _per_image(res, v, key):
    """{image: [target scores]} with errors scored 0 using the target count from any other variant."""
    d = {}
    for n, r in res.items():
        if "error" in r[v]:
            k = next((len(r[w]["targets"]) for w in r if "targets" in r[w]), 0)
            d[n] = [0.0] * k
        else:
            d[n] = [t[key] for t in r[v]["targets"]]
    return d


def _boot(dA, dB=None, n=10000, seed=0):
    names = sorted(dA); rng = np.random.default_rng(seed)
    sA = np.array([sum(dA[k]) for k in names]); c = np.array([len(dA[k]) for k in names])
    sB = np.array([sum(dB[k]) for k in names]) if dB else np.zeros(len(names))
    idx = rng.integers(0, len(names), (n, len(names)))
    diff = (sA[idx].sum(1) - sB[idx].sum(1)) / np.maximum(c[idx].sum(1), 1)
    return float((sA.sum() - sB.sum()) / max(c.sum(), 1)), np.percentile(diff, [2.5, 97.5]), float((diff <= 0).mean())


def report(path, base=None):
    res = json.load(open(path))
    variants = list(next(iter(res.values())).keys()); base = base or variants[0]
    man = json.load(open(os.path.join(ROOT, "manifest.json")))
    nt = sum(len(_per_image(res, base, "hiou")[n]) for n in res)
    print(f"icons={len(res)} targets={nt}")
    print(f"{'variant':34s} {'hIoU':>14s} {'p-hIoU':>14s} {'hBIoU':>14s} match  SSIM   elems  sec  err")
    for v in variants:
        row = []
        for key in ("hiou", "phiou", "hbiou"):
            m, ci, _ = _boot(_per_image(res, v, key))
            row.append(f"{m:.3f}({ci[0]:.2f}-{ci[1]:.2f})")
        ok = [r[v] for r in res.values() if "error" not in r[v]]
        mt = np.mean([t["matched"] for r in ok for t in r["targets"]])
        print(f"{v:34s} {row[0]:>14s} {row[1]:>14s} {row[2]:>14s} {mt:.3f} {np.mean([r['ssim'] for r in ok]):.3f} "
              f"{np.mean([r['n_elements'] for r in ok]):5.1f} {np.mean([r['sec'] for r in ok]):4.1f} {len(res) - len(ok)}")
    for lib in LIBS:
        sub = {n: r for n, r in res.items() if man.get(n, {}).get("lib") == lib}
        if sub:
            print(f"  {lib:9s} " + "  ".join(f"{v}={_boot({n: _per_image(sub, v, 'hiou')[n] for n in sub})[0]:.3f}" for v in variants))
    if all("ambiguous" in man.get(n, {}) for n in res):        # targets that the pixels can actually separate
        sub = {n: {v: (r[v] if "error" in r[v] else {**r[v], "targets": [t for t, a in zip(r[v]["targets"], man[n]["ambiguous"]) if not a]})
                   for v in variants} for n, r in res.items()}
        nt = sum(1 for n in sub for t in sub[n][base].get("targets", []))
        print(f"distinguishable targets only (no same-colour touching layer): {nt}")
        for v in variants:
            ok = [t for r in sub.values() if "targets" in r[v] for t in r[v]["targets"]]
            print(f"  {v:32s} " + " ".join(f"{k}={_boot(_per_image(sub, v, k))[0]:.3f}" for k in ("hiou", "phiou", "hbiou"))
                  + f" match={np.mean([t['matched'] for t in ok]):.3f}")
        for v in variants:
            if v != base:
                m, ci, p = _boot(_per_image(sub, base, "hiou"), _per_image(sub, v, "hiou"))
                print(f"  {base} - {v}: hiou diff={m:+.3f} CI=({ci[0]:+.3f},{ci[1]:+.3f}) p(diff<=0)={p:.4f}")
    for v in variants:
        if v == base:
            continue
        for key in ("hiou", "phiou", "hbiou"):
            m, ci, p = _boot(_per_image(res, base, key), _per_image(res, v, key))
            print(f"{base} - {v}: {key} diff={m:+.3f} CI=({ci[0]:+.3f},{ci[1]:+.3f}) p(diff<=0)={p:.4f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["prepare", "flags", "run", "report"]); ap.add_argument("path", nargs="?")
    ap.add_argument("--variants", default="ours_pro,vtracer,openvec"); ap.add_argument("--out", default="data/results/real_benchmark/underdraw_protocol.json")
    ap.add_argument("--workers", type=int, default=6); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--base")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare()
    elif a.cmd == "flags":
        flags(a.workers)
    elif a.cmd == "run":
        run([v for v in a.variants.split(",") if v], a.out, a.workers, a.limit)
    else:
        report(a.path or a.out, a.base)


if __name__ == "__main__":
    sys.path.insert(0, os.getcwd())
    main()
