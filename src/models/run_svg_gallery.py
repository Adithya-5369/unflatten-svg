"""
Gallery on REAL designer SVGs: render the SVG -> raster, run DesignerPro, save everything per scene so the result can be
checked by eye and by numbers (simple / medium / high complexity).
    python -m src.models.run_svg_gallery --out data/results/svg_gallery --n 20
Per scene folder  <level>_<name>/ :
  target.svg            the designer's original SVG (ground truth)
  target.png            its render (= the raster our method gets as input)
  result.svg            OUR editable layered SVG
  vtracer.svg           VTracer on the same raster (tracing baseline)
  compare.png           input | ours | VTracer
  target_vs_render.png  target | ours | |difference|
  progression.png       canvas after each progressive step
  layers.png            every layer alone on a checkerboard (amodal hidden parts visible, * = completed)
  stats.json            SSIM, L1, hidden-shape IoU, z-order accuracy, sizes, layer / group counts
plus summary.md (table) and overview.png (all scenes: input | ours).
"""
import argparse, json, os, shutil, warnings
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage.metrics import structural_similarity

SETS = [("data/raw/real_occ_svgs", "real200"), ("data/raw/real_val_svgs", "realval"), ("data/raw/complex_svgs", "complex")]


def _scan(max_per_set=160, seed=0):
    from src.evaluation.real_benchmark import gt_layers
    rng = np.random.default_rng(seed)
    rows = []
    for d, tag in SETS:
        files = sorted(f for f in os.listdir(d) if f.endswith(".svg"))
        files = [files[i] for i in rng.permutation(len(files))[:max_per_set]]
        for f in files:
            try:
                g = gt_layers(open(os.path.join(d, f), encoding="utf-8", errors="replace").read())
            except Exception:
                g = None
            if not g:
                continue
            rgb, masks = g[0], g[1]
            owner = np.full(masks[0].shape, -1)
            for i, m in enumerate(masks):
                owner[m] = i
            vf = [(owner == i).sum() / max(m.sum(), 1) for i, m in enumerate(masks)]
            n_occ = sum(0.1 < v < 0.9 for v in vf)
            ncol = len(np.unique(rgb.reshape(-1, 3)[::7] // 16, axis=0))
            rows.append(dict(path=os.path.join(d, f), name=f[:-4], set=tag, n_shapes=len(masks), n_occ=int(n_occ), colours=int(ncol)))
    return rows


def _pick(rows, n, seed=0):
    rng = np.random.default_rng(seed)
    occ = [r for r in rows if r["n_occ"] >= 1]                       # occlusion is the point: every scene has a hidden part
    lv = {"simple": [r for r in occ if r["n_shapes"] <= 4],
          "medium": [r for r in occ if 5 <= r["n_shapes"] <= 8],
          "high": [r for r in occ if r["n_shapes"] >= 9]}
    want = {"simple": n - 2 * (n // 3), "medium": n // 3, "high": n // 3}
    out = []
    for k, pool in lv.items():
        pool = sorted(pool, key=lambda r: (r["set"], r["name"]))
        sel = [pool[i] for i in rng.permutation(len(pool))[: want[k]]]
        out += [dict(r, level=k) for r in sorted(sel, key=lambda r: r["n_shapes"])]
    return out


def _label(img, text, h=26):
    im = Image.new("RGB", (img.shape[1], img.shape[0] + h), "white")
    im.paste(Image.fromarray(img), (0, h))
    try:
        f = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        f = ImageFont.load_default()
    ImageDraw.Draw(im).text((6, 4), text, fill="black", font=f)
    return np.array(im)


def run_scene(r, out_root, view=384):
    from src.evaluation.real_benchmark import gt_layers
    from src.evaluation.layer_benchmark import evaluate
    from src.evaluation.dev_bench import _external_svg, normalize_svg, compactness
    from src.semantic.designer_pro import DesignerPro
    from src.semantic.pipeline import render_svg
    from src.models.run_progressive_demo import _grid, _alone, _checker
    gt_svg = open(r["path"], encoding="utf-8", errors="replace").read()
    rgb, masks = gt_layers(gt_svg)[:2]
    S = rgb.shape[0]
    od = os.path.join(out_root, f'{r["level"]}_{r["name"]}')
    os.makedirs(od, exist_ok=True)
    shutil.copy(r["path"], os.path.join(od, "target.svg"))
    Image.fromarray(rgb).save(os.path.join(od, "target.png"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = DesignerPro().generate(rgb)
        svg = res["svg"]
        open(os.path.join(od, "result.svg"), "w", encoding="utf-8").write(svg)
        vt = normalize_svg(_external_svg("vtracer", r["name"], rgb))
        open(os.path.join(od, "vtracer.svg"), "w", encoding="utf-8").write(vt)
        ev = evaluate(svg, rgb, ("masks", masks)); ev_vt = evaluate(vt, rgb, ("masks", masks))
    ours, vtr = render_svg(svg, view), render_svg(vt, view)
    tgt = np.array(Image.fromarray(rgb).resize((view, view), Image.LANCZOS))
    # compare.png and target_vs_render.png
    row = [_label(tgt, "input (designer SVG render)"), _label(ours, f'ours  SSIM {ev["recon_ssim"]:.3f}'),
           _label(vtr, f'VTracer  SSIM {ev_vt["recon_ssim"]:.3f}')]
    Image.fromarray(np.hstack([np.pad(t, ((0, 0), (4, 4), (0, 0)), constant_values=255) for t in row])).save(os.path.join(od, "compare.png"))
    diff = np.abs(ours.astype(int) - tgt.astype(int)).mean(-1)
    Image.fromarray(np.hstack([tgt, ours, np.repeat((255 - np.clip(diff * 3, 0, 255)).astype(np.uint8)[..., None], 3, -1)])).save(os.path.join(od, "target_vs_render.png"))
    # progression.png
    tr = res["trace"]
    small = 160
    tiles = [np.array(Image.fromarray(rgb).resize((small, small)))] + [render_svg(t["svg"], small) for t in tr]
    Image.fromarray(_grid(tiles, 6, ["target"] + [f"step {t['t']}" for t in tr])).save(os.path.join(od, "progression.png"))
    # layers.png
    defs = [svg.split("<defs>")[1].split("</defs>")[0]] if "<defs>" in svg else []
    lt, ll = [], []
    for k, e in enumerate(res["elements"][:36]):
        rgba = _alone(e["svg"], defs, S, S, small)
        al = rgba[..., 3:4] / 255.0
        lt.append((_checker(small, small) * (1 - al) + rgba[..., :3] * al).astype(np.uint8))
        ll.append(f"L{k + 1} {(e['group']['id'] + ':') if e.get('group') else ''}{e['kind'][:6]}{' *' if e['completed'] else ''}")
    if lt:
        Image.fromarray(_grid(lt, 6, ll)).save(os.path.join(od, "layers.png"))
    st = {k: r[k] for k in ("set", "name", "level", "n_shapes", "n_occ")}
    keep = ("recon_ssim", "recon_l1", "full_iou_all", "full_iou_occluded_rm", "z_acc", "n_elements")
    st["ours"] = {k: ev.get(k) for k in keep}; st["ours"].update(compactness(svg))
    st["vtracer"] = {k: ev_vt.get(k) for k in keep}; st["vtracer"].update(compactness(vt))
    rs = res["stats"]
    st["ours"].update(n_layers=rs.get("n_layers"), n_groups=rs.get("n_groups"), synth_shapes=rs.get("synth"),
                      completed_hidden=rs.get("completed"))
    json.dump(st, open(os.path.join(od, "stats.json"), "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
    return st, tgt, ours


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/results/svg_gallery"); ap.add_argument("--n", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    picks = _pick(_scan(), a.n)
    rows, thumbs = [], []
    for i, r in enumerate(picks):
        st, tgt, ours = run_scene(r, a.out)
        rows.append(st)
        t = 200
        thumbs.append(_label(np.hstack([np.array(Image.fromarray(tgt).resize((t, t))), np.full((t, 4, 3), 255, np.uint8),
                                        np.array(Image.fromarray(ours).resize((t, t)))]),
                             f'{r["level"]} {r["name"]}  SSIM {st["ours"]["recon_ssim"]:.3f}'))
        print(f'[{i + 1}/{len(picks)}] {r["level"]:6s} {r["name"]:12s} shapes={r["n_shapes"]:2d} occ={r["n_occ"]}  '
              f'ours ssim={st["ours"]["recon_ssim"]:.3f} hidIoU={st["ours"]["full_iou_occluded_rm"]:.3f} | '
              f'vtracer ssim={st["vtracer"]["recon_ssim"]:.3f} hidIoU={st["vtracer"]["full_iou_occluded_rm"]:.3f}', flush=True)
    cols = 4
    h, w = thumbs[0].shape[:2]
    grid = np.full((((len(thumbs) + cols - 1) // cols) * (h + 8), cols * (w + 8), 3), 255, np.uint8)
    for k, t in enumerate(thumbs):
        y, x = divmod(k, cols)
        grid[y * (h + 8): y * (h + 8) + h, x * (w + 8): x * (w + 8) + w] = t
    Image.fromarray(grid).save(os.path.join(a.out, "overview.png"))
    # summary
    f = lambda v: "-" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"
    L = ["# SVG gallery: DesignerPro vs VTracer on real designer SVGs", "",
         "Input = render of the designer SVG (256 px). hidden IoU = IoU of the full (amodal) shape for shapes 10-90% hidden.", "",
         "| level | scene | set | GT shapes | hidden | SSIM ours | SSIM VTracer | hidden IoU ours | hidden IoU VTracer | z-acc ours | coords ours | coords VTracer | layers | groups |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in rows:
        o, v = s["ours"], s["vtracer"]
        L.append(f'| {s["level"]} | [{s["name"]}]({s["level"]}_{s["name"]}/compare.png) | {s["set"]} | {s["n_shapes"]} | {s["n_occ"]} | '
                 f'{f(o["recon_ssim"])} | {f(v["recon_ssim"])} | {f(o["full_iou_occluded_rm"])} | {f(v["full_iou_occluded_rm"])} | '
                 f'{f(o["z_acc"])} | {o["n_coords"]} | {v["n_coords"]} | {o["n_layers"]} | {o["n_groups"]} |')
    L.append("")
    for lvl in ("simple", "medium", "high", None):
        sel = [s for s in rows if lvl is None or s["level"] == lvl]
        m = lambda who, k: np.nanmean([np.nan if s[who][k] is None else s[who][k] for s in sel])
        L.append(f'**{lvl or "all"}** (n={len(sel)}): SSIM ours {m("ours", "recon_ssim"):.3f} vs VTracer {m("vtracer", "recon_ssim"):.3f}; '
                 f'hidden IoU ours {m("ours", "full_iou_occluded_rm"):.3f} vs VTracer {m("vtracer", "full_iou_occluded_rm"):.3f}; '
                 f'coords ours {m("ours", "n_coords"):.0f} vs VTracer {m("vtracer", "n_coords"):.0f}  ')
    open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L[-4:]))


if __name__ == "__main__":
    main()
