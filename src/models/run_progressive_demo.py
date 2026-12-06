"""
Progressive layered SVG for ONE image (any PNG/JPG), with the progression and the layers shown.
    python -m src.models.run_progressive_demo --image req.png --out data/results/prog_demo/req --size 384
Writes:
  result.svg              editable layered SVG (<g id="layer_k"> per shape, data-source / data-completed on each)
  target_vs_render.png    target | final render | |difference|
  progression.png         canvas after each progressive step (the render-in-the-loop sequence)
  layers.png              every layer drawn ALONE on a checkerboard: completed (amodal) shapes show their hidden part
  stats.json              counts, primitive/path share, completed shapes, fidelity (SSIM, L1)
"""
import argparse, json, os
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
from src.semantic.progressive import ProgressiveLayeredGenerator
from src.semantic.pipeline import render_svg


def _checker(h, w, s=8):
    y, x = np.mgrid[:h, :w]
    return np.where(((y // s + x // s) % 2)[..., None] == 0, 235, 205).astype(np.uint8).repeat(3, -1)


def _alone(svg_el, defs, W, H, size):
    import cairosvg, io
    doc = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><defs>{"".join(defs)}</defs>{svg_el}</svg>'
    png = cairosvg.svg2png(bytestring=doc.encode(), output_width=size, output_height=size)
    return np.array(Image.open(io.BytesIO(png)).convert("RGBA"))


def _grid(tiles, cols, labels=None, pad=4):
    h, w = tiles[0].shape[:2]
    rows = (len(tiles) + cols - 1) // cols
    out = np.full((rows * (h + pad + 14) + pad, cols * (w + pad) + pad, 3), 255, np.uint8)
    img = Image.fromarray(out); d = ImageDraw.Draw(img)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols); y, x = pad + r * (h + pad + 14), pad + c * (w + pad)
        img.paste(Image.fromarray(t[..., :3]), (x, y + 14))
        if labels:
            d.text((x + 2, y), labels[k], fill=(0, 0, 0))
    return np.array(img)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True); ap.add_argument("--out", default="data/results/prog_demo")
    ap.add_argument("--size", type=int, default=384); ap.add_argument("--max-steps", type=int, default=24)
    ap.add_argument("--detail-passes", type=int, default=4); ap.add_argument("--max-detail-layers", type=int, default=200)
    ap.add_argument("--tau", type=float, default=0.96, help="stop adding detail layers once FG-Qual >= tau")
    ap.add_argument("--pro", action="store_true", help="DesignerPro: designer-exact regions + progressive render-aware layering (src/semantic/designer_pro.py)")
    ap.add_argument("--layered", action="store_true", help="progressive designer layering with render feedback (src/semantic/layered.py)")
    ap.add_argument("--flat", action="store_true", help="semantic flat mode: shading ignored, occluded shapes completed (src/semantic/flat.py)")
    ap.add_argument("--name-objects", action="store_true", help="name each object group with CLIP (cached openai/clip-vit-base-patch32)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    from src.utils.rendering import load_raster_target                 # transparent PNG -> composited on white
    rgb = np.array(load_raster_target(a.image).resize((a.size, a.size), Image.LANCZOS).convert("RGB"))
    namer = None
    if a.name_objects:
        from src.semantic.grouping import ClipNamer
        namer = ClipNamer()
    if a.pro:
        from src.semantic.designer_pro import DesignerPro
        gen = DesignerPro(namer=namer)
    elif a.layered:
        from src.semantic.layered import ProgressiveDesignerLayering
        gen = ProgressiveDesignerLayering(namer=namer)
    elif a.flat:
        from src.semantic.flat import FlatSemanticLayering
        gen = FlatSemanticLayering(namer=namer, geom_first=os.environ.get("GEOM_FIRST", "0") == "1")
    else:
      gen = ProgressiveLayeredGenerator(keep_trace=True, detail_passes=a.detail_passes, max_detail_layers=a.max_detail_layers, tau=a.tau, namer=namer)
    r = gen.generate(rgb)
    S = a.size
    open(f"{a.out}/result.svg", "w", encoding="utf-8").write(r["svg"])
    out = render_svg(r["svg"], S)
    diff = np.abs(out.astype(int) - rgb.astype(int)).mean(-1)
    Image.fromarray(np.hstack([rgb, out, np.repeat((255 - np.clip(diff * 3, 0, 255)).astype(np.uint8)[..., None], 3, -1)])).save(f"{a.out}/target_vs_render.png")
    # progression: evenly subsampled steps
    tr = r["trace"]
    pick = sorted(set(np.linspace(0, len(tr) - 1, min(a.max_steps, len(tr))).round().astype(int).tolist())) if tr else []
    small = 160
    tiles = [np.array(Image.fromarray(rgb).resize((small, small)))] + [render_svg(tr[k]["svg"], small) for k in pick]
    Image.fromarray(_grid(tiles, 6, ["target"] + [f"step {tr[k]['t']}" for k in pick])).save(f"{a.out}/progression.png")
    # layers alone
    defs = [d for d in r["svg"].split("<defs>")[1].split("</defs>")[0:1]] if "<defs>" in r["svg"] else []
    lt, ll = [], []
    for k, e in enumerate(r["elements"][: 36]):
        rgba = _alone(e["svg"], defs, S, S, small)
        bg = _checker(small, small); al = rgba[..., 3:4] / 255.0
        lt.append((bg * (1 - al) + rgba[..., :3] * al).astype(np.uint8))
        ll.append(f"L{k + 1} {e['name'][:22]}" if e.get("name") else f"L{k + 1} {(e['group']['id'] + ':') if e.get('group') else ''}{e['kind'][:6]}{' *' if e['completed'] else ''}")
    if lt:
        Image.fromarray(_grid(lt, 6, ll)).save(f"{a.out}/layers.png")
    st = dict(r["stats"])
    objs = {}
    for e in r["elements"]:
        if e.get("group"):
            objs.setdefault(e["group"]["id"], {"label": e["group"]["label"], "p": round(e["group"]["p"], 2), "shapes": 0})["shapes"] += 1
    st["objects"] = objs
    st.update(ssim=float(structural_similarity(out, rgb, channel_axis=2)), l1=float(np.abs(out.astype(float) - rgb.astype(float)).mean() / 255))
    json.dump(st, open(f"{a.out}/stats.json", "w"), indent=1)
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in st.items()}, indent=1))
    print("layers marked * are amodally completed (they continue under the shapes drawn above them)")


if __name__ == "__main__":
    main()
