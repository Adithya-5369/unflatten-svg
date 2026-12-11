"""Thumbnails for the architecture figure, from a real DesignerPro run on landscape.png (mountain-lake example).

Reads landscape.png from OUT and writes there: target, region, amodal-completion and group views, one picture per
progressive build step (trace_NN.png), the result SVG and one picture per top-level element (el_<id>.png).

    python docs/figure/make_assets.py      # run from the repository root

OUT is relative to the current directory; make_figure.py reads its assets from docs/figure/assets_v2/.
"""

import io
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
import cairosvg
from lxml import etree
from PIL import Image

from src.semantic.designer_pro import DesignerPro
from src.semantic.pipeline import render_svg

OUT = "data/results/architecture_final/assets_v2/"
S = 512
NS = "{http://www.w3.org/2000/svg}"
GROUP_COLORS = [
    (230, 80, 60),
    (60, 140, 220),
    (90, 180, 90),
    (240, 170, 40),
    (150, 90, 200),
    (40, 180, 180),
    (220, 90, 160),
    (120, 120, 120),
]


def main():
    rgb = np.array(Image.open(OUT + "landscape.png").convert("RGB"))
    Image.fromarray(rgb).save(OUT + "target.png")
    gen = DesignerPro()
    regions, _palette, _background, _stats = gen._build(rgb)

    # Regions: each region in a random colour.
    rng = np.random.default_rng(5)
    region_view = np.full((S, S, 3), 255, np.uint8)
    for region in regions:
        region_view[region["mask"]] = rng.integers(40, 235, 3)
    Image.fromarray(region_view).save(OUT + "regions.png")

    # Amodal completion: hidden parts of completed regions in red over a faded target, with their full outline.
    amodal_view = (0.35 * rgb + 0.65 * 255).astype(np.uint8)
    n_completed = 0
    for region in regions:
        if region.get("completed"):
            n_completed += 1
            hidden = region["full"] & ~region["mask"]
            amodal_view[hidden] = (0.4 * amodal_view[hidden] + 0.6 * np.array([220, 40, 60])).astype(np.uint8)
            contours, _ = cv2.findContours(region["full"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(amodal_view, contours, -1, (200, 20, 40), 1)
    Image.fromarray(amodal_view).save(OUT + "amodal.png")

    # Groups: the same steps DesignerPro runs before emitting layers, then one colour per group (largest first).
    groups = gen._group(regions, rgb, (S, S))
    groups += gen._layer_groups(regions, rgb, groups)
    gen._after_grouping(regions, groups)
    _order, made, _dropped = gen._arrange(regions, groups)
    group_view = (0.25 * rgb + 0.75 * 255).astype(np.uint8)
    for i, group in enumerate(sorted(made, key=lambda x: -len(x["members"]))):
        for k in group["members"]:
            group_view[regions[k]["mask"]] = GROUP_COLORS[i % len(GROUP_COLORS)]
    Image.fromarray(group_view).save(OUT + "groups.png")
    print(
        "regions",
        len(regions),
        "completed",
        n_completed,
        "groups",
        [(group.get("kind"), len(group["members"])) for group in made],
    )

    # Full run: one picture per build step, the final SVG, and each top-level element drawn alone.
    out = DesignerPro().generate(rgb)
    trace = out["trace"]
    print("trace", [(step["t"], step.get("layer")) for step in trace])
    for step in trace:
        Image.fromarray(render_svg(step["svg"], S)).save(OUT + f"trace_{step['t']:02d}.png")
    with open(OUT + "result.svg", "w", encoding="utf-8") as fh:
        fh.write(out["svg"])
    root = etree.fromstring(out["svg"].encode())
    defs = "".join(etree.tostring(d, encoding="unicode") for d in root if d.tag == NS + "defs")
    info = []
    for e in root:
        if e.tag != NS + "g" and e.tag != NS + "path":
            continue
        element_id = e.get("id")
        single = (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{root.get("viewBox")}" width="{S}" height="{S}">'
            f"{defs}{etree.tostring(e, encoding='unicode')}</svg>"
        )
        Image.open(io.BytesIO(cairosvg.svg2png(bytestring=single.encode(), output_width=S, output_height=S))).save(
            OUT + f"el_{element_id}.png"
        )
        info.append((element_id, e.tag.split("}")[1], len(e.findall(".//" + NS + "path")) if e.tag == NS + "g" else 1))
    print("top-level", info)
    print({k: out["stats"].get(k) for k in ("n_layers", "n_groups", "ssim")})


if __name__ == "__main__":
    main()
