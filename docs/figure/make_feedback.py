"""Feedback heatmaps and palette swatches for the architecture figure.

The heatmaps show the CIELAB colour difference (Delta E) to the target inside one layer's own pixels, before and
after that layer is added. Also extracts up to 10 distinct region colours for the palette swatches. Reads the
assets written by make_assets.py from A and writes hm_before.png, hm_after.png and feedback.json there.

    python docs/figure/make_feedback.py    # run from the repository root

A is relative to the current directory; make_figure.py reads its assets from docs/figure/assets_v2/.
"""

import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from PIL import Image

from src.semantic.designer_pro import DesignerPro

A = "data/results/architecture_final/assets_v2/"
# Target, canvas before and after the shown layer, and that layer drawn alone.
T, BEFORE, AFTER, LAYER = "target.png", "trace_06.png", "trace_07.png", "el_object_5.png"


def lab(f):
    """Load an asset image as float CIELAB."""
    return cv2.cvtColor(np.array(Image.open(A + f).convert("RGB")).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def main():
    target_lab = lab(T)
    omega = np.array(Image.open(A + LAYER).convert("RGBA"))[..., 3] > 127  # the layer's own pixels
    contours, _ = cv2.findContours(omega.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = {}
    for name, f in (("before", BEFORE), ("after", AFTER)):
        delta_e = np.linalg.norm(lab(f) - target_lab, axis=2)
        out[name] = float(delta_e[omega].mean())
        scaled = np.clip(delta_e / 40, 0, 1)
        heatmap = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
        gray = np.array(Image.open(A + T).convert("L"))
        base = np.stack([gray * 0.25 + 150] * 3, -1).astype(np.uint8)
        base[omega] = heatmap[omega]
        cv2.drawContours(base, contours, -1, (40, 200, 255), 2)
        Image.fromarray(base).save(A + f"hm_{name}.png")
    rgb = np.array(Image.open(A + T).convert("RGB"))
    regions, _palette, _background, _stats = DesignerPro()._build(rgb)
    seen = []
    for region in sorted(regions, key=lambda r: -r["mask"].sum()):
        color = tuple(int(x) for x in np.median(rgb[region["mask"]], 0))
        if all(np.abs(np.array(color) - np.array(s)).sum() > 30 for s in seen):
            seen.append(color)
    out["palette"] = [f"#{c[0]:02x}{c[1]:02x}{c[2]:02x}" for c in seen[:10]]
    out["n_regions"] = len(regions)
    with open(A + "feedback.json", "w") as fh:
        json.dump(out, fh, indent=1)
    print(out)


if __name__ == "__main__":
    main()
