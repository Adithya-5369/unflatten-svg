"""Collect masks of single real shapes as the "free-form" examples for the shape classifier.

Every shape element of the development SVG sets is drawn alone. Elements that are themselves near-perfect
primitives are dropped, since they would be mislabelled as free-form. The held-out set (real_val2_svgs) is never
read. Writes the packed masks to real_free.npy next to this script.

    python real_masks.py
"""

import copy
import glob
import io
import os

import cairosvg
import cv2
import numpy as np
from lxml import etree
from PIL import Image

SETS = ["real_val_svgs", "real_occ_svgs", "complex_svgs"]
ROOT = r"D:\Technical Works\Major Project\data\raw"
SHAPES = ("path", "polygon", "circle", "ellipse", "rect", "polyline")
S = 160


def primitive_like(m):
    """True if the mask is (close to) a circle, ellipse, rectangle or simple convex polygon."""
    m8 = m.astype(np.uint8)
    contours, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(contours) != 1 or len(contours[0]) < 6:
        return True
    contour = contours[0]

    def iou(other):
        return (other & m).sum() / max((other | m).sum(), 1)

    ellipse = cv2.fitEllipse(contour)
    ellipse_mask = np.zeros_like(m8)
    cv2.ellipse(ellipse_mask, ellipse, 1, -1)
    if iou(ellipse_mask.astype(bool)) > 0.95:
        return True
    rect = cv2.minAreaRect(contour)
    rect_mask = np.zeros_like(m8)
    cv2.fillPoly(rect_mask, [cv2.boxPoints(rect).astype(np.int32)], 1)
    if iou(rect_mask.astype(bool)) > 0.95:
        return True
    approx = cv2.approxPolyDP(contour, 0.012 * cv2.arcLength(contour, True), True)
    poly_mask = np.zeros_like(m8)
    cv2.fillPoly(poly_mask, [approx], 1)
    return bool(len(approx) <= 12 and iou(poly_mask.astype(bool)) > 0.97)


def main():
    out = []
    for set_name in SETS:
        for f in sorted(glob.glob(os.path.join(ROOT, set_name, "*.svg"))):
            try:
                tree = etree.parse(f)
            except Exception:
                continue
            root = tree.getroot()
            elements = [e for e in root.iter() if isinstance(e.tag, str) and etree.QName(e).localname in SHAPES]
            for i in range(len(elements)):
                single = copy.deepcopy(root)
                single_elements = [
                    e for e in single.iter() if isinstance(e.tag, str) and etree.QName(e).localname in SHAPES
                ]
                for j, e in enumerate(single_elements):
                    if j != i:
                        e.getparent().remove(e)
                e = single_elements[i]
                # Draw the element as a plain opaque black fill so its alpha is exactly its shape.
                for attr in ("style", "stroke", "fill-opacity", "opacity", "filter", "mask", "clip-path"):
                    e.attrib.pop(attr, None)
                e.set("fill", "#000")
                try:
                    png = cairosvg.svg2png(bytestring=etree.tostring(single), output_width=S, output_height=S)
                except Exception:
                    continue
                alpha = np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] >= 128
                if alpha.sum() < 60 or alpha.mean() > 0.9:
                    continue
                ys, xs = np.nonzero(alpha)
                if xs.max() - xs.min() < 10 or ys.max() - ys.min() < 10:
                    continue
                if primitive_like(alpha):
                    continue
                out.append(np.packbits(alpha))
        print(set_name, len(out), flush=True)
    np.save(os.path.join(os.path.dirname(__file__), "real_free.npy"), np.array(out))
    print("saved", len(out))


if __name__ == "__main__":
    main()
