"""Masks of single real shapes (each element of the dev SVG sets drawn alone), as the 'free-form' examples for the
shape classifier. Elements that are themselves near-perfect primitives are dropped (they would be mislabelled).
Never reads the held-out set (real_val2_svgs)."""
import sys, os, io, glob, copy
import numpy as np, cv2, cairosvg
from lxml import etree
from PIL import Image
SETS = ["real_val_svgs", "real_occ_svgs", "complex_svgs"]
ROOT = r"D:\Technical Works\Major Project\data\raw"
SHAPES = ("path", "polygon", "circle", "ellipse", "rect", "polyline")
S = 160


def primitive_like(m):
    """True if the mask is (close to) a circle, ellipse, rectangle or simple convex polygon"""
    m8 = m.astype(np.uint8)
    cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if len(cs) != 1 or len(cs[0]) < 6:
        return True
    c = cs[0]; area = m.sum()
    def iou(mm): return (mm & m).sum() / max((mm | m).sum(), 1)
    e = cv2.fitEllipse(c); me = np.zeros_like(m8); cv2.ellipse(me, e, 1, -1)
    if iou(me.astype(bool)) > 0.95: return True
    r = cv2.minAreaRect(c); mr = np.zeros_like(m8); cv2.fillPoly(mr, [cv2.boxPoints(r).astype(np.int32)], 1)
    if iou(mr.astype(bool)) > 0.95: return True
    ap = cv2.approxPolyDP(c, 0.012 * cv2.arcLength(c, True), True)
    mp = np.zeros_like(m8); cv2.fillPoly(mp, [ap], 1)
    if len(ap) <= 12 and iou(mp.astype(bool)) > 0.97: return True
    return False


out = []
for s in SETS:
    for f in sorted(glob.glob(os.path.join(ROOT, s, "*.svg"))):
        try:
            tree = etree.parse(f)
        except Exception:
            continue
        root = tree.getroot()
        els = [e for e in root.iter() if isinstance(e.tag, str) and etree.QName(e).localname in SHAPES]
        for i in range(len(els)):
            r2 = copy.deepcopy(root)
            e2 = [e for e in r2.iter() if isinstance(e.tag, str) and etree.QName(e).localname in SHAPES]
            for j, e in enumerate(e2):
                if j != i:
                    e.getparent().remove(e)
            e = e2[i]
            for k in ("style", "stroke", "fill-opacity", "opacity", "filter", "mask", "clip-path"):
                e.attrib.pop(k, None)
            e.set("fill", "#000")
            try:
                png = cairosvg.svg2png(bytestring=etree.tostring(r2), output_width=S, output_height=S)
            except Exception:
                continue
            a = np.array(Image.open(io.BytesIO(png)).convert("RGBA"))[..., 3] >= 128
            if a.sum() < 60 or a.mean() > 0.9:
                continue
            ys, xs = np.nonzero(a)
            if xs.max() - xs.min() < 10 or ys.max() - ys.min() < 10:
                continue
            if primitive_like(a):
                continue
            out.append(np.packbits(a))
    print(s, len(out), flush=True)
np.save(os.path.join(os.path.dirname(__file__), "real_free.npy"), np.array(out))
print("saved", len(out))
