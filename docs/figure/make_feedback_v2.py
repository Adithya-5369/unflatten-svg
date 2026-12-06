"""feedback heatmaps (ΔE in the layer's own pixels, before/after layer t) + palette swatches for the v2-style figure"""
import sys, json, numpy as np, cv2
sys.path.insert(0, ".")
from PIL import Image
from src.semantic.designer_pro import DesignerPro
A = "data/results/architecture_final/assets_v2/"
T, BEFORE, AFTER, LAYER = "target.png", "trace_06.png", "trace_07.png", "el_object_5.png"
lab = lambda f: cv2.cvtColor(np.array(Image.open(A + f).convert("RGB")).astype(np.float32) / 255, cv2.COLOR_RGB2LAB)
I = lab(T)
omega = np.array(Image.open(A + LAYER).convert("RGBA"))[..., 3] > 127
k = cv2.dilate(omega.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
cs, _ = cv2.findContours(omega.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
out = {}
for name, f in (("before", BEFORE), ("after", AFTER)):
    de = np.linalg.norm(lab(f) - I, axis=2)
    out[name] = float(de[omega].mean())
    v = np.clip(de / 40, 0, 1)
    hm = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)[..., ::-1]
    g = np.array(Image.open(A + T).convert("L"))
    base = np.stack([g * 0.25 + 150] * 3, -1).astype(np.uint8)
    base[omega] = hm[omega]
    cv2.drawContours(base, cs, -1, (40, 200, 255), 2)
    Image.fromarray(base).save(A + f"hm_{name}.png")
rgb = np.array(Image.open(A + T).convert("RGB"))
regs, pal, bg, st = DesignerPro()._build(rgb)
seen = []
for r in sorted(regs, key=lambda r: -r["mask"].sum()):
    c = tuple(int(x) for x in np.median(rgb[r["mask"]], 0))
    if all(np.abs(np.array(c) - np.array(s)).sum() > 30 for s in seen):
        seen.append(c)
out["palette"] = ["#%02x%02x%02x" % c for c in seen[:10]]
out["n_regions"] = len(regs)
json.dump(out, open(A + "feedback.json", "w"), indent=1)
print(out)
