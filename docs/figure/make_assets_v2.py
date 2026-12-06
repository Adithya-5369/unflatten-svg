"""thumbnails for the v2-style figure, from a real DesignerPro run on landscape.png (mountain-lake example)"""
import sys, io, json, numpy as np, cv2
sys.path.insert(0, ".")
from PIL import Image
import cairosvg
from lxml import etree
from src.semantic.designer_pro import DesignerPro
from src.semantic.pipeline import render_svg
OUT = "data/results/architecture_final/assets_v2/"
S = 512
rgb = np.array(Image.open(OUT + "landscape.png").convert("RGB"))
Image.fromarray(rgb).save(OUT + "target.png")
g = DesignerPro()
regs, pal, bg, st = g._build(rgb)
rng = np.random.default_rng(5)
vis = np.full((S, S, 3), 255, np.uint8)
for r in regs:
    vis[r["mask"]] = rng.integers(40, 235, 3)
Image.fromarray(vis).save(OUT + "regions.png")
am = (0.35 * rgb + 0.65 * 255).astype(np.uint8)
nc = 0
for r in regs:
    if r.get("completed"):
        nc += 1
        hid = r["full"] & ~r["mask"]
        am[hid] = (0.4 * am[hid] + 0.6 * np.array([220, 40, 60])).astype(np.uint8)
        cs, _ = cv2.findContours(r["full"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(am, cs, -1, (200, 20, 40), 1)
Image.fromarray(am).save(OUT + "amodal.png")
groups = g._group(regs, rgb, (S, S)); groups += g._layer_groups(regs, rgb, groups); g._after_grouping(regs, groups)
order, made, dropped = g._arrange(regs, groups)
gv = (0.25 * rgb + 0.75 * 255).astype(np.uint8)
cols = [(230, 80, 60), (60, 140, 220), (90, 180, 90), (240, 170, 40), (150, 90, 200), (40, 180, 180), (220, 90, 160), (120, 120, 120)]
for i, gr in enumerate(sorted(made, key=lambda x: -len(x["members"]))):
    for k in gr["members"]:
        gv[regs[k]["mask"]] = cols[i % len(cols)]
Image.fromarray(gv).save(OUT + "groups.png")
print("regions", len(regs), "completed", nc, "groups", [(gr.get("kind"), len(gr["members"])) for gr in made])

out = DesignerPro().generate(rgb)
tr = out["trace"]
print("trace", [(t["t"], t.get("layer")) for t in tr])
for t in tr:
    Image.fromarray(render_svg(t["svg"], S)).save(OUT + f"trace_{t['t']:02d}.png")
open(OUT + "result.svg", "w", encoding="utf-8").write(out["svg"])
NS = "{http://www.w3.org/2000/svg}"
root = etree.fromstring(out["svg"].encode())
defs = "".join(etree.tostring(d, encoding="unicode") for d in root if d.tag == NS + "defs")
info = []
for e in root:
    if e.tag != NS + "g" and e.tag != NS + "path":
        continue
    gid = e.get("id")
    one = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{root.get("viewBox")}" width="{S}" height="{S}">{defs}{etree.tostring(e, encoding="unicode")}</svg>'
    Image.open(io.BytesIO(cairosvg.svg2png(bytestring=one.encode(), output_width=S, output_height=S))).save(OUT + f"el_{gid}.png")
    info.append((gid, e.tag.split("}")[1], len(e.findall(".//" + NS + "path")) if e.tag == NS + "g" else 1))
print("top-level", info)
print({k: out["stats"].get(k) for k in ("n_layers", "n_groups", "ssim")})
