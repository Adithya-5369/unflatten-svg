"""Build the example set of the project page: website/cases/ + website/cases.js.
    venv/Scripts/python.exe website/build_cases.py
1. benchmark scenes: copied from the SVG gallery (data/results/svg_gallery, real designer SVGs, with scores vs VTracer);
2. emoji and icons: Twemoji (CC-BY 4.0) from data/raw/emoji_dev, converted with src/semantic/convert.py exactly like an
   upload (a converted case is cached; delete its folder to redo it).
"""
import io, json, os, re, shutil, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "data", "results", "svg_gallery")
DST = os.path.join(ROOT, "website", "cases")
EMOJI = os.path.join(ROOT, "data", "raw", "emoji_dev", "src", "assets", "svg")
TITLES = {
    "occ_0155": "Heart badge", "val_01674": "Diamond button", "occ_0133": "Soft blobs", "val_00424": "Idea bulb",
    "occ_0003": "Exit sign", "occ_0094": "Target and cursor", "occ_0027": "Upload", "occ_0140": "Flag",
    "occ_0000": "Podium", "occ_0161": "Coin", "val_01599": "TV badge", "val_02030": "Shield", "val_00759": "Small badge",
    "val_01493": "Medal", "occ_0123": "Magic hat", "val_00777": "Donkey", "occ_0170": "Open book", "occ_0083": "Bunting",
}
SKIP = {"occ_0174", "occ_0179"}            # real brand logos (card issuer, broadcaster): kept out of a public page
# (file, title, recolour to one ink or None)
EXTRAS = [("1f600", "Grinning face", None), ("1f3ae", "Game controller", None), ("1f3c4-1f3fd", "Surfer", None),
          ("1f9d1-200d-1f9bd-200d-27a1-fe0f", "Wheelchair", None), ("1f6a3-200d-2642-fe0f", "Rowing", None),
          ("1f6b2", "Bicycle glyph", "#0057b8"), ("2764", "Heart", None), ("1f3ae", "Controller silhouette", "#1d1d1f")]
LEVEL = {"mono": 0, "simple": 1, "medium": 2, "high": 3, "emoji": 4}


def _shapes(svg):
    return dict(sorted({k: len(re.findall(f'data-shape="{k}"', svg)) for k in set(re.findall(r'data-shape="([a-z_]+)"', svg))}.items()))


def gallery():
    out = []
    for d in sorted(os.listdir(SRC)):
        p = os.path.join(SRC, d)
        if not os.path.isdir(p) or not os.path.exists(os.path.join(p, "result.svg")):
            continue
        st = json.load(open(os.path.join(p, "stats.json")))
        if st["name"] in SKIP:
            continue
        od = os.path.join(DST, d); os.makedirs(od, exist_ok=True)
        shutil.copy(os.path.join(p, "target.png"), os.path.join(od, "input.png"))
        for a, b in (("result.svg", "ours.svg"), ("vtracer.svg", "vtracer.svg")):
            shutil.copy(os.path.join(p, a), os.path.join(od, b))
        svg = open(os.path.join(od, "ours.svg"), encoding="utf-8").read()
        o, v = st["ours"], st["vtracer"]
        r = lambda x: None if x is None else round(float(x), 3)
        out.append({"id": d, "title": TITLES.get(st["name"], st["name"]), "level": st["level"], "kind": "layered",
                    "gt_shapes": st["n_shapes"], "shapes": _shapes(svg),
                    "ours": {"ssim": r(o["recon_ssim"]), "hidden_iou": r(o["full_iou_occluded_rm"]), "coords": o["n_coords"]},
                    "vtracer": {"ssim": r(v["recon_ssim"]), "hidden_iou": r(v["full_iou_occluded_rm"]), "coords": v["n_coords"]}})
    return out


def extras():
    import cairosvg
    from PIL import Image
    from src.semantic.convert import convert
    out = []
    for name, title, ink in EXTRAS:
        f = os.path.join(EMOJI, name + ".svg")
        cid = ("mono_" if ink else "emoji_") + name
        od = os.path.join(DST, cid)
        meta_p = os.path.join(od, "meta.json")
        if not os.path.exists(meta_p) and not os.path.exists(f):
            continue
        os.makedirs(od, exist_ok=True)
        if not os.path.exists(meta_p):
            s = open(f, encoding="utf-8").read()
            if ink:
                s = re.sub(r'fill="#[0-9A-Fa-f]{3,6}"', f'fill="{ink}"', s)
            png = cairosvg.svg2png(bytestring=s.encode(), output_width=512, output_height=512)
            Image.open(io.BytesIO(png)).save(os.path.join(od, "input.png"))
            r = convert(png)
            open(os.path.join(od, "ours.svg"), "w", encoding="utf-8").write(r.pop("svg"))
            json.dump(r, open(meta_p, "w"), indent=1)
            print("converted", cid, r["kind"], r["layers"], "layers", r["sec"], "s")
        m = json.load(open(meta_p))
        svg = open(os.path.join(od, "ours.svg"), encoding="utf-8").read()
        out.append({"id": cid, "title": title, "level": "mono" if m["kind"] == "mono" else "emoji", "kind": m["kind"],
                    "gt_shapes": None, "shapes": _shapes(svg),
                    "meta": {k: m[k] for k in ("kind", "layers", "shapes", "colours", "sec")}})
    return out


def main():
    os.makedirs(DST, exist_ok=True)
    cases = gallery() + extras()
    cases.sort(key=lambda c: (LEVEL.get(c["level"], 9), c["gt_shapes"] or 0, c["id"]))
    for c in cases:  # inline the SVG text so the page also works when opened straight from disk (file://)
        c["ours_svg"] = open(os.path.join(DST, c["id"], "ours.svg"), encoding="utf-8").read()
        vt = os.path.join(DST, c["id"], "vtracer.svg")
        c["vtracer_svg"] = open(vt, encoding="utf-8").read() if os.path.exists(vt) else None
    with open(os.path.join(ROOT, "website", "cases.js"), "w", encoding="utf-8") as f:
        f.write("// generated by website/build_cases.py\nwindow.CASES = " + json.dumps(cases) + ";\n")
    print(f"{len(cases)} cases -> website/cases/")


if __name__ == "__main__":
    main()
