"""Build the example set of the project page: website/cases/ and website/cases.js.

    venv/Scripts/python.exe website/build_cases.py

The examples come from two sources:

1. Designer icons, copied from the SVG gallery (data/results/svg_gallery, real designer SVGs).
2. Emoji and icons from Twemoji (CC-BY 4.0) in data/raw/emoji_dev, converted with src/semantic/convert.py exactly
   like an upload. A converted case is cached; delete its folder to convert it again.

Each case gets a folder under website/cases/ (input.png, ours.svg) and an entry in website/cases.js, which the
page reads as window.CASES.
"""

import io
import json
import os
import re
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
SRC = os.path.join(ROOT, "data", "results", "svg_gallery")
DST = os.path.join(ROOT, "website", "cases")
EMOJI = os.path.join(ROOT, "data", "raw", "emoji_dev", "src", "assets", "svg")
# Display titles for the gallery scenes, by scene name.
TITLES = {
    "occ_0155": "Heart badge",
    "val_01674": "Diamond button",
    "occ_0133": "Soft blobs",
    "val_00424": "Idea bulb",
    "occ_0003": "Exit sign",
    "occ_0094": "Target and cursor",
    "occ_0027": "Upload",
    "occ_0140": "Flag",
    "occ_0000": "Podium",
    "occ_0161": "Coin",
    "val_01599": "TV badge",
    "val_02030": "Shield",
    "val_00759": "Small badge",
    "val_01493": "Medal",
    "occ_0123": "Magic hat",
    "val_00777": "Donkey",
    "occ_0170": "Open book",
    "occ_0083": "Bunting",
}
SKIP = {"occ_0174", "occ_0179"}  # real brand logos (card issuer, broadcaster): kept out of a public page
# Twemoji cases as (file name, title, colour to recolour every fill to, or None to keep the colours).
EXTRAS = [
    ("1f600", "Grinning face", None),
    ("1f3ae", "Game controller", None),
    ("1f3c4-1f3fd", "Surfer", None),
    ("1f9d1-200d-1f9bd-200d-27a1-fe0f", "Wheelchair", None),
    ("1f6a3-200d-2642-fe0f", "Rowing", None),
    ("1f6b2", "Bicycle glyph", "#0057b8"),
    ("2764", "Heart", None),
    ("1f3ae", "Controller silhouette", "#1d1d1f"),
]
# Order of the case groups on the page.
LEVEL = {"emoji": 0, "mono": 1, "icon": 2}


def _read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def _shapes(svg):
    """Count the shapes in `svg` by their data-shape kind, as a dict sorted by kind."""
    kinds = set(re.findall(r'data-shape="([a-z_]+)"', svg))
    counts = {kind: len(re.findall(f'data-shape="{kind}"', svg)) for kind in kinds}
    return dict(sorted(counts.items()))


def gallery():
    """Copy the designer icons from the SVG gallery into website/cases/ and return their case entries."""
    cases = []
    for scene_dir in sorted(os.listdir(SRC)):
        src_path = os.path.join(SRC, scene_dir)
        if not os.path.isdir(src_path) or not os.path.exists(os.path.join(src_path, "result.svg")):
            continue
        with open(os.path.join(src_path, "stats.json")) as f:
            stats = json.load(f)
        if stats["name"] in SKIP:
            continue
        out_dir = os.path.join(DST, scene_dir)
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy(os.path.join(src_path, "target.png"), os.path.join(out_dir, "input.png"))
        shutil.copy(os.path.join(src_path, "result.svg"), os.path.join(out_dir, "ours.svg"))
        # The page shows no vtracer comparison: remove any stale vtracer.svg in the case folder.
        vtracer_svg = os.path.join(out_dir, "vtracer.svg")
        if os.path.exists(vtracer_svg):
            os.remove(vtracer_svg)
        svg = _read_text(os.path.join(out_dir, "ours.svg"))
        cases.append(
            {
                "id": scene_dir,
                "title": TITLES.get(stats["name"], stats["name"]),
                "level": "icon",
                "kind": "layered",
                "gt_shapes": stats["n_shapes"],
                "shapes": _shapes(svg),
            }
        )
    return cases


def extras():
    """Convert the Twemoji cases (cached in their folders) and return their case entries."""
    import cairosvg
    from PIL import Image

    from src.semantic.convert import convert

    cases = []
    for name, title, ink in EXTRAS:
        emoji_svg = os.path.join(EMOJI, name + ".svg")
        case_id = ("mono_" if ink else "emoji_") + name
        out_dir = os.path.join(DST, case_id)
        meta_path = os.path.join(out_dir, "meta.json")
        if not os.path.exists(meta_path) and not os.path.exists(emoji_svg):
            continue
        os.makedirs(out_dir, exist_ok=True)
        if not os.path.exists(meta_path):
            source = _read_text(emoji_svg)
            if ink:
                source = re.sub(r'fill="#[0-9A-Fa-f]{3,6}"', f'fill="{ink}"', source)
            png = cairosvg.svg2png(bytestring=source.encode(), output_width=512, output_height=512)
            Image.open(io.BytesIO(png)).save(os.path.join(out_dir, "input.png"))
            result = convert(png)
            with open(os.path.join(out_dir, "ours.svg"), "w", encoding="utf-8") as f:
                f.write(result.pop("svg"))
            with open(meta_path, "w") as f:
                json.dump(result, f, indent=1)
            print("converted", case_id, result["kind"], result["layers"], "layers", result["sec"], "s")
        with open(meta_path) as f:
            meta = json.load(f)
        svg = _read_text(os.path.join(out_dir, "ours.svg"))
        cases.append(
            {
                "id": case_id,
                "title": title,
                "level": "mono" if meta["kind"] == "mono" else "emoji",
                "kind": meta["kind"],
                "gt_shapes": None,
                "shapes": _shapes(svg),
                "meta": {k: meta[k] for k in ("kind", "layers", "shapes", "colours", "sec")},
            }
        )
    return cases


def main():
    os.makedirs(DST, exist_ok=True)
    cases = gallery() + extras()
    cases.sort(key=lambda c: (LEVEL.get(c["level"], 9), c["gt_shapes"] or 0, c["id"]))
    # Inline the SVG text so the page also works when opened straight from disk (file://).
    for case in cases:
        case["ours_svg"] = _read_text(os.path.join(DST, case["id"], "ours.svg"))
    with open(os.path.join(ROOT, "website", "cases.js"), "w", encoding="utf-8") as f:
        f.write("// generated by website/build_cases.py\nwindow.CASES = " + json.dumps(cases) + ";\n")
    print(f"{len(cases)} cases -> website/cases/")


if __name__ == "__main__":
    main()
