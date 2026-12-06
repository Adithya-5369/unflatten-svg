"""
A designer-style test scene with KNOWN objects made of parts (tree = trunk + overlapping crown discs, house = wall + roof +
door + window, cloud = overlapping discs, sun, ground, sky). Used to check that layers come out as OBJECTS, not random paths.
    python -m src.evaluation.designer_scene --out data/results/designer_scene
Writes scene.svg (ground truth, one <g id=object> per object) and scene.png.
"""
import argparse, io, os


def scene_svg(S=512, variant=0):
    dx = 30 * variant
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {S} {S}" width="{S}" height="{S}">
<rect x="0" y="0" width="{S}" height="{S}" fill="#bfe3f5"/>
<g id="sun"><circle cx="{420 - dx}" cy="90" r="45" fill="#f7c948"/></g>
<g id="cloud"><ellipse cx="{150 + dx}" cy="95" rx="55" ry="28" fill="#ffffff"/><circle cx="{125 + dx}" cy="80" r="30" fill="#ffffff"/><circle cx="{170 + dx}" cy="72" r="34" fill="#ffffff"/></g>
<g id="ground"><rect x="0" y="380" width="{S}" height="132" fill="#7bc36a"/></g>
<g id="tree_1"><rect x="{95 + dx}" y="290" width="26" height="110" fill="#8a5a2b"/><circle cx="{108 + dx}" cy="265" r="52" fill="#2f8f46"/><circle cx="{78 + dx}" cy="290" r="34" fill="#3aa655"/><circle cx="{140 + dx}" cy="292" r="36" fill="#3aa655"/></g>
<g id="house"><rect x="{230 + dx}" y="280" width="140" height="120" fill="#e9d8a6"/><polygon points="{215 + dx},285 {300 + dx},210 {385 + dx},285" fill="#c0392b"/><rect x="{285 + dx}" y="335" width="32" height="65" fill="#6d4c41"/><rect x="{245 + dx}" y="305" width="30" height="28" fill="#5dade2"/></g>
<g id="tree_2"><rect x="{420 - dx // 2}" y="300" width="20" height="95" fill="#8a5a2b"/><circle cx="{430 - dx // 2}" cy="280" r="40" fill="#2f8f46"/><circle cx="{452 - dx // 2}" cy="300" r="26" fill="#3aa655"/></g>
</svg>'''


def main():
    import cairosvg
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data/results/designer_scene"); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    svg = scene_svg()
    open(os.path.join(a.out, "scene.svg"), "w").write(svg)
    cairosvg.svg2png(bytestring=svg.encode(), write_to=os.path.join(a.out, "scene.png"), output_width=512, output_height=512)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
