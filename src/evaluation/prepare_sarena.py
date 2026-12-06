"""
Prepare an open benchmark's SVG files for our layered benchmark AND report how much of it our method can handle (coverage).
    hf download InternSVG/SArena SArena.zip --repo-type dataset --local-dir D:\\data\\sarena
    (extract the zip; read only the .svg / image files, never unpickle anything)
    python -m src.evaluation.prepare_sarena --root D:\\data\\sarena\\SArena --out data/raw/sarena_svgs [--max 300]
Then:  python -m src.evaluation.real_benchmark --svg-dir data/raw/sarena_svgs
Works on any folder tree of .svg files (SArena, SVG-Stack dumps, MMSVG, SVGenius ...). Written without access to the dataset in the
authoring sandbox: check the folder layout and licence (the SArena card says apache-2.0) before use.
"""
import argparse, collections, os, shutil
from lxml import etree

NS = "{http://www.w3.org/2000/svg}"
DRAW = ("rect", "circle", "ellipse", "polygon", "path")


def classify(svg_text: str) -> str:
    """first reason a file cannot be used by the flat-fill layered benchmark, or 'ok'."""
    try:
        root = etree.fromstring(svg_text.encode("utf-8"))
    except Exception:
        return "unparsable"
    tags = [e.tag.replace(NS, "") for e in root.iter() if isinstance(e.tag, str)]
    if any(t in ("text", "image", "use", "filter", "mask", "clipPath") for t in tags): return "text/image/filter/mask/clip/use"
    leaves = [e for e in root.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]
    if any(t in ("line", "polyline") for t in tags): return "line/polyline"
    if any(e.get("stroke") not in (None, "none") or "stroke:" in (e.get("style") or "").replace("stroke:none", "") for e in leaves + [root]): return "strokes"
    if len(leaves) < 2: return "fewer than 2 shapes"
    if len(leaves) > 14: return "more than 14 shapes"
    return "ok"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default="data/raw/sarena_svgs"); ap.add_argument("--max", type=int, default=300)
    ap.add_argument("--max-chars", type=int, default=20000); a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    why = collections.Counter(); kept = 0; seen = 0
    for dp, _, fs in os.walk(a.root):
        for f in sorted(fs):
            if not f.lower().endswith(".svg"): continue
            seen += 1
            try: t = open(os.path.join(dp, f), encoding="utf-8", errors="replace").read()
            except Exception: why["unreadable"] += 1; continue
            r = "too long" if len(t) > a.max_chars else classify(t)
            why[r] += 1
            if r == "ok" and kept < a.max:
                rel = os.path.relpath(os.path.join(dp, f), a.root).replace(os.sep, "_")
                open(os.path.join(a.out, rel), "w", encoding="utf-8").write(t); kept += 1
    print(f"scanned {seen} svg files -> kept {kept} in {a.out}\n\ncoverage (why files were / were not usable by the flat-fill pipeline):")
    for k, v in why.most_common(): print(f"  {k:36s} {v:6d}  {v/max(seen,1):6.1%}")
    print("\nReport this coverage table next to any result: the method only claims the 'ok' share.")


if __name__ == "__main__":
    main()
