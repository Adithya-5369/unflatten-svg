"""Sketch benchmark: does a real hand-made drawing come out as an editable, faithful SVG?

Drawings: random samples of Meta's Amateur Drawings (Smith et al., ACM TOG 2023; MIT licence, github
facebookresearch/AnimatedDrawings), children's drawings photographed on paper (read from the Hugging Face copy
keshan/amateur_drawings-controlnet-dataset), each with a human-made mask of the drawn figure. The seed-0 sample
(amateur_sketch) is the development set the real-drawing fixes were tuned on; the seed-1 sample (amateur_sketch_test)
is disjoint and was scored once, after the fixes.

Methods:
- ours: the converter as shipped (mode auto: the sketch check decides the route);
- forced: the converter with the sketch check always saying yes (the sketch route on every drawing);
- old: the converter with the sketch check switched off (what the engine did before the sketch route);
- vtracer: VTracer with its default settings (a traditional tracer);
- before: "ours" as committed before the real-drawing fixes (run from a checkout of that commit with
  SKETCH_OUT pointing here and the method named "ours", then renamed).

Scores per drawing:
- route: which route the converter took (sketch detection rate);
- line recall / precision / F1: the drawn lines of the picture against the lines of the rendered SVG, within a
  tolerance of 1% of the long side. Lines are found the same way on both (dark against a local mean), so the judge
  is not this engine's own ink finder;
- the same three scores near the drawn figure only (the figure mask grown by three tolerances), so ruled or grid
  paper and the desk around the sheet do not count;
- figure colour error: mean Lab difference near the figure between the render and the photo, white-balanced by
  its own channel percentiles;
- SSIM of the render against the photo (secondary: a redraw on white paper loses the paper's shading on purpose);
- shapes, primitive share (circle, ellipse, rect, polygon, line: shapes a designer edits by handles, not nodes),
  path nodes, bytes;
- figure clicks: top-level units needed to select the drawn figure (80% recall and 80% precision, as in the photo
  editability benchmark), and Pass@1 / Pass@3.

    python -m src.evaluation.sketch_benchmark run old ours forced vtracer
    python -m src.evaluation.sketch_benchmark score
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

from .photo_editability import MAX_CLICKS, clicks_for, id_map

ROOT = Path(__file__).resolve().parents[2]
# the dev sample (seed 0, used while fixing the route) or the held-out test sample (seed 1, disjoint):
#   SKETCH_SET=amateur_sketch_test python -m src.evaluation.sketch_benchmark ...
SET = os.environ.get("SKETCH_SET", "amateur_sketch")
DATA = ROOT / "data" / "raw" / SET
SUFFIX = SET.removeprefix("amateur_sketch")
OUT = Path(os.environ.get("SKETCH_OUT", ROOT / "data" / "results" / f"sketch_bench{SUFFIX}"))
METHODS = ("ours", "forced", "old", "vtracer", "before")
PRIMITIVES = ("circle", "ellipse", "rect", "polygon", "polyline", "line")
SHAPES = (*PRIMITIVES, "path", "text", "use")
LINE_TOL = 0.01  # share of the long side
LINE_DARK = 18.0  # grey levels darker than the local mean


class _GpuWatch(logging.Handler):
    """Notices a stage that failed on the GPU. After a CUDA error the process's GPU state is broken, so every later
    model step would fail too and the drawing would quietly fall back to a weaker route."""

    hit = False

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "CUDA" in msg or "CUBLAS" in msg:
            _GpuWatch.hit = True


_DETECT = None  # the converter's own sketch check, kept before any method replaces it


def run(method: str) -> None:
    """Convert every drawing of the set with one method (finished drawings are skipped, so a run can resume).

    The old route (sketch check off) runs first: "ours" and "before" give the same result wherever their sketch check
    says no, so that result is reused there instead of being converted again."""
    global _DETECT
    rows = json.loads((DATA / "manifest.json").read_text())["rows"]
    out = OUT / method
    out.mkdir(parents=True, exist_ok=True)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    if method != "vtracer":
        sys.path.insert(0, str(ROOT / "src"))
        from PIL import Image

        import semantic.sketch as sk
        from semantic.convert import SKETCH_TEST_SIDE, _resize, convert

        logging.getLogger("semantic.convert").addHandler(_GpuWatch())

        _DETECT = _DETECT or sk.detect_sketch
        sk.detect_sketch = {
            "old": lambda *a, **k: None,
            "forced": lambda *a, **k: {"forced": True},  # every picture takes the sketch route
        }.get(method, _DETECT)
    old = json.loads((OUT / "old" / "meta.json").read_text()) if (OUT / "old" / "meta.json").exists() else {}
    for row in rows:
        svg_path = out / f"{row['id']}.svg"
        if svg_path.exists():
            continue
        if time.time() > float(os.environ.get("SKETCH_DEADLINE", "inf")):  # stop cleanly; a rerun resumes here
            print(method, "deadline reached, stopping", flush=True)
            sys.exit(4)
        src = DATA / f"{row['id']}_input.jpg"
        data = src.read_bytes()
        if method in ("ours", "before") and row["id"] in old:
            im = Image.open(src).convert("RGB")
            if _DETECT(_resize(im, SKETCH_TEST_SIDE, 1.0)) is None:
                svg_path.write_text((OUT / "old" / f"{row['id']}.svg").read_text(encoding="utf8"), encoding="utf8")
                meta[row["id"]] = dict(old[row["id"]])
                meta_path.write_text(json.dumps(meta, indent=1))
                continue
        t = time.time()
        if method == "vtracer":
            import vtracer

            svg, kind = vtracer.convert_bytes(data), "trace"
        else:
            try:
                res = convert(data, mode="auto")
                svg, kind = res["svg"], res.get("kind")
            except Exception as err:  # a failed conversion scores as an empty drawing
                if "CUDA" in str(err) or "CUBLAS" in str(err):
                    _GpuWatch.hit = True
                svg, kind = '<svg xmlns="http://www.w3.org/2000/svg"/>', f"failed: {type(err).__name__}"
            if _GpuWatch.hit:  # the GPU broke (usually out of memory): keep nothing, retry in a fresh process
                print(method, row["id"], "GPU failure, exiting for a retry", flush=True)
                sys.exit(3)
        svg_path.write_text(svg, encoding="utf8")
        meta[row["id"]] = {"sec": round(time.time() - t, 2), "kind": kind}
        meta_path.write_text(json.dumps(meta, indent=1))
        print(method, row["id"], meta[row["id"]], flush=True)


# ---------------------------------------------------------------------------------------------------- score
def _render(svg: str, W: int, H: int) -> np.ndarray:
    import cairosvg
    from PIL import Image

    svg = re.sub(r"<svg\b", '<svg preserveAspectRatio="none"', svg, count=1)
    png = cairosvg.svg2png(bytestring=svg.encode(), output_width=W, output_height=H, background_color="#ffffff")
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def lines(rgb: np.ndarray) -> np.ndarray:
    """Drawn lines: pixels clearly darker than their surroundings (a local mean over ~4% of the long side)."""
    import cv2

    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    s = 0.04 * max(g.shape)
    mean = cv2.GaussianBlur(g, (0, 0), s)
    m = (mean - g) > LINE_DARK
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= max(6, int(2e-5 * g.size))  # specks and JPEG noise are not lines
    return keep[lab]


def line_scores(a: np.ndarray, b: np.ndarray, tol: float) -> tuple[float, float]:
    """(recall of a's lines in b, precision of b's lines against a), each within tol pixels."""
    import cv2

    def near(m):
        return cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3) <= tol

    rec = float((a & near(b)).sum() / max(1, a.sum()))
    pre = float((b & near(a)).sum() / max(1, b.sum())) if b.any() else 0.0
    return rec, pre


def colour_error(src: np.ndarray, ren: np.ndarray, where: np.ndarray) -> float:
    """Mean Lab colour difference of the render from the photo, white-balanced so its paper is white (each channel
    divided by its own 95th percentile: no method's own lighting correction is used)."""
    from skimage.color import rgb2lab

    wb = np.clip(src / np.maximum(np.percentile(src.reshape(-1, 3), 95, axis=0), 1.0) * 255.0, 0, 255)
    a, b = rgb2lab(wb.astype(np.uint8)), rgb2lab(ren)
    return float(np.linalg.norm(a - b, axis=2)[where].mean()) if where.any() else float("nan")


def svg_stats(svg: str) -> dict:
    tags = re.findall(r"<(\w+)\b", svg)
    shapes = [t for t in tags if t in SHAPES]
    nodes = sum(len(re.findall(r"[MLCQSTAHVZmlcqstahvz]", d)) for d in re.findall(r'\sd="([^"]*)"', svg))
    return {
        "shapes": len(shapes),
        "primitive_share": sum(t in PRIMITIVES for t in shapes) / max(1, len(shapes)),
        "path_nodes": nodes,
        "bytes": len(svg.encode()),
    }


def score(methods: list[str]) -> None:
    from PIL import Image
    from skimage.metrics import structural_similarity

    rows = json.loads((DATA / "manifest.json").read_text())["rows"]
    per, summary = {}, {}
    for method in methods:
        meta = json.loads((OUT / method / "meta.json").read_text())
        recs = []
        for row in rows:
            p = OUT / method / f"{row['id']}.svg"
            if not p.exists():
                continue
            src = np.asarray(Image.open(DATA / f"{row['id']}_input.jpg").convert("RGB"))
            H, W = src.shape[:2]
            mask = np.asarray(Image.open(DATA / f"{row['id']}_mask.jpg").convert("L").resize((W, H))) > 127
            svg = p.read_text(encoding="utf8")
            try:
                ren = _render(svg, W, H)
            except Exception:
                ren = np.full_like(src, 255)
            tol = LINE_TOL * max(W, H)
            a, b = lines(src), lines(ren)
            rec, pre = line_scores(a, b, tol)
            f1 = 2 * rec * pre / max(1e-9, rec + pre)
            import cv2

            near_fig = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=int(3 * tol)) > 0
            fig_rec, fig_pre = line_scores(a & near_fig, b & near_fig, tol)
            fig_f1 = 2 * fig_rec * fig_pre / max(1e-9, fig_rec + fig_pre)
            has_fig = bool(mask.any())
            fig_de = colour_error(src, ren, near_fig) if has_fig else None
            g = lambda x: (0.299 * x[..., 0] + 0.587 * x[..., 1] + 0.114 * x[..., 2])  # noqa: E731
            ssim = float(structural_similarity(g(src), g(ren), data_range=255))
            try:
                ids, units = id_map(svg, W, H)
                clicks, _ = clicks_for(ids, mask, len(units)) if has_fig else (None, None)
            except Exception:
                clicks = MAX_CLICKS + 1
            recs.append(
                {
                    "id": row["id"],
                    "kind": meta.get(row["id"], {}).get("kind"),
                    "sec": meta.get(row["id"], {}).get("sec"),
                    "line_recall": rec,
                    "line_precision": pre,
                    "line_f1": f1,
                    "figure_line_recall": fig_rec if has_fig else None,
                    "figure_line_f1": fig_f1 if has_fig else None,
                    "figure_colour_de": fig_de,
                    "ssim": ssim,
                    "clicks": clicks,
                    **svg_stats(svg),
                }
            )
        per[method] = recs
        n = len(recs)

        def med(k, rs=recs):
            return float(np.median([r[k] for r in rs])) if rs else None

        def mean(k, rs=recs):
            v = [r[k] for r in rs if r[k] is not None]
            return float(np.mean(v)) if v else None

        summary[method] = {
            "n": n,
            "sketch_route": sum(r["kind"] == "sketch" for r in recs) / max(1, n),
            "routes": {k: sum(r["kind"] == k for r in recs) for k in sorted({str(r["kind"]) for r in recs})},
            "line_recall": mean("line_recall"),
            "line_precision": mean("line_precision"),
            "line_f1": mean("line_f1"),
            "figure_line_recall": mean("figure_line_recall"),
            "figure_line_f1": mean("figure_line_f1"),
            "figure_colour_de": mean("figure_colour_de"),
            "ssim": mean("ssim"),
            "shapes_median": med("shapes"),
            "primitive_share": mean("primitive_share"),
            "path_nodes_median": med("path_nodes"),
            "kb_median": med("bytes") / 1024 if n else None,
            "pass@1": float(np.mean([r["clicks"] <= 1 for r in recs if r["clicks"] is not None])),
            "pass@3": float(np.mean([r["clicks"] <= 3 for r in recs if r["clicks"] is not None])),
            "clicks_median": float(np.median([r["clicks"] for r in recs if r["clicks"] is not None])),
            "sec_median": med("sec"),
        }
    (OUT / "report.json").write_text(json.dumps({"summary": summary, "per_drawing": per}, indent=1))
    keys = list(next(iter(summary.values())).keys())
    print("metric".ljust(18) + "".join(m.rjust(14) for m in methods))
    for k in keys:
        if k == "routes":
            continue
        cells = []
        for m in methods:
            v = summary[m][k]
            cells.append(("-" if v is None else f"{v:.3f}" if isinstance(v, float) else str(v)).rjust(14))
        print(k.ljust(18) + "".join(cells))
    for m in methods:
        print(m, "routes", summary[m]["routes"])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("methods", nargs="+", choices=METHODS)
    s = sub.add_parser("score")
    s.add_argument("methods", nargs="*", default=list(METHODS))
    a = ap.parse_args()
    if a.cmd == "run":
        for m in a.methods:
            run(m)
    else:
        score([m for m in a.methods if (OUT / m / "meta.json").exists()])


if __name__ == "__main__":
    main()
