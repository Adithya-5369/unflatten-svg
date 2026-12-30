"""One-click edit test: does editing one shape do what it would do in the designer's own file?

Pixel scores cannot tell a rebuilt drawing from a good copy. Here every authored shape that is at least 25 % visible is
edited in the authored file and in the vectorised file, and the two edited pictures are compared:

  recolour   the shape gets a new colour
  move       the shape is shifted by 12 % of the canvas, showing what is behind it
  delete     the shape is removed, showing what is behind it

In the vectorised file the edit is applied to ONE element: the one on top at most of the shape's visible pixels, which
is what a click selects. An edit passes when, over all pixels that either edit changed, at most 10 % differ visibly
(dE > 10) from the authored result. This is the one-click case of the part-level editability idea of Pass@k
(arXiv:2611.10088), with authored SVG files as the reference; the numbers are not comparable with that paper.

At 256 pixels the outline of a thin shape is more than 10 % of its pixels, so the strict test also fails correct
elements for sub-pixel outline differences. `--tol 1` accepts outlines displaced by up to one pixel. Report both.

    python -m src.evaluation.edit_test --svg-dir <authored files> --pred <dir> [<dir> ...]

Each <dir> holds vectorised files with the names of the authored files (see error_analysis.py, which writes them).
"""

from __future__ import annotations

import argparse
import copy
import glob
import io
import json
import os
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

S = 256
SHIFT = 31
EDITS = ("recolour", "move", "delete")
NS = "{http://www.w3.org/2000/svg}"
DRAW = ("rect", "circle", "ellipse", "polygon", "path")


def layers(svg):
    """Every drawable element rendered alone, bottom to top: list of (S, S, 4) float arrays in 0..1."""
    import cairosvg
    from lxml import etree
    from PIL import Image

    root = etree.fromstring(svg.encode("utf-8"))

    def leaves(r):
        return [e for e in r.iter() if isinstance(e.tag, str) and e.tag.replace(NS, "") in DRAW]

    out = []
    for k in range(len(leaves(root))):
        single = copy.deepcopy(root)
        for q, e in enumerate(leaves(single)):
            if q != k:
                e.getparent().remove(e)
        png = cairosvg.svg2png(bytestring=etree.tostring(single), output_width=S, output_height=S)
        out.append(np.asarray(Image.open(io.BytesIO(png)).convert("RGBA"), np.float32) / 255.0)
    return out


def stack(items):
    """Composite the layers over white."""
    img = np.ones((S, S, 3), np.float32)
    for a in items:
        img = img * (1 - a[..., 3:]) + a[..., :3] * a[..., 3:]
    return img


def edit(items, k, kind, colour):
    """A copy of the layer list with element `k` edited."""
    out = list(items)
    if kind == "delete":
        del out[k]
    elif kind == "recolour":
        new = items[k].copy()
        new[..., :3] = colour
        out[k] = new
    else:
        new = np.zeros_like(items[k])
        new[SHIFT:, SHIFT:] = items[k][:-SHIFT, :-SHIFT]
        out[k] = new
    return out


def _visible(a, b):
    """True where two pictures differ visibly (dE > 10)."""
    from skimage.color import rgb2lab

    return np.linalg.norm(rgb2lab(a) - rgb2lab(b), axis=2) > 10


def _outside(a, b, tol):
    """True where the colour of `a` is visibly outside the colours `b` has within `tol` pixels."""
    from scipy.ndimage import maximum_filter, minimum_filter
    from skimage.color import rgb2lab

    a, b, size = rgb2lab(a), rgb2lab(b), (2 * tol + 1, 2 * tol + 1, 1)
    low, high = minimum_filter(b, size, mode="nearest"), maximum_filter(b, size, mode="nearest")
    return np.linalg.norm(np.maximum(np.maximum(low - a, a - high), 0), axis=2) > 10


def _wrong(a, b, tol):
    """Visible difference; with `tol` > 0, an outline displaced by up to `tol` pixels is not a difference.

    Checked both ways, so a thin line missing from either picture still counts.
    """
    return _outside(a, b, tol) | _outside(b, a, tol) if tol else _visible(a, b)


def edit_scores(gt_svg, pred_svg, tol=0):
    """[(visible fraction, {edit: passed})] for every authored shape at least 25 % visible."""
    G, P = layers(gt_svg), layers(pred_svg)
    top_g, top_p = np.full((S, S), -1), np.full((S, S), -1)
    for i, a in enumerate(G):
        top_g[a[..., 3] > 0.5] = i
    for j, a in enumerate(P):
        top_p[a[..., 3] > 0.5] = j
    g0, p0 = stack(G), stack(P)
    out = []
    for i, a in enumerate(G):
        vis = top_g == i
        size = int((a[..., 3] > 0.5).sum())
        if vis.sum() < 12 or vis.sum() < 0.25 * size:
            continue
        hits = np.bincount(top_p[vis] + 1, minlength=len(P) + 1)[1:]
        j = int(hits.argmax()) if len(P) and hits.any() else None
        own = g0[vis].mean(0)
        colour = np.array([1.0, 0.0, 0.8] if abs(own - [1.0, 0.0, 0.8]).sum() > 1 else [0.0, 0.8, 0.2], np.float32)
        passed = {}
        for kind in EDITS:
            g1 = stack(edit(G, i, kind, colour))
            p1 = p0 if j is None else stack(edit(P, j, kind, colour))
            changed = _visible(g0, g1) | _visible(p0, p1)
            # an edit without a visible effect in either file (a shape on its own colour) says nothing
            passed[kind] = None if changed.sum() < 12 else bool((_wrong(p1, g1, tol) & changed).sum() <= 0.1 * changed.sum())
        out.append((float(vis.sum() / size), passed))
    return out


def _one(job):
    name, gt_path, preds, tol = job
    res = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with open(gt_path, encoding="utf-8", errors="replace") as fh:
            gt = fh.read()
        for d in preds:
            try:
                with open(os.path.join(d, name), encoding="utf-8") as fh:
                    res[d] = edit_scores(gt, fh.read(), tol)
            except Exception as e:
                res[d] = f"{type(e).__name__}: {e}"[:200]
    return name, res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svg-dir", required=True)
    ap.add_argument("--pred", nargs="+", required=True, help="the first one is the baseline")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tol", type=int, default=0, help="outline displacement in pixels that is not an error")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    names = [os.path.basename(f) for f in sorted(glob.glob(os.path.join(a.svg_dir, "*.svg")))]
    # a file only some methods have a result for stays in: the missing one is reported as a failure
    names = [n for n in names if any(os.path.exists(os.path.join(d, n)) for d in a.pred)]
    names = names[: a.limit] if a.limit else names
    with ProcessPoolExecutor(a.workers) as pool:
        res = dict(pool.map(_one, [(n, os.path.join(a.svg_dir, n), a.pred, a.tol) for n in names], chunksize=2))
    failed = {d: [n for n in names if isinstance(res[n][d], str)] for d in a.pred}
    use = [n for n in names if not any(n in v for v in failed.values())]
    print(f"{len(use)} files, failures: { {os.path.basename(d): len(v) for d, v in failed.items()} }")
    rng = np.random.default_rng(0)
    draws = rng.integers(0, len(use), (10000, len(use)))

    def per_file(d, kinds):
        """Pass rate of each file over its shapes and the given edits (nan when no edit had an effect)."""
        out = []
        for n in use:
            v = [p[k] for _, p in res[n][d] for k in kinds if p[k] is not None]
            out.append(np.mean(v) if v else np.nan)
        return np.array(out, float)

    for label, kinds in (*((k, (k,)) for k in EDITS), ("all edits", EDITS)):
        base = per_file(a.pred[0], kinds)
        for d in a.pred:
            x = per_file(d, kinds)
            diff = x - base
            ci = np.percentile(np.nanmean(diff[draws], 1), [2.5, 97.5])
            print(
                f"{label:10s} {os.path.basename(os.path.normpath(d)):28s} pass {np.nanmean(x):.3f}  "
                f"diff {np.nanmean(diff):+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]  "
                f"W/L {(diff > 1e-9).sum()}/{(diff < -1e-9).sum()}"
            )
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(res, fh)


if __name__ == "__main__":
    main()
