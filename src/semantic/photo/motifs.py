"""Textured objects (a flower cluster, foliage, gravel) rebuilt as one motif repeated with <use>.

Traced as colour regions, a textured object becomes hundreds of irregular patches: the look of a painting.
Instead it keeps a coarse base (its outline in a few smooth gradient shapes), and its small bright blobs (florets,
leaves, pebbles) each become a <use> of one motif, placed, scaled, turned and coloured from the photo. The motif is
the outline of a small loose copy found elsewhere in the photo (a single floret lying on the table); without one a
plain ellipse is used. Loose copies are drawn with the same motif.
"""

from __future__ import annotations

import cv2
import numpy as np


def texture_energy(lightness, mask) -> float:
    """Share of the object's inner pixels with a strong small-scale Laplacian response (0 = smooth, 1 = busy)."""
    log = np.abs(cv2.Laplacian(cv2.GaussianBlur(lightness.astype(np.float32), (0, 0), 2.0), cv2.CV_32F))
    core = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    return float(np.mean(log[core] > 1.0)) if core.any() else 0.0


def is_textured(mask, energy, min_area=0.02, min_energy=0.4) -> bool:
    """Whether an object is texture (many small light and dark blobs) rather than a few smooth surfaces."""
    return mask.sum() >= min_area * mask.size and energy >= min_energy


def blob_radius(rgb, mask, radii=(3, 4, 5, 6, 8, 10, 13, 16, 20)) -> float:
    """The texture's typical blob radius: the scale where the scale-normalised blob response is strongest."""
    lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    core = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    if core.sum() < 50:
        core = mask
    best, best_r = -1.0, radii[0]
    for r in radii:
        s = r / np.sqrt(2)
        response = -cv2.Laplacian(cv2.GaussianBlur(lightness, (0, 0), s), cv2.CV_32F) * s * s
        v = float(np.percentile(response[core], 95))
        if v > best:
            best, best_r = v, r
    return float(best_r)


def template_symbol(template, smooth_path, sid) -> str:
    """A <symbol> with the template's outline, centred on 0,0 with unit radius; its fill follows `color`."""
    ys, xs = np.nonzero(template)
    cy, cx = ys.mean(), xs.mean()
    r = np.sqrt(template.sum() / np.pi)
    pad = 2 * (int(r) + 4)
    y0, x0 = max(int(cy) - pad, 0), max(int(cx) - pad, 0)
    crop = template[y0 : int(cy) + pad, x0 : int(cx) + pad]
    # drawn 8x larger and blurred, so the small outline comes out as a smooth curve
    big = cv2.resize(crop.astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_LINEAR)
    big = cv2.GaussianBlur(big.astype(np.float32), (0, 0), 3) > 0.5
    d = smooth_path(big, sigma=3, eps=2.0)
    ox, oy = (cx - x0) * 8, (cy - y0) * 8
    return (
        f'<symbol id="{sid}" overflow="visible"><g transform="scale({1 / (8 * r):.5f}) translate({-ox:.1f} {-oy:.1f})">'
        f'<path d="{d}" fill="currentColor"/></g><circle r="0.22" fill="#000" fill-opacity="0.22"/></symbol>'
    )


def plain_symbol(sid) -> str:
    return f'<symbol id="{sid}" overflow="visible"><ellipse rx="1" ry="0.8" fill="currentColor"/></symbol>'


def place_copies(rgb, mask, r, max_n=600):
    """Copies of a motif of radius `r` inside `mask`: [(x, y, radius, colour, strength)], weakest first.

    Bright blobs are the maxima of a difference of Gaussians tried at three sizes around `r`; each copy takes the
    median colour under it. Weak (darker, deeper) copies come first so the brightest are drawn on top.
    """
    from skimage.feature import peak_local_max

    lightness = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    best = best_s = None
    for s in (0.75, 1.0, 1.3):
        dog = (cv2.GaussianBlur(lightness, (0, 0), 0.55 * r * s) - cv2.GaussianBlur(lightness, (0, 0), 1.6 * r * s)) * s
        if best is None:
            best, best_s = dog, np.full(lightness.shape, s, np.float32)
        else:
            better = dog > best
            best, best_s = np.where(better, dog, best), np.where(better, s, best_s)
    inner = mask & (cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3) > 0.5 * r)
    if not inner.any():
        return []
    peaks = peak_local_max(
        np.where(inner, best, -1e9),
        min_distance=max(2, int(1.1 * r)),
        threshold_abs=max(0.5, float(np.percentile(best[inner], 35))),
        num_peaks=max_n,
    )
    copies = []
    for y, x in peaks:
        s = float(best_s[y, x])
        half = max(1, int(0.5 * r * s))
        colour = np.median(rgb[max(y - half, 0) : y + half + 1, max(x - half, 0) : x + half + 1].reshape(-1, 3), 0)
        copies.append((int(x), int(y), 1.7 * r * s, colour, float(best[y, x])))
    copies.sort(key=lambda c: c[4])
    return copies


def uses_svg(copies, hex_colour, sid, seed=0) -> str:
    """One <use> per copy; turns are random (seeded) since the photo does not show them reliably."""
    rng = np.random.default_rng(seed)
    out = []
    for x, y, radius, colour, _ in copies:
        angle = float(rng.uniform(0, 90))
        out.append(
            f'<use href="#{sid}" transform="translate({x} {y}) rotate({angle:.0f}) scale({radius:.1f})" '
            f'color="{hex_colour(colour)}"/>'
        )
    return "".join(out)
