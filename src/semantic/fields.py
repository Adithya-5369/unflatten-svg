"""Colour fields: one shape with a gradient, not a stack of flat bands.

A palette cuts a gradient into bands. Between two bands the picture has no edge: the colour goes on changing as slowly
as inside them. Between two shapes it jumps. So neighbouring regions without a colour step on their shared border are
one candidate surface, and one gradient (linear or radial, up to `KNOTS` stops) is fitted to it. The surface becomes a
single shape when the gradient explains its colours within a tolerance and better than the flat bands do.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

KNOTS = 5  # evenly spaced gradient stops
REACH = 2  # pixels on either side of a border between which a colour step is measured
STEP = 10.0  # largest colour change (0-255, strongest channel) over that distance that is not an edge
SOFT = 0.8  # share of the border that must be free of an edge


def soft_borders(region_of, rgb):
    """Pairs of touching regions (a < b) whose shared border shows no edge along at least `SOFT` of its length."""
    img = rgb.astype(np.float32)
    length, soft = {}, {}
    for axis in (0, 1):
        lab, pic = (region_of, img) if axis else (region_of.T, img.transpose(1, 0, 2))
        rows, cols = np.nonzero((lab[:, :-1] != lab[:, 1:]) & (lab[:, :-1] >= 0) & (lab[:, 1:] >= 0))
        if not len(rows):
            continue
        a, b = lab[rows, cols], lab[rows, cols + 1]
        before, after = np.maximum(cols - REACH + 1, 0), np.minimum(cols + REACH, lab.shape[1] - 1)
        calm = np.abs(pic[rows, before] - pic[rows, after]).max(1) <= STEP
        for i, j, ok in zip(np.minimum(a, b).tolist(), np.maximum(a, b).tolist(), calm.tolist()):
            length[(i, j)] = length.get((i, j), 0) + 1
            soft[(i, j)] = soft.get((i, j), 0) + ok
    return [p for p, n in length.items() if n >= 4 and soft[p] >= SOFT * n]


def _profile(t, colours):
    """Least-squares colour stops along `t` (0..1). Returns (rms, stops)."""
    at = np.linspace(0, 1, KNOTS)
    basis = np.clip(1 - np.abs(t[:, None] - at[None]) * (KNOTS - 1), 0, 1)
    coef, *_ = np.linalg.lstsq(basis, colours, rcond=None)
    rms = float(np.sqrt(((basis @ coef - colours) ** 2).mean()))
    return rms, [(float(k), np.clip(c, 0, 255)) for k, c in zip(at, coef)]


def _linear(x, colours):
    """Best linear gradient: (rms, dict) or None."""
    from scipy.optimize import minimize_scalar

    centre = x.mean(0)

    def along(angle):
        d = np.array([np.cos(angle), np.sin(angle)])
        t = (x - centre) @ d
        return d, t.min(), t.max(), (t - t.min()) / max(np.ptp(t), 1e-6)

    grid = np.deg2rad(np.arange(0, 180, 15))
    start = min(grid, key=lambda a: _profile(along(a)[3], colours)[0])
    best = minimize_scalar(
        lambda a: _profile(along(a)[3], colours)[0], bounds=(start - 0.26, start + 0.26), method="bounded"
    ).x
    d, lo, hi, t = along(best)
    if hi - lo < 4:
        return None
    rms, stops = _profile(t, colours)
    return rms, {"type": "linear", "p0": centre + lo * d, "p1": centre + hi * d, "stops": stops}


def _radial(x, colours):
    """Best radial (circular or elliptical) gradient: (rms, dict) or None.

    A quadratic fitted to the strongest colour direction gives the centre and the axes to start from.
    """
    from scipy.optimize import minimize

    centred = colours - colours.mean(0)
    _, _, vt = np.linalg.svd(centred, full_matrices=False)
    s = centred @ vt[0]
    mid, scale = x.mean(0), max(float(np.ptp(x, axis=0).max()) / 2, 1.0)
    u = (x - mid) / scale
    A = np.c_[np.ones(len(u)), u, u[:, 0] ** 2, u[:, 0] * u[:, 1], u[:, 1] ** 2]
    c = np.linalg.lstsq(A, s, rcond=None)[0]
    Q = np.array([[c[3], c[4] / 2], [c[4] / 2, c[5]]])
    values, vectors = np.linalg.eigh(Q)
    if values[0] * values[1] <= 0:
        return None  # a saddle: no centre
    peak = -np.linalg.solve(Q, c[1:3]) / 2
    if np.abs(peak).max() > 2:
        return None  # centre far outside: as good as linear
    order = np.argsort(np.abs(values))  # the slow direction is the long axis
    ratio = np.sqrt(abs(values[order[0]] / values[order[1]]))
    angle = np.arctan2(vectors[1, order[0]], vectors[0, order[0]])

    def distance(p):
        cos, sin = np.cos(p[3]), np.sin(p[3])
        d = u - p[:2]
        return np.hypot(d[:, 0] * cos + d[:, 1] * sin, (d[:, 1] * cos - d[:, 0] * sin) / np.clip(p[2], 0.1, 1))

    def error(p):
        r = distance(p)
        return _profile(r / max(r.max(), 1e-6), colours)[0]

    found = None
    for start in ([*peak, max(ratio, 0.3), angle], [*peak, 1.0, 0.0]):
        fit = minimize(error, start, method="Nelder-Mead", options={"maxiter": 120, "xatol": 1e-3, "fatol": 1e-2})
        if found is None or fit.fun < found.fun - 0.2:
            found = fit
    p = found.x
    p[2] = np.clip(p[2], 0.1, 1)
    r = distance(p)
    rms, stops = _profile(r / r.max(), colours)
    return rms, {
        "type": "radial",
        "centre": p[:2] * scale + mid,
        "r": float(r.max() * scale),
        "ratio": float(p[2]),
        "angle": float(np.degrees(p[3])),
        "stops": stops,
    }


def fit_field(rgb, mask, samples=2500):
    """The simplest gradient for the colours under a mask: (rms, gradient), or (1e9, None) for a tiny mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) < 40:
        return 1e9, None
    if len(xs) > samples:
        pick = np.random.default_rng(0).choice(len(xs), samples, replace=False)
        ys, xs = ys[pick], xs[pick]
    x, colours = np.c_[xs, ys].astype(np.float64), rgb[ys, xs].astype(np.float64)
    fits = [f for f in (_linear(x, colours),) if f]
    if not fits or fits[0][0] > 2.0:  # a clear linear ramp needs no second look
        radial = _radial(x, colours)
        if radial and (not fits or radial[0] < 0.8 * fits[0][0]):
            fits = [radial]
    return fits[0] if fits else (1e9, None)


def _core(mask):
    """The mask without its antialiased rim (or the mask itself when too thin)."""
    core = cv2.erode(np.asarray(mask, np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    return core if core.sum() >= 40 else mask


def _surface(ids, regs, rgb, max_rms):
    """(mask, rms, gradient) when one gradient explains the regions `ids` better than flat colours do, else None."""
    mask = np.any([regs[i]["mask"] for i in ids], 0)
    core = _core(mask)
    rms, field = fit_field(rgb, core)
    if field is None or rms > max_rms:
        return None
    flat = 0.0
    for i in ids:
        own = regs[i]["mask"] & core
        if own.any():
            colours = rgb[own].astype(np.float64)
            flat += float(((colours - np.median(colours, 0)) ** 2).sum())
    if np.sqrt(flat / (3 * core.sum())) <= rms:
        return None  # flat shapes that happen to touch
    return mask, rms, field


def _late(deadline):
    """True once a time.time() value has passed (never without one)."""
    return deadline is not None and time.time() > deadline


def _grow(ids, near, regs, rgb, max_rms, limit=40, deadline=None):
    """Split a cluster no single gradient explains: grow surfaces from its largest regions, one neighbour at a time."""
    left, found = set(ids), []
    if len(ids) > limit:
        return found
    for seed in sorted(ids, key=lambda i: -regs[i]["area"]):
        if seed not in left:
            continue
        got, best, refused = [seed], None, set()
        while True:
            more = sorted(
                {q for i in got for q in near.get(i, ()) if q in left and q not in got and q not in refused},
                key=lambda i: -regs[i]["area"],
            )
            if not more or _late(deadline):
                break
            trial = _surface([*got, more[0]], regs, rgb, max_rms)
            if trial is None:
                refused.add(more[0])
            else:
                got, best = [*got, more[0]], trial
                refused = set()
        if best is not None:
            found.append((got, best))
            left -= set(got)
    return found


def _region(ids, regs, surface):
    """One region dict for a surface, based on its largest part."""
    mask, _, field = surface
    ys, xs = np.nonzero(mask)
    big = max(ids, key=lambda i: regs[i]["area"])
    r = {k: v for k, v in regs[big].items() if k not in ("grad", "grad_id")}
    r.update(mask=mask, area=int(mask.sum()), field=field, grad=True)
    r["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
    return r


def merge_fields(regs, rgb, max_rms=7.0, deadline=None):
    """Join the bands of every gradient into one region with r["field"]. Returns the new region list.

    Once `deadline` (a time.time() value) has passed, the bands not looked at yet stay separate regions.
    """
    H, W = rgb.shape[:2]
    if not 2 <= len(regs) <= 1500:
        return regs
    region_of = np.full((H, W), -1, np.int32)
    for i, r in enumerate(regs):
        region_of[r["mask"]] = i
    near = {}
    for a, b in soft_borders(region_of, rgb):
        if "opacity" not in regs[a] and "opacity" not in regs[b]:
            near.setdefault(a, set()).add(b)
            near.setdefault(b, set()).add(a)
    out, gone, seen = [], set(), set()
    for start in near:
        if start in seen:
            continue
        if _late(deadline):
            break
        ids, todo = [], [start]
        seen.add(start)
        while todo:
            i = todo.pop()
            ids.append(i)
            for q in near[i] - seen:
                seen.add(q)
                todo.append(q)
        whole = _surface(ids, regs, rgb, max_rms)
        for part, surface in [(ids, whole)] if whole else _grow(ids, near, regs, rgb, max_rms, deadline=deadline):
            out.append(_region(part, regs, surface))
            gone |= set(part)
    regs = [r for i, r in enumerate(regs) if i not in gone] + out
    return regs if _late(deadline) else _join_across(regs, rgb, deadline=deadline)


def _join_across(regs, rgb, reach=0.12, limit=40, deadline=None):
    """Join gradient pieces cut apart by something in front.

    Flat pieces of one colour may well be separate shapes. Two pieces that continue the same gradient on both sides
    of a third shape are one surface: they are joined when one gradient explains both as well as each explains itself
    and the space between them is covered by other shapes, not by the canvas.
    """
    H, W = rgb.shape[:2]
    ids = [i for i, r in enumerate(regs) if "grad" in r and "opacity" not in r and r["area"] >= 60]
    if not 2 <= len(ids) <= limit:
        return regs
    bare = ~np.any([r["mask"] for r in regs], 0)
    parts = {i: (regs[i]["mask"], fit_field(rgb, _core(regs[i]["mask"]))[0]) for i in ids}
    members = {i: [i] for i in ids}
    changed = True
    while changed:
        changed = False
        keys = sorted(parts, key=lambda i: -int(parts[i][0].sum()))
        away = {i: cv2.distanceTransform((~parts[i][0]).astype(np.uint8), cv2.DIST_L2, 5) for i in keys}
        for x, i in enumerate(keys):
            for j in keys[x + 1 :]:
                if _late(deadline):
                    break
                gap = float(away[i][parts[j][0]].min())
                if gap > reach * max(H, W):
                    continue
                between = (away[i] + away[j] <= gap + 2) & ~parts[i][0] & ~parts[j][0]
                if between.any() and bare[between].mean() > 0.1:
                    continue
                union = parts[i][0] | parts[j][0]
                rms, field = fit_field(rgb, _core(union))
                if field is None or rms > max(parts[i][1], parts[j][1]) + 0.5:
                    continue
                parts[i] = (union, rms)
                members[i] += members.pop(j)
                regs[i] = {**_region(members[i], regs, (union, rms, field)), "completed": "joined"}
                del parts[j]
                changed = True
                break
            if changed:
                break
    lost = set(ids) - set(parts)
    return [r for i, r in enumerate(regs) if i not in lost]


def field_def(field, gid, to_hex):
    """The SVG gradient element of a field (user-space units; pixel (0, 0) spans 0..1)."""
    stops = "".join(f'<stop offset="{o:.2f}" stop-color="{to_hex(c)}"/>' for o, c in field["stops"])
    if field["type"] == "linear":
        (x1, y1), (x2, y2) = field["p0"] + 0.5, field["p1"] + 0.5
        return (
            f'<linearGradient id="{gid}" gradientUnits="userSpaceOnUse" '
            f'x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}">{stops}</linearGradient>'
        )
    cx, cy = field["centre"] + 0.5
    turn = ""
    if field["ratio"] < 0.97:
        turn = (
            f' gradientTransform="translate({cx:.1f} {cy:.1f}) rotate({field["angle"]:.1f}) '
            f'scale(1 {field["ratio"]:.3f}) translate({-cx:.1f} {-cy:.1f})"'
        )
    return (
        f'<radialGradient id="{gid}" gradientUnits="userSpaceOnUse" '
        f'cx="{cx:.1f}" cy="{cy:.1f}" r="{field["r"]:.1f}"{turn}>{stops}</radialGradient>'
    )
