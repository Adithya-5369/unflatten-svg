"""The photo route from start to end: photo in, layered SVG of named objects out (see the package docstring)."""

from __future__ import annotations

import time
from collections.abc import Callable

import cv2
import numpy as np

from . import motifs
from .details import add_details, find_text, text_mask
from .objects import (
    back_to_front,
    clean_name,
    clean_segments,
    fill_unlabelled,
    front_votes,
    group_parts,
    split_parts,
    surface_extent,
)
from .regions import (
    complete,
    continue_lines,
    gradient_fill,
    gradient_regions,
    hex_colour,
    smooth_path,
    stroke_svg,
    thin_lines,
)

RMS_MAX = 10.0  # colour error (RGB, RMS) one gradient region may have
PX_PER_SEG = 300  # starting superpixel size
TEXT_SHARE = 0.15  # an object this much covered by text lines is not drawn as texture
SURFACE_DE = 15  # background parts this close (Lab) to the main surface colour continue under objects
GROW = np.ones((3, 3), np.uint8)


def available() -> bool:
    """Whether the photo route can run here (torch and transformers installed)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        return False
    return True


class _Canvas:
    """Collects gradients, symbols and statistics while the groups are drawn."""

    def __init__(self, scale):
        self.scale = scale
        self.defs: list[str] = []
        self.stats = {"shapes": 0, "completed": 0, "primitives": {}, "lines": 0, "motif_copies": 0}

    def fill(self, mask, plane):
        return gradient_fill(mask, plane, self.scale, f"g{len(self.defs)}", self.defs)


def _part_shapes(canvas, rgb, visible, full, result=None):
    """The shapes of one part: its whole outline in its main colour, then its other colour regions on top.

    Colours come from what is visible. Each colour region grows into the hidden part (nearest region) and its
    gradient is measured on its visible pixels, so a hidden continuation keeps the colours the photo shows.
    """
    labels, planes = gradient_regions(rgb, visible, canvas.scale, rms_max=RMS_MAX, px_per_seg=PX_PER_SEG)
    if (full & ~visible).any():
        labels = np.where(full, fill_unlabelled(np.where(visible, labels, -1)), -1)
    shapes = []
    for j, k in enumerate(sorted(planes, key=lambda k: -(labels == k).sum())):
        own = labels == k
        head = None
        if j == 0:
            region = full
            if result is not None:
                head = result["tag"]
                kinds = canvas.stats["primitives"]
                kinds[result["kind"]] = kinds.get(result["kind"], 0) + 1
        else:
            if own.sum() < 25:
                continue
            # grown by a pixel so neighbouring regions overlap instead of leaving hairline gaps
            region = cv2.dilate(own.astype(np.uint8), GROW).astype(bool) & full
        if head is None:
            d = smooth_path(region)
            if not d:
                continue
            head = f'<path d="{d}" fill-rule="evenodd"'
        seen = own & visible
        fill = canvas.fill(seen if seen.any() else (own if own.any() else region), planes[k])
        closing = "</g>" if result is not None and j == 0 and result.get("wrapped") else ""
        shapes.append(f'{head} fill="{fill}"/>{closing}')
    canvas.stats["shapes"] += len(shapes)
    return shapes


def _wrap(pid, shapes, amodal):
    attr = ' data-amodal="1"' if amodal else ""
    return f'<g id="{pid}"{attr}>{"".join(shapes)}</g>' if shapes else ""


def _motif_group(canvas, rgb, mask, sid, radius, seed, gid):
    """A textured object: a coarse base of a few gradient shapes, then the motif copies."""
    labels, planes = gradient_regions(rgb, mask, canvas.scale, rms_max=22.0, px_per_seg=2500)
    base = []
    for j, k in enumerate(sorted(planes, key=lambda k: -(labels == k).sum())):
        own = labels == k
        if j and own.sum() < 60:
            continue
        region = mask if j == 0 else cv2.dilate(own.astype(np.uint8), GROW).astype(bool) & mask
        d = smooth_path(region)
        if d:
            base.append(f'<path d="{d}" fill-rule="evenodd" fill="{canvas.fill(own, planes[k])}"/>')
    copies = motifs.place_copies(rgb, mask, radius)
    canvas.stats["shapes"] += len(base)
    canvas.stats["motif_copies"] += len(copies)
    return (
        f'<g id="{gid}_base">{"".join(base)}</g>'
        f'<g id="{gid}_copies" data-role="repeats">{motifs.uses_svg(copies, hex_colour, sid, seed)}</g>'
    )


def build_photo(rgb: np.ndarray, say: Callable[[str], None] | None = None) -> tuple[str, dict]:
    """Rebuild a photo (H x W x 3 uint8) as an SVG of named, depth-ordered objects.

    Returns (svg, stats). The SVG has one <g data-role="background"> and one <g data-role="object"> per object,
    back to front; each holds a group per part (data-amodal="1" when its hidden part was completed).
    """
    from skimage.color import rgb2lab

    from . import models

    say = say or (lambda text: None)
    t0 = time.time()
    H, W = rgb.shape[:2]
    say("Photo: naming objects")
    found = models.named_masks(rgb)
    say("Photo: estimating depth")
    depth = models.depth_map(rgb)
    say("Photo: finding lettering")
    text_lines = find_text(rgb)
    lettered = text_mask(text_lines, (H, W))
    say("Photo: finding objects")
    seg, infos = clean_segments(*models.panoptic(rgb))
    sam = models.sam_masks(rgb)
    parts = split_parts(seg, sorted(sam + [m for _, m in found], key=lambda m: -m.sum()))
    lab_img = rgb2lab(rgb)
    groups, owner, part_names = group_parts(
        rgb,
        lab_img,
        seg,
        infos,
        sam,
        parts,
        lambda masks, vocab: models.clip_names(rgb, masks, vocab),
        depth=depth,
        found=found,
    )
    n, G = len(owner), len(groups)
    say("Photo: " + ", ".join(clean_name(g["label"]) for g in groups[1:]) if G > 1 else "Photo: no separate objects")

    # ---- order: objects first (summed part votes between objects), then parts inside each object
    masks = [parts == i for i in range(n)]
    area = [int(m.sum()) for m in masks]
    nearness = [float(np.median(depth[m])) for m in masks]
    thing = [groups[o]["thing"] for o in owner]
    votes = front_votes(parts, n, depth, thing)
    between = {}
    for (f, b), w in votes.items():
        if owner[f] != owner[b]:
            between[(owner[f], owner[b])] = between.get((owner[f], owner[b]), 0) + w
    group_votes = {(f, b): w - between.get((b, f), 0) for (f, b), w in between.items()}
    group_votes = {e: w for e, w in group_votes.items() if w > 0 and e[0] != 0}  # the background is behind all
    gmask = [np.zeros((H, W), bool) for _ in range(G)]
    for i in range(n):
        gmask[owner[i]] |= masks[i]
    gnear = [float(np.median(depth[m])) if m.any() else 0.0 for m in gmask]
    group_order = back_to_front(range(G), group_votes, key=lambda g: (g != 0, gnear[g]))
    order = []
    for g in group_order:
        mine = [i for i in range(n) if owner[i] == g]
        order += back_to_front(mine, votes, key=lambda i: (-area[i], nearness[i]))
    in_front, covered = {}, np.zeros((H, W), bool)
    for i in reversed(order):
        in_front[i] = covered.copy()
        covered |= masks[i]

    # ---- which background parts are surface (continue under objects)
    background = [i for i in range(n) if owner[i] == 0]
    surface = set()
    if background:
        ref = np.median(lab_img[masks[max(background, key=lambda i: area[i])]], 0)
        surface = {i for i in background if np.linalg.norm(np.median(lab_img[masks[i]], 0) - ref) < SURFACE_DE}

    canvas = _Canvas(max(H, W))

    # ---- textured objects and their motif
    garea = [int(m.sum()) for m in gmask]
    gcolour = [np.median(lab_img[m], 0) if m.any() else np.zeros(3) for m in gmask]
    small = [g for g in range(1, G) if 60 <= garea[g] <= 0.005 * H * W]
    textured, loose = {}, {}
    for g in range(1, G):
        if not motifs.is_textured(gmask[g], motifs.texture_energy(lab_img[..., 0], gmask[g])):
            continue
        if (gmask[g] & lettered).sum() > TEXT_SHARE * garea[g]:  # lettering is busy too, but it is not texture
            continue
        sid = f"motif_{len(textured) + 1}"
        light = lab_img[..., 0][gmask[g]]
        bright = gmask[g] & (lab_img[..., 0] >= np.percentile(light, 60))
        ref = np.median(lab_img[bright], 0)
        similar = [t for t in small if np.linalg.norm(gcolour[t] - ref) < 30]
        if similar:
            template = min(similar, key=lambda t: np.linalg.norm(gcolour[t] - ref))
            canvas.defs.append(motifs.template_symbol(gmask[template], smooth_path, sid))
            for c in similar:
                if 0.4 * garea[template] <= garea[c] <= 2.5 * garea[template]:
                    loose[c] = sid
        else:
            canvas.defs.append(motifs.plain_symbol(sid))
        textured[g] = (sid, motifs.blob_radius(rgb, gmask[g]))

    # ---- draw, back to front
    out, used_ids = [], {}

    def new_id(label):
        used_ids[label] = used_ids.get(label, 0) + 1
        return label if used_ids[label] == 1 else f"{label}_{used_ids[label]}"

    def group_id(label):
        # objects get the plain name ("deer", "deer_2"); background parts are named under the background
        return new_id(clean_name(label))

    first = True
    for g in group_order:
        group = groups[g]
        gid = group_id(group["label"])
        role = "background" if group.get("background") else "set" if group.get("set") else "object"
        head = f'<g id="{gid}" data-role="{role}" data-label="{group["label"]}" data-depth="{gnear[g]:.2f}">'
        if g in textured:
            sid, radius = textured[g]
            out.append(head + _motif_group(canvas, rgb, gmask[g], sid, radius, g, gid) + "</g>")
            continue
        if g in loose:
            ys, xs = np.nonzero(gmask[g])
            copy = (int(xs.mean()), int(ys.mean()), np.sqrt(garea[g] / np.pi), np.median(rgb[gmask[g]], 0), 0)
            canvas.stats["motif_copies"] += 1
            out.append(head + motifs.uses_svg([copy], hex_colour, loose[g], g) + "</g>")
            continue
        img, lines = rgb, []
        if role == "background":
            # Seams become strokes, continued across objects where they come out again on the other side;
            # their pixels are smoothed away before the surface colours are fitted.
            lines, line_px = thin_lines(rgb, gmask[g])
            lines = continue_lines(lines, ~gmask[g], line_px)
            if line_px.any():
                grown = cv2.dilate(line_px.astype(np.uint8), np.ones((5, 5), np.uint8))
                img = cv2.inpaint(rgb, grown * 255, 4, cv2.INPAINT_TELEA)
        body = []
        for pn, i in enumerate(i for i in order if owner[i] == g):
            visible, hidden = masks[i], in_front[i]
            result = None
            if first:
                full, first = np.ones((H, W), bool), False  # the farthest part is the backdrop: it fills the page
            elif role == "background" or area[i] > 0.25 * H * W:
                full = surface_extent(i, visible, hidden, parts, order, surface)
            else:
                full, result = complete(visible, hidden)
            amodal = bool((full & ~visible).any())
            canvas.stats["completed"] += amodal
            pid = f"{gid}_{clean_name(part_names[i])}_{pn + 1}" if role == "background" else f"{gid}_part{pn + 1}"
            body.append(_wrap(pid, _part_shapes(canvas, img, visible, full, result), amodal))
        if lines:
            body.append(f'<g id="{gid}_lines" data-role="lines">{"".join(stroke_svg(s) for s in lines)}</g>')
            canvas.stats["lines"] += len(lines)
        if any(body):  # an object whose parts all came out empty is left out
            out.append(head + "".join(body) + "</g>")
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f"<defs>{''.join(canvas.defs)}</defs>{''.join(out)}</svg>"
    )
    # lettering the smooth object shapes blurred: one sharp group per text line on top (details.py)
    svg, detail_stats = add_details(rgb, svg, say=say, known=text_lines)
    canvas.stats["text_lines"] = detail_stats["lines"]
    canvas.stats["text_letters"] = detail_stats["letters"]
    canvas.stats["seams_dropped"] = detail_stats["lines_dropped"]
    stats = dict(canvas.stats, objects=[clean_name(groups[g]["label"]) for g in group_order[1:]], parts=n)
    stats["sec"] = round(time.time() - t0, 1)
    return svg, stats
