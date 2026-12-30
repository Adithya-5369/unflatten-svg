"""
Progressive designer layering: build the picture layer by layer, back to front, the way a designer would draw it,
checking the render against the target after every layer.

The conversion has three stages:

  base         Flat, shading-free shapes whose hidden parts are re-imagined (amodal completion) and whose drawing
               order comes from occlusion. This is FlatSemanticLayering._build.
  layers       Designer elements, each one <g>: background, rings, figures, text runs, lettering, repeated parts and
               assemblies of one material (such as a colonnade). Small pieces painted inside an element (highlights,
               translucent overlaps) are attached to that element.
  progressive  Each layer is added in drawing order, rendered and compared with the target inside the pixels the
               layer owns. If it is still visibly wrong (mean dE above `detail_de`), the exact regions of that area
               (adaptive palette, tolerance 2.5) are added as a separate "<layer>_detail" sub-group the user can hide.

Each shape is drawn as the simplest geometry that covers its MUST pixels (its visible pixels), stays off its FORBID
pixels (earlier shapes and bare canvas that are visible) and may freely cover FREE pixels (pixels that later shapes
paint over anyway).

Two-tone line art is handed to LineArtLayering (border, rings, text band, emblem parts).

Entry point: ProgressiveDesignerLayering(...).generate(rgb).
"""

from __future__ import annotations

import re

import cv2
import numpy as np
from skimage.color import rgb2lab

from .designer import palette_labels
from .flat import FlatSemanticLayering, _adjacency
from .lineart import _fill_holes, _hex
from .shape_synth import paint

_K3 = np.ones((3, 3), np.uint8)


def _circle_ransac(P, iters=400, tol=1.2, seed=0):
    """Fit a circle through most of the 2-D points in P with RANSAC, then refine it by least squares.

    Outliers are expected (edges of other shapes). Returns (cx, cy, r) or None if no good circle is found.
    """
    if len(P) < 20:
        return None
    rng = np.random.default_rng(seed)
    best, best_inliers = None, 0
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]))
        if abs(d) < 1e-6:  # collinear sample
            continue
        sa, sb, sc = (a**2).sum(), (b**2).sum(), (c**2).sum()
        cx = (sa * (b[1] - c[1]) + sb * (c[1] - a[1]) + sc * (a[1] - b[1])) / d
        cy = (sa * (c[0] - b[0]) + sb * (a[0] - c[0]) + sc * (b[0] - a[0])) / d
        r = float(np.hypot(a[0] - cx, a[1] - cy))
        if r < 4:
            continue
        n_inliers = int((np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r) < tol).sum())
        if n_inliers > best_inliers:
            best, best_inliers = (cx, cy, r), n_inliers
    if best is None:
        return None
    cx, cy, r = best
    for _ in range(2):  # least squares on the inliers
        inliers = P[np.abs(np.hypot(P[:, 0] - cx, P[:, 1] - cy) - r) < tol]
        if len(inliers) < 10:
            break
        A = np.c_[inliers[:, 0], inliers[:, 1], np.ones(len(inliers))]
        sol, *_ = np.linalg.lstsq(A, -(inliers**2).sum(1), rcond=None)
        cx, cy = -sol[0] / 2, -sol[1] / 2
        r2 = cx * cx + cy * cy - sol[2]
        if r2 <= 16:
            return None
        r = float(np.sqrt(r2))
    return float(cx), float(cy), r


def _tag_mask(tag: str, W: int, H: int) -> np.ndarray:
    """Pixels a synthesized SVG element really paints (cairo render, fully covered pixels only).

    `tag` is an unclosed element such as '<circle cx="5" cy="5" r="3"'.
    """
    import io

    import cairosvg
    from PIL import Image

    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        f"{paint(tag, '#000')}/></svg>"
    )
    alpha = np.array(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode()))).convert("RGBA"))[..., 3]
    return alpha >= 250  # partly covered edge pixels stay the job of the shape behind


class ProgressiveDesignerLayering(FlatSemanticLayering):
    """Designer-style layered SVG built progressively with a render check after every layer.

    Args:
        namer: optional object namer passed to FlatSemanticLayering.
        detail_de: mean CIELAB dE inside a layer above which a detail sub-group is tried.
        detail_min: smallest detail region, in pixels.
        **kw: passed to FlatSemanticLayering.

    Optional attributes read with getattr (set by subclasses or hosts): attach, kind_priority, loose_join,
    lift_primitives, shape_synth, bg_group, synth_free, exact_fit, clean_outline, name_layers, simplify, guard,
    guard_de, detail_gain, palette_tail, deadline (a time.time() value) and progress (a status callback).
    """

    def __init__(self, namer=None, detail_de=6.0, detail_min=6, **kw):
        super().__init__(namer=namer, **kw)
        self.detail_de = detail_de
        self.detail_min = detail_min

    # ------------------------------------------------------------------------------------------ layer groups
    def _layer_groups(self, regs, rgb, groups):
        """Build designer layers from the shapes the grouping rules left over.

        Small loose pieces lying inside an existing group join it (in place). Returns a list of new groups:
        rings made of several arcs, the background surfaces, and assemblies of touching parts.
        """
        H, W = rgb.shape[:2]
        n = len(regs)
        taken = {k for g in groups for k in g["members"]}
        free = [k for k in range(n) if k not in taken]
        out = []
        # a) pieces painted inside an element (translucent overlaps, highlights) belong to that element
        for g in groups:
            # the element's visible footprint (holes filled), NOT its re-imagined hidden part
            g["_full"] = np.any([_fill_holes(regs[k]["mask"]) for k in g["members"]], 0)
        for k in list(free) if getattr(self, "attach", True) else []:
            if regs[k]["area"] > 0.03 * H * W:
                continue
            best, best_overlap = None, 0.0
            for g in groups:
                if g.get("kind") in ("ring",):
                    continue
                overlap = (regs[k]["mask"] & g["_full"]).sum() / regs[k]["area"]
                if overlap > best_overlap:
                    best, best_overlap = g, overlap
            if best is not None and best_overlap >= 0.8:
                best["members"].append(k)
                free.remove(k)
        for g in groups:
            g.pop("_full", None)
        # b) ring bands made of several arcs (e.g. a two-tone metallic rim)
        cy, cx = (H - 1) / 2, (W - 1) / 2
        r_max = min(H, W) / 2
        band = {}  # region -> (10th percentile radius, 90th percentile radius, pixel angles)
        for k in free:
            ys, xs = np.nonzero(regs[k]["mask"])
            r = np.hypot(ys - cy, xs - cx)
            r10, r90 = np.percentile(r, 10), np.percentile(r, 90)
            if r10 > 0.3 * r_max and r90 - r10 < 0.1 * r_max:  # a thin band away from the centre
                band[k] = (r10, r90, np.arctan2(ys - cy, xs - cx))
        used = set()
        n_rings = 0
        for k in sorted(band, key=lambda k: -regs[k]["area"]):
            if k in used:
                continue
            members = [j for j in band if j not in used and band[j][0] < band[k][1] and band[k][0] < band[j][1]]
            angles = np.concatenate([band[j][2] for j in members])
            cover = len(np.unique(((angles + np.pi) / (2 * np.pi) * 72).astype(int))) / 72  # 5-degree bins
            if cover >= 0.75:
                n_rings += 1
                used |= set(members)
                out.append({"id": f"rim_{n_rings}", "label": "ring", "members": sorted(members), "kind": "ring"})
        free = [k for k in free if k not in used]
        # c) the background surfaces (large areas holding everything else)
        bg_members = [k for k in free if regs[k]["area"] >= 0.03 * H * W]
        if bg_members:
            out.append({"id": "background", "label": "background", "members": bg_members, "kind": "background"})
        free = [k for k in free if k not in bg_members]
        # d) assemblies: touching parts of one material family (pillars, capitals, a beam -> one colonnade)
        tiny = max(12, int(0.00005 * H * W))
        cand = [k for k in free if regs[k]["area"] >= tiny]
        if len(cand) >= 2:
            lab = {k: rgb2lab(np.median(rgb[regs[k]["mask"]], 0)[None, None] / 255.0)[0, 0] for k in cand}
            label_map = -np.ones((H, W), np.int64)
            for k in cand:
                grown = cv2.dilate(regs[k]["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                label_map[grown & (label_map < 0)] = k
            pairs, counts, _, _ = _adjacency(label_map)
            parent = {k: k for k in cand}

            def find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            # same material family: touching for at least 4 px with a chroma (a*, b*) distance below 14
            for (a, b), c in zip(pairs.tolist(), counts.tolist()):
                if a >= 0 and b >= 0 and c >= 4 and np.hypot(*(lab[a][1:] - lab[b][1:])) < 14:
                    parent[find(a)] = find(b)
            clusters = {}
            for k in cand:
                clusters.setdefault(find(k), []).append(k)
            # structure: neighbouring assemblies (within a few px, any tone) form one built object
            # (capitals + beam + shafts)
            near_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            keys = list(clusters)
            grown_union = {
                q: cv2.dilate(np.any([regs[k]["mask"] for k in clusters[q]], 0).astype(np.uint8), near_kernel).astype(
                    bool
                )
                for q in keys
            }
            parent2 = {q: q for q in keys}

            def find2(a):
                while parent2[a] != a:
                    parent2[a] = parent2[parent2[a]]
                    a = parent2[a]
                return a

            for i, a in enumerate(keys):
                for b in keys[i + 1 :]:
                    if len(clusters[a]) + len(clusters[b]) >= 2 and (grown_union[a] & grown_union[b]).any():
                        parent2[find2(a)] = find2(b)
            merged = {}
            for q in keys:
                merged.setdefault(find2(q), []).extend(clusters[q])
            n_assemblies = 0
            for members in sorted(merged.values(), key=len, reverse=True):
                if len(members) >= 2:
                    n_assemblies += 1
                    name = "assembly"  # CLIP names are unreliable for part assemblies
                    out.append(
                        {
                            "id": f"{name.replace(' ', '_')}_{n_assemblies}",
                            "label": name,
                            "members": sorted(members),
                            "kind": "assembly",
                        }
                    )
        return out

    # ------------------------------------------------------------------------------------------ arrangement
    PRIORITY = {
        "text": 0,
        "named": 1,
        "figure": 1,
        "ring": 2,
        "repeated": 3,
        "illustration": 3,
        "object": 4,
        "assembly": 5,
        "background": 6,
    }

    @staticmethod
    def _named_groups(regs, groups, found, N, inside=0.7, in_box=0.9, min_share=0.002, max_share=0.6):
        """Gather the shapes of each object a detector found (a boat, a sun) into one group with its name.

        `found` holds (name, mask, box) triples: the mask is where the object surely is (it may be only a part, a
        sail of a boat), the box (x0, y0, x1, y1) how far it reaches. A shape joins when most of it (`inside`) lies
        in the mask; then shapes almost wholly in the box (`in_box`) that touch the group so far join too (the mast
        and the hull), while a shape that only sits near it (the sun beside the boat) does not. Larger finds go
        first, so a part found on its own stays in its whole. The background surfaces never join. Shapes taken
        this way leave the colour groups they were in; empty groups are dropped.
        """
        import cv2

        taken: dict[int, int] = {}
        named = []
        grow = np.ones((5, 5), np.uint8)
        for name, mask, box in sorted(found, key=lambda f: -(f[2][2] - f[2][0]) * (f[2][3] - f[2][1])):
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            if not (min_share * N <= (x1 - x0) * (y1 - y0) <= max_share * N):
                continue
            free = [k for k, r in enumerate(regs) if k not in taken and r["farea"] < 0.5 * N]
            members = [k for k in free if (regs[k]["mask"] & mask).sum() >= inside * regs[k]["mask"].sum()]
            if not members:
                continue
            boxed = np.zeros_like(mask)
            boxed[max(0, y0 - 2) : y1 + 3, max(0, x0 - 2) : x1 + 3] = True
            near = [
                k
                for k in free
                if k not in members and (regs[k]["mask"] & boxed).sum() >= in_box * regs[k]["mask"].sum()
            ]
            added = True
            while added and near:
                union = cv2.dilate(np.any([regs[k]["mask"] for k in members], 0).astype(np.uint8), grow).astype(bool)
                touch = [k for k in near if (regs[k]["mask"] & union).any()]
                members += touch
                near = [k for k in near if k not in touch]
                added = bool(touch)
            for k in members:
                taken[k] = len(named)
            base = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "object"
            n = sum(1 for g in named if g["label"] == name) + 1
            named.append(
                {"id": base if n == 1 else f"{base}_{n}", "label": name, "members": sorted(members), "kind": "named"}
            )
        rest = []
        for g in groups:
            members = [k for k in g["members"] if k not in taken]
            if members:
                rest.append(dict(g, members=members))
        return named + rest

    @staticmethod
    def _shape_overlaps(regs):
        """Table of the pairs of shapes that share a pixel (full, amodal masks), as a square bool array."""
        n = len(regs)
        hits = np.zeros((n, n), bool)
        box = np.zeros((n, 4), int)
        for k, r in enumerate(regs):
            ys, xs = np.flatnonzero(r["full"].any(1)), np.flatnonzero(r["full"].any(0))
            box[k] = (ys[0], xs[0], ys[-1], xs[-1]) if len(ys) else (0, 0, -1, -1)
        for a in range(n):
            y0, x0 = np.maximum(box[a, 0], box[a + 1 :, 0]), np.maximum(box[a, 1], box[a + 1 :, 1])
            y1, x1 = np.minimum(box[a, 2], box[a + 1 :, 2]), np.minimum(box[a, 3], box[a + 1 :, 3])
            for i in np.flatnonzero((y0 <= y1) & (x0 <= x1)):
                part = np.s_[y0[i] : y1[i] + 1, x0[i] : x1[i] + 1]
                b = a + 1 + int(i)
                hits[a, b] = hits[b, a] = (regs[a]["full"][part] & regs[b]["full"][part]).any()
        return hits

    @staticmethod
    def _block_overlaps(blocks, hits):
        """Table of the pairs of blocks in which some shape of one overlaps some shape of the other."""
        shapes = [k for b in blocks for k in b]
        starts = np.cumsum([0] + [len(b) for b in blocks[:-1]])
        rows = np.logical_or.reduceat(hits[np.ix_(shapes, shapes)], starts, axis=0)
        return np.logical_or.reduceat(rows, starts, axis=1)

    @staticmethod
    def _arrange_blocks(blocks, gset, ov):
        """Gather the blocks holding the shapes in `gset` into one contiguous block without changing the render.

        `blocks` is a list of shape-id lists in drawing order and `ov` is their overlap table (`_block_overlaps`).
        Blocks lying between the group's blocks move, as units, to just below or just above the gathered run.

        Returns (new_blocks, None) on success, or (None, indices of the blocks that cannot be moved).
        """
        members = [i for i, b in enumerate(blocks) if any(k in gset for k in b)]
        lo, hi = members[0], members[-1]
        inside = np.zeros(len(blocks), bool)
        inside[members] = True
        others = [i for i in range(lo, hi + 1) if not inside[i]]
        # a block may go below the run if it overlaps no group block drawn before it, above if none drawn after it
        meets, earlier = ov[np.ix_(others, members)], np.less.outer(members, others).T
        can_below = ~(meets & earlier).any(1)
        can_above = ~(meets & ~earlier).any(1)
        bad = [x for x, below, above in zip(others, can_below, can_above) if not (below or above)]
        if bad:
            return None, bad
        goes_below = can_below.copy()
        # a block sent above must not overlap a later block sent below: that would swap their order
        between = ov[np.ix_(others, others)]
        for _ in range(len(others) + 1):
            changed = False
            for i in range(len(others)):
                if goes_below[i]:
                    continue
                clash = between[i, i + 1 :] & goes_below[i + 1 :]
                if not clash.any():
                    continue
                j = i + 1 + int(clash.argmax())  # the first one
                if can_above[j]:
                    goes_below[j] = False
                elif can_below[i]:
                    goes_below[i] = True
                else:
                    return None, [others[j]]
                changed = True
            if not changed:
                break
        side = {x: "B" if below else "A" for x, below in zip(others, goes_below)}
        run = [k for i in members for k in blocks[i]]
        new = (
            blocks[:lo]
            + [blocks[x] for x in others if side[x] == "B"]
            + [run]
            + [blocks[x] for x in others if side[x] == "A"]
            + blocks[hi + 1 :]
        )
        return new, None

    def _arrange(self, regs, groups):
        """Find a render-safe drawing order where every accepted group is one contiguous block.

        Groups are placed in priority order (see PRIORITY). A group that cannot be gathered may absorb loose
        shapes or small groups that block it; a finished block is never split later. Large groups that still
        cannot be one block are cut into the fewest contiguous chunks.

        Returns (order, made, dropped): the drawing order of all shapes, the accepted groups, and the ids of
        groups that could not be placed.
        """
        hits = self._shape_overlaps(regs)
        tables = {}

        def ov(blocks):
            """The overlap table of a block list, kept until the blocks change."""
            if tables.get("blocks") is not blocks:
                tables.update(blocks=blocks, table=self._block_overlaps(blocks, hits))
            return tables["table"]

        blocks = [[k] for k in range(len(regs))]
        owner = {k: g["id"] for g in groups for k in g["members"]}
        made, merged = [], set()
        if getattr(self, "kind_priority", True):

            def key(g):
                return (self.PRIORITY.get(g.get("kind"), 4), -len(g["members"]))

        else:

            def key(g):
                return -len(g["members"])

        for g in sorted(groups, key=key):
            if g["id"] in merged:
                continue
            members = set(g["members"])
            new = None
            if g.get("kind") == "named" and len(members) == 1:
                # one shape is already one block: a found object drawn as a single shape keeps its name
                (k,) = members
                if not any(len(b) > 1 and k in b for b in blocks):
                    g["members"] = [k]
                    owner[k] = g["id"]
                    made.append(g)
                continue
            for _ in range(10):
                if any(len(b) > 1 and any(k in members for k in b) for b in blocks):
                    new = None
                    break  # a member already sits in a finished group
                new, bad = self._arrange_blocks(blocks, members, ov(blocks))
                if new is not None:
                    break
                biggest = max(regs[k]["farea"] for k in members)
                add = set()
                for x in bad:
                    b = blocks[x]
                    if len(b) > 1:
                        continue  # a finished group is never split or swallowed
                    k = b[0]
                    o = owner.get(k)
                    if o is None and regs[k]["farea"] <= biggest:
                        add.add(k)  # a loose shape painted on the group
                    elif o is not None and o != g["id"] and o not in merged:
                        other = next(z for z in groups if z["id"] == o)
                        if other not in made and (
                            other.get("kind") in ("assembly", "object", "background") or len(other["members"]) <= 2
                        ):
                            add |= set(other["members"])
                            merged.add(o)
                if not add:
                    break
                members |= add
            if new is not None:
                g["members"] = sorted(members)
                for k in members:
                    owner[k] = g["id"]
                blocks = new
                made.append(g)
            elif (
                g.get("kind") in ("background", "assembly", "figure", "illustration", "named") and len(g["members"]) > 1
            ):
                # cannot be one block: the fewest contiguous chunks (greedy in drawing order)
                pos = {k: i for i, b in enumerate(blocks) for k in b}
                rest = sorted((k for k in g["members"] if not any(len(b) > 1 and k in b for b in blocks)), key=pos.get)
                n_chunks = 0
                while rest:
                    chunk = [rest[0]]
                    cur = blocks
                    for k in rest[1:]:
                        trial, _ = self._arrange_blocks(cur, set(chunk) | {k}, ov(cur))
                        if trial is not None:
                            chunk.append(k)
                    trial, _ = (
                        self._arrange_blocks(blocks, set(chunk), ov(blocks)) if len(chunk) > 1 else (blocks, None)
                    )
                    if trial is None:
                        chunk = chunk[:1]
                        trial = blocks
                    n_chunks += 1
                    blocks = trial
                    made.append(
                        {
                            "id": f"{g['id']}_{n_chunks}"
                            if n_chunks > 1 or len(chunk) < len(g["members"])
                            else g["id"],
                            "label": g["label"],
                            "members": chunk,
                            "kind": g["kind"],
                        }
                    )
                    for k in chunk:
                        owner[k] = made[-1]["id"]
                    rest = [k for k in rest if k not in chunk]
                merged.add(g["id"])
        order = [k for b in blocks for k in b]
        # loose runs touching a neighbouring layer join it (adjacent in drawing order -> render-safe)
        group_of = {k: g for g in made for k in g["members"]}
        K = np.ones((5, 5), np.uint8)
        runs, i = [], 0
        while i < len(order):
            j = i
            while j < len(order) and group_of.get(order[j]) is group_of.get(order[i]):
                j += 1
            runs.append(order[i:j])
            i = j
        for run_index, run in enumerate(runs if getattr(self, "loose_join", True) else []):
            if run[0] in group_of:
                continue
            grown = cv2.dilate(np.any([regs[k]["mask"] for k in run], 0).astype(np.uint8), K).astype(bool)
            best, best_touch = None, 0
            for nb in (run_index - 1, run_index + 1):
                if 0 <= nb < len(runs) and runs[nb][0] in group_of:
                    g = group_of[runs[nb][0]]
                    if g.get("kind") in ("text", "ring"):
                        continue
                    touch = int((grown & np.any([regs[k]["mask"] for k in runs[nb]], 0)).sum())
                    if touch > best_touch:
                        best, best_touch = g, touch
            if best is not None and best_touch >= 10:
                best["members"] = sorted(set(best["members"]) | set(run))
                for k in run:
                    group_of[k] = best
        return order, made, [g["id"] for g in groups if g not in made and g["id"] not in merged]

    def _complete_background(self, regs, made, order, st):
        """Make each background layer one whole surface.

        An ellipse (or else the convex hull) is fitted to the layer's outline, and its largest piece is extended to
        that shape under everything drawn after it. Only pixels owned by later shapes are added, so the render does
        not change. Updates `regs` and the amodal stats `st` in place.
        """
        H, W = regs[0]["mask"].shape
        pos = {k: i for i, k in enumerate(order)}
        vis = -np.ones((H, W), np.int64)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        for g in made:
            if g.get("kind") != "background":
                continue
            union = np.any([regs[k]["full"] for k in g["members"]], 0)
            union_filled = _fill_holes(union)
            cnts, _ = cv2.findContours(union_filled.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            pts = np.concatenate([c.reshape(-1, 2) for c in cnts])
            ellipse, inliers = self._ellipse_ransac(pts)
            if ellipse is not None and inliers.mean() > 0.5:
                surface = self._ell_mask(ellipse, (H, W))
                kind = "ellipse"
            else:
                surface = np.zeros((H, W), np.uint8)
                cv2.fillPoly(surface, [cv2.convexHull(pts)], 1)
                surface = surface.astype(bool)
                kind = "convex"
            base = max(g["members"], key=lambda k: regs[k]["area"])
            add = surface & ~regs[base]["full"]
            own = vis[add]
            # ok_owner is indexed by owner + 1 (vis = -1, bare canvas, maps to index 0)
            ok_owner = np.array([o >= 0 and pos[o] > pos[base] for o in range(-1, len(regs))], bool)
            # a shape seen through a hole of the surface that continues outside the surface is behind it (a window,
            # not an inlay): the surface does not continue under it
            for o in np.unique(vis[add & union_filled & ~union]):
                if o >= 0 and ok_owner[o + 1] and (regs[o]["mask"] & ~union_filled).sum() > 0.02 * regs[o]["area"]:
                    ok_owner[o + 1] = False
            keep = ok_owner[own + 1]
            add_ok = np.zeros((H, W), bool)
            add_ok[add] = keep
            if add_ok.sum() > 0.02 * regs[base]["area"]:
                # the base piece must be the group's first-drawn shape so it is under its siblings
                regs[base]["full"] = regs[base]["full"] | add_ok
                regs[base]["farea"] = int(regs[base]["full"].sum())
                regs[base]["completed"] = f"background_{kind}"
                st["completed"] = st.get("completed", 0) + 1
                st["kinds"][f"background_{kind}"] = st["kinds"].get(f"background_{kind}", 0) + 1

    def _lift_for_primitives(self, regs, made, order, st, bg=None):
        """Draw big round shapes as whole circles or ellipses, moving the small pieces inside them to the front.

        A big shape whose visible edge is a circle or an ellipse (a sun, a moon, a plate) is drawn as that whole
        primitive. Small pieces that the order put behind it but that lie inside the primitive (mist streaks,
        highlights, petals across the sun) are really in front of it: they move to just after it, drawn exactly as
        seen. The primitive then covers nothing that is still visible, so the shape synthesis accepts it. Bare
        canvas showing inside the primitive (white streaks across a red sun) becomes such a piece too, in the
        canvas colour `bg`.

        Updates `regs` and `made` in place and returns the new drawing order.
        """
        from skimage.measure import find_contours

        H, W = regs[0]["mask"].shape
        owner = np.full((H, W), -1, np.int32)  # region shown at each pixel (-1: bare canvas)
        for k in order:
            owner[regs[k]["mask"]] = k
        group_of = {k: g for g in made for k in g["members"]}
        lifted_all = set()
        for k in sorted(order, key=lambda k: -regs[k]["area"]):
            r = regs[k]
            if r["area"] < max(1500, 0.01 * H * W) or "opacity" in r or k in lifted_all:
                continue
            pos = {q: i for i, q in enumerate(order)}
            earlier = np.zeros(len(regs) + 1, bool)  # index o + 1 (canvas at 0)
            earlier[0] = True
            for q in order[: pos[k]]:
                earlier[q + 1] = True
            forbid = earlier[owner + 1]
            must = r["mask"]
            padded = np.pad(must.astype(np.float32), 2)
            loops = [c[:, ::-1] - 2 for c in find_contours(padded, 0.5) if len(c) >= 8]
            if not loops:
                continue
            pts = np.concatenate(loops)  # outline points as (x, y)
            near = cv2.dilate(forbid.astype(np.uint8), _K3, iterations=2).astype(bool)
            ix = np.clip(np.round(pts[:, 0]).astype(int), 0, near.shape[1] - 1)
            iy = np.clip(np.round(pts[:, 1]).astype(int), 0, near.shape[0] - 1)
            edge = pts[near[iy, ix]]  # the visible edge: where it meets earlier shapes
            if len(edge) < 30:
                continue
            best = None
            yy, xx = np.mgrid[0:H, 0:W]
            for kind, fit in (
                ("circle", _circle_ransac(pts)),
                ("ellipse", self._ellipse_ransac(pts, iters=400, tol=1.2)[0]),
            ):
                if fit is None:
                    continue
                if kind == "circle":
                    cx, cy, rr = fit
                    prim = (xx - cx) ** 2 + (yy - cy) ** 2 <= rr * rr
                    d_rim = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - rr)
                    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
                    radius = rr
                else:
                    cx, cy, A, B, a = fit
                    prim = self._ell_mask((cx, cy, A, B, a), (H, W))
                    t = np.radians(a)
                    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
                    u, v = dx * np.cos(t) + dy * np.sin(t), -dx * np.sin(t) + dy * np.cos(t)
                    ea, eb = max(A / 2, 1e-3), max(B / 2, 1e-3)
                    d_rim = np.abs(np.sqrt((u / ea) ** 2 + (v / eb) ** 2) - 1) * np.sqrt(ea * eb)
                    ang = np.arctan2(-dx * np.sin(t) + dy * np.cos(t), dx * np.cos(t) + dy * np.sin(t))
                    radius = max(A, B) / 2
                if radius > 0.75 * max(H, W):  # a huge arc imitating a straight edge
                    continue
                on = d_rim < 1.5
                # the visible outline must run along the rim for at least half of it (not one short arc)
                cover = len(np.unique(((ang[on] + np.pi) / (2 * np.pi) * 36).astype(int) % 36)) / 36
                if cover < 0.5 or on.sum() < 40:
                    continue
                if (must & ~prim).sum() > 0.01 * r["area"]:  # the primitive must hold the whole visible shape
                    continue
                band = prim & ~cv2.erode(prim.astype(np.uint8), _K3, iterations=3).astype(bool)  # just inside the rim
                rim_forbid = float((band & forbid).sum()) / max(1, int(band.sum()))
                # mostly bare canvas just inside the rim: the primitive is bigger than the shape, not a shape partly
                # hidden
                if rim_forbid > 0.2:
                    continue
                spill = forbid & cv2.erode(prim.astype(np.uint8), _K3, iterations=2).astype(bool)
                who = owner[spill]
                lift, ok = [], True
                canvas_in = forbid & prim & (owner < 0)
                for o, n in zip(*np.unique(who, return_counts=True)):
                    if n < 3:
                        continue
                    if o < 0:  # bare canvas inside: streaks in front, or not a sun
                        if bg is None or canvas_in.sum() > 0.3 * prim.sum() or r["area"] < 0.4 * prim.sum():
                            ok = False
                            break
                        lift.append(-1)
                        continue
                    q = regs[o]
                    inside = (q["mask"] & prim).sum() / max(1, q["area"])
                    if inside < 0.85 or q["area"] > 0.3 * r["area"] or o in lifted_all:
                        ok = False
                        break
                    lift.append(int(o))
                if ok:

                    def num(v):
                        return f"{v:.1f}".rstrip("0").rstrip(".")

                    # +0.5: pixel (i, j) covers [i, i + 1], so a pixel centre is at i + 0.5 in SVG units
                    if kind == "circle":
                        tag = f'<circle cx="{num(cx + 0.5)}" cy="{num(cy + 0.5)}" r="{num(rr)}"'
                    else:
                        rot = (
                            f' transform="rotate({num(a)} {num(cx + 0.5)} {num(cy + 0.5)})"'
                            if abs(a) % 180 > 0.5
                            else ""
                        )
                        tag = (
                            f'<ellipse cx="{num(cx + 0.5)}" cy="{num(cy + 0.5)}" rx="{num(A / 2)}" ry="{num(B / 2)}"'
                            f"{rot}"
                        )
                if ok and (best is None or len(lift) < len(best[1])):
                    best = (kind, lift, prim, tag)
                if ok and kind == "circle":
                    break
            if best is None or not best[1]:
                continue
            kind, lift, prim, tag = best
            if -1 in lift:  # the canvas seen inside: a new shape in the canvas colour
                # it runs a little past the rim (canvas colour over canvas: invisible), so no sliver of the rim shows
                canvas_mask = cv2.dilate(prim.astype(np.uint8), _K3, iterations=3).astype(bool) & (owner < 0)
                if getattr(self, "islands", False):  # but it is no band around the whole primitive
                    core = cv2.erode(prim.astype(np.uint8), _K3, iterations=2).astype(bool) & (owner < 0)
                    canvas_mask &= cv2.dilate(core.astype(np.uint8), _K3, iterations=5).astype(bool)
                ys, xs = np.nonzero(canvas_mask)
                regs.append(
                    {
                        "color": bg,
                        "mask": canvas_mask,
                        "full": canvas_mask.copy(),
                        "draw": canvas_mask.copy(),
                        "area": int(canvas_mask.sum()),
                        "farea": int(canvas_mask.sum()),
                        "box": (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)),
                    }
                )
                owner[canvas_mask] = len(regs) - 1
                lift = [o for o in lift if o >= 0] + [len(regs) - 1]
                pos[len(regs) - 1] = pos[k] - 0.5
            lift.sort(key=pos.get)
            # lifted pieces are drawn as seen (they do not overlap), so a found object's pieces can stay together
            first = {}
            for i, o in enumerate(lift):
                g = group_of.get(o)
                first.setdefault(g["id"] if g is not None and g.get("kind") == "named" else o, i)
            lift.sort(key=lambda o: first[group_of[o]["id"] if group_of.get(o, {}).get("kind") == "named" else o])
            for o in lift:  # drawn exactly as seen, now in front of the primitive
                q = regs[o]
                q["full"], q["farea"], q["completed"] = q["mask"].copy(), q["area"], None
                g = group_of.get(o)
                if g is not None and g.get("kind") == "named" and set(g["members"]) <= set(lift):
                    continue  # a found object lifted whole stays one group (its shapes move together)
                g = group_of.pop(o, None)
                if g is not None:
                    g["members"] = [x for x in g["members"] if x != o]
            order = [q for q in order if q not in lift]
            i = order.index(k) + 1
            order[i:i] = lift
            r["full"] = r["full"] | prim
            r["farea"] = int(r["full"].sum())
            r["completed"] = f"lifted_{kind}"
            r["prim_tag"] = tag
            lifted_all |= set(lift) | {k}
            st["kinds"][f"lifted_{kind}"] = st["kinds"].get(f"lifted_{kind}", 0) + 1
        made[:] = [g for g in made if g["members"]]
        return order

    @staticmethod
    def _drop_ghosts(r):
        """Remove hidden pieces of a shape that no visible part of it reaches.

        A completion fills every place later shapes cover. Inside a frame that can be just the outline of the letter
        drawn there: a copy of the letter under the letter, which stays behind when the letter is deleted. A hidden
        part is only believable as the continuation of something visible, so each piece must touch the visible mask.
        """
        hidden = r["full"] & ~r["mask"]
        if not hidden.any():
            return
        n, cc = cv2.connectedComponents(r["full"].astype(np.uint8), connectivity=4)
        if n <= 2:
            return
        keep = np.zeros(n, bool)
        keep[np.unique(cc[r["mask"]])] = True
        keep[0] = False
        r["full"] = keep[cc]
        r["farea"] = int(r["full"].sum())

    @staticmethod
    def _drop_blank(regs, order, made, bg):
        """Leave out shapes in the canvas colour that lie on the bare canvas: they show nothing at all."""
        drawn = np.zeros(regs[0]["mask"].shape, bool)
        out = []
        for k in order:
            r = regs[k]
            blank = r.get("color") == bg and not ({"grad", "mgrad", "opacity"} & r.keys())
            if blank and (r["full"] & drawn).sum() <= 0.02 * r["full"].sum():
                for g in made:
                    g["members"] = [q for q in g["members"] if q != k]
                continue
            drawn |= r["full"]
            out.append(k)
        made[:] = [g for g in made if g["members"]]
        return out

    def _correct_fills(self, paths, members, regs, rgb, exact, errors):
        """Give a shape its own colour when it was drawn in a wrong one.

        Shapes of slightly different colours can share one palette entry. The detail pass would repair that by
        drawing a second copy on top, and deleting the copy would then uncover the wrong one.
        """
        err, out = errors(paths), list(paths)
        for k in members:
            r = regs[k]
            if "opacity" in r or r["mask"].sum() < self.detail_min or err[r["mask"]].mean() <= self.detail_de:
                continue
            tones = np.bincount(exact[r["mask"]])
            if tones.max() < 0.7 * tones.sum():
                continue  # really several colours: left to the detail pass
            fill = _hex(np.median(rgb[r["mask"] & (exact == tones.argmax())], 0))
            for i, p in enumerate(out):
                if re.search(rf' id="shape_{k}(_patch)?"', p) and ' fill="#' in p:
                    out[i] = re.sub(r' fill="#[0-9a-fA-F]+"', f' fill="{fill}"', p)
        if out == paths:
            return paths
        own = np.any([regs[k]["mask"] for k in members], 0)
        return out if errors(out)[own].mean() < err[own].mean() else paths

    def _simplify_layer(self, regs, members, rgb, pal):
        """Merge touching members of similar colour (dE < simplify_de) into single shapes.

        Each cluster of two or more members becomes one new shape drawn at its first member's place. Translucent
        members are never merged.

        Returns (new member list, new shapes), where new shape i appears in the member list as -i - 1, or
        (members, []) if nothing merges.
        """
        lab = {
            k: rgb2lab(np.asarray(regs[k].get("solid", np.median(rgb[regs[k]["mask"]], 0)))[None, None] / 255.0)[0, 0]
            for k in members
        }
        K = np.ones((3, 3), np.uint8)
        grown = {k: cv2.dilate(regs[k]["mask"].astype(np.uint8), K).astype(bool) for k in members}
        parent = {k: k for k in members}

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for i, a in enumerate(members):
            if "opacity" in regs[a] or "field" in regs[a]:
                continue
            for b in members[i + 1 :]:
                if "opacity" in regs[b] or "field" in regs[b] or np.linalg.norm(lab[a] - lab[b]) >= self.simplify_de:
                    continue
                if "part_of" in regs[a] and regs[a]["part_of"] == regs[b].get("part_of"):
                    continue  # two shapes the shape-set network told apart on purpose
                if (grown[a] & regs[b]["mask"]).any():
                    parent[find(a)] = find(b)
        clusters = {}
        for k in members:
            clusters.setdefault(find(k), []).append(k)
        if all(len(v) == 1 for v in clusters.values()):
            return members, []
        new, out, seen = [], [], set()
        for k in members:
            root = find(k)
            if len(clusters[root]) == 1:
                out.append(k)
                continue
            if root in seen:
                continue
            seen.add(root)
            cluster = clusters[root]
            mask = np.any([regs[q]["mask"] for q in cluster], 0)
            merged = {
                "color": regs[cluster[0]]["color"],
                "mask": mask,
                "full": np.any([regs[q]["full"] for q in cluster], 0),
                "draw": np.any([regs[q]["draw"] for q in cluster], 0),
                "area": int(mask.sum()),
            }
            merged["farea"] = int(merged["full"].sum())
            ys, xs = np.nonzero(merged["full"])
            merged["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
            completed = [regs[q].get("completed") for q in cluster if regs[q].get("completed")]
            if completed:
                merged["completed"] = completed[0]
            flat_err, grad_err, grad_params = self._profile_grad(rgb, mask)
            # a gradient only when it clearly explains the colour change better than a flat fill
            if self.gradients and grad_params is not None and flat_err - grad_err > 3 and grad_err < 0.7 * flat_err:
                merged["mgrad"] = grad_params
            else:
                merged["solid"] = np.median(rgb[mask], 0)
            new.append(merged)
            out.append(-len(new))
        return out, new

    # ------------------------------------------------------------------------------------------ pipeline
    def generate(self, rgb: np.ndarray) -> dict:
        """Convert an RGB image into a layered designer SVG.

        Returns a dict with "svg", "elements" (one dict per layer), "segments" (always empty), "stats" (layer and
        shape counts, amodal and guard statistics, a per-layer log under "steps") and "trace" (the partial SVG
        after every layer).
        """
        import time

        from .lineart import LineArtLayering, detect_lineart
        from .pipeline import render_svg
        from .progressive import smooth_path_d

        tones = detect_lineart(rgb)
        if tones is not None:
            return LineArtLayering(namer=self.namer).generate(rgb, tones)
        # deadline (a time.time() value, set by hosts with a time limit): once it passes, the remaining shapes skip
        # the slow steps (exact curve fitting, render checks) and are traced directly, so the result still arrives
        deadline = getattr(self, "deadline", None)

        def late():
            return deadline is not None and time.time() > deadline

        # progress (a callable, set by servers that stream status): say(text, svg=partial picture so far)
        progress = getattr(self, "progress", None)
        last_sent = [0.0]

        def say(text, svg=None, force=False):
            if progress is None:
                return
            now = time.time()
            if svg is not None and not force and now - last_sent[0] < 4.0:  # a partial picture at most every 4 s
                svg = None
            if svg is not None:
                last_sent[0] = now
            try:  # noqa: SIM105 - a failing status callback must never stop the conversion
                progress(text, svg)
            except Exception:
                pass

        H, W = rgb.shape[:2]
        say("Reading colours")
        regs, pal, bg, st_amodal = self._build(rgb)
        say(f"Found {len(regs)} colour regions, grouping them into objects")
        if not regs:  # nothing but the canvas colour
            svg = (
                f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
                f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(pal[bg])}"/></svg>'
            )
            return {
                "svg": svg,
                "elements": [],
                "segments": [],
                "trace": [{"t": 0, "svg": svg}],
                "stats": {"mode": "progressive_designer", "n_shapes": 0, "n_layers": 0, "steps": []},
            }
        groups = self._group(regs, rgb, (H, W))
        detector = getattr(self, "detector", None)  # (rgb) -> [(name, mask)], set by hosts that can run one
        if detector is not None:
            say("Naming objects")
            import contextlib

            with contextlib.suppress(Exception):  # naming is optional; the colour grouping stays
                groups = self._named_groups(regs, groups, detector(rgb), H * W)
        groups += self._layer_groups(regs, rgb, groups)
        self._after_grouping(regs, groups)
        order, made, dropped = self._arrange(regs, groups)
        self._complete_background(regs, made, order, st_amodal)
        if getattr(self, "lift_primitives", True) and getattr(self, "shape_synth", False):
            order = self._lift_for_primitives(regs, made, order, st_amodal, bg)
        if not getattr(self, "bg_group", True):  # the background surfaces stay whole, but ungrouped
            made = [g for g in made if g.get("kind") != "background"]
        for r in regs:
            if "open" in r:  # later completions must not close a hole that was judged to be real
                r["full"] = r["full"] & ~r["open"]
                r["farea"] = int(r["full"].sum())
        if getattr(self, "no_ghosts", False):
            for r in regs:
                self._drop_ghosts(r)
        if getattr(self, "drop_blank", False):
            order = self._drop_blank(regs, order, made, bg)
        # what each shape draws: its full shape, grown by 1 px under later shapes so no seam shows between them
        later = np.zeros((H, W), bool)
        K3 = np.ones((3, 3), np.uint8)
        for k in reversed(order):
            r = regs[k]
            r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K3).astype(bool) & later)
            later |= r["mask"]
        group_of = {k: g for g in made for k in g["members"]}
        # layers = contiguous runs in drawing order (a group, or a run of loose shapes)
        items: list[dict] = []
        for k in order:
            g = group_of.get(k)
            if items and ((g is not None and items[-1]["group"] is g) or (g is None and items[-1]["group"] is None)):
                items[-1]["members"].append(k)
            else:
                items.append({"group": g, "members": [k]})
        n_loose = 0
        for it in items:
            if it["group"] is None:
                n_loose += 1
                it["id"], it["label"] = f"details_{n_loose}", "details"
            else:
                it["id"], it["label"] = it["group"]["id"], it["group"]["label"]
        # exact palette for the render-feedback detail pass
        exact, _ = palette_labels(
            rgb, tol=2.5, kmax=24, min_piece=self.detail_min, tail=getattr(self, "palette_tail", None)
        )
        target_lab = rgb2lab(rgb)
        defs: list[str] = []
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        bg_xml = (
            f'  <g id="canvas" data-role="stage">'
            f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(pal[bg])}"/></g>'
        )
        done: list[str] = []
        trace, els, log = [], [], []

        def svg_now(extra=()):
            """The whole SVG so far: finished layers plus `extra` lines."""
            defs_lines = ["  <defs>" + "".join(defs) + "</defs>"] if defs else []
            return "\n".join([head, *defs_lines, bg_xml, *done, *extra, "</svg>"])

        # occlusion-aware designer shape synthesis: the simplest geometry that covers the shape's visible pixels and
        # leaves earlier shapes / canvas alone (pixels painted over by later shapes are free) -- no boundary tracing
        n_synth = {}
        if getattr(self, "shape_synth", False):
            from .shape_synth import synth_shape

            pos = {k: i for i, k in enumerate(order)}
            owner = np.full((H, W), -1, np.int32)  # drawing position of the shape shown at each pixel
            transl = np.zeros((H, W), bool)  # pixels shown by translucent shapes
            for k in order:
                owner[regs[k]["mask"]] = pos[k]
                if "opacity" in regs[k]:
                    transl |= regs[k]["mask"]
            # front-to-back, so every shape knows the ACTUAL geometry of the shapes in front of it: a visible pixel of a
            # front shape that its fitted geometry leaves uncovered (allowed band miss) must be covered by the nearest
            # shape behind it, otherwise a far-back colour shows through as a sliver.
            cover = np.zeros((H, W), bool)

            def drawn(mask):
                """What the smoothed traced outline of `mask` really paints."""
                d = smooth_path_d(mask)
                return _tag_mask(f'<path d="{d}"', W, H) if d else np.zeros((H, W), bool)

            K5 = np.ones((5, 5), np.uint8)
            say(f"Drawing {len(order)} shapes as whole geometry")
            for i_s, k in enumerate(reversed(order)):
                if i_s and i_s % 10 == 0:
                    say(f"Drawing shape {i_s} of {len(order)}")
                r = regs[k]
                if "opacity" in r:
                    continue
                if r["mask"].sum() < 12:
                    cover |= drawn(r["draw"])
                    continue
                later_transl = transl & (owner > pos[k])
                uncovered = (owner > pos[k]) & ~transl & ~cover
                raw_uncovered = uncovered.copy()
                n_u, lab_u, st_u, _ = cv2.connectedComponentsWithStats(uncovered.astype(np.uint8), connectivity=8)
                # gaps of 6+ px, not stray specks
                uncovered = np.isin(lab_u, np.flatnonzero(st_u[:, 4] >= 6)[1:] if n_u > 1 else [])
                near = cv2.dilate((r["full"] | r["mask"]).astype(np.uint8), K5).astype(bool)
                must = r["mask"] | (later_transl & r["full"]) | (uncovered & near)
                # FREE = only what the front shapes REALLY cover; their uncovered pixels away from this shape are not
                # ours to cover
                forbid = ((owner < pos[k]) | (later_transl & ~r["full"]) | (raw_uncovered & ~near)) & ~must
                if "open" in r:
                    forbid |= cv2.erode(r["open"].astype(np.uint8), K5).astype(bool) & ~must
                if not getattr(self, "synth_free", True):  # ablation: no FREE pixels beyond the amodal estimate
                    forbid |= (owner > pos[k]) & ~(r["full"] | must)
                res = None
                if "prim_tag" in r and not late():  # the known primitive (a sun behind its streaks), if it holds
                    prim_mask = _tag_mask(r["prim_tag"], W, H)
                    miss_p = must & ~prim_mask
                    if miss_p.sum() <= 0.03 * must.sum() + 5 and (forbid & prim_mask).sum() <= 0.002 * must.sum() + 10:
                        kind_p = r["prim_tag"][1 : r["prim_tag"].index(" ")]
                        res = {"kind": kind_p, "tag": r["prim_tag"], "nodes": 1, "err": float(miss_p.sum())}
                        if miss_p.sum() >= 6:  # visible bits just past the rim: a small patch
                            res["residual"] = (
                                cv2.dilate(miss_p.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~forbid
                            )
                try:
                    if res is None:
                        fine = getattr(self, "true_edges", False)
                        whole = r["full"] | must
                        res = None if late() else synth_shape(must, forbid, whole, hard=uncovered & near, faithful=fine)
                except Exception:
                    res = None
                if res and getattr(self, "true_edges", False) and res["kind"] in ("path", "polygon"):
                    # a free-form shape: its hidden part is the simple continuation just found, its visible edge is
                    # drawn as it is (straight lines, circles, fitted curves), not loosely inside the tolerance band
                    r["draw"], res = _tag_mask(res["tag"], W, H) & ~forbid | must, None
                    cover |= drawn(r["draw"])
                    continue
                if res and "residual" in res and getattr(self, "one_piece", False):
                    # a primitive plus a patch would be two elements for one shape: draw their union as one outline
                    r["draw"] = _tag_mask(res["tag"], W, H) | res["residual"]
                    cover |= drawn(r["draw"])
                elif res:
                    r["synth"] = res
                    n_synth[res["kind"]] = n_synth.get(res["kind"], 0) + 1
                    cover |= _tag_mask(res["tag"], W, H)
                    if "residual" in res:
                        cover |= drawn(res["residual"])
                else:  # traced outline: let it absorb the gaps left in front of it too
                    g_n, g_lab, g_st, _ = cv2.connectedComponentsWithStats(
                        (uncovered & near).astype(np.uint8), connectivity=8
                    )
                    # only real holes (30+ px): keeps outlines simple
                    big = np.isin(g_lab, np.flatnonzero(g_st[:, 4] >= 30)[1:] if g_n > 1 else [])
                    gap = cv2.dilate(big.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~forbid
                    r["draw"] = r["draw"] | gap
                    cover |= drawn(r["draw"])

        exact_fits = {}  # cache of fit_exact results by mask

        def outline(mask, sid, am, fill, tension=None, vis=None):
            """Draw a shape with exactly its own outline: the simplest geometry that matches it, else a traced path.

            `sid` is the element id, `am` the extra data-amodal attribute text (or ""), `vis` the visible pixels
            used to read soft edges (defaults to `mask`). Returns a list of SVG element strings.
            """
            if late():
                d = smooth_path_d(mask) if tension is None else smooth_path_d(mask, tension=tension)
                return [f'<path id="{sid}"{am} d="{d}" fill="{fill}"/>'] if d else []
            if getattr(self, "shape_synth", False) and getattr(self, "exact_fit", True):
                key = (mask.shape, np.packbits(mask).tobytes())
                if key not in exact_fits:
                    try:
                        from .shape_synth import fit_exact

                        exact_fits[key] = fit_exact(
                            mask,
                            rgb=rgb,
                            vis=mask if vis is None else vis,
                            faithful=getattr(self, "true_edges", False),
                        )
                    except Exception:
                        exact_fits[key] = None
                fit = exact_fits[key]
                if fit and "residual" not in fit:
                    return [paint(f'{fit["tag"]} id="{sid}"{am} data-shape="{fit["kind"]}"', fill) + "/>"]
            d = None
            if getattr(self, "clean_outline", True):  # exact lines + fitted curves, edges read from the input
                try:
                    from .progressive import fitted_path_d
                    from .shape_synth import soft_alpha

                    alpha = soft_alpha(rgb, mask, mask if vis is None else vis)[0] if rgb is not None else None
                    d = fitted_path_d(mask, alpha, tol=0.6)
                except Exception:
                    d = None
            if not d:
                d = smooth_path_d(mask) if tension is None else smooth_path_d(mask, tension=tension)
            return [f'<path id="{sid}"{am} d="{d}" fill="{fill}"/>'] if d else []

        def make_paths(members, tight=False):
            """SVG elements for the given shapes: their synthesized geometry, or their outline.

            With `tight`, synthesized geometry is ignored and outlines are traced with zero smoothing tension.
            """
            out = []
            for k in members:
                if not tight and "synth" in regs[k]:
                    synth = regs[k]["synth"]
                    am = f' data-amodal="{regs[k]["completed"]}"' if regs[k].get("completed") else ""
                    out.append(
                        paint(
                            f'{synth["tag"]} id="shape_{k}"{am} data-shape="{synth["kind"]}"',
                            self._fill(regs[k], pal, defs),
                        )
                        + "/>"
                    )
                    if "residual" in synth:  # small visible patches the primitive does not reach
                        d_res = smooth_path_d(synth["residual"])
                        if d_res:
                            out.append(
                                f'<path id="shape_{k}_patch" data-shape="patch" d="{d_res}" '
                                f'fill="{self._fill(regs[k], pal, defs)}"/>'
                            )
                    continue
                am = f' data-amodal="{regs[k]["completed"]}"' if regs[k].get("completed") else ""
                out += outline(
                    regs[k]["draw"],
                    f"shape_{k}",
                    am,
                    self._fill(regs[k], pal, defs),
                    0.0 if tight else None,
                    vis=regs[k]["mask"],
                )
            return out

        def make_paths_safe(members):
            """Visible-only fallback: no completed hidden parts, no see-through opacity (exact visible colours)."""
            out = []
            for k in members:
                r = regs[k]
                # keep the 1 px seam under later shapes
                vis = r["draw"] & cv2.dilate(r["mask"].astype(np.uint8), K3).astype(bool)
                if "opacity" in r:
                    for c in np.unique(exact[r["mask"]]):
                        n_cc, cc = cv2.connectedComponents((vis & (exact == c)).astype(np.uint8), connectivity=8)
                        for q in range(1, n_cc):
                            piece = cc == q
                            if piece.sum() >= 3:
                                out += outline(
                                    piece,
                                    f"shape_{k}_{c}_{q}",
                                    "",
                                    _hex(
                                        np.median(
                                            rgb[piece & r["mask"]] if (piece & r["mask"]).any() else rgb[piece], 0
                                        )
                                    ),
                                    0.0,
                                )
                else:
                    out += outline(vis, f"shape_{k}", "", self._fill(r, pal, defs), 0.0)
            return out

        def err_of(lines):
            """Per-pixel CIELAB dE between the target and the render of the SVG so far plus `lines`."""
            return np.linalg.norm(rgb2lab(render_svg(svg_now(lines), W)) - target_lab, axis=2)

        # readable layer names (as in a designer's file): generic layers are named by their main colour and form,
        # "red circle", "black shapes", "pink and white shapes"; text, rings, figures and the background keep their role
        if getattr(self, "name_layers", True):
            from .tidy import colour_name

            used = {}
            for it in items:
                if it["label"] not in ("object", "details", "assembly"):
                    continue
                area = {}  # colour name -> visible area
                for k in it["members"]:
                    reg = regs[k]
                    c = reg.get("solid", pal[reg["color"]] if reg.get("color") is not None else (0, 0, 0))
                    cname = colour_name(np.asarray(c, float))
                    area[cname] = area.get(cname, 0) + int(reg["mask"].sum())
                cols = sorted(area, key=area.get, reverse=True)
                if not cols:
                    continue
                kinds = {regs[k].get("synth", {}).get("kind") for k in it["members"]}
                form = {"circle": "circle", "ellipse": "oval", "rect": "box", "rounded_rect": "rounded box"}
                if len(it["members"]) == 1 and len(kinds) == 1 and next(iter(kinds)) in form:
                    what = form[next(iter(kinds))]
                else:
                    what = "shape" if len(it["members"]) == 1 else "shapes"
                total = sum(area.values())
                name = (
                    f"{cols[0]} and {cols[1]} {what}"
                    if len(cols) > 1 and area[cols[1]] >= 0.3 * total
                    else f"{cols[0]} {what}"
                )
                base = re.sub(r"[^a-z0-9]+", "_", name).strip("_")
                used[base] = used.get(base, 0) + 1
                it["id"] = base if used[base] == 1 else f"{base}_{used[base]}"
                it["label"] = name.replace(" ", "_")
        finished = np.zeros((H, W), bool)  # pixels owned by layers already built
        e_prev = None  # error map of the canvas so far (guard)
        n_guard = 0
        n_simpl = 0
        for t, it in enumerate(items):
            paths = make_paths(it["members"])
            loose = it["group"] is None
            # render-aware simplification: similar-colour neighbours inside the layer (shading / ramp bands) become
            # one shape when the render of the layer stays within the budget
            if (
                getattr(self, "simplify", False)
                and len(it["members"]) >= 2
                and not loose
                and not late()
                and (it["group"].get("kind") not in ("text", "ring"))
            ):
                trial_members, new_regs = self._simplify_layer(regs, it["members"], rgb, pal)
                if new_regs:
                    own_before = np.any([regs[k]["mask"] for k in it["members"]], 0)
                    header = [f'  <g id="{it["id"]}" data-role="object" data-object="{it["label"]}">']
                    e_exact = np.linalg.norm(
                        rgb2lab(render_svg(svg_now(header + ["    " + p for p in paths] + ["  </g>"]), W)) - target_lab,
                        axis=2,
                    )[own_before].mean()
                    base = len(regs)
                    regs.extend(new_regs)
                    trial_ids = [m if m >= 0 else base + (-m - 1) for m in trial_members]
                    n_defs = len(defs)
                    trial_paths = make_paths(trial_ids)
                    e_simple = np.linalg.norm(
                        rgb2lab(render_svg(svg_now(header + ["    " + p for p in trial_paths] + ["  </g>"]), W))
                        - target_lab,
                        axis=2,
                    )[own_before].mean()
                    if e_simple <= e_exact + self.simplify_budget:
                        n_simpl += len(it["members"]) - len(trial_ids)
                        it["members"], paths = trial_ids, trial_paths
                    else:
                        del defs[n_defs:]
                        del regs[base:]
            open_tag = f'  <g id="{it["id"]}" data-role="object" data-object="{it["label"]}">'
            # error-propagation guard (checked on the RENDER, so curve-fit overshoot counts too):
            #  (1) the layer must not damage pixels that earlier layers already finished
            #  (2) a layer with completed hidden parts / see-through opacity must not be worse in its own pixels
            #      than its visible-only version.  On failure the layer falls back to visible-only, tight outlines.
            # A pixel counts as damaged when its dE rises by more than 10.
            guarded, gcheck = None, None
            if getattr(self, "guard", False) and not late():
                guard_de = getattr(self, "guard_de", 2.0)
                own_g = np.any([regs[k]["mask"] for k in it["members"]], 0)
                risky = any(regs[k].get("completed") or "opacity" in regs[k] for k in it["members"])
                if e_prev is None:
                    e_prev = err_of([])
                outside = finished & ~own_g
                e_r = err_of([open_tag, *("    " + p for p in paths), "  </g>"])
                n_bad = int((outside & (e_r - e_prev > 10)).sum())
                need = n_bad >= max(20, int(0.0005 * H * W))
                if need or risky:
                    safe = make_paths_safe(it["members"])
                    e_s = err_of([open_tag, *("    " + p for p in safe), "  </g>"])
                    n_bad_s = int((outside & (e_s - e_prev > 10)).sum())
                    own_rise = float(e_r[own_g].mean() - e_s[own_g].mean()) if (risky and own_g.any()) else 0.0
                    gcheck = {"damaged_px": n_bad, "damaged_px_safe": n_bad_s, "own_rise": round(own_rise, 2)}
                    if own_rise > guard_de:  # wrong hidden part / see-through: visible-only
                        paths, n_guard = safe, n_guard + 1
                        guarded = {**gcheck, "fix": "visible_only"}
                    elif need and n_bad_s <= 0.5 * n_bad:  # overdraw: first refit tightly, keeping hidden parts
                        tight = make_paths(it["members"], tight=True)
                        e_t = err_of([open_tag, *("    " + p for p in tight), "  </g>"])
                        n_bad_t = int((outside & (e_t - e_prev > 10)).sum())
                        if n_bad_t <= 0.5 * n_bad:
                            paths, guarded = tight, {**gcheck, "damaged_px_tight": n_bad_t, "fix": "tight_outline"}
                        else:
                            paths, guarded = safe, {**gcheck, "damaged_px_tight": n_bad_t, "fix": "visible_only"}
                        n_guard += 1
            if getattr(self, "fix_fill", False) and not late():
                paths = self._correct_fills(
                    paths,
                    it["members"],
                    regs,
                    rgb,
                    exact,
                    lambda q, o=open_tag: err_of([o, *("    " + p for p in q), "  </g>"]),
                )
            block = [open_tag, *("    " + p for p in paths)]
            # render feedback inside the pixels this layer owns in the final picture
            own = np.any([regs[k]["mask"] for k in it["members"]], 0)
            if late():
                err, e0 = None, 0.0
            else:
                ren = render_svg(svg_now(block + ["  </g>"]), W)
                err = np.linalg.norm(rgb2lab(ren) - target_lab, axis=2)
                e0 = float(err[own].mean()) if own.any() else 0.0
            n_det, e1 = 0, e0
            kind = it["group"].get("kind") if it["group"] is not None else "details"
            if err is not None and own.sum() >= 50 and e0 > self.detail_de and kind not in ("text", "ring"):
                det = []
                bad = own & (err > self.detail_de)
                for c in np.unique(exact[bad]):
                    n_cc, cc = cv2.connectedComponents(((exact == c) & own).astype(np.uint8), connectivity=8)
                    for q in range(1, n_cc):
                        piece = cc == q
                        if piece.sum() < self.detail_min or err[piece].mean() <= self.detail_de:
                            continue
                        d = smooth_path_d(piece)
                        if d:
                            det.append(f'<path d="{d}" fill="{_hex(np.median(rgb[piece], 0))}"/>')
                if det:
                    trial = block + [
                        f'    <g id="{it["id"]}_detail" data-role="detail">',
                        *("      " + p for p in det),
                        "    </g>",
                    ]
                    ren = render_svg(svg_now(trial + ["  </g>"]), W)
                    e1_trial = float(np.linalg.norm(rgb2lab(ren) - target_lab, axis=2)[own].mean())
                    # keep the detail only where it clearly helps
                    if e1_trial < e0 - max(1.0, getattr(self, "detail_gain", 0.0) * len(det)):
                        block, n_det, e1 = trial, len(det), e1_trial
            block.append("  </g>")
            if loose and len(block) == len(paths) + 2:  # loose shapes stay ungrouped (no detail added)
                block = ["  " + p for p in paths]
            done.extend(block)
            finished |= own
            if getattr(self, "guard", False) and not late():
                e_prev = err_of([])
            trace.append({"t": t + 1, "svg": svg_now(), "layer": it["id"]})
            say(f"Built layer {t + 1} of {len(items)}", svg=trace[-1]["svg"])
            log.append(
                {
                    "step": t + 1,
                    "layer": it["id"],
                    "shapes": len(it["members"]),
                    "dE_before": round(e0, 2),
                    "detail_shapes": n_det,
                    "dE_after": round(e1, 2),
                    "amodal": sorted({regs[k]["completed"] for k in it["members"] if regs[k].get("completed")})
                    if (guarded or {}).get("fix") != "visible_only"
                    else [],
                    "guard": guarded,
                    "guard_check": gcheck,
                }
            )
            body = "".join(p.strip() for p in block[1:-1])
            els.append(
                {
                    "svg": body,
                    "kind": it["label"],
                    "name": it["id"],
                    "source": "layered",
                    "mask": own,
                    "vis": own,
                    "completed": (guarded or {}).get("fix") != "visible_only"
                    and any(regs[k].get("completed") for k in it["members"]),
                    "fill": "#000",
                    "background": False,
                    "group": None,
                }
            )
        svg = svg_now()
        stats = {
            "mode": "progressive_designer",
            "n_shapes": len(regs),
            "n_layers": len(items),
            "n_groups": len(made),
            "dropped_groups": dropped,
            "amodal": st_amodal,
            "detail_shapes": int(sum(step["detail_shapes"] for step in log)),
            "simplified_away": n_simpl,
            "guarded_layers": n_guard,
            "synth": n_synth,
            "steps": log,
            "groups": {g["id"]: {"label": g["label"], "shapes": len(g["members"])} for g in made},
        }
        return {"svg": svg, "elements": els, "segments": [], "stats": stats, "trace": trace}
