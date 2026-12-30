"""
DesignerPro: the exact regions of designer mode combined with progressive, render-aware designer layering.

This is the main generator for flat colour artwork (icons, emoji, badges, illustrations). Steps:

  regions      the exact designer regions (adaptive Lab palette, specks absorbed, smooth ramps become one gradient
               shape); see designer.palette_labels
  whole shapes holes are filled only when they are inlays (letter counters, painted details); a hole that is a window
               onto a shape continuing outside it stays open
  see-through  a shape crossing a surface at partial opacity is detected from colours and drawn once with
               fill-opacity, the surface continuing underneath (optional)
  amodal       pieces split by an occluder are joined; shapes are completed (ring / mirror / ellipse / rectangle /
               bridge / hull) only under shapes that can be in front; drawing order comes from the occlusion graph
  groups       rings, text runs, illustrations, repeated look-alikes, big lettering, the learned designer-grouping
               model, then rims, the background (completed as one whole surface) and pieces inside an element
  progressive  the file is built layer by layer, back to front; after each layer the render is compared with the
               target inside the pixels that layer owns; a layer still visibly wrong gets a hideable detail sub-group

Every step has a constructor switch, so each one can be turned off and evaluated on its own.
The main entry point is DesignerPro(...).generate(rgb), inherited from ProgressiveDesignerLayering.
"""

from __future__ import annotations

import time

import cv2
import numpy as np

from .designer import palette_labels
from .fields import merge_fields
from .holes import enclosed, hole_thickness
from .layered import ProgressiveDesignerLayering
from .lineart import _fill_holes


class DesignerPro(ProgressiveDesignerLayering):
    """Progressive designer layering on exact designer regions, with a switch for every step.

    Most switches are booleans named after the step they enable (inlay, translucent, join, geom, rims, background,
    attach, ...). Other keyword arguments go to ProgressiveDesignerLayering.
    """

    def __init__(
        self,
        namer=None,
        inlay=True,
        translucent=True,
        join=True,
        geom=True,
        figures=False,
        learned=True,
        rims=True,
        background=True,
        attach=True,
        assemblies=False,
        detail_de=6.0,
        tol=2.5,
        kmax=24,
        min_piece=6,
        grad_rms=7.0,
        kind_priority=True,
        loose_join=True,
        lettering=False,
        simplify=True,
        simplify_de=12.0,
        simplify_budget=1.0,
        detail_gain=1.5,
        bg_complete=True,
        figure_first=True,
        attach_details=False,
        free_surfaces=False,
        bg_group=False,
        guard=True,
        guard_de=2.0,
        shape_synth=True,
        palette_tail=0.003,
        synth_free=True,
        exact_fit=True,
        clean_outline=True,
        halo=False,
        whole=True,
        windows=True,
        ramp_test=True,
        no_ghosts=True,
        drop_blank=False,
        fix_fill=True,
        one_piece=True,
        hole_net=False,
        canvas_rule=3,
        see_through=0.7,
        islands=True,
        fringes=True,
        true_edges=True,
        fields=True,
        bays=True,
        sets=False,
        sets_split=True,
        sets_join=True,
        sets_conf=0.5,
        sets_prior=2.0,
        **kw,
    ):
        # read by layered.py: FREE pixels beyond the amodal estimate, exact refits, clean outlines
        self.synth_free = bool(synth_free)
        self.exact_fit = bool(exact_fit)
        self.clean_outline = bool(clean_outline)
        self.halo = bool(halo)  # merge blur / JPEG halo bands along edges into their neighbours
        self.windows = bool(windows)  # a hole showing the colour found just outside the shape stays open
        # shape-set prediction (shape_set.py): a small network says which whole shapes make up each visible region;
        # sets_split / sets_join switch off its splitting of shared regions / its joining of divided shapes
        self.sets = bool(sets)
        self.sets_split = bool(sets_split)
        self.sets_join = bool(sets_join)
        self.sets_conf = float(sets_conf)
        self.sets_prior = float(sets_prior)  # weight of the hole-filling rule against the network (log-odds)
        self.no_ghosts = bool(no_ghosts)  # a hidden part must be connected to a visible part of its shape
        self.drop_blank = bool(drop_blank)  # leave out canvas-coloured shapes lying on the bare canvas
        self.fix_fill = bool(fix_fill)  # correct a wrong fill instead of drawing a second copy on top
        self.one_piece = bool(one_piece)  # a primitive that needs a patch becomes one outline, not two elements
        self.hole_net = bool(hole_net)  # learned decision whether a shape continues under its holes (holes.py)
        # canvas colour by border pixels: 0 all, 1 no thin rims, 2 per region, 3 the colour of all four corners first
        self.canvas_rule = int(canvas_rule)
        self.see_through = float(see_through)  # outline thickness / hole radius below which a hole is real; 0: off
        self.fringes = bool(fringes)  # thin strips of mixed colour along an edge are antialiasing, not shapes
        self.islands = bool(islands)  # that rule also sees holes with other shapes in them (a ring around a dot)
        self.bays = bool(bays)  # a shape continues under a smaller part sitting in a bay of its outline
        self.fields = bool(fields)  # bands without an edge between them become one linear or radial gradient
        self.true_edges = bool(true_edges)  # visible edges of free-form shapes are drawn as they are, not simplified
        self.ramp_test = bool(ramp_test)  # a gradient must fit better than one flat colour per region
        self.whole = bool(whole)  # False (ablation only): a region's shape is its visible part, holes are not filled
        super().__init__(namer=namer, detail_de=detail_de, grad_rms=grad_rms, translucency=translucent, **kw)
        self.tol = tol
        self.kmax = kmax
        self.min_piece = min_piece
        self.inlay = bool(inlay)
        self.do_join = bool(join)
        self.do_geom = bool(geom)
        self.figures = bool(figures)
        self.use_learned = bool(learned)
        self.rims = bool(rims)
        self.bg_layer = bool(background)
        self.attach = bool(attach)
        self.assemblies = bool(assemblies)
        self.ill_min = 15
        self.kind_priority = bool(kind_priority)
        self.loose_join = bool(loose_join)
        self.lettering = bool(lettering)
        self.simplify = bool(simplify)
        self.simplify_de = float(simplify_de)
        self.simplify_budget = float(simplify_budget)
        self.detail_gain = float(detail_gain)
        self.bg_complete = bool(bg_complete)
        self.figure_first = bool(figure_first)
        self.attach_details = bool(attach_details)
        self.free_surfaces = bool(free_surfaces)
        self.bg_group = bool(bg_group)
        self.guard = bool(guard)  # error-propagation guard (layered.generate)
        self.guard_de = float(guard_de)
        self.palette_tail = float(palette_tail)  # palette must also fit (almost) every flat pixel
        self.shape_synth = bool(shape_synth)  # designer shape synthesis instead of traced outlines
        self.complete = True  # always order by the occlusion graph

    @staticmethod
    def _open_windows(mask, full, seen):
        """Keep a filled hole open when it shows the same colour as the surface just outside the shape.

        An outline (a ring, a laptop frame, a letter "O") on a page shows the page through its hole. Filling the hole
        and stacking a page-coloured patch on top looks the same, but it is the wrong document: delete the patch and
        the hole turns solid. A hole whose main colour equals the main colour around the shape's outer edge is a
        window, so it stays open. Holes showing anything else (an eye on a face) stay filled, drawn on top later.

        Args:
            mask: (H, W) bool visible pixels of the shape.
            full: (H, W) bool the shape with its inlay holes filled.
            seen: (H, W) int colour key visible at each pixel.
        """
        holes = full & ~mask
        if not holes.any():
            return full
        ring = cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~full
        if not ring.any():
            return full
        outside = np.bincount(seen[ring] - seen.min()).argmax() + seen.min()
        n, cc = cv2.connectedComponents(holes.astype(np.uint8), connectivity=4)
        out = full.copy()
        for hole_id in range(1, n):
            hole = cc == hole_id
            vals = seen[hole] - seen.min()
            counts = np.bincount(vals)
            if counts.argmax() + seen.min() == outside and counts.max() >= 0.6 * hole.sum():
                out &= ~hole
        return out

    @staticmethod
    def _decide_holes(r, vis, areas, tones, canvas):
        """Fill or open the holes of a region by the learned decision; open holes are kept in r["open"].

        Holes that show the canvas colour keep the default rule. What is seen there is a separate element (a white
        mark on a sign), and behind an open hole deleting it would change nothing.
        """
        from .holes import continues, features

        plain = np.array([np.abs(t - canvas).max() <= 8 for t in tones] + [True])  # last entry: the bare canvas
        holes = enclosed(r["mask"]) if r["area"] >= 30 else []
        holes = [h for h in holes if plain[vis[h]].mean() < 0.5]
        if not holes:
            return
        solid = continues(features(r["mask"], holes, vis, areas, tones, canvas)) >= 0.5
        gone = [h for h, s in zip(holes, solid) if not s]
        for h, s in zip(holes, solid):
            r["full"] = r["full"] | h if s else r["full"] & ~h
        if gone:
            r["open"] = np.any(gone, 0)

    def _look_through(self, regs, bgc):
        """Give what is seen through the hole of an outline back to the surface behind it.

        A ring, a tent or a letter "O" drawn on a page shows the page inside. As a region of its own, that patch of
        page colour becomes an extra shape, and the outline becomes a solid shape under it: move the outline and the
        patch stays behind. When the hole shows the colour found just outside the shape, and the shape is an outline
        there (`hole_thickness` below `see_through`), the patch joins the
        surface outside, or is dropped where that is the bare canvas, and the hole is kept in r["open"]. In the
        SVG-Stack training split such holes are real in 80 % of the files and more; around thick shapes (a white mark
        on a sign) it is a coin toss, and the patch stays a shape.

        Changes the regions in place and returns the remaining ones.
        """
        H, W = regs[0]["mask"].shape
        vis = np.full((H, W), -1, np.int64)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        plain = [not ({"grad", "opacity"} & r.keys()) for r in regs]
        # from outside to inside: whether a frame is open decides if the ring of page colour in it is a shape at all
        order = list(range(len(regs)))
        if self.islands:
            order.sort(key=lambda i: -regs[i]["box"][2] * regs[i]["box"][3])
        gone = set()
        deadline = getattr(self, "deadline", None)  # past it, the remaining patches stay shapes
        changed = True
        while changed:
            changed = False
            for i in order:
                r = regs[i]
                if i in gone or r["area"] < 30 or "opacity" in r:
                    continue
                if deadline is not None and time.time() > deadline:
                    changed = False
                    break
                holes = [h for h in enclosed(r["mask"]) if not ("open" in r and (r["open"] & h).any())]
                if not holes:
                    continue
                full = r["mask"] | np.any(holes, 0) | r.get("open", False)
                ring = cv2.dilate(full.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~full
                if not ring.any():
                    continue
                around = int(np.bincount(vis[ring] + 1).argmax()) - 1
                if around >= 0 and not plain[around]:
                    continue
                colour = bgc if around < 0 else regs[around]["color"]
                rim = cv2.dilate(r["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
                for hole in holes:
                    # what the outline borders on inside; more shapes may lie further in (the dot of a radio button)
                    ids, n = np.unique(vis[hole & rim], return_counts=True)
                    top = int(ids[n.argmax()]) if self.islands else int(np.bincount(vis[hole] + 1).argmax()) - 1
                    if top != around and (top < 0 or not plain[top] or regs[top]["color"] != colour):
                        continue
                    if self.islands:
                        same = [q for q in map(int, ids) if q == around or (plain[q] and regs[q]["color"] == colour)]
                        patch = hole & np.isin(vis, same)
                    else:
                        ids, patch = np.unique(vis[hole]), None
                    if hole_thickness(r["mask"], hole, patch) >= self.see_through:
                        continue
                    r["open"] = r.get("open", False) | hole
                    for q in ids:
                        q = int(q)
                        if q in (-1, around) or not plain[q] or regs[q]["color"] != colour:
                            continue
                        patch = regs[q]["mask"]
                        if (patch & ~hole).any():
                            continue
                        vis[patch] = around
                        if around >= 0:
                            a = regs[around]
                            a["mask"] = a["mask"] | patch
                            a.update(area=int(a["mask"].sum()), box=self._box(a["mask"]))
                        gone.add(q)
                    changed = True
        return [r for i, r in enumerate(regs) if i not in gone]

    @staticmethod
    def _canvas_colour(lbl, n, rule):
        """Palette index of the canvas: the colour owning most of the picture border.

        Rule 1 skips border pixels whose colour ends within two pixels (an antialiased rim along the edge). Rule 2
        also compares connected regions instead of colours, so many separate shapes that run off the picture do not
        outvote the one surface between them. Rule 3 first looks at the corners: when all four show one colour, that
        colour is the canvas, even if a rounded icon covers most of the border (true for 97 % and more of such files
        in the SVG-Stack training split, whatever the border share of the icon).
        """
        if rule >= 3:
            corners = lbl[[0, 0, -1, -1], [0, -1, 0, -1]]
            if (corners == corners[0]).all():
                comp = cv2.connectedComponents((lbl == corners[0]).astype(np.uint8), connectivity=4)[1]
                rim = np.unique(np.r_[comp[0], comp[-1], comp[:, 0], comp[:, -1]])
                if np.isin(rim[rim > 0], comp[[0, 0, -1, -1], [0, -1, 0, -1]]).all():
                    return int(corners[0])  # not a pattern whose tiles also lie between the corners
        border = np.r_[lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]
        if not rule:
            return int(np.bincount(border, minlength=n).argmax())
        inner = np.r_[lbl[2], lbl[-3], lbl[:, 2], lbl[:, -3]]
        solid = border == inner
        if solid.mean() < 0.25:
            solid[:] = True
        if rule == 1:
            return int(np.bincount(border[solid], minlength=n).argmax())
        comp = np.zeros(lbl.shape, np.int64)
        for c in np.unique(border):
            q = cv2.connectedComponents((lbl == c).astype(np.uint8), connectivity=4)[1]
            comp = np.where(q > 0, q + comp.max(), comp)
        ids = np.r_[comp[0], comp[-1], comp[:, 0], comp[:, -1]][solid]
        best = np.bincount(ids).argmax()
        return int(border[solid][ids == best][0])

    def _regions(self, rgb):
        """The visible colour regions of the image, before anything hidden is added.

        Returns (regs, pal, bgc, stats): one dict per region ("color", "mask", "box", "area", maybe "grad" /
        "opacity" / "under"), the palette, the background colour index and empty completion counters.
        """
        H, W = rgb.shape[:2]
        lbl, pal = palette_labels(
            rgb, self.tol, self.kmax, self.min_piece, tail=self.palette_tail, halo=getattr(self, "halo", False)
        )
        bgc = self._canvas_colour(lbl, len(pal), getattr(self, "canvas_rule", 0))
        regs = []
        for c in range(len(pal)):
            # background colour 4-connected so the inside of a thin 8-connected outline stays inside
            n, comp, comp_stats, _ = cv2.connectedComponentsWithStats(
                (lbl == c).astype(np.uint8), connectivity=4 if c == bgc else 8
            )
            for q in range(1, n):
                x, y, w, h, area = comp_stats[q]
                if area < self.min_piece:
                    continue
                if c == bgc and (x == 0 or y == 0 or x + w == W or y + h == H):
                    continue  # the canvas background itself
                box = (int(x), int(y), int(w), int(h))
                regs.append({"color": c, "mask": comp == q, "box": box, "area": int(area)})
        if regs and getattr(self, "fringes", False):
            regs = self._drop_fringes(regs, pal, bgc)
        if self.gradients:
            regs = self._merge_gradients(regs, rgb, pal)
            if getattr(self, "fields", False):
                regs = merge_fields(regs, rgb, self.grad_rms, getattr(self, "deadline", None))
        stats = {"joined": 0, "completed": 0, "kinds": {}}
        if self.translucency and regs:
            regs = self._translucency(regs, rgb, stats)
        return regs, pal, bgc, stats

    def _drop_fringes(self, regs, pal, bgc):
        """Give strips of antialiasing back to the shapes they lie between.

        A straight edge that cuts through a column of pixels leaves a long strip one pixel wide in a mixture of the
        two colours beside it. It is even enough to look like a flat shape of its own. A strip at most two pixels wide
        whose two main neighbours both run along most of it, and whose colour is a mixture of theirs, joins the one
        with the nearer colour. Changes the regions in place and returns the remaining ones.
        """
        H, W = regs[0]["mask"].shape
        vis = np.full((H, W), -1, np.int64)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        tone = np.array([pal[r["color"]] for r in regs] + [pal[bgc]], float)  # last entry: the bare canvas
        gone, grown = set(), set()
        for i in sorted(range(len(regs)), key=lambda i: regs[i]["area"]):
            r = regs[i]
            x, y, w, h = r["box"]
            cut = (slice(max(y - 1, 0), y + h + 1), slice(max(x - 1, 0), x + w + 1))
            m = np.pad(r["mask"][cut], 1).astype(np.uint8)
            if r["area"] > 2 * (w + h) + 4 or cv2.distanceTransform(m, cv2.DIST_L2, 3).max() > 1.5:
                continue
            m = m[1:-1, 1:-1].astype(bool)
            v = vis[cut]
            sides = {}  # neighbour: the pixels of the strip touching it
            for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                q = np.pad(v, 1, constant_values=-2)[1 + dy : 1 + dy + m.shape[0], 1 + dx : 1 + dx + m.shape[1]]
                for o in np.unique(q[m]):
                    if o not in (-2, i):
                        sides[int(o)] = sides.get(int(o), False) | (m & (q == o))
            if len(sides) < 2:
                continue
            a, b = sorted(sides, key=lambda o: -sides[o].sum())[:2]
            if sides[b].sum() < 0.4 * r["area"]:
                continue
            line = tone[b] - tone[a]
            t = float((tone[i] - tone[a]) @ line) / max(float(line @ line), 1e-6)
            if not 0.05 < t < 0.95 or np.abs(tone[a] + t * line - tone[i]).max() > 14:
                continue
            to = a if t < 0.5 else b
            vis[r["mask"]] = to
            gone.add(i)
            if to >= 0:
                regs[to]["mask"] = regs[to]["mask"] | r["mask"]
                grown.add(to)
        for k in grown - gone:
            regs[k].update(area=int(regs[k]["mask"].sum()), box=self._box(regs[k]["mask"]))
        return [r for i, r in enumerate(regs) if i not in gone]

    def _shape_sets(self, regs, rgb, pal, bgc, stats, min_area=30, max_regions=200):
        """Replace the visible regions by the whole shapes the shape-set network sees in them.

        A region holding several touching shapes of one colour is split into them; every shape gets its predicted
        hidden part ("full"), limited to pixels other shapes can hide and to a set of overlaps that allows a drawing
        order; pieces of one shape that each predict the other are joined. Regions under `min_area` pixels keep the
        hole-filling rule. Returns the new regions, or None when the network is not available.
        """
        from . import shape_set

        H, W = rgb.shape[:2]
        vis = np.full((H, W), -1, np.int32)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        colors = np.array([np.median(rgb[r["mask"]], 0) for r in regs]).astype(np.uint8)
        solid = [i for i, r in enumerate(regs) if r["area"] >= min_area and "opacity" not in r]
        which = sorted(solid, key=lambda i: -regs[i]["area"])[:max_regions]
        canvas = np.clip(pal[bgc], 0, 255).astype(np.uint8)
        found = shape_set.predict(vis, colors, canvas, which)
        if found is None:
            return None
        # 1) parts: one region may hold several shapes
        parts = []
        for i, r in enumerate(regs):
            cut = shape_set.decide(r["mask"], found.get(i, ()), conf_min=self.sets_conf)
            if len(cut) > 1 and (not self.sets_split or "grad" in r):
                cut = [(r["mask"], found[i][0][1])]
            for mask, prob in cut or [(r["mask"], None)]:
                q = dict(r) if len(cut) < 2 else {k: v for k, v in r.items() if k != "under"}
                q.update(mask=mask, area=int(mask.sum()), prob=prob, box=self._box(mask), tone=colors[i])
                if len(cut) > 1:
                    q["part_of"] = i
                parts.append(q)
        stats["split"] = len(parts) - len(regs)
        # 2) pieces of one shape: same colour, and the whole shape of each covers the other
        if self.sets_join:
            parts = self._join_predicted(parts, stats)
        # 3) hidden parts, kept only where a drawing order exists
        n = len(parts)
        vis = np.full((H, W), -1, np.int32)
        for i, q in enumerate(parts):
            vis[q["mask"]] = i
        areas = np.array([q["area"] for q in parts])
        keys = np.array([q.get("color", -2 - i) for i, q in enumerate(parts)])
        seen = np.where(vis >= 0, keys[np.maximum(vis, 0)], bgc)
        added, votes = [], {}
        for i, q in enumerate(parts):
            rule = self._fill_inlays(q["mask"], vis, areas) if self.inlay else _fill_holes(q["mask"])
            if self.windows:
                rule = self._open_windows(q["mask"], rule, seen)
            if q["prob"] is None:
                add = rule & ~q["mask"] & (vis >= 0)
                vote = {int(t): self.sets_prior for t in np.unique(vis[add])}
            else:
                add, vote = shape_set.hidden_area(q["prob"], q["mask"], rule, vis, n, self.sets_prior)
            added.append(add)
            votes.update({(i, t): v for t, v in vote.items()})
        allowed = np.zeros((n, n + 1), bool)
        for a, b in shape_set.order_free_of_cycles(votes):
            allowed[a, b + 1] = True
        for i, q in enumerate(parts):
            q["full"] = q["mask"] | (added[i] & allowed[i][vis + 1])
            del q["prob"], q["tone"]
            stats["completed"] += int(q["full"].sum() > 1.02 * q["area"])
        return parts

    @staticmethod
    def _box(mask):
        """(x, y, w, h) of a non-empty mask."""
        ys, xs = np.nonzero(mask)
        return int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1)

    def _join_predicted(self, parts, stats):
        """Join pieces of one colour when the whole shape predicted for each covers most of the other."""
        n = len(parts)
        parent = list(range(n))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        able = [i for i in range(n) if parts[i]["prob"] is not None and "grad" not in parts[i]]
        for x, i in enumerate(able):
            for j in able[x + 1 :]:
                a, b = parts[i], parts[j]
                if "part_of" in a and a["part_of"] == b.get("part_of"):
                    continue
                if np.abs(a["tone"].astype(int) - b["tone"].astype(int)).max() > 4:
                    continue
                if a["prob"][b["mask"]].mean() > 0.5 and b["prob"][a["mask"]].mean() > 0.5:
                    parent[find(j)] = find(i)
        out, members = [], {}
        for i in range(n):
            members.setdefault(find(i), []).append(i)
        for ids in members.values():
            q = parts[ids[0]]
            if len(ids) > 1:
                mask = np.any([parts[i]["mask"] for i in ids], 0)
                prob = np.max([parts[i]["prob"] for i in ids], 0)
                q = {**q, "mask": mask, "prob": prob, "area": int(mask.sum()), "box": self._box(mask)}
                q["completed"] = "joined"
                stats["joined"] += len(ids) - 1
            out.append(q)
        return out

    def _build(self, rgb):
        """Build the exact designer regions (instead of flat ones), complete them and order them.

        Returns (regs, pal, bgc, stats): regions in drawing order, the palette, the background colour index and
        counters of joined / completed shapes.
        """
        H, W = rgb.shape[:2]
        regs, pal, bgc, stats = self._regions(rgb)
        if regs and self.see_through:
            regs = self._look_through(regs, bgc)
        predicted = self._shape_sets(regs, rgb, pal, bgc, stats) if regs and self.sets else None
        if predicted is not None:
            regs = predicted
        if regs:
            vis = -np.ones((H, W), np.int64)
            for i, r in enumerate(regs):
                vis[r["mask"]] = i
            areas = np.array([r["area"] for r in regs])
            # colour seen at each pixel (palette index; the canvas background where no region is visible)
            keys = np.array([r.get("color", -2 - i) for i, r in enumerate(regs)])
            seen = np.where(vis >= 0, keys[np.maximum(vis, 0)], bgc)
            tones = [np.median(rgb[r["mask"]], 0) for r in regs] if self.hole_net else None
            for r in regs:
                if predicted is not None:
                    pass  # already whole
                elif not self.whole:
                    r["full"] = r["mask"].copy()
                else:
                    r["full"] = self._fill_inlays(r["mask"], vis, areas) if self.inlay else _fill_holes(r["mask"])
                    if self.windows:
                        r["full"] = self._open_windows(r["mask"], r["full"], seen)
                if "open" in r:
                    r["full"] = (r["full"] & ~r["open"]) | r["mask"]
                if self.whole and self.hole_net and predicted is None:
                    self._decide_holes(r, vis, areas, tones, pal[bgc])
                if "under" in r:
                    r["full"] = r["full"] | r.pop("under")
                r["farea"] = int(r["full"].sum())
            regs = self._amodal(regs, pal, (H, W), stats)
            regs = self._order(regs)
            # seam-free: each shape extends 1px under the shapes drawn after it
            later = np.zeros((H, W), bool)
            K = np.ones((3, 3), np.uint8)
            for r in reversed(regs):
                r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K).astype(bool) & later)
                later |= r["mask"]
        return regs, pal, bgc, stats

    # ---------------------------------------------------------------- grouping switches
    def _first_groups(self, regs, rgb, free, shape):
        return super()._first_groups(regs, rgb, free, shape) if self.figures else []

    def _extra_groups(self, regs, rgb, free, shape):
        return super()._extra_groups(regs, rgb, free, shape) if self.lettering else []

    def _complete_background(self, regs, made, order, st):
        if self.bg_layer and self.bg_complete:
            super()._complete_background(regs, made, order, st)

    def _layer_groups(self, regs, rgb, groups):
        """Clean up the designer groups semantically, then make the layer groups (rims, background, inside-attach)."""
        if regs:
            if self.figure_first:
                self._claim_figures(regs, groups)
            if self.attach_details:
                self._attach_details(regs, groups)
            if self.free_surfaces:
                self._free_surfaces(regs, groups)
        return self._layer_groups_base(regs, rgb, groups)

    def _layer_groups_base(self, regs, rgb, groups):
        """The inherited layer groups, without the kinds whose switch is off."""
        out = (
            super()._layer_groups(regs, rgb, groups)
            if (self.attach or self.rims or self.bg_layer or self.assemblies)
            else []
        )
        keep = []
        for g in out:
            kind = g.get("kind")
            if (
                (kind == "ring" and not self.rims)
                or (kind == "background" and not self.bg_layer)
                or (kind == "assembly" and not self.assemblies)
            ):
                continue
            keep.append(g)
        return keep

    @staticmethod
    def _prune(groups):
        """Drop, in place, groups left with too few members (rings need one, other groups two)."""
        groups[:] = [g for g in groups if len(g["members"]) >= (1 if g.get("kind") == "ring" else 2)]

    def _claim_figures(self, regs, groups, fig_min=30, inside=0.6):
        """Treat a figure (statue, person, mascot: an illustration group of at least `fig_min` shapes) as one object.

        A text run lying inside the figure (at least `inside` of its area) is a chain of the figure's fragments and
        joins it. Members of other object groups lying inside the figure are its parts and move to it.
        """
        K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        figs = [g for g in groups if g.get("kind") == "illustration" and len(g["members"]) >= fig_min]
        for fig in figs:
            union = np.any([regs[k]["mask"] for k in fig["members"]], 0)
            fig["_foot"] = _fill_holes(cv2.morphologyEx(union.astype(np.uint8), cv2.MORPH_CLOSE, K).astype(bool))
        for g in groups:
            if g in figs or g.get("kind") not in ("text", "object", "repeated") or not g["members"]:
                continue
            for fig in figs:
                own = {k: (regs[k]["mask"] & fig["_foot"]).sum() / max(regs[k]["area"], 1) for k in g["members"]}
                total = sum(regs[k]["area"] for k in g["members"])
                frac = sum(own[k] * regs[k]["area"] for k in g["members"]) / max(total, 1)
                if g.get("kind") == "text" and frac >= inside:
                    fig["members"] = sorted(set(fig["members"]) | set(g["members"]))
                    g["members"] = []
                    break
                moved = [k for k in g["members"] if own[k] >= 0.9 and regs[k]["area"] < 0.5 * fig["_foot"].sum()]
                if moved:
                    fig["members"] = sorted(set(fig["members"]) | set(moved))
                    g["members"] = [k for k in g["members"] if k not in moved]
        for fig in figs:
            fig.pop("_foot", None)
        self._prune(groups)

    def _attach_details(self, regs, groups, small=0.003):
        """Move small shapes inside another element (a letter counter, an eye, a window) to that element.

        Such a shape belongs to the element around it, not to a group of look-alike specks scattered over the picture.
        A shape counts as small below `small` of the image area, and as inside when 80% of it lies in the element.
        """
        H, W = regs[0]["mask"].shape
        foot = {
            g["id"]: _fill_holes(np.any([regs[k]["mask"] for k in g["members"]], 0))
            for g in groups
            if g["members"] and g.get("kind") != "ring"
        }
        for g in groups:
            if g.get("kind") not in ("object", "repeated"):
                continue
            for k in list(g["members"]):
                if regs[k]["area"] >= small * H * W:
                    continue
                best, best_overlap = None, 0.0
                for other in groups:
                    if other is g or other["id"] not in foot:
                        continue
                    overlap = (regs[k]["mask"] & foot[other["id"]]).sum() / max(regs[k]["area"], 1)
                    if overlap > best_overlap:
                        best, best_overlap = other, overlap
                if best is not None and best_overlap >= 0.8:
                    g["members"].remove(k)
                    best["members"] = sorted(set(best["members"]) | {k})
        self._prune(groups)

    def _free_surfaces(self, regs, groups, big=0.03):
        """Remove large surfaces touching the frame (the canvas border or a ring) from object groups.

        Such a surface is the ground other objects sit on, not part of an object; it is left free so that it becomes
        the background layer. A surface is large from `big` of the image area.
        """
        H, W = regs[0]["mask"].shape
        K = np.ones((5, 5), np.uint8)
        frame = np.zeros((H, W), bool)
        frame[:2] = frame[-2:] = True
        frame[:, :2] = frame[:, -2:] = True
        for g in groups:
            if g.get("kind") == "ring":
                frame |= np.any([regs[k]["mask"] for k in g["members"]], 0)
        frame = cv2.dilate(frame.astype(np.uint8), K).astype(bool)
        for g in groups:
            if g.get("kind") not in ("object", "repeated") or len(g["members"]) < 2:
                continue
            surf = [k for k in g["members"] if regs[k]["area"] >= big * H * W and (regs[k]["mask"] & frame).sum() >= 20]
            if surf and len(surf) < len(g["members"]):
                g["members"] = [k for k in g["members"] if k not in surf]
        self._prune(groups)
