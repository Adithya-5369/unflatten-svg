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

import cv2
import numpy as np

from .designer import palette_labels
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
        **kw,
    ):
        # read by layered.py: FREE pixels beyond the amodal estimate, exact refits, clean outlines
        self.synth_free = bool(synth_free)
        self.exact_fit = bool(exact_fit)
        self.clean_outline = bool(clean_outline)
        self.halo = bool(halo)  # merge blur / JPEG halo bands along edges into their neighbours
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

    def _build(self, rgb):
        """Build the exact designer regions (instead of flat ones), complete them and order them.

        Returns (regs, pal, bgc, stats): regions in drawing order, the palette, the background colour index and
        counters of joined / completed shapes.
        """
        H, W = rgb.shape[:2]
        lbl, pal = palette_labels(
            rgb, self.tol, self.kmax, self.min_piece, tail=self.palette_tail, halo=getattr(self, "halo", False)
        )
        # background colour: the one owning most of the canvas border
        border = np.r_[lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]
        bgc = int(np.bincount(border, minlength=len(pal)).argmax())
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
        if self.gradients:
            regs = self._merge_gradients(regs, rgb, pal)
        stats = {"joined": 0, "completed": 0, "kinds": {}}
        if self.translucency and regs:
            regs = self._translucency(regs, rgb, stats)
        if regs:
            vis = -np.ones((H, W), np.int64)
            for i, r in enumerate(regs):
                vis[r["mask"]] = i
            areas = np.array([r["area"] for r in regs])
            for r in regs:
                r["full"] = self._fill_inlays(r["mask"], vis, areas) if self.inlay else _fill_holes(r["mask"])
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
