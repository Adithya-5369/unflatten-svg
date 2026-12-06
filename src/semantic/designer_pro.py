"""
DesignerPro: designer-mode exactness + progressive, render-aware designer layering.

  regions      the exact designer regions (adaptive Lab palette, specks absorbed, smooth ramps -> one gradient shape)
  whole shapes holes are filled only when they are inlays (letter counters, painted details); a hole that is a window
               onto a shape continuing outside it stays open (gap vs inlay)
  see-through  a shape crossing a surface at partial opacity is detected from colours and drawn once with
               fill-opacity, the surface continuing underneath (optional)
  amodal       pieces split by an occluder are joined; shapes are completed (ring / mirror / ellipse / rectangle /
               bridge / hull) only under shapes that can be in front; drawing order from the occlusion graph
  groups       rings, text runs, illustrations, repeated look-alikes, big lettering, the learned designer-grouping
               model, then rims, the background (completed as one whole surface) and pieces inside an element
  progressive  the file is built layer by layer, back to front; after each layer the render is compared with the
               target inside the pixels that layer owns; a layer still visibly wrong gets a hideable detail sub-group
Every option can be switched off, so each one is measured on its own (dev_bench variant ours_pro:key=val,...).
"""
from __future__ import annotations
from typing import Dict
import cv2
import numpy as np

from .layered import ProgressiveDesignerLayering
from .designer import DesignerLayering, palette_labels
from .lineart import _fill_holes


class DesignerPro(ProgressiveDesignerLayering):
    def __init__(self, namer=None, inlay=True, translucent=True, join=True, geom=True, figures=False, learned=True,
                 rims=True, background=True, attach=True, assemblies=False, detail_de=6.0, tol=2.5, kmax=24,
                 min_piece=6, grad_rms=7.0, kind_priority=True, loose_join=True, lettering=False, simplify=True, simplify_de=12.0, simplify_budget=1.0, detail_gain=1.5, bg_complete=True, figure_first=True, attach_details=False, free_surfaces=False, bg_group=False, guard=True, guard_de=2.0, shape_synth=True, palette_tail=0.003, synth_free=True, exact_fit=True, clean_outline=True, halo=False, **kw):
        self.synth_free, self.exact_fit, self.clean_outline, self.halo = bool(synth_free), bool(exact_fit), bool(clean_outline), bool(halo)   # ablations: FREE pixels / exact refits
        super().__init__(namer=namer, detail_de=detail_de, grad_rms=grad_rms, translucency=translucent, **kw)
        self.tol, self.kmax, self.min_piece = tol, kmax, min_piece
        self.inlay, self.do_join, self.do_geom = bool(inlay), bool(join), bool(geom)
        self.figures, self.use_learned = bool(figures), bool(learned)
        self.rims, self.bg_layer, self.attach, self.assemblies = bool(rims), bool(background), bool(attach), bool(assemblies)
        self.ill_min = 15
        self.kind_priority, self.loose_join = bool(kind_priority), bool(loose_join)
        self.lettering = bool(lettering)
        self.simplify, self.simplify_de, self.simplify_budget = bool(simplify), float(simplify_de), float(simplify_budget)
        self.detail_gain = float(detail_gain)
        self.bg_complete = bool(bg_complete)
        self.figure_first = bool(figure_first)
        self.attach_details, self.free_surfaces = bool(attach_details), bool(free_surfaces)
        self.bg_group = bool(bg_group)
        self.guard, self.guard_de = bool(guard), float(guard_de)
        self.palette_tail = float(palette_tail)                      # palette must also fit (almost) every flat pixel
        self.shape_synth = bool(shape_synth)                       # designer shape synthesis instead of traced outlines   # error-propagation guard (layered.generate)
        self.complete = True                                      # always order by the occlusion graph

    # exact designer regions instead of flat ones
    def _build(self, rgb):
        H, W = rgb.shape[:2]
        lbl, pal = palette_labels(rgb, self.tol, self.kmax, self.min_piece, tail=self.palette_tail, halo=getattr(self, "halo", False))
        border = np.r_[lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]
        bgc = int(np.bincount(border, minlength=len(pal)).argmax())
        regs = []
        for c in range(len(pal)):
            n, cc, st, _ = cv2.connectedComponentsWithStats((lbl == c).astype(np.uint8), connectivity=4 if c == bgc else 8)
            for q in range(1, n):
                x, y, w, h, a = st[q]
                if a < self.min_piece:
                    continue
                if c == bgc and (x == 0 or y == 0 or x + w == W or y + h == H):
                    continue
                regs.append({"color": c, "mask": cc == q, "box": (int(x), int(y), int(w), int(h)), "area": int(a)})
        if self.gradients:
            regs = self._merge_gradients(regs, rgb, pal)
        stats_c = {"joined": 0, "completed": 0, "kinds": {}}
        if self.translucency and regs:
            regs = self._translucency(regs, rgb, stats_c)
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
            regs = self._amodal(regs, pal, (H, W), stats_c)
            regs = self._order(regs)
            later = np.zeros((H, W), bool)
            K = np.ones((3, 3), np.uint8)
            for r in reversed(regs):
                r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K).astype(bool) & later)
                later |= r["mask"]
        return regs, pal, bgc, stats_c

    # grouping switches
    def _first_groups(self, regs, rgb, free, shape):
        return super()._first_groups(regs, rgb, free, shape) if self.figures else []

    def _extra_groups(self, regs, rgb, free, shape):
        return super()._extra_groups(regs, rgb, free, shape) if self.lettering else []

    def _complete_background(self, regs, made, order, st):
        if self.bg_layer and self.bg_complete:
            super()._complete_background(regs, made, order, st)

    def _fill(self, r, pal, defs):
        return super()._fill(r, pal, defs)

    # semantic clean-up of the designer groups BEFORE the layer groups (rims / background / inside-attach) are made
    def _layer_groups(self, regs, rgb, groups):
        if regs:
            if self.figure_first:
                self._claim_figures(regs, groups)
            if self.attach_details:
                self._attach_details(regs, groups)
            if self.free_surfaces:
                self._free_surfaces(regs, groups)
        return self._layer_groups_base(regs, rgb, groups)

    def _layer_groups_base(self, regs, rgb, groups):
        out = super()._layer_groups(regs, rgb, groups) if (self.attach or self.rims or self.bg_layer or self.assemblies) else []
        keep = []
        for g in out:
            k = g.get("kind")
            if (k == "ring" and not self.rims) or (k == "background" and not self.bg_layer) or (k == "assembly" and not self.assemblies):
                continue
            keep.append(g)
        return keep

    @staticmethod
    def _prune(groups):
        groups[:] = [g for g in groups if len(g["members"]) >= (1 if g.get("kind") == "ring" else 2)]

    def _claim_figures(self, regs, groups, fig_min=30, inside=0.6):
        """a figure (statue, person, mascot: a big illustration cluster) is ONE object: a text run lying inside it is
        a chain of its fragments, and members of other objects lying inside it are its parts."""
        K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        figs = [g for g in groups if g.get("kind") == "illustration" and len(g["members"]) >= fig_min]
        for f in figs:
            u = np.any([regs[k]["mask"] for k in f["members"]], 0)
            f["_foot"] = _fill_holes(cv2.morphologyEx(u.astype(np.uint8), cv2.MORPH_CLOSE, K).astype(bool))
        for g in groups:
            if g in figs or g.get("kind") not in ("text", "object", "repeated") or not g["members"]:
                continue
            for f in figs:
                own = {k: (regs[k]["mask"] & f["_foot"]).sum() / max(regs[k]["area"], 1) for k in g["members"]}
                tot = sum(regs[k]["area"] for k in g["members"])
                frac = sum(own[k] * regs[k]["area"] for k in g["members"]) / max(tot, 1)
                if g.get("kind") == "text" and frac >= inside:
                    f["members"] = sorted(set(f["members"]) | set(g["members"])); g["members"] = []
                    break
                mv = [k for k in g["members"] if own[k] >= 0.9 and regs[k]["area"] < 0.5 * f["_foot"].sum()]
                if mv:
                    f["members"] = sorted(set(f["members"]) | set(mv))
                    g["members"] = [k for k in g["members"] if k not in mv]
        for f in figs:
            f.pop("_foot", None)
        self._prune(groups)

    def _attach_details(self, regs, groups, small=0.003):
        """a small shape inside another element (a letter counter, an eye, a window) belongs to that element, not to a
        group of look-alike specks scattered over the picture."""
        H, W = regs[0]["mask"].shape
        foot = {g["id"]: _fill_holes(np.any([regs[k]["mask"] for k in g["members"]], 0)) for g in groups
                if g["members"] and g.get("kind") != "ring"}
        for g in groups:
            if g.get("kind") not in ("object", "repeated"):
                continue
            for k in list(g["members"]):
                if regs[k]["area"] >= small * H * W:
                    continue
                best, bo = None, 0.0
                for h in groups:
                    if h is g or h["id"] not in foot:
                        continue
                    o = (regs[k]["mask"] & foot[h["id"]]).sum() / max(regs[k]["area"], 1)
                    if o > bo:
                        best, bo = h, o
                if best is not None and bo >= 0.8:
                    g["members"].remove(k); best["members"] = sorted(set(best["members"]) | {k})
        self._prune(groups)

    def _free_surfaces(self, regs, groups, big=0.03):
        """a large surface touching the frame (the canvas border or a ring) is the ground other objects sit on: it is
        not part of an object group; it is left free so it becomes the background layer."""
        H, W = regs[0]["mask"].shape
        K = np.ones((5, 5), np.uint8)
        frame = np.zeros((H, W), bool); frame[:2] = frame[-2:] = True; frame[:, :2] = frame[:, -2:] = True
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
