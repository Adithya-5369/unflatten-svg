"""
Progressive designer layering: the picture is BUILT layer by layer, back to front, the way a designer would draw it,
with a render-and-compare check after every layer.

  base        flat, shading-free shapes with their hidden parts re-imagined (FlatSemanticLayering._build:
              amodal completion, occlusion-derived drawing order)
  layers      designer elements, each one <g>: background, rings, figures, text runs, lettering, repeated parts,
              assemblies of one material (a colonnade), with small pieces painted inside an element attached to it
  progressive for every layer, in drawing order: add it -> render -> compare with the target inside the pixels the
              layer owns. If it is still visibly wrong (mean dE > detail_de) the exact designer regions of that area
              (adaptive palette, tol 2.5) are added as a separate "<layer>_detail" sub-group the user can hide.
Two-tone line art goes to LineArtLayering (border / rings / text band / emblem parts), as before.
"""
from __future__ import annotations
from typing import Dict, List
import cv2
import numpy as np
from skimage.color import rgb2lab

from .flat import FlatSemanticLayering, _adjacency
from .designer import palette_labels
from .lineart import _hex, _fill_holes


def _tag_mask(tag: str, W: int, H: int) -> np.ndarray:
    """Pixels a synthesized SVG element really paints (cairo render, fully covered pixels only)."""
    import io
    import cairosvg
    from PIL import Image
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">{tag} fill="#000"/></svg>'
    return np.array(Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode()))).convert("RGBA"))[..., 3] >= 250   # partly covered edge pixels stay the back shape's job


class ProgressiveDesignerLayering(FlatSemanticLayering):
    def __init__(self, namer=None, detail_de=6.0, detail_min=6, **kw):
        super().__init__(namer=namer, **kw)
        self.detail_de, self.detail_min = detail_de, detail_min

    # ------------------------------------------------------------------------------------------ layer groups
    def _layer_groups(self, regs, rgb, groups):
        """designer layers for what the shape rules left over."""
        H, W = rgb.shape[:2]
        n = len(regs)
        taken = {k for g in groups for k in g["members"]}
        free = [k for k in range(n) if k not in taken]
        out = []
        # a) pieces painted inside an element (translucent overlaps, highlights) belong to that element
        for g in groups:
            # the element's visible footprint (holes filled), NOT its re-imagined hidden part
            g["_full"] = np.any([_fill_holes(regs[k]["mask"]) for k in g["members"]], 0)
        for k in (list(free) if getattr(self, "attach", True) else []):
            if regs[k]["area"] > 0.03 * H * W:
                continue
            best, bo = None, 0.0
            for g in groups:
                if g.get("kind") in ("ring",):
                    continue
                o = (regs[k]["mask"] & g["_full"]).sum() / regs[k]["area"]
                if o > bo:
                    best, bo = g, o
            if best is not None and bo >= 0.8:
                best["members"].append(k); free.remove(k)
        for g in groups:
            g.pop("_full", None)
        # b) ring bands made of several arcs (e.g. a two-tone metallic rim)
        cy, cx = (H - 1) / 2, (W - 1) / 2
        Rmax = min(H, W) / 2
        band = {}
        for k in free:
            ys, xs = np.nonzero(regs[k]["mask"])
            r = np.hypot(ys - cy, xs - cx)
            r10, r90 = np.percentile(r, 10), np.percentile(r, 90)
            if r10 > 0.3 * Rmax and r90 - r10 < 0.1 * Rmax:
                band[k] = (r10, r90, np.arctan2(ys - cy, xs - cx))
        used = set()
        nr = 0
        for k in sorted(band, key=lambda k: -regs[k]["area"]):
            if k in used:
                continue
            mem = [j for j in band if j not in used and band[j][0] < band[k][1] and band[k][0] < band[j][1]]
            ang = np.concatenate([band[j][2] for j in mem])
            cover = len(np.unique(((ang + np.pi) / (2 * np.pi) * 72).astype(int))) / 72
            if cover >= 0.75:
                nr += 1; used |= set(mem)
                out.append({"id": f"rim_{nr}", "label": "ring", "members": sorted(mem), "kind": "ring"})
        free = [k for k in free if k not in used]
        # c) the background surfaces (large areas holding everything else)
        bgm = [k for k in free if regs[k]["area"] >= 0.03 * H * W]
        if bgm:
            out.append({"id": "background", "label": "background", "members": bgm, "kind": "background"})
        free = [k for k in free if k not in bgm]
        # d) assemblies: touching parts of one material family (pillars, capitals, a beam -> one colonnade)
        tiny = max(12, int(0.00005 * H * W))
        cand = [k for k in free if regs[k]["area"] >= tiny]
        if len(cand) >= 2:
            lab = {k: rgb2lab(np.median(rgb[regs[k]["mask"]], 0)[None, None] / 255.0)[0, 0] for k in cand}
            R = -np.ones((H, W), np.int64)
            for k in cand:
                R[cv2.dilate(regs[k]["mask"].astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & (R < 0)] = k
            u, cnt, _, _ = _adjacency(R)
            parent = {k: k for k in cand}

            def f(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]; a = parent[a]
                return a
            for (a, b), c in zip(u.tolist(), cnt.tolist()):
                if a >= 0 and b >= 0 and c >= 4 and np.hypot(*(lab[a][1:] - lab[b][1:])) < 14:
                    parent[f(a)] = f(b)
            cl = {}
            for k in cand:
                cl.setdefault(f(k), []).append(k)
            # structure: neighbouring assemblies (within a few px, any tone) form one built object (capitals + beam + shafts)
            Kd = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
            keys = list(cl)
            dm = {q: cv2.dilate(np.any([regs[k]["mask"] for k in cl[q]], 0).astype(np.uint8), Kd).astype(bool) for q in keys}
            P2 = {q: q for q in keys}

            def f2(a):
                while P2[a] != a:
                    P2[a] = P2[P2[a]]; a = P2[a]
                return a
            for i, a in enumerate(keys):
                for b in keys[i + 1:]:
                    if len(cl[a]) + len(cl[b]) >= 2 and (dm[a] & dm[b]).any():
                        P2[f2(a)] = f2(b)
            cl2 = {}
            for q in keys:
                cl2.setdefault(f2(q), []).extend(cl[q])
            cl = cl2
            na = 0
            for mem in sorted(cl.values(), key=len, reverse=True):
                if len(mem) >= 2:
                    na += 1
                    un = np.any([regs[k]["mask"] for k in mem], 0)
                    nm = "assembly"                                # CLIP names are unreliable for part assemblies
                    out.append({"id": f"{nm.replace(' ', '_')}_{na}", "label": nm, "members": sorted(mem), "kind": "assembly"})
        return out

    # ------------------------------------------------------------------------------------------ arrangement
    PRIORITY = {"text": 0, "figure": 1, "ring": 2, "repeated": 3, "illustration": 3, "object": 4, "assembly": 5, "background": 6}

    @staticmethod
    def _arrange_blocks(blocks, gset, ov):
        """blocks: shape-id lists in drawing order. Gather the blocks holding gset into one block without changing
        the render: blocks between them go below or above the group run, as units.
        Returns (new_blocks, None) or (None, blocking block indices)."""
        pos = [i for i, b in enumerate(blocks) if any(k in gset for k in b)]
        lo, hi = pos[0], pos[-1]
        mem = [i for i in range(lo, hi + 1) if i in pos]
        non = [i for i in range(lo, hi + 1) if i not in pos]
        canB = {x: not any(ov(blocks[x], blocks[m]) for m in mem if m < x) for x in non}
        canA = {x: not any(ov(blocks[x], blocks[m]) for m in mem if m > x) for x in non}
        bad = [x for x in non if not (canB[x] or canA[x])]
        if bad:
            return None, bad
        side = {x: "B" if canB[x] else "A" for x in non}
        for _ in range(len(non) + 1):
            ch = False
            for i, x in enumerate(non):
                if side[x] != "A":
                    continue
                for y in non[i + 1:]:
                    if side[y] == "B" and ov(blocks[x], blocks[y]):
                        if canA[y]:
                            side[y] = "A"
                        elif canB[x]:
                            side[x] = "B"
                        else:
                            return None, [y]
                        ch = True
                        break
            if not ch:
                break
        run = [k for i in mem for k in blocks[i]]
        new = blocks[:lo] + [blocks[x] for x in non if side[x] == "B"] + [run] + [blocks[x] for x in non if side[x] == "A"] + blocks[hi + 1:]
        return new, None

    def _arrange(self, regs, groups):
        """render-safe drawing order where every accepted group is ONE contiguous block (never split later)."""
        boxes = {}

        def box(k):
            if k not in boxes:
                ys = np.flatnonzero(regs[k]["full"].any(1)); xs = np.flatnonzero(regs[k]["full"].any(0))
                boxes[k] = (ys[0], xs[0], ys[-1], xs[-1]) if len(ys) else (0, 0, -1, -1)
            return boxes[k]

        def ov(A, B):
            for a in A:
                ba = box(a)
                for b in B:
                    bb = box(b)
                    y0, x0, y1, x1 = max(ba[0], bb[0]), max(ba[1], bb[1]), min(ba[2], bb[2]), min(ba[3], bb[3])
                    if y0 <= y1 and x0 <= x1 and (regs[a]["full"][y0:y1 + 1, x0:x1 + 1] & regs[b]["full"][y0:y1 + 1, x0:x1 + 1]).any():
                        return True
            return False
        blocks = [[k] for k in range(len(regs))]
        owner = {k: g["id"] for g in groups for k in g["members"]}
        made, merged = [], set()
        key = (lambda g: (self.PRIORITY.get(g.get("kind"), 4), -len(g["members"]))) if getattr(self, "kind_priority", True) else (lambda g: -len(g["members"]))
        for g in sorted(groups, key=key):
            if g["id"] in merged:
                continue
            mem = set(g["members"])
            new = None
            for _ in range(10):
                if any(len(b) > 1 and any(k in mem for k in b) for b in blocks):
                    new = None
                    break                                         # a member already sits in a finished group
                new, bad = self._arrange_blocks(blocks, mem, ov)
                if new is not None:
                    break
                big = max(regs[k]["farea"] for k in mem)
                add = set()
                for x in bad:
                    b = blocks[x]
                    if len(b) > 1:
                        continue                                  # a finished group is never split or swallowed
                    k = b[0]
                    o = owner.get(k)
                    if o is None and regs[k]["farea"] <= big:
                        add.add(k)                                # a loose shape painted on the group
                    elif o is not None and o != g["id"] and o not in merged:
                        g2 = next(z for z in groups if z["id"] == o)
                        if g2 not in made and (g2.get("kind") in ("assembly", "object", "background") or len(g2["members"]) <= 2):
                            add |= set(g2["members"]); merged.add(o)
                if not add:
                    break
                mem |= add
            if new is not None:
                g["members"] = sorted(mem)
                for k in mem:
                    owner[k] = g["id"]
                blocks = new
                made.append(g)
            elif g.get("kind") in ("background", "assembly", "figure", "illustration") and len(g["members"]) > 1:
                # cannot be one block: the fewest contiguous chunks (greedy in drawing order)
                pos = {k: i for i, b in enumerate(blocks) for k in b}
                rest = sorted((k for k in g["members"] if not any(len(b) > 1 and k in b for b in blocks)), key=pos.get)
                q = 0
                while rest:
                    chunk = [rest[0]]
                    cur = blocks
                    for k in rest[1:]:
                        trial, _ = self._arrange_blocks(cur, set(chunk) | {k}, ov)
                        if trial is not None:
                            chunk.append(k)
                    trial, _ = self._arrange_blocks(blocks, set(chunk), ov) if len(chunk) > 1 else (blocks, None)
                    if trial is None:
                        chunk = chunk[:1]; trial = blocks
                    q += 1
                    blocks = trial
                    made.append({"id": f'{g["id"]}_{q}' if q > 1 or len(chunk) < len(g["members"]) else g["id"], "label": g["label"], "members": chunk, "kind": g["kind"]})
                    for k in chunk:
                        owner[k] = made[-1]["id"]
                    rest = [k for k in rest if k not in chunk]
                merged.add(g["id"])
        order = [k for b in blocks for k in b]
        # loose runs touching a neighbouring layer join it (adjacent in drawing order -> render-safe)
        gid = {k: g for g in made for k in g["members"]}
        K = np.ones((5, 5), np.uint8)
        runs, i = [], 0
        while i < len(order):
            j = i
            while j < len(order) and gid.get(order[j]) is gid.get(order[i]):
                j += 1
            runs.append(order[i:j])
            i = j
        for r_i, run in enumerate(runs if getattr(self, "loose_join", True) else []):
            if run[0] in gid:
                continue
            um = cv2.dilate(np.any([regs[k]["mask"] for k in run], 0).astype(np.uint8), K).astype(bool)
            best, bt = None, 0
            for nb in (r_i - 1, r_i + 1):
                if 0 <= nb < len(runs) and runs[nb][0] in gid:
                    g = gid[runs[nb][0]]
                    if g.get("kind") in ("text", "ring"):
                        continue
                    t = int((um & np.any([regs[k]["mask"] for k in runs[nb]], 0)).sum())
                    if t > bt:
                        best, bt = g, t
            if best is not None and bt >= 10:
                best["members"] = sorted(set(best["members"]) | set(run))
                for k in run:
                    gid[k] = best
        return order, made, [g["id"] for g in groups if g not in made and g["id"] not in merged]


    def _complete_background(self, regs, made, order, st):
        """the background layer is one whole surface: fit an ellipse (or the box) to its outline and let its largest
        piece continue under everything drawn after it (only pixels owned by later shapes -> render unchanged)."""
        H, W = regs[0]["mask"].shape
        pos = {k: i for i, k in enumerate(order)}
        vis = -np.ones((H, W), np.int64)
        for i, r in enumerate(regs):
            vis[r["mask"]] = i
        for g in made:
            if g.get("kind") != "background":
                continue
            U = np.any([regs[k]["full"] for k in g["members"]], 0)
            Uf = _fill_holes(U)
            cnts, _ = cv2.findContours(Uf.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not cnts:
                continue
            pts = np.concatenate([c.reshape(-1, 2) for c in cnts])
            e, inl = self._ellipse_ransac(pts)
            if e is not None and inl.mean() > 0.5:
                P = self._ell_mask(e, (H, W)); kind = "ellipse"
            else:
                P = np.zeros((H, W), np.uint8); cv2.fillPoly(P, [cv2.convexHull(pts)], 1); P = P.astype(bool); kind = "convex"
            base = max(g["members"], key=lambda k: regs[k]["area"])
            first = min(pos[k] for k in g["members"])
            add = P & ~regs[base]["full"]
            own = vis[add]
            ok_owner = np.array([o >= 0 and pos[o] > pos[base] for o in range(-1, len(regs))], bool)
            # a shape seen through a hole of the surface that continues outside the surface is behind it (a window,
            # not an inlay): the surface does not continue under it
            for o in np.unique(vis[add & Uf & ~U]):
                if o >= 0 and ok_owner[o + 1] and (regs[o]["mask"] & ~Uf).sum() > 0.02 * regs[o]["area"]:
                    ok_owner[o + 1] = False
            # owners index shifted by one (vis = -1 -> index 0)
            keep = ok_owner[own + 1]
            add_ok = np.zeros((H, W), bool); add_ok[add] = keep
            if add_ok.sum() > 0.02 * regs[base]["area"]:
                # the base piece must be the group's first-drawn shape so it is under its siblings
                regs[base]["full"] = regs[base]["full"] | add_ok
                regs[base]["farea"] = int(regs[base]["full"].sum())
                regs[base]["completed"] = f"background_{kind}"
                st["completed"] = st.get("completed", 0) + 1
                st["kinds"][f"background_{kind}"] = st["kinds"].get(f"background_{kind}", 0) + 1


    def _simplify_layer(self, regs, members, rgb, pal):
        """cluster touching members of similar colour (dE < simplify_de); each cluster of 2+ becomes one shape drawn at
        its first member's place. Returns (new member list with -i-1 for new shape i, new shapes) or (members, [])."""
        H, W = rgb.shape[:2]
        lab = {k: rgb2lab(np.asarray(regs[k].get("solid", np.median(rgb[regs[k]["mask"]], 0)))[None, None] / 255.0)[0, 0] for k in members}
        K = np.ones((3, 3), np.uint8)
        dil = {k: cv2.dilate(regs[k]["mask"].astype(np.uint8), K).astype(bool) for k in members}
        parent = {k: k for k in members}

        def f(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]; a = parent[a]
            return a
        for i, a in enumerate(members):
            if "opacity" in regs[a]:
                continue
            for b in members[i + 1:]:
                if "opacity" in regs[b] or np.linalg.norm(lab[a] - lab[b]) >= self.simplify_de:
                    continue
                if (dil[a] & regs[b]["mask"]).any():
                    parent[f(a)] = f(b)
        cl = {}
        for k in members:
            cl.setdefault(f(k), []).append(k)
        if all(len(v) == 1 for v in cl.values()):
            return members, []
        new, out, seen = [], [], set()
        for k in members:
            r = f(k)
            if len(cl[r]) == 1:
                out.append(k); continue
            if r in seen:
                continue
            seen.add(r)
            mem = cl[r]
            m = np.any([regs[q]["mask"] for q in mem], 0)
            nr = {"color": regs[mem[0]]["color"], "mask": m, "full": np.any([regs[q]["full"] for q in mem], 0),
                  "draw": np.any([regs[q]["draw"] for q in mem], 0), "area": int(m.sum())}
            nr["farea"] = int(nr["full"].sum())
            ys, xs = np.nonzero(nr["full"]); nr["box"] = (int(xs.min()), int(ys.min()), int(np.ptp(xs) + 1), int(np.ptp(ys) + 1))
            done = [regs[q].get("completed") for q in mem if regs[q].get("completed")]
            if done:
                nr["completed"] = done[0]
            rf, rg, prm = self._profile_grad(rgb, m)
            if self.gradients and prm is not None and rf - rg > 3 and rg < 0.7 * rf:
                nr["mgrad"] = prm
            else:
                nr["solid"] = np.median(rgb[m], 0)
            new.append(nr); out.append(-len(new))
        return out, new

    # ------------------------------------------------------------------------------------------ pipeline
    def generate(self, rgb: np.ndarray) -> Dict:
        from .lineart import detect_lineart, LineArtLayering
        from .progressive import smooth_path_d
        from .pipeline import render_svg
        import time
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
        sent = [0.0]

        def say(text, svg=None, force=False):
            if progress is None:
                return
            now = time.time()
            if svg is not None and not force and now - sent[0] < 4.0:   # a partial picture at most every 4 s
                svg = None
            if svg is not None:
                sent[0] = now
            try:
                progress(text, svg)
            except Exception:
                pass
        H, W = rgb.shape[:2]
        say("Reading colours")
        regs, pal, bg, st_amodal = self._build(rgb)
        say(f"Found {len(regs)} colour regions, grouping them into objects")
        if not regs:                                             # nothing but the canvas colour
            svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
                   f'<rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(pal[bg])}"/></svg>')
            return {"svg": svg, "elements": [], "segments": [], "trace": [{"t": 0, "svg": svg}],
                    "stats": {"mode": "progressive_designer", "n_shapes": 0, "n_layers": 0, "steps": []}}
        groups = self._group(regs, rgb, (H, W))
        groups += self._layer_groups(regs, rgb, groups)
        self._after_grouping(regs, groups)
        order, made, dropped = self._arrange(regs, groups)
        self._complete_background(regs, made, order, st_amodal)
        if not getattr(self, "bg_group", True):                  # the background surfaces stay whole, but ungrouped
            made = [g for g in made if g.get("kind") != "background"]
        later = np.zeros((H, W), bool)                           # seam-free for the final order
        K3 = np.ones((3, 3), np.uint8)
        for k in reversed(order):
            r = regs[k]
            r["draw"] = r["full"] | (cv2.dilate(r["full"].astype(np.uint8), K3).astype(bool) & later)
            later |= r["mask"]
        gid = {k: g for g in made for k in g["members"]}
        # layers = contiguous runs in drawing order (a group, or a run of loose shapes)
        items: List[Dict] = []
        for k in order:
            g = gid.get(k)
            if items and ((g is not None and items[-1]["group"] is g) or (g is None and items[-1]["group"] is None)):
                items[-1]["members"].append(k)
            else:
                items.append({"group": g, "members": [k]})
        nm = 0
        for it in items:
            if it["group"] is None:
                nm += 1; it["id"], it["label"] = f"details_{nm}", "details"
            else:
                it["id"], it["label"] = it["group"]["id"], it["group"]["label"]
        # exact palette for the render-feedback detail pass
        exact, _ = palette_labels(rgb, tol=2.5, kmax=24, min_piece=self.detail_min, tail=getattr(self, "palette_tail", None))
        tlab = rgb2lab(rgb)
        defs: List[str] = []
        head = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">'
        bgxml = f'  <g id="canvas" data-role="stage"><rect x="0" y="0" width="{W}" height="{H}" fill="{_hex(pal[bg])}"/></g>'
        done: List[str] = []
        trace, els, log = [], [], []

        def svg_now(extra=()):
            dd = ["  <defs>" + "".join(defs) + "</defs>"] if defs else []
            return "\n".join([head, *dd, bgxml, *done, *extra, "</svg>"])

        # occlusion-aware designer shape synthesis: the simplest geometry that covers the shape's visible pixels and
        # leaves earlier shapes / canvas alone (pixels painted over by later shapes are free) -- no boundary tracing
        n_synth = {}
        if getattr(self, "shape_synth", False):
            from .shape_synth import synth_shape
            pos = {k: i for i, k in enumerate(order)}
            owner = np.full((H, W), -1, np.int32)
            transl = np.zeros((H, W), bool)
            for k in order:
                owner[regs[k]["mask"]] = pos[k]
                if "opacity" in regs[k]:
                    transl |= regs[k]["mask"]
            # front-to-back, so every shape knows the ACTUAL geometry of the shapes in front of it: a visible pixel of a
            # front shape that its fitted geometry leaves uncovered (allowed band miss) must be covered by the nearest
            # shape behind it, otherwise a far-back colour shows through as a sliver.
            cover = np.zeros((H, W), bool)

            def drawn(m):                              # what the smoothed traced outline really paints
                d = smooth_path_d(m)
                return _tag_mask(f'<path d="{d}"', W, H) if d else np.zeros((H, W), bool)

            k3 = np.ones((5, 5), np.uint8)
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
                later_t = transl & (owner > pos[k])
                unc = (owner > pos[k]) & ~transl & ~cover
                raw_unc = unc.copy()
                n_u, lab_u, st_u, _ = cv2.connectedComponentsWithStats(unc.astype(np.uint8), connectivity=8)
                unc = np.isin(lab_u, np.flatnonzero(st_u[:, 4] >= 6)[1:] if n_u > 1 else [])   # gaps, not stray specks
                near = cv2.dilate((r["full"] | r["mask"]).astype(np.uint8), k3).astype(bool)
                must = r["mask"] | (later_t & r["full"]) | (unc & near)
                # free = only what the front shapes REALLY cover; their uncovered pixels away from this shape are not ours
                forbid = ((owner < pos[k]) | (later_t & ~r["full"]) | (raw_unc & ~near)) & ~must
                if not getattr(self, "synth_free", True):          # ablation: no FREE pixels beyond the amodal estimate
                    forbid |= (owner > pos[k]) & ~(r["full"] | must)
                try:
                    res = None if late() else synth_shape(must, forbid, r["full"] | must, hard=unc & near)
                except Exception:
                    res = None
                if res:
                    r["synth"] = res
                    n_synth[res["kind"]] = n_synth.get(res["kind"], 0) + 1
                    cover |= _tag_mask(res["tag"], W, H)
                    if "residual" in res:
                        cover |= drawn(res["residual"])
                else:                                      # traced outline: let it absorb the gaps left in front of it too
                    g_n, g_lab, g_st, _ = cv2.connectedComponentsWithStats((unc & near).astype(np.uint8), connectivity=8)
                    big = np.isin(g_lab, np.flatnonzero(g_st[:, 4] >= 30)[1:] if g_n > 1 else [])   # only real holes: keeps outlines simple
                    gap = cv2.dilate(big.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool) & ~forbid
                    r["draw"] = r["draw"] | gap
                    cover |= drawn(r["draw"])

        _exact = {}

        def outline(mask, sid, am, fill, tension=None, vis=None):
            """a shape drawn with exactly its own outline: the simplest geometry that matches it, else the traced path"""
            if late():
                d = smooth_path_d(mask) if tension is None else smooth_path_d(mask, tension=tension)
                return [f'<path id="{sid}"{am} d="{d}" fill="{fill}"/>'] if d else []
            if getattr(self, "shape_synth", False) and getattr(self, "exact_fit", True):
                key = (mask.shape, np.packbits(mask).tobytes())
                if key not in _exact:
                    try:
                        from .shape_synth import fit_exact
                        _exact[key] = fit_exact(mask, rgb=rgb, vis=mask if vis is None else vis)
                    except Exception:
                        _exact[key] = None
                fx = _exact[key]
                if fx and "residual" not in fx:
                    return [f'{fx["tag"]} id="{sid}"{am} data-shape="{fx["kind"]}" fill="{fill}"/>']
            d = None
            if getattr(self, "clean_outline", True):         # exact lines + fitted curves, edges read from the input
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
            out = []
            for k in members:
                if not tight and "synth" in regs[k]:
                    sy = regs[k]["synth"]
                    am = f' data-amodal="{regs[k]["completed"]}"' if regs[k].get("completed") else ""
                    out.append(f'{sy["tag"]} id="shape_{k}"{am} data-shape="{sy["kind"]}" fill="{self._fill(regs[k], pal, defs)}"/>')
                    if "residual" in sy:                   # small visible patches the primitive does not reach
                        dr = smooth_path_d(sy["residual"])
                        if dr:
                            out.append(f'<path id="shape_{k}_patch" data-shape="patch" d="{dr}" fill="{self._fill(regs[k], pal, defs)}"/>')
                    continue
                am = f' data-amodal="{regs[k]["completed"]}"' if regs[k].get("completed") else ""
                out += outline(regs[k]["draw"], f"shape_{k}", am, self._fill(regs[k], pal, defs), 0.0 if tight else None, vis=regs[k]["mask"])
            return out

        def make_paths_safe(members):
            """visible-only fallback: no completed hidden parts, no see-through opacity (exact visible colours)"""
            out = []
            for k in members:
                r = regs[k]
                vis = r["draw"] & cv2.dilate(r["mask"].astype(np.uint8), K3).astype(bool)   # keep the seam under later shapes
                if "opacity" in r:
                    for c in np.unique(exact[r["mask"]]):
                        n_, cc = cv2.connectedComponents((vis & (exact == c)).astype(np.uint8), connectivity=8)
                        for q in range(1, n_):
                            m = cc == q
                            if m.sum() >= 3:
                                out += outline(m, f"shape_{k}_{c}_{q}", "", _hex(np.median(rgb[m & r["mask"]] if (m & r["mask"]).any() else rgb[m], 0)), 0.0)
                else:
                    out += outline(vis, f"shape_{k}", "", self._fill(r, pal, defs), 0.0)
            return out

        def err_of(lines):
            return np.linalg.norm(rgb2lab(render_svg(svg_now(lines), W)) - tlab, axis=2)

        finished = np.zeros((H, W), bool)                         # pixels owned by layers already built
        e_prev = None                                             # error map of the canvas so far (guard)
        n_guard = 0
        n_simpl = 0
        for t, it in enumerate(items):
            paths = make_paths(it["members"])
            loose = it["group"] is None
            # render-aware simplification: similar-colour neighbours inside the layer (shading / ramp bands) become
            # one shape when the render of the layer stays within the budget
            if getattr(self, "simplify", False) and len(it["members"]) >= 2 and not loose and not late() \
                    and (it["group"].get("kind") not in ("text", "ring")):
                trial_mem, new_regs = self._simplify_layer(regs, it["members"], rgb, pal)
                if new_regs:
                    own0 = np.any([regs[k]["mask"] for k in it["members"]], 0)
                    hdr = [f'  <g id="{it["id"]}" data-role="object" data-object="{it["label"]}">']
                    e_ex = np.linalg.norm(rgb2lab(render_svg(svg_now(hdr + ["    " + p for p in paths] + ["  </g>"]), W)) - tlab, axis=2)[own0].mean()
                    base = len(regs)
                    regs.extend(new_regs)
                    tm = [m if m >= 0 else base + (-m - 1) for m in trial_mem]
                    nd = len(defs)
                    tp = make_paths(tm)
                    e_si = np.linalg.norm(rgb2lab(render_svg(svg_now(hdr + ["    " + p for p in tp] + ["  </g>"]), W)) - tlab, axis=2)[own0].mean()
                    if e_si <= e_ex + self.simplify_budget:
                        n_simpl += len(it["members"]) - len(tm)
                        it["members"], paths = tm, tp
                    else:
                        del defs[nd:]
                        del regs[base:]
            open_ = f'  <g id="{it["id"]}" data-role="object" data-object="{it["label"]}">'
            # error-propagation guard (checked on the RENDER, so curve-fit overshoot counts too):
            #  (1) the layer must not damage pixels that earlier layers already finished
            #  (2) a layer with completed hidden parts / see-through opacity must not be worse in its own pixels
            #      than its visible-only version.  On failure the layer falls back to visible-only, tight outlines.
            guarded, gcheck = None, None
            if getattr(self, "guard", False) and not late():
                gde = getattr(self, "guard_de", 2.0)
                own_g = np.any([regs[k]["mask"] for k in it["members"]], 0)
                risky = any(regs[k].get("completed") or "opacity" in regs[k] for k in it["members"])
                if e_prev is None:
                    e_prev = err_of([])
                outside = finished & ~own_g
                e_r = err_of([open_, *("    " + p for p in paths), "  </g>"])
                n_bad = int((outside & (e_r - e_prev > 10)).sum())
                need = n_bad >= max(20, int(0.0005 * H * W))
                if need or risky:
                    safe = make_paths_safe(it["members"])
                    e_s = err_of([open_, *("    " + p for p in safe), "  </g>"])
                    n_bad_s = int((outside & (e_s - e_prev > 10)).sum())
                    own_rise = float(e_r[own_g].mean() - e_s[own_g].mean()) if (risky and own_g.any()) else 0.0
                    gcheck = {"damaged_px": n_bad, "damaged_px_safe": n_bad_s, "own_rise": round(own_rise, 2)}
                    if own_rise > gde:                                # wrong hidden part / see-through: visible-only
                        paths, n_guard = safe, n_guard + 1
                        guarded = {**gcheck, "fix": "visible_only"}
                    elif need and n_bad_s <= 0.5 * n_bad:             # overdraw: first refit tightly, keeping hidden parts
                        tight = make_paths(it["members"], tight=True)
                        e_t = err_of([open_, *("    " + p for p in tight), "  </g>"])
                        n_bad_t = int((outside & (e_t - e_prev > 10)).sum())
                        if n_bad_t <= 0.5 * n_bad:
                            paths, guarded = tight, {**gcheck, "damaged_px_tight": n_bad_t, "fix": "tight_outline"}
                        else:
                            paths, guarded = safe, {**gcheck, "damaged_px_tight": n_bad_t, "fix": "visible_only"}
                        n_guard += 1
            block = [open_, *("    " + p for p in paths)]
            # render feedback inside the pixels this layer owns in the final picture
            own = np.any([regs[k]["mask"] for k in it["members"]], 0)
            if late():
                err, e0 = None, 0.0
            else:
                ren = render_svg(svg_now(block + ["  </g>"]), W)
                err = np.linalg.norm(rgb2lab(ren) - tlab, axis=2)
                e0 = float(err[own].mean()) if own.any() else 0.0
            n_det, e1 = 0, e0
            kind = it["group"].get("kind") if it["group"] is not None else "details"
            if err is not None and own.sum() >= 50 and e0 > self.detail_de and kind not in ("text", "ring"):
                det = []
                bad = own & (err > self.detail_de)
                for c in np.unique(exact[bad]):
                    k_, cc = cv2.connectedComponents(((exact == c) & own).astype(np.uint8), connectivity=8)
                    for q in range(1, k_):
                        m = cc == q
                        if m.sum() < self.detail_min or err[m].mean() <= self.detail_de:
                            continue
                        d = smooth_path_d(m)
                        if d:
                            det.append(f'<path d="{d}" fill="{_hex(np.median(rgb[m], 0))}"/>')
                if det:
                    trial = block + [f'    <g id="{it["id"]}_detail" data-role="detail">', *("      " + p for p in det), "    </g>"]
                    ren = render_svg(svg_now(trial + ["  </g>"]), W)
                    e1t = float(np.linalg.norm(rgb2lab(ren) - tlab, axis=2)[own].mean())
                    if e1t < e0 - max(1.0, getattr(self, "detail_gain", 0.0) * len(det)):   # keep the detail only where it clearly helps
                        block, n_det, e1 = trial, len(det), e1t
            block.append("  </g>")
            if loose and len(block) == len(paths) + 2:            # loose shapes stay ungrouped (no detail added)
                block = ["  " + p for p in paths]
            done.extend(block)
            finished |= own
            if getattr(self, "guard", False) and not late():
                e_prev = err_of([])
            trace.append({"t": t + 1, "svg": svg_now(), "layer": it["id"]})
            say(f"Built layer {t + 1} of {len(items)}", svg=trace[-1]["svg"])
            log.append({"step": t + 1, "layer": it["id"], "shapes": len(it["members"]), "dE_before": round(e0, 2),
                        "detail_shapes": n_det, "dE_after": round(e1, 2),
                        "amodal": sorted({regs[k]["completed"] for k in it["members"] if regs[k].get("completed")}) if (guarded or {}).get("fix") != "visible_only" else [],
                        "guard": guarded, "guard_check": gcheck})
            body = "".join(p.strip() for p in block[1:-1])
            els.append({"svg": body, "kind": it["label"], "name": it["id"], "source": "layered", "mask": own, "vis": own,
                        "completed": (guarded or {}).get("fix") != "visible_only" and any(regs[k].get("completed") for k in it["members"]), "fill": "#000",
                        "background": False, "group": None})
        svg = svg_now()
        stats = {"mode": "progressive_designer", "n_shapes": len(regs), "n_layers": len(items),
                 "n_groups": len(made), "dropped_groups": dropped, "amodal": st_amodal,
                 "detail_shapes": int(sum(l["detail_shapes"] for l in log)), "simplified_away": n_simpl, "guarded_layers": n_guard, "synth": n_synth, "steps": log,
                 "groups": {g["id"]: {"label": g["label"], "shapes": len(g["members"])} for g in made}}
        return {"svg": svg, "elements": els, "segments": [], "stats": stats, "trace": trace}
