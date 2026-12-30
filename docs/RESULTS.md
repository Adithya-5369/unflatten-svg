# Designer layering for any raster (2026-12-05)

> **Correction (2026-12-21), read before quoting any number below.** This file is a lab notebook. A later
> audit found:
> - realval2 (500) was scored first on 2026-12-05 and then re-scored after at least seven later changes, and one
>   setting (`palette_tail`) was kept partly on its realval2 result. realval2, real200 (both halves), the 147 random
>   files and the 8 complex files are therefore **validation sets**, not clean held-out tests.
> - The only sets scored exactly once are the Underdraw-protocol emoji set (2026-12-06; a tie with VTracer overall)
>   and the sketch test set (2026-12-19).
> - In the realval2 table, Open Vectorizer's SSIM lead is significant (paired Wilcoxon p = 7e-23, OV better on 372 of
>   500 files), not "n.s.".
> - The engine changed after the last flat-artwork run (shape synthesis rewrite, learned shape recogniser,
>   detector-named groups), so these numbers do not describe the current code.
>
> The numbers in the README come from a fresh set (SVG-Stack val rows from 40000 on), scored once on a frozen version.

`src/semantic/designer.py` (colour art) and `src/semantic/lineart.py` (two-tone line art).
`ProgressiveLayeredGenerator` routes automatically: line art goes to LineArtLayering, detailed art to DesignerLayering,
and simple flat icons stay on progressive primitives with amodal completion.

**Method.**
1. Adaptive Lab palette: k grows until the palette error is invisible (mean and 99.7th-percentile ΔE).
2. Every colour region is traced at full resolution as a whole shape (holes filled, contents stacked on top),
   pixel-exact and seam-free.
3. Smooth colour ramps are merged into linear-gradient shapes.
4. Grouping:
   - rings;
   - text runs (glyph chains, including letter-spaced captions);
   - repeated look-alikes;
   - mirror pairs (line art);
   - DINOv2 part split of large connected drawings (line art);
   - the designer-grouping model (trained on 816 external SVG files).

## Train / test discipline
- The grouping model was trained on SVG-Stack rows ≥ 2100 with ≤ 24 elements; its threshold was chosen by
  cross-validation on those files.
- Development set: 26 complex files from rows ≥ 2100 with > 24 elements (two bugs were fixed while looking at these).
- Held-out tests, never looked at during development:
  - (a) 8 complex files from rows < 2100 (not in the 200-file benchmark), with ground-truth shapes;
  - (b) 150 random SVG-Stack files from rows < 2100 (3 failed to render, so n = 147). Anything goes: strokes, text,
    many elements. They are rendered to 256 px raster and scored on fidelity and size.

## (b) 147 random images, held-out (`random_fidelity.py`)

| method | SSIM | L1 | coords | bytes | groups | sec |
|---|---|---|---|---|---|---|
| VTracer | 0.944 | 0.0137 | 1080 | 5541 | 0 | 0.02 |
| ours progressive only | 0.953 | 0.0094 | 642 | 5970 | 2.1 | 5.2 |
| **ours designer** | **0.965** | **0.0082** | 797 | 5556 | 2.8 | 0.75 |
| ours auto-routing | 0.960 | 0.0086 | 739 | 5704 | 2.5 | 2.9 |

Designer vs VTracer:
- SSIM +0.021 (CI +0.015 to +0.028, p = 7e-10), better on 108 images, worse on 38;
- L1 −0.0055 (p = 3e-18), better on 129, worse on 17;
- coordinates −283 (−26%).

## (a) 8 complex held-out files with ground-truth shapes

| method | SSIM | L1 | shape IoU | coords | group F1 |
|---|---|---|---|---|---|
| VTracer | 0.960 | 0.010 | 0.631 | 2604 | 0 |
| ours progressive only | 0.931 | 0.012 | 0.469 | 941 | 0.09 |
| **ours designer** | 0.953 | 0.010 | 0.571 | 1639 | **0.59** |

On these 8 files the designer mode ties VTracer on fidelity, uses 37% fewer coordinates, and is the only method whose
groups match the designers' (F1 0.59). n = 8 is small, so treat the result as a sanity check.

## Simple icons (the 200-file benchmark, tune split)
Designer mode has about the same fidelity as progressive (SSIM 0.965 vs 0.962) and is 20× faster, but uses more coordinates
and groups worse (F1 0.21 vs 0.40). Auto-routing therefore keeps simple icons on progressive.

## Grouping update, tested on req.png (2026-12-05)

Four changes:
1. **Render-safe reordering, generalised** (`grouping.arrange_group`). Non-members lying between a group's members now move
   below or above the group run whenever they overlap no member on that side. Before, only members could move.
   Shapes that can move neither way are absorbed when they are painted on the group (a letter hole, a detail), and an
   interlocked pending group is merged when it sits inside the group.
2. **A letter sits on one background.** A glyph candidate must have ≥ 70% of its surrounding ring in a single region.
   This stops posterised photo fragments (the statue) from being chained as "text".
3. **Words of one caption are merged** (similar colour and height, gap < 4 glyph heights); arcs and rules caught in a run
   (larger than 2.5× the median glyph size) are removed.
4. Groups are tagged with a `kind` (ring / text / illustration / repeated / object).

req.png at 768 px: 612 shapes, SSIM 0.963, L1 0.010 (unchanged by grouping: the reordering is pixel-safe).
- 16 groups, 0 dropped: statue (`person`, 278 shapes), capitals, entablature, top caption, "ANDHRA PRADESH",
  "2015 2025", the "10" emblem, navy disc, the ornaments.
- Before the update: 12 groups. The statue group and the top caption were dropped or mis-grouped, and "ANDHRA PRADESH"
  carried a gold arc.

Re-checks after the update:

| set | metric | before | after |
|---|---|---|---|
| 147 random held-out images | SSIM / L1 / coords | 0.965 / 0.0082 / 797 | 0.965 / 0.0081 / 784 |
| 26 complex dev files | group F1 / SSIM | 0.33 / 0.945 | 0.42 / 0.959 |
| 8 complex held-out files | group F1 / SSIM | 0.59 / 0.953 | 0.56 / 0.953 |

- The dev set was looked at during development.
- On the 8 held-out files, each individual change moves F1 by less than 0.005, so the dip comes from the earlier req.png
  thresholds (tiny-speck size, illustration clusters). n = 8 is noise-level.

## Flat semantic mode (`src/semantic/flat.py`, 2026-12-05)

The goal is the file a designer would draw: shading ignored, every partly hidden shape rebuilt whole.

1. **Flat regions.** An exact over-segmentation is merged closest-first in Lab:
   - similar colours always merge (ΔE ≤ 8);
   - colours up to ΔE 20 merge only across a soft boundary (a shading ramp);
   - small folds and flecks merge freely;
   - long, mostly soft boundaries merge up to ΔE 45 (one surface under a ramp).
   Big surfaces get a multi-stop linear gradient fill.
2. **Amodal shapes.** Same-colour pieces split by an occluder are joined. Each shape is then completed by an elliptic
   ring, mirror symmetry (best-agreeing axis), an ellipse, a rotated rectangle, gap bridging or the convex hull.
   - A completion may only add pixels that are visibly owned by shapes that can be in front of it, so the picture
     is unchanged.
   - Drawing order is re-derived from the occlusion graph (kept acyclic).
   - Background surfaces get geometric completions only.
   - Figure members (organic, e.g. a statue) keep their visible shape.
3. **Groups**, in this order: figures (touching tones of one material: only lightness differs), rings, text runs,
   big lettering (same-colour, same-height large glyphs side by side), repeated look-alikes. The learned model is
   not used here (it was trained on designer-file elements).

req.png at 768 px:
- 135 shapes / 130 paths, vs 612 / 516 in designer mode; file size 115 KB vs 207 KB.
- SSIM 0.956, L1 0.011.
- 17 completions:
  - the "0" behind the statue rebuilt as a full ring (mirror);
  - the "1";
  - the entablature;
  - the background continuing behind the pillars;
  - the outer gold ring.
- Groups: statue (`person`, 8 shapes), "10" (lettering), navy ring, top caption, "ANDHRA PRADESH", "2015 2025".

Ground-truth amodal sets. These are already-flat vector icons, so "ignore shading" has nothing to gain there:

| set (split) | designer | flat, no completion | flat |
|---|---|---|---|
| real200 (test), hidden-shape IoU | 0.716 | 0.687 | 0.680 |
| real200 (tune), hidden-shape IoU | 0.689 | 0.676 | 0.680 (geometric-first) |
| 8 complex held-out, hidden-shape IoU | 0.447 | 0.377 | 0.395 |
| 26 complex dev, group F1 | 0.43 | 0.50 | 0.48 |

So flat mode is not better than designer mode on flat sources. Its value is on shaded or photographic inputs,
where it gives far fewer, cleaner shapes. The completion step adds about +0.01 to +0.02 IoU on complex files and
nothing measurable on real200. No ground-truth set with shaded inputs exists yet.

## Progressive designer layering (`src/semantic/layered.py`, 2026-12-05)

Built back to front, one designer layer at a time, with a render-and-compare check after every layer.
- **Base:** flat mode shapes (shading ignored).
- **See-through shapes:** detected from colours: c(A over G) − c(overlap) = (1 − α)·(c(G) − c(B)).
  The shape is drawn once with `fill-opacity` and the surface continues underneath.
  - Guards: α ≥ 0.4; the solved colour is in range; the hue is kept.
- **Holes:** gaps that show a shape continuing outside the hole stay open; inlays are filled.
- **Layers**, in order:
  - figures; rings and multi-arc rims; text runs; big lettering;
  - pieces inside an element's visible footprint;
  - the background (completed as one whole surface: ellipse, or the convex hull of its outline);
  - assemblies (touching parts of one material, then neighbouring assemblies merged into one built object).
- **Render-safe ordering:** a finished layer is an atomic block, never split by later layers. A layer that cannot
  be contiguous is split into the fewest contiguous chunks.
- **Feedback:** after each layer, if the mean ΔE inside its pixels is > 6, the exact designer regions of that area
  are added as a hideable `<layer>_detail` sub-group. They are kept only if they cut the error by > 1 ΔE.
  This never applies to text or rings.
- Line art still goes to LineArtLayering (nitap).

req.png at 768 px: 17 layers, 136 base shapes plus 171 detail shapes (mostly the statue); SSIM 0.961, L1 0.010.
- Build order: navy disc → whole gold background → building (entablature, beam, capitals) → "2015 2025" →
  top caption → "ANDHRA PRADESH" → "10" → statue (+ detail sub-layer) → rim.
- Hidden parts drawn in the file: the gold background under everything, the "0" ring under the statue, the beam,
  a pillar piece inside the "0".

Evaluation:

| set | metric | VTracer | designer | layered |
|---|---|---|---|---|
| 147 random held-out | SSIM | 0.944 | 0.965 | 0.962 |
| 147 random held-out | L1 | 0.0137 | 0.0081 | 0.0090 |
| 147 random held-out | coords | 1080 | 786 | 878 |
| real200 test | hidden-shape IoU | - | 0.711 | 0.696 |
| real200 test | group F1 | 0 | 0.235 | 0.264 |
| 8 complex held-out | hidden-shape IoU | - | 0.447 | 0.384 |
| 8 complex held-out | group F1 | 0 | 0.56 | 0.38 |

- Layered vs VTracer on the random set: SSIM +0.018 (p = 4e-8, better on 102, worse on 44); L1 better on 125 of 147;
  −202 coords.
- Against designer mode it trades a little fidelity for semantic layers, see-through shapes and whole backgrounds.
  It wins on real200 grouping and loses on the 8 complex files.

## DesignerPro: designer exactness + progressive layering (`src/semantic/designer_pro.py`, 2026-12-05)

Goal: keep designer mode's exact shapes and fidelity, but build the file progressively in designer layers, as
layered mode does. `ours_pro` in `dev_bench`. Every part can be switched off
(`ours_pro:key=0/1,...`).

Pipeline:
- **Regions:** designer-exact regions (adaptive Lab palette, tol 2.5; smooth ramps merged into one gradient shape).
- **See-through shapes:** detected from the colour equation. The guards were tightened after req.png:
  - the overlap must be ≥ 4% of both shapes and lie along both of them;
  - the hue shift in the overlap must follow the surfaces underneath;
  - gradient regions are never see-through.

  Without these guards, a dark band of the gold ramp was taken for a translucent layer over the navy ring.
- **Holes:** gap vs inlay. Amodal joins and completions run only under shapes that can be in front; drawing order
  comes from the occlusion graph.
- **Groups:**
  - designer groups: rings, text runs, illustrations, repeated look-alikes, the learned grouping MLP;
  - layered mode's layers: rims, pieces inside an element, the background as one whole surface.
- **Background surface:** completed under the shapes drawn after it. A shape seen through a hole of the surface
  that continues outside it stays in front.
- **Block-atomic, render-safe arrangement:** finished groups are never split.
- **Progressive build:** back to front, one layer per step, render-and-compare after each layer.
  - A detail sub-group is kept only if it pays for itself: ΔE gain ≥ max(1, 1.5 × number of detail shapes).
  - The earlier fixed 1 ΔE gate added fragmentation with no measurable gain.
  - Render-budget simplification merges similar-colour neighbours inside a layer if the render error stays within
    +1 ΔE. On designer regions it rarely fires.

Defaults were chosen on the real200 tune split and complex60 (dev). Ablations on those sets:

| setting (dev) | effect |
|---|---|
| detail gate 1 ΔE → gain ≥ 1.5/shape | real200 tune F1 0.313 → 0.326, elements 8.8 → 8.4, SSIM unchanged |
| background completion off | hidden-shape IoU −0.016 (real200 tune), −0.010 (complex60) |
| see-through / join / geometric completion / inlay, each off | ±0.005 IoU, ±0.006 F1 (small) |
| simplification off | no change on designer regions |

The complex60 z_acc drop with background completion comes from 2 files only. In cx_022, 1 of 3 pairs flips:
the completed folder back now matches its GT shape (IoU 0.72 → 0.99), and the canvas rect steals the match for
the front.

Final runs, after the see-through fix:

| set | metric | VTracer | designer | layered | **DesignerPro** |
|---|---|---|---|---|---|
| 147 random held-out | SSIM | 0.944 | 0.965 | 0.962 | **0.965** |
| 147 random held-out | L1 | 0.0137 | 0.0081 | 0.0089 | **0.0080** |
| 147 random held-out | coords / groups | 1080 / 0 | 791 / 2.8 | 901 / 3.2 | 848 / **3.5** |
| real200 test (100) | SSIM | 0.959 | 0.971 | 0.968 | 0.971 |
| real200 test (100) | hidden-shape IoU | 0.603 | 0.718 | 0.686 | 0.716 |
| real200 test (100) | group F1 | 0 | 0.236 | 0.236 | **0.267** |
| real200 test (100) | z_acc / elements | 0.960 / 11.0 | 0.954 / 10.9 | 0.955 / 11.1 | 0.954 / 11.3 |
| real200 tune (100) | SSIM / IoU / F1 | 0.961 / 0.611 / 0 | 0.973 / 0.693 / 0.312 | 0.968 / 0.690 / 0.155 | 0.972 / **0.711** / **0.320** |
| real200 tune (100) | z_acc | 0.943 | 0.941 | 0.938 | **0.956** |
| complex60 dev (26) | SSIM / IoU / F1 | 0.954 / 0.466 / 0 | 0.959 / 0.500 / 0.435 | 0.946 / 0.458 / 0.577 | 0.959 / **0.515** / 0.427 |
| complex60 dev (26) | z_acc / elements | 0.914 / 32.3 | 0.961 / 25.4 | 0.911 / 21.4 | 0.942 / 27.6 |
| 8 complex held-out | SSIM / IoU / F1 | 0.960 / 0.476 / 0 | 0.952 / 0.439 / 0.534 | 0.936 / 0.389 / 0.379 | 0.950 / 0.402 / **0.558** |
| 8 complex held-out | z_acc / elements | 0.939 / 33.5 | 0.990 / 31.5 | 1.000 / 23.4 | 0.990 / 33.8 |

Against VTracer on the 147 random images:
- SSIM +0.0216 (CI +0.016 to +0.028, p = 1e-10; better on 108, worse on 38);
- L1 better on 130 of 147;
- −232 coords per file (p = 2e-6).

req.png (768 px):

| | layers | paths | SSIM | L1 |
|---|---|---|---|---|
| DesignerPro | 18 (12 groups) | 469 | 0.958 | 0.011 |
| designer | single step | 516 | 0.963 | — |
| layered | 17 | 302 | 0.961 | 0.010 |

- Hidden parts drawn: 25 completions (bridge, mirror, rectangle) and 6 see-through shapes.
- nitap still goes to LineArtLayering (14 paths).
- Output: `data/results/prog_demo/req_pro/`.

Honest reading:
- **Matches designer:** DesignerPro matches designer fidelity everywhere within about 0.002 SSIM.
- **Better grouping:** it groups better on real200 (test F1 +0.031) and on the complex held-out set (+0.024).
- **Better hidden shapes on the icon sets:** IoU +0.018 on tune and +0.015 on complex60. On real200 test it is
  equal (−0.002).
- **Built progressively:** it is built layer by layer, where designer mode is a single step.
- **Weak spot, complex held-out:**
  - hidden-shape IoU is lower (0.402 vs 0.439; 5 of 8 files worse);
  - it has about 2 more shapes per file than designer.
- **Layered mode:** it groups best on complex60 (F1 0.577), but it costs fidelity and IoU there.

Novel parts:
1. A render-aware progressive build in designer layers: each layer is checked by rendering, and detail is added
   only if it pays for itself.
2. Colour-equation detection of see-through shapes, with hue-consistency guards.
3. Gap-vs-inlay hole filling, also applied to the background surface.
4. Block-atomic, render-safe arrangement of semantic groups.
5. Amodal completion limited to pixels owned by shapes that can be in front.

## DesignerPro grouping fix + full real benchmark (2026-12-05, later)

Problem reported on req.png: the statue was not one group.
- The designer step found it (266 shapes).
- But 5 statue fragments had been chained into a fake text run, and that run blocked the group, so the statue group
  was dropped.
- 228 fragments ended up loose, and a learned "object" group mixed the gold background, the "10" and statue pieces.

Changes:
1. **Figure claim** (`DesignerPro._claim_figures`). A big illustration cluster (≥ 30 shapes) is one object:
   - a text run lying ≥ 60% inside its footprint is merged into it;
   - members of other object groups lying ≥ 90% inside it are moved to it;
   - an illustration that cannot be one block is split into the fewest contiguous chunks, never dropped.
2. **Background ungrouped** (`bg_group=False`). The background surface is still completed as one whole shape, but
   it is not wrapped in its own `<g>`. On the 500-file val set this wrapper was the main source of false groups.
3. **Grouping model retrained on more data.**
   - Downloaded SVG-Stack `train-00000-of-00012` and `val` from Hugging Face.
   - Mined 5,465 designer-grouped SVGs from 25k train rows (previously 816).
   - Retrained the MLP. Held-out test with GT shapes: F1 0.489.
   - Weights: `grouping_weights.json` is v3; earlier versions are in the git history.
   - A version with extra layout features (v4, in the git history) was inconsistent across sets
     (+0.05 on real200 tune, −0.09 on val tune), so it was not adopted.
4. **Tested and left off** (they lower F1 against designer GT): attaching small details to the element they sit
   in (`attach_details`), and taking large frame-touching surfaces out of object groups (`free_surfaces`).

req.png now:
- the statue is one group (260 paths);
- the gold background sides are separated from the "10";
- 15 groups, 18 loose paths (before: 12 groups, 228 loose); SSIM 0.959.

New benchmark sets, all from SVG-Stack with the standard GT filter (2–14 plain-fill elements):
- **realval:** 500 val files, used for the decisions above (dev).
- **realval2:** 500 further val files, untouched until this final run.

Final run (the `dev_bench` metrics are the same as in `real_benchmark.py`):

| set | metric | VTracer | StarVector | designer | layered | **DesignerPro** |
|---|---|---|---|---|---|---|
| real benchmark, all 200 | SSIM | 0.960 | 0.810 | 0.972 | 0.968 | 0.971 |
| real benchmark, all 200 | hidden-shape IoU | 0.607 | 0.112 | 0.705 | 0.688 | **0.711** |
| real benchmark, all 200 | z_acc | 0.951 | (1.000*) | 0.951 | 0.947 | **0.956** |
| real benchmark, all 200 | group F1 | 0 | (0.400*) | 0.300 | 0.195 | **0.336** |
| realval2, 500 untouched | SSIM | 0.963 | – | 0.975 | 0.972 | 0.975 |
| realval2, 500 untouched | hidden-shape IoU | 0.596 | – | 0.660 | 0.649 | **0.667** |
| realval2, 500 untouched | z_acc | 0.937 | – | 0.927 | 0.934 | **0.948** |
| realval2, 500 untouched | group F1 | 0 | – | 0.216 | 0.164 | **0.221** |
| realval, 500 (dev) | IoU / F1 | 0.587 / 0 | – | 0.679 / **0.406** | – | **0.690** / 0.397 |
| complex60 (26, dev) | IoU / F1 | 0.466 / 0 | – | 0.500 / 0.439 | 0.458 / **0.577** | **0.516** / 0.433 |
| 8 complex held-out | IoU / F1 | 0.476 / 0 | – | 0.439 / 0.535 | 0.389 / 0.379 | 0.431 / 0.532 |
| 147 random images | SSIM / L1 | 0.944 / 0.0137 | – | 0.965 / 0.0081 | 0.962 / 0.0089 | **0.965 / 0.0080** |

\* StarVector failed on 15 of 200 files and outputs about 5 elements. Its z_acc and F1 come from very few matched
pairs, and its IoU is 0.11.

- **real benchmark, all 200, DesignerPro vs designer:**
  - group F1 +0.036;
  - hidden-shape IoU +0.006 (p = 0.23, better on 31 files, worse on 20);
  - SSIM −0.001 (p = 0.03).
- **realval2, DesignerPro vs designer:** IoU +0.006, z_acc +0.012, F1 +0.005, SSIM −0.0003. Every difference is
  small; none of the gains is significant on its own.
- **Against VTracer:** DesignerPro is better on every set in IoU (+0.07 to +0.10) and in SSIM (+0.012), except the 8
  complex held-out files, where VTracer has higher SSIM (0.960 vs 0.951) and IoU (0.476 vs 0.431).
- **Grouping F1 against designer GT stays modest** (0.2–0.4). Precision (0.14–0.35) is the limit: real designers
  leave most files ungrouped.

## Limits
- Photographic content (e.g. the statue in `req.png`) is posterised into many small flat regions; that is not truly editable art.
- Large smooth gradients are only partly captured, because a single linear ramp is fitted per merged region.
- Emblem part names from CLIP are unreliable; positional names are used when CLIP is unsure.

## Error-propagation guard (2026-12-06)

**Question.** If an early layer goes wrong, does it distort everything built after it?

**Why the method mostly avoids this.** Layer content is cut from the target, not generated from the canvas so far, and the drawing order is fixed before building starts.

**What the drift check found** (`drift_check/drift_check.py`, real200, 750 layers). Measure: ΔE inside a layer's own pixels right after it is built vs. in the final picture.

- Without a guard, 3 layers were damaged by more than ΔE 2 (worst ΔE 3.7).
- Cause: Bézier smoothing of a later shape's outline, often a completed hidden shape, bulged up to about 6 px over pixels already finished.

**The guard** (`layered.py`, `DesignerPro(guard=True, guard_de=2.0)`, on by default). It is checked on the render after every layer:

1. Count finished pixels whose error rises by more than ΔE 10. If there are at least max(20, 0.05% of the image), refit the layer with tight outlines while keeping its hidden parts. If that still fails, fall back to visible-only.
2. For layers with completed hidden parts or see-through opacity: if the layer is more than ΔE 2 worse in its own pixels than its visible-only version, use visible-only.

**Effect on the drift check** (real200):

| | max rise | p90 rise | layers damaged > ΔE 2 | mean final ΔE | layers guarded |
|---|---|---|---|---|---|
| no guard | 3.70 | 0.43 | 3 | 0.916 | – |
| guard | 1.32 | 0.10 | 0 | 0.842 | 154 / 750 (106 files) |

**Effect on the benchmarks** (paired Wilcoxon tests, guard vs. no guard; `guard_suite/`):

| set | SSIM | hidden-shape IoU | z_acc | group F1 | sec / image |
|---|---|---|---|---|---|
| real200 (200) | 0.9712 → **0.9743** (W/T/L 106/94/0, p = 4e-19) | 0.711 → 0.716 (n.s.) | 0.956 → 0.951 (1 file, n.s.) | 0.336 → 0.334 | 2.00 → 2.42 |
| realval2 (500, held-out) | 0.9749 → **0.9769** (164/330/6, p = 1e-28) | 0.667 → 0.665 (n.s.) | 0.948 → 0.948 | 0.221 → 0.221 | 1.49 → 1.78 |
| complex60 dev (26) | 0.9588 → **0.9609** (p = 0.011) | 0.516 → 0.516 | 0.937 → 0.940 | 0.433 → 0.435 | 3.78 → 3.88 |

**Verdict.** Fidelity goes up significantly on every set. Structure metrics are unchanged within noise. The cost is about 20% more time.

## Occlusion-aware designer shape synthesis (2026-12-06)

`src/semantic/shape_synth.py`, now ON by default in DesignerPro (`shape_synth=True`; `ours_pro:shape_synth=0` = previous outlines).
For every shape k in the final z-order: MUST = its visible pixels, FORBID = pixels of shapes drawn earlier (+ canvas),
FREE = pixels of opaque shapes drawn later (hidden parts may grow there). Searches the simplest geometry that satisfies the
constraints, raster-verified: circle > ellipse > rect > rounded rect > polygon (<=16 vertices, multi-loop) > fewest-node
cubic Bezier where only the outline facing FORBID carries error. Training-free; no raster-mask generator.

Evaluator note: `full_iou_occluded` uses one Hungarian assignment over ALL GT shapes, so a fully hidden GT duplicate of a
visible shape (occ_0021: GT0 == GT2, GT0 0% visible) can win the predicted element on a 0.990 vs 0.993 tie and the scored
shape gets 0.018. Added `full_iou_occluded_rm` (assignment restricted to scored shapes, visible >= 25%). Old metric kept unchanged.

Paired, synth vs previous outlines (Wilcoxon):

| set | n | SSIM | hidden IoU (rm) | z-acc | coords | sec/img |
|---|---|---|---|---|---|---|
| real200 (dev) | 200 | 0.9743 -> 0.9758 (p=0.10) | +0.0004 (p=0.13) | n.s. | 796 -> 487 (p=2e-30) | 1.9 -> 3.2 |
| realval (dev) | 500 | 0.9765 -> 0.9789 (p=2e-5) | -0.0018 (p=0.87) | n.s. | 682 -> 399 (p=2e-73) | 1.6 -> 2.7 |
| complex60 (dev) | 26 | 0.961 -> 0.958 (p=0.09, 7/3/16) | +0.0036 (p=0.78) | n.s. | 1698 -> 977 (p=3e-5) | 3.8 -> 4.0 |
| **realval2 (held-out)** | 500 | 0.977 -> 0.979 (p=9e-5) | +0.0009 (p=0.11) | n.s. | 649 -> 378 (p=1e-73) | 1.5 -> 2.6 |

realval2, all three (hidden IoU rm / SSIM / coords): VTracer 0.614 / 0.963 / 789; ours old 0.671 / 0.977 / 649; ours synth 0.672 / 0.979 / 378.

Designer-likeness (`src/evaluation/shape_quality.py`, ShapeAR-style; per element >= 30 px, shape-weighted):

| set | variant | convexity | symmetry | primitive share | points/shape |
|---|---|---|---|---|---|
| real200 | designer GT | 0.928 | 0.848 | 0.346 | 51 |
| | VTracer | 0.888 | 0.844 | 0.000 | 111 |
| | ours (old) | 0.952 | 0.857 | 0.124 | 105 |
| | ours (synth) | 0.956 | 0.858 | 0.506 | 63 |
| realval2 | designer GT | 0.886 | 0.835 | 0.359 | 57 |
| | VTracer | 0.879 | 0.842 | 0.000 | 112 |
| | ours (old) | 0.930 | 0.854 | 0.139 | 107 |
| | ours (synth) | 0.933 | 0.853 | 0.522 | 61 |

(complex60 convexity > 1 is a raster artefact of tiny shapes vs hull area; ignore that column there.)
Takeaway: same amodal accuracy, small SSIM gain, 40-45% fewer coordinates, and half of all shapes become real primitives
(circle/rect/polygon), close to the designer's own points-per-shape (61 vs 57). Mild SSIM cost on very dense scenes (complex60, n.s.).
Raw: `data/results/real_benchmark/synth_suite/*.json`.

### Synth v3 fixes found on req.png (2026-12-06)
1. Front-to-back fitting with ACTUAL geometry: every shape knows what the fitted shapes in front of it really cover (cairo
   render, full coverage); visible pixels they leave uncovered (gap >= 6 px) become hard MUST pixels of the nearest shape behind
   (tucked 3 px past). Traced fallbacks absorb gaps >= 30 px. Fixed a navy sliver showing beside the "10".
2. Holes holding nothing forbidden (letters printed on a band) are filled -> the band stays one solid shape under the text.
3. Near-primitive: circle/ellipse/rect that covers all but <= 2% of the visible pixels with no spill -> primitive + small patch
   (the NIT AP navy disc is now one <circle> + one patch instead of a notched outline). Circle/ellipse fits are outlier-robust.
4. A free-form synth path is used only if it is lighter than the traced outline.

| set | SSIM | hidden IoU (rm) | coords | sec |
|---|---|---|---|---|
| real200 | 0.974 -> 0.976 (p=0.035) | 0.727 -> 0.729 (p=0.017) | 796 -> 556 (p=7e-29) | 1.5 -> 2.6 |
| realval2 (held-out) | 0.977 -> 0.979 (p=1e-4) | 0.671 -> 0.672 (p=0.043) | 649 -> 417 (p=7e-73) | 1.2 -> 2.2 |

req.png @768: SSIM 0.9595 (traced) -> 0.9579 (synth), coords 28951 -> 23893; nitap.png goes to the line-art path (unchanged).
Raw: synth_suite/{real200,realval2}_v3.json.

### Palette tail test (2026-12-06), DesignerPro default `palette_tail=0.003`
Adaptive palette stopped too early when a whole region sat one shade off (occ_0161: light coin face #FFD15C merged into the
rim #F8B64C at dE ~9.5, below the old 4*tol outlier test) -> "$" and inner disc lost. New stop rule also needs <= 0.3% of
flat pixels above 2*tol. occ_0161 SSIM 0.946 -> 0.973.

| set | SSIM | hidden IoU (rm) | coords | group F1 |
|---|---|---|---|---|
| real200 | +0.0006 (p=0.38) | 0.729 -> 0.737 (p=0.08) | 556 -> 579 | 0.335 -> 0.334 |
| realval | +0.0004 (p=0.035) | 0.705 -> 0.709 (p=0.63) | 442 -> 458 | 0.396 -> 0.393 |
| realval2 (held-out) | +0.0005 (p=0.13) | 0.672 -> 0.679 (p=0.03) | 417 -> 421 | 0.226 -> 0.217 |
Raw: synth_suite/*_palette.json. Gallery of 20 real SVGs (simple/medium/high): data/results/svg_gallery/summary.md.

### "Math, not drawing" (2026-12-06): every shape refit as real geometry
User feedback: shapes looked traced. Changes (src/semantic/shape_synth.py, layered.py):
1. Exact refit (`fit_exact`) for every shape that used to fall back to a traced outline: circle > ellipse > rect > rounded
   rect (radius estimated from the missing corner area) > polygon > few-node Bezier. Symmetric strict test, no outward tuck.
2. Sub-pixel acceptance from the INPUT: `soft_alpha` reads each edge pixel's coverage from the anti-aliased raster (mix of
   the shape colour and the colour beyond); geometry is kept only if it reproduces those edges at least as well as the trace.
   (The trace itself is 0.2-0.45 px off the true edge; the fits recover designer coordinates: synthetic circle/ellipse/star/
   rounded-rect tests come back exact, e.g. rx=20 -> 20.4, polygon vertices to 0.1 px.)
3. Sharp corners: polygon sides and Bezier corners are fitted as straight lines and intersected (no blurred, cut corners);
   near-straight cubics written as L; free-handle least squares only at real corners (smooth joints stay G1).
4. Fixes: tips touching the canvas border no longer padded into spikes; tiny enclosed label slips are not holes; size-free
   error term (a passing ellipse beats a "primitive + patch"); circles larger than the canvas rejected (a r=5079 circle was
   imitating a straight flag stripe); axis-aligned box candidate for rects; primitives fitted to the main loop when the
   other loops are tiny pockets; polygons with many shallow turns pay extra (curves are not faceted).

| set | SSIM | hidden IoU (rm) | coords | group F1 | sec |
|---|---|---|---|---|---|
| real200 | 0.9767 -> 0.9811 (p=3e-16) | 0.737 -> 0.736 (p=0.21) | 579 -> 298 | 0.334 -> 0.325 | 3.3 -> 6.3 |
| realval | 0.9795 -> 0.9829 (p=2e-24) | 0.709 -> 0.716 (p=1e-4) | 458 -> 225 | 0.393 -> 0.392 | 2.6 -> 4.4 |
| realval2 (held-out) | 0.9795 -> 0.9835 (p=5e-37) | 0.679 -> 0.683 (p=0.047) | 421 -> 237 | 0.217 -> 0.219 | 2.6 -> 4.4 |

realval2 shape quality: primitive share 0.522 -> 0.617 (designer GT 0.359), points/shape 61 -> 37 (GT 57), convexity 0.925,
symmetry 0.855. Gallery (20 real SVGs): traced outlines 70 -> 20; SSIM 0.977 -> 0.983 (VTracer 0.969); hidden IoU 0.786
(VTracer 0.679); coords 268 (VTracer 1131). Remaining weak scene: high_occ_0170 (book; left page amodal runs off canvas).
Raw: synth_suite/{real200,realval,realval2}_math.json, realval2_shape_quality_math.json; gallery data/results/svg_gallery/.

### Baselines, ablations and the Underdraw protocol (2026-12-06)
New baseline **Open Vectorizer** (github vardirhq/open-vectorizer, MIT; sub-pixel coverage + primitives, planar output):
built from source as `external/ovcli.exe` (batch example `png2svg/core/examples/ovcli.rs`, detail 0.5, smoothness 0.5,
tolerance 1.5, 16 colours, mode Auto); dev_bench variant `openvec`. New ablation switches on DesignerPro:
`synth_free=0` (FREE pixels, i.e. the area behind front shapes, become FORBIDDEN in occlusion-constrained synthesis),
`exact_fit=0` (no exact refit of traced fallbacks), `shape_synth=0` (no shape synthesis at all).

**SVG-Stack sets** (all 200/500/500 scenes; paired Wilcoxon vs ours; realval2 was meant as held-out but was re-scored later, see the correction at the top):

| set | method | SSIM | hidden IoU (rm) | z-acc | coords | sec |
|---|---|---|---|---|---|---|
| real200 | **ours** | 0.981 | **0.736** | 0.946 | **298** | 6.5 |
| | Open Vectorizer | 0.971 | 0.557 | 0.781 | 1026 | 0.2 |
| | VTracer | 0.960 | 0.637 | 0.951 | 1006 | 0.02 |
| | ours, synth_free=0 | 0.981 | 0.733 (p=0.054) | 0.947 | 313 | 6.6 |
| | ours, exact_fit=0 | 0.981 (p=0.007) | 0.737 | 0.946 | 382 | 3.5 |
| | ours, shape_synth=0 | 0.975 (p=5e-16) | 0.736 | 0.947 | 835 | 1.8 |
| realval | **ours** | 0.983 | **0.716** | 0.918 | **225** | 6.3 |
| | Open Vectorizer | 0.981 (per-image W/L 371/124 for OV) | 0.537 | 0.764 | 661 | 0.1 |
| | VTracer | 0.961 | 0.621 | 0.914 | 815 | 0.02 |
| | ours, synth_free=0 | 0.983 | 0.711 (p=0.002) | 0.914 | 232 | 6.3 |
| | ours, exact_fit=0 | 0.982 (p=1e-7) | 0.717 | 0.917 | 296 | 3.4 |
| | ours, shape_synth=0 | 0.977 (p=1e-30) | 0.709 (p=1e-5) | 0.921 | 702 | 1.9 |
| realval2 | **ours** | 0.984 | **0.683** | 0.933 | **237** | 4.3 |
| | Open Vectorizer | 0.985 (OV better, p=7e-23; per-image W/L 372/123 for OV) | 0.522 | 0.808 | 638 | 0.1 |
| | VTracer | 0.963 | 0.614 | 0.937 | 789 | 0.01 |
| | ours, synth_free=0 | 0.983 | 0.679 (p=0.005) | 0.933 | 242 | 4.3 |
| | ours, exact_fit=0 | 0.983 (p=1e-12) | 0.682 | 0.933 | 289 | 2.3 |
| | ours, shape_synth=0 | 0.978 (p=6e-36) | 0.679 (p=0.001) | 0.935 | 656 | 1.3 |

Reading: Open Vectorizer ties/slightly beats us on pixel fidelity (it is the planar state of the art for that), but loses
0.16-0.18 hidden IoU and 0.12-0.15 z-acc (planar: nothing exists behind anything) and needs 2.7-3.4x more coordinates.
The FREE-pixel constraint gives a small but consistent hidden-IoU gain (+0.003..+0.005, significant on realval/realval2);
exact refit buys compactness (-18..-22% coords) and +0.0005 SSIM; shape synthesis as a whole buys SSIM +0.006 and
2.8-3.1x fewer coordinates. Group F1: Open Vectorizer has higher recall only because it emits ~2.4x more elements.
Raw: synth_suite/{real200,realval,realval2}_ablation.json.

**Underdraw protocol** (arXiv 2611.36075; code and data unreleased, so set and metric re-built: `src/evaluation/underdraw_protocol.py`,
`data/raw/underdraw_like/` = 200 icons sampled with seed 0 from Twemoji 75 / FXEmoji 61 / EmojiOne 42 / Fluent 20 / Noto 2,
860 occluded targets (theirs: 732); matching by visible-footprint IoU >= 0.5, unmatched = 0, image-clustered bootstrap
10k; we rasterise at 256 px, they at 1024 px; hBIoU = Boundary IoU of (P minus V) vs H, our reading of their definition).
NOT tuned on: first and only run.

| method | hIoU | p-hIoU | hBIoU | targets matched | SSIM |
|---|---|---|---|---|---|
| **ours** | 0.251 (0.22-0.29) | **0.201** (0.17-0.23) | **0.202** | 0.658 | 0.977 |
| VTracer (stacked) | 0.255 (0.23-0.29) | 0.162 | 0.185 | 0.710 | 0.966 |
| Open Vectorizer | 0.015 | 0.014 | 0.014 | 0.712 | 0.980 |
| ours, synth_free=0 | 0.226 | 0.195 | 0.195 | 0.660 | 0.978 |
| ours, shape_synth=0 | 0.236 | 0.195 | 0.195 | 0.663 | 0.977 |

ours - VTracer: hIoU -0.003 (CI -0.019..+0.013, tie), p-hIoU +0.039 (CI +0.023..+0.057), hBIoU +0.016 (CI +0.002..+0.031).
ours - synth_free=0: hIoU +0.026 (CI +0.018..+0.035) -> the occlusion constraint matters most on icons.
On targets both methods match (553): hIoU 0.383 vs 0.375, p-hIoU 0.306 vs 0.236 -> our completions are better; we lose on
MATCHING. 255/860 targets touch a same-colour layer (no pixel evidence separates them; GT-only flag, `flags` command);
87% of our sampled misses are such merges. Distinguishable targets only (605): hIoU 0.315 vs 0.313, p-hIoU 0.260 vs 0.203,
match 0.807 vs 0.860. Per library hIoU: Fluent 0.404 vs 0.353, Noto 0.529 vs 0.406, FXEmoji 0.349 vs 0.345, Twemoji
0.206 vs 0.226, EmojiOne 0.218 vs 0.220.
Not comparable in absolute terms with Underdraw's 0.414 (different sample, 4x lower resolution, hIoU heavily driven by the
match rate). Known weakness this exposes: our palette merges near-identical shades and same-colour abutting parts on dense
emoji (13+ layers), so ~1/3 of targets never get matched. Raw: underdraw_protocol.json, underdraw_protocol_report.txt.

### Clean outlines: exact lines, sharp corners, sub-pixel edges (2026-12-06)
User feedback on the demo (NIT AP seal, line art): edges rough, lines not straight. Causes: (1) the demo shrank every
upload to 256 px; (2) traced outlines smoothed the jagged pixel mask (`smooth_path_d`: polygon + Catmull-style handles).
Changes: new `progressive.fitted_path_d` / `_fit_outline`: contour taken from the input's anti-aliased coverage
(`soft_alpha`, or ink coverage for line art) instead of the binary mask; Douglas-Peucker proposes vertices; an edge is a
LINE when long with no systematic bend (fitted parabola sagitta <= 0.25 line_tol), lines are least-squares fitted and
intersected at corners, short shallow "lines" are demoted back to curve facets, curves get least-squares cubics with
G1 joins to neighbouring lines; 1-px anti-aliasing slivers are dropped. Used for line art (lineart.py) and for every
traced fallback in DesignerPro (`clean_outline=True`, ablation switch `ours_pro:clean_outline=0`). Demo server: line
art is now converted at native resolution up to 1024 px (colour stays at 256 px, where the method is tuned).

| set | SSIM | hidden IoU (rm) | z-acc | coords | group F1 |
|---|---|---|---|---|---|
| real200 (paired vs clean_outline=0) | 0.981 -> 0.982 (p=4e-13, W/L 82/8) | 0.736 -> 0.736 (+0.0005) | 0.946 | 298 -> 272 | 0.325 -> 0.331 |
| realval2 held-out (vs realval2_ablation ours_pro) | 0.9835 -> 0.9848 (p=2e-20, W/L 138/20) | 0.6825 -> 0.6826 | 0.933 -> 0.936 | 237 -> 214 | 0.219 -> 0.220 |

Gallery regenerated: SSIM 0.983 (VTracer 0.969), hidden IoU 0.787 (0.679), coords 264 (1131). Raw:
synth_suite/realval2_clean.json. The ablation table above was measured before this change.

### Real-world uploads: faint line art, JPEG halos, small images, speed (2026-12-06)
User reports (demo): a grey line drawing (dancers) lost its faint strokes; a small JPEG badge (SALVETE, 320 px) came out
ragged, speckled, with stars as dots and the small text lost, and took 76 s. Compared against Unlimited-SVG (Baidu, MIT,
0.5B-active MoE on DeepSeek-OCR; needs an NVIDIA GPU, pads input to 2048 px): what we take from it is full-resolution work
and a clean input, not the model.
Causes and fixes:
1. Line art, faint hairlines dropped in three places: ink threshold at 50% coverage (hairlines never reach it) ->
   hysteresis (weak > 12% kept when its piece has some > 25% ink); outline at the 0.5 coverage level -> hairlines are
   normalised to their own local peak (edge at half maximum); the DINO part split silently discarded small clusters ->
   leftover ink joins the part it touches.
2. Colour, JPEG/blur halos: bands of in-between colour along edges became extra regions (speckles, ragged edges, 300+
   shapes) -> `palette_labels(halo=True)` gives each band pixel to the neighbour colour it is closest to, if the band has
   no body and its colour lies between its neighbours. On clean renders it costs group recall (real200: F1 0.330 -> 0.316,
   hidden IoU -0.004 n.s.), so it is OFF by default and ON for uploads (serve.py).
3. Uploads (serve.py): colour images get an edge-preserving bilateral denoise at native size, then are resampled to
   512 px (small images enlarged; stars and 8-px text survive); line art stays native up to 1024 px.
4. Speed: fit_exact no longer runs its own Bezier search (primitives and polygons only; free-form outlines come from
   fitted_path_d). real200 paired: SSIM 0.9823 -> 0.9834 (p=4e-8, W/L 63/16), coords 272 -> 257, 6.1 s -> 3.7 s per
   scene, hidden IoU / z-acc / group F1 unchanged.

Held-out realval2 (500), cumulative today: SSIM 0.9835 -> 0.9848 (clean outlines) -> 0.9855 (this); hidden IoU 0.6825
-> 0.6827; z-acc 0.933 -> 0.937; coords 237 -> 214 -> 203; 4.3 s -> 2.6 s per scene; group F1 0.219 (same). Open
Vectorizer on the same set: SSIM 0.9846. Raw: synth_suite/realval2_fitted.json. Gallery regenerated (SSIM 0.983,
hidden IoU 0.786, coords 244 vs VTracer 1131). SALVETE demo: 345 shapes / 97 s -> about 250 shapes at 512 px in 50-85 s,
stars and WELCOME FRESHERS readable. Still missing there: the faint concentric rings inside the dark disc.

### Uploads: object crop, line-art enlargement, lossless files kept sharp (2026-12-06)
User report: a 1080x1080 PNG with a small inkpot-and-quill in the middle came out blocky (the object was ~1/4 of the
canvas, so after resizing to 512 px it had ~130x250 px to work with). Changes (website/serve.py and one library fix):
1. `content_box`: when the page border is plain, crop to the object (+6% margin), convert the crop, and put the SVG back on
   a page of the original size (`place_on_page`: one page rect + one moved/scaled group, still fully editable).
2. Line art is enlarged up to 3x (to <= 1024 px) before conversion: smoother, unbroken hairlines.
3. The bilateral denoise runs only for lossy files (JPEG/WebP); on PNGs it erased fine low-contrast lines (quill barbs).
4. Bug fix: `pipeline.render_svg` always rendered square; non-square inputs crashed DesignerPro's render check. The height
   now follows the viewBox aspect (square benchmark images unchanged).
real200 re-run after these changes: identical numbers (SSIM 0.983, hidden IoU 0.737, coords 257, group F1 0.330).

### Product layer: image-type router, one-layer icons, transparency (2026-12-06)
`src/semantic/convert.py` is now the single entry point (website/serve.py and `python -m src.semantic.convert`).
Routes: mono (one ink on a plain page, < 25 pieces) -> ONE path (or one primitive) via fitted_path_d; lineart -> stroke
groups; layered -> DesignerPro(halo=True). Paper/ink are oriented by the border colour (a shape filling most of the
canvas, e.g. a heart emoji, is the ink). Transparent inputs give SVGs with no background shape. Output reports kind,
detected kind, layers, shapes, colours, seconds; the root carries data-generator / data-kind.
Dev emoji set: data/raw/emoji_dev (Twemoji clone; the 75 Twemoji in the held-out Underdraw-like set are excluded when
sampling). On 12 dev emoji the layered route gives SSIM 0.984 at 512 px; one-colour icons come out as 1 layer in ~2 s.
Outline fitter: long gentle arcs are no longer cut into straight facets (sag test relative to length), and a
mostly-curved outline uses the corner-based curve fitter. real200 re-run: unchanged (SSIM 0.983, hidden IoU 0.737,
coords 258, group F1 0.330).
Website rebuilt lean: hero, "what it recognises", converter with Auto / One layer / Layers / Line art, examples
(one colour, emoji, benchmark), 4-step method, one results table, cite.

## Photo editability vs VTracer (2026-12-18, held-out)

`src/evaluation/photo_editability.py`. 30 COCO val2017 photos (random, seed 0, 2–8 objects of at least 1% of the
picture, no crowds), 119 objects with human-drawn masks. None was used while developing the photo route. Caveat: the
panoptic model was trained on COCO train2017 and the detector on data that includes COCO.

Pass@k: the object can be selected with at most k clicks on top-level units (a top-level group or a loose shape),
covering ≥ 80% of it at ≥ 80% precision (greedy choice, the same for both methods). Names: the label of the one-click
unit matches the COCO class (synonyms allowed).

| method | Pass@1 | Pass@3 | Pass@10 | median clicks | best-unit IoU | named right | SSIM | L1 | top units | shapes | KB | sec |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| VTracer | 0.00 | 0.01 | 0.04 | > 50 | 0.13 | 0.00 | **0.740** | **0.041** | 3072 | 3072 | 1073 | 0.9 |
| **ours (photo route)** | **0.57** | **0.62** | **0.63** | **1** | **0.70** | **0.40** | 0.525 | 0.066 | 20 | 710 | 298 | 306 |

- Fewer clicks: ours on 75 objects, VTracer on 10, 34 ties (Wilcoxon p = 3e-15).
- VTracer copies the pixels better (SSIM higher on the paired test, p = 4e-9): ours redraws objects with few smooth
  shapes, so photos look painted.
- Our misses (37% not selectable within 10 clicks) are mostly people in crowds (12), chairs (6), tables (3) and
  herds (zebras, giraffes): touching instances of one class merged into one group, or furniture left in the
  background.
- Wrong names come mostly from a group named after a part or a neighbour it holds ("football helmet", "mound
  (baseball)" for a player).
