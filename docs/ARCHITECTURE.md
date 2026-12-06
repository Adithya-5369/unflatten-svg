# Architecture

![Final architecture](architecture_final.png)

The figure is generated from code: `docs/figure/make_figure_v3.py` (assets in `docs/figure/assets_v2/`).
Red stars mark the components that are new in this work.

## 1. Recognise + designer-exact regions

`src/semantic/convert.py`, `src/semantic/designer.py`

- **Image-type router.** One ink on a plain page with few pieces is a *one-colour icon* and becomes a single path;
  one ink with many pieces is *line art* (seals, sketches) and goes to the stroke route (`lineart.py`); everything
  else is *colour artwork* and goes through the layered method below. The paper colour is taken from the image border,
  so a shape that fills most of the canvas is still the shape.
- **Preparation.** Transparency is kept (no background shape is written); an object on a plain page is cropped so the
  working resolution goes to it, then put back; lossy files are denoised edge-preservingly; small images are enlarged.
- **Regions.** Adaptive CIELAB palette (k-means, k grows until ΔE ≤ 2.5 on flat pixels), connected regions,
  anti-aliasing specks absorbed, blur / JPEG halo bands given to the neighbour they are closest to, colour ramps merged
  into one gradient region.

## 2. Whole-shape (amodal) reasoning

`src/semantic/flat.py`, `src/semantic/shape_synth.py`

- **Occlusion graph and z-order.** For every pair of touching regions, the shape of the shared boundary votes for who
  is in front; cycles are broken and the graph is sorted back to front.
- **Occlusion-constrained completion.** Each region is fitted with three pixel sets: MUST (its visible pixels),
  FORBID (visible pixels of regions behind it) and FREE (pixels hidden under regions in front). Candidates go from
  simplest to most flexible (ring, mirror, rectangle, bridge, hull, then circle / ellipse / rounded rectangle /
  polygon / few-node Bézier); the hidden part may only grow into FREE pixels, using the actual geometry of the fitted
  shapes in front.
- **See-through and inlays.** Translucent overlaps (c(A over G) − c(O) = (1−α)(c(G) − c(B))) stay open; inlays are filled.

## 3. Semantic designer grouping

`src/semantic/grouping.py`, `src/semantic/designer_pro.py`

Structure rules (rings, text runs, illustrations, repeated look-alikes, rims), a learned pairwise grouping prior
(MLP on 5,465 SVG-Stack designer files, average linkage) and a figure claim (a person / statue / tree stays one object).

## 4. Progressive render-aware layer builder

`src/semantic/layered.py`, `src/semantic/progressive.py`

- **Layer planner.** Block-atomic arrangement: background, then main objects, then details; one block per group.
- **Layer emitter.** Designer shapes, not traces: exact primitive refits first; free-form outlines from the clean
  outline fitter (contour read from the anti-aliased input at sub-pixel accuracy, Douglas-Peucker vertices, straight
  runs written as exact lines that meet at their intersection, curves as least-squares cubics with G1 joins).
- **Layer acceptance.** Simplify (merge similar shapes) when ΔE rises ≤ 1; add a detail sub-group only if its ΔE gain
  ≥ max(1, 1.5·n); guard: earlier pixels must stay intact, else a tight refit or the visible-only shape.

## 5. Rendering-aware visual feedback

After each layer the SVG is rendered and compared with the target inside the layer's own pixels Ω_t: colour difference
ΔE(I, ·) before and after, gain test, edit cost (paths per layer), SSIM of the whole canvas, order validity.
The updated canvas P_{t+1} becomes the current canvas for the next layer.

## Output

One `<g>` per object, shapes in back-to-front order, hidden parts kept, `data-shape` (circle, rect, polygon, path …)
and `data-amodal` attributes for completed shapes; the root carries `data-generator` and `data-kind`.
