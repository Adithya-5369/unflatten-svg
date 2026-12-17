"""Photos rebuilt as named, depth-ordered objects made of smooth shapes (not colour patches).

The flat-artwork routes look for a few inks. A photo has none: tracing its colours gives hundreds of irregular
patches that look like a painting. This package instead works out what the objects are, which one lies over which,
and what they look like where they are hidden, and then draws each one with a few smooth gradient shapes:

  1. Objects (objects.py). A panoptic segmenter (Mask2Former, COCO classes) names things and surfaces; SAM splits
     the photo into object-sized masks. Candidates are the outermost SAM masks that stand apart from the backdrop
     (by class or colour). They are then shaped into whole objects: a candidate CLIP sees as a blend of things
     (a deer against a tree trunk) or as copies of one thing (two deer) is split along SAM's finer masks; pieces of
     one object (enclosed, or sharing a long outline at the same depth) are joined; four or more small alike
     pieces become one set (fragments, petals). Each object keeps the parts inside it. Everything else is the
     background, with parts named by their class (table, wall, sky). CLIP names every object (prompts for photos
     and drawings), or its colour does when CLIP is unsure.
  2. Order (objects.py). For each pair of touching parts, three cues vote on which is in front: depth from a
     monocular depth model (Depth Anything V2), compared on both sides of their shared boundary; completion (when
     one part fills the other's convex-hull gap, the other continues behind it); enclosure; and things over stuff.
  3. Hidden parts (regions.py). A partly hidden part is completed under the parts in front of it: a primitive
     (rectangle, ellipse, polygon) when one passes the MUST / FORBID / FREE check of shape_synth, else its clipped
     convex hull. Surfaces continue under objects by nearest region, and straight seams continue across them
     when they come out again on the other side.
  4. Shapes (regions.py). Each part is split into regions whose colour is one linear gradient; each region is one
     smooth path with a <linearGradient>. Textured objects (a flower cluster) become one motif repeated with
     <use> over a coarse base (motifs.py).

Entry points: available() says whether the models can run here (torch and transformers installed);
build_photo(rgb) returns (svg, stats).
"""

from .build import available, build_photo

__all__ = ["available", "build_photo"]
