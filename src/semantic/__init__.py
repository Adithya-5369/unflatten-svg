"""Semantic layering: turn a raster image into editable, grouped SVG layers."""

from .amodal import Completed, complete_segment
from .labeler import ClipLabeler, StubLabeler, group_objects
from .pipeline import SemanticLayeredGenerator, render_svg
from .segmenter import Segment, absorb_slivers, classical_segments, infer_z_order, merge_gradient_bands, sam_segments

__all__ = [
    "ClipLabeler",
    "Completed",
    "Segment",
    "SemanticLayeredGenerator",
    "StubLabeler",
    "absorb_slivers",
    "classical_segments",
    "complete_segment",
    "group_objects",
    "infer_z_order",
    "merge_gradient_bands",
    "render_svg",
    "sam_segments",
]
