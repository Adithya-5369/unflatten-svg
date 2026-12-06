"""
Layer Planner — Predicts the number of layers (N) and assigns layer types/order.

This module matches the "Layer Planner" block in the architecture diagram:
    - Layer Count Prediction (N)
    - Layer Type / Order (e.g., background, objects, details)

The planner analyzes the target image complexity and optionally the current
canvas state to decide how many progressive layers to generate and what
each layer should focus on.

Two modes:
    1. Heuristic Planner (default): Uses image analysis (edge density, color
       distribution) to estimate complexity and assign layers.
    2. SVG-aware Planner: If a reference SVG is available, analyzes its
       element structure to plan decomposition.
"""

import numpy as np
from PIL import Image, ImageFilter
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Layer Type Definitions
# ---------------------------------------------------------------------------

LAYER_TYPES = [
    "background",    # Solid fills, gradients, large rectangles
    "primary",       # Major shapes (circles, large paths)
    "secondary",     # Medium elements, groupings
    "details",       # Fine lines, small shapes, text, decorations
    "refinement",    # Final polish — tiny adjustments, overlays
]


@dataclass
class LayerPlan:
    """A complete plan for progressive SVG generation."""
    num_layers: int
    layers: List[dict] = field(default_factory=list)
    complexity_score: float = 0.0
    edge_density: float = 0.0
    color_count: int = 0

    def __repr__(self):
        types = [l["type"] for l in self.layers]
        return (f"LayerPlan(N={self.num_layers}, "
                f"types={types}, "
                f"complexity={self.complexity_score:.2f})")

    def get_layer_info_string(self, layer_idx: int) -> str:
        """
        Return a formatted string for the LLM prompt describing what
        this layer should generate. This corresponds to the
        'Planned Layer Info' input in the architecture diagram.
        """
        if layer_idx >= len(self.layers):
            return f"<layer_{layer_idx + 1}>"

        layer = self.layers[layer_idx]
        return (f"<layer_{layer_idx + 1} "
                f"type=\"{layer['type']}\" "
                f"total=\"{self.num_layers}\" "
                f"desc=\"{layer['description']}\">")


# ---------------------------------------------------------------------------
# Image Complexity Analysis
# ---------------------------------------------------------------------------

def _compute_edge_density(image: Image.Image, size: int = 256) -> float:
    """
    Compute edge density of an image using Sobel-like filtering.
    Returns a value in [0, 1] where 1 = maximum edge density.
    """
    gray = image.convert("L").resize((size, size))
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_np = np.array(edges).astype(np.float32) / 255.0
    return float(np.mean(edge_np))


def _compute_color_complexity(image: Image.Image, max_colors: int = 256) -> int:
    """
    Estimate the number of distinct colors in the image.
    Uses quantization to get a manageable color count.
    """
    quantized = image.convert("RGB").quantize(colors=max_colors, method=Image.Quantize.MEDIANCUT)
    palette = quantized.getpalette()
    if palette is None:
        return 1
    # Count non-zero palette entries
    colors = len(set(quantized.getdata()))
    return min(colors, max_colors)


def _compute_spatial_complexity(image: Image.Image, grid: int = 4) -> float:
    """
    Divide image into grid×grid blocks and measure variance across blocks.
    High variance = spatially complex (many different regions).
    """
    img_np = np.array(image.convert("RGB").resize((256, 256))).astype(np.float32) / 255.0
    block_h = 256 // grid
    block_w = 256 // grid

    block_means = []
    for i in range(grid):
        for j in range(grid):
            block = img_np[i*block_h:(i+1)*block_h, j*block_w:(j+1)*block_w]
            block_means.append(np.mean(block))

    return float(np.std(block_means))


# ---------------------------------------------------------------------------
# Layer Planner
# ---------------------------------------------------------------------------

class LayerPlanner:
    """
    Predicts layer count (N) and assigns layer types based on image analysis.

    This is the 'Layer Planner' block from the architecture diagram:
        Target Image → [Layer Count Prediction (N)] + [Layer Type / Order]

    Algorithm:
        1. Analyze target image: edge density, color complexity, spatial variance
        2. Compute overall complexity score (0-1)
        3. Map complexity to layer count: simple=2, medium=3, complex=4-5
        4. Assign layer types in order: background → primary → secondary → details → refinement
    """

    def __init__(
        self,
        min_layers: int = 2,
        max_layers: int = 5,
        complexity_thresholds: Optional[List[float]] = None,
    ):
        """
        Args:
            min_layers: Minimum number of layers to plan
            max_layers: Maximum number of layers to plan
            complexity_thresholds: Boundaries for mapping complexity to layer count.
                                  Default: [0.15, 0.25, 0.35] → 2/3/4/5 layers
        """
        self.min_layers = min_layers
        self.max_layers = max_layers
        self.thresholds = complexity_thresholds or [0.15, 0.25, 0.35]

    def plan(self, target_image: Image.Image) -> LayerPlan:
        """
        Analyze the target image and produce a LayerPlan.

        Args:
            target_image: The input raster image to convert to SVG.

        Returns:
            LayerPlan with N layers and their types/descriptions.
        """
        # --- Step 1: Compute image complexity metrics ---
        edge_density = _compute_edge_density(target_image)
        color_count = _compute_color_complexity(target_image)
        spatial_complexity = _compute_spatial_complexity(target_image)

        # Normalize color count to [0, 1] (assume max 128 distinct colors is very complex)
        color_norm = min(1.0, color_count / 128.0)

        # Combined complexity score (weighted average)
        complexity = (
            0.4 * edge_density +
            0.3 * color_norm +
            0.3 * spatial_complexity
        )

        # --- Step 2: Map complexity to layer count ---
        num_layers = self.min_layers
        for threshold in self.thresholds:
            if complexity > threshold:
                num_layers += 1
        num_layers = min(num_layers, self.max_layers)

        # --- Step 3: Assign layer types and descriptions ---
        layer_assignments = self._assign_layers(num_layers, complexity, edge_density)

        return LayerPlan(
            num_layers=num_layers,
            layers=layer_assignments,
            complexity_score=complexity,
            edge_density=edge_density,
            color_count=color_count,
        )

    def _assign_layers(
        self,
        num_layers: int,
        complexity: float,
        edge_density: float,
    ) -> List[dict]:
        """Assign types and descriptions to each layer based on count."""

        # Layer templates ordered by generation priority
        templates = [
            {
                "type": "background",
                "description": "Large background fills, solid colors, and gradients covering the full canvas",
                "keep_ratio": 0.25,
                "temperature": 0.7,
            },
            {
                "type": "primary",
                "description": "Major geometric shapes — large paths, circles, rectangles forming the main composition",
                "keep_ratio": 0.50,
                "temperature": 0.8,
            },
            {
                "type": "secondary",
                "description": "Medium-sized elements, grouped shapes, and secondary compositional objects",
                "keep_ratio": 0.75,
                "temperature": 0.8,
            },
            {
                "type": "details",
                "description": "Fine lines, small shapes, text elements, decorative strokes, and thin paths",
                "keep_ratio": 0.90,
                "temperature": 0.9,
            },
            {
                "type": "refinement",
                "description": "Final adjustments — overlays, shadows, highlights, and tiny decorative elements",
                "keep_ratio": 1.0,
                "temperature": 1.0,
            },
        ]

        # Select the first N templates
        layers = []
        for i in range(num_layers):
            if i < len(templates):
                layer = templates[i].copy()
            else:
                layer = templates[-1].copy()
                layer["type"] = f"extra_{i}"
            layer["index"] = i
            layers.append(layer)

        return layers

    def plan_from_svg(
        self,
        target_image: Image.Image,
        reference_svg: str,
    ) -> LayerPlan:
        """
        Plan layers using both image analysis AND the reference SVG structure.
        This provides more accurate decomposition when ground truth SVG is available
        (e.g., during training data preparation).

        Args:
            target_image: The target raster image.
            reference_svg: The ground truth SVG code.

        Returns:
            LayerPlan informed by actual SVG element count and types.
        """
        from lxml import etree

        # Start with image-based plan
        plan = self.plan(target_image)

        # Augment with SVG structure analysis
        try:
            root = etree.fromstring(reference_svg.encode("utf-8"))
        except etree.XMLSyntaxError:
            return plan  # Fall back to image-only plan

        # Count element types
        drawable_tags = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text", "use"}
        elements = []
        for elem in root.iter():
            tag = etree.QName(elem.tag).localname if "}" in str(elem.tag) else elem.tag
            if tag in drawable_tags:
                elements.append(tag)

        total_elements = len(elements)

        # Adjust layer count based on element count
        if total_elements <= 5:
            plan.num_layers = max(self.min_layers, 2)
        elif total_elements <= 15:
            plan.num_layers = max(self.min_layers, 3)
        elif total_elements <= 40:
            plan.num_layers = min(self.max_layers, 4)
        else:
            plan.num_layers = self.max_layers

        # Recalculate layer assignments
        plan.layers = self._assign_layers(
            plan.num_layers, plan.complexity_score, plan.edge_density
        )

        return plan


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def plan_layers(image: Image.Image, min_layers: int = 2, max_layers: int = 5) -> LayerPlan:
    """
    Quick function to plan layers for an image.

    Usage:
        plan = plan_layers(image)
        print(f"Will generate {plan.num_layers} layers: {plan}")
        for i in range(plan.num_layers):
            info = plan.get_layer_info_string(i)
            print(f"  {info}")
    """
    planner = LayerPlanner(min_layers=min_layers, max_layers=max_layers)
    return planner.plan(image)
