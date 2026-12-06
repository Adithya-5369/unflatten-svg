"""
Rendering Feedback — Computes multi-loss feedback signals during progressive generation.

This module implements the "Rendering Feedback" block from the architecture diagram:
    - Reconstruction Loss (L_rec):  Pixel-level MSE between rendered SVG and target
    - Perceptual Loss (L_perc):     LPIPS distance (deep perceptual similarity)
    - Edge Loss (L_edge):           MSE on Sobel edge maps
    - Code Efficiency (L_EN):       Penalty for excessive SVG token count

These losses are computed at each iteration t → t+1 of the progressive loop
and used to:
    1. Decide whether the current layer improved the output (accept/reject)
    2. Log per-layer quality progression
    3. Guide temperature/strategy for the next layer
"""

import numpy as np
from PIL import Image, ImageFilter
from dataclasses import dataclass
from typing import Optional, Tuple

# Optional deep losses (loaded lazily to avoid import overhead)
_lpips_model = None
_lpips_device = None


@dataclass
class RenderingFeedback:
    """Feedback signals computed after rendering a progressive layer."""

    # Core losses (always computed)
    L_rec: float = 0.0       # Reconstruction loss (MSE)
    L_edge: float = 0.0      # Edge loss (Sobel MSE)
    L_EN: float = 0.0        # Code efficiency (normalized token penalty)

    # Optional deep loss (computed if model is available)
    L_perc: Optional[float] = None  # Perceptual loss (LPIPS)

    # Composite score (weighted sum — lower is better)
    total_loss: float = 0.0

    # Coverage metric
    coverage: float = 0.0    # 1 - L_rec (higher = better match)

    # Improvement over previous iteration
    delta: float = 0.0       # Previous total_loss - current total_loss (positive = improved)

    # Layer metadata
    layer_idx: int = 0
    layer_type: str = ""
    svg_tokens: int = 0

    @property
    def improved(self) -> bool:
        """Did this layer improve over the previous state?"""
        return self.delta > 0

    def summary(self) -> str:
        """Human-readable one-line summary."""
        parts = [
            f"Layer {self.layer_idx + 1} ({self.layer_type})",
            f"L_rec={self.L_rec:.4f}",
            f"L_edge={self.L_edge:.4f}",
            f"L_EN={self.L_EN:.4f}",
        ]
        if self.L_perc is not None:
            parts.append(f"L_perc={self.L_perc:.4f}")
        parts.append(f"Total={self.total_loss:.4f}")
        parts.append(f"Coverage={self.coverage:.1%}")
        if self.delta != 0:
            arrow = "↑" if self.delta > 0 else "↓"
            parts.append(f"Δ={self.delta:+.4f}{arrow}")
        return " | ".join(parts)


# ---------------------------------------------------------------------------
# Loss Functions
# ---------------------------------------------------------------------------

def compute_reconstruction_loss(
    target: np.ndarray,
    rendered: np.ndarray,
) -> float:
    """
    L_rec: Mean Squared Error between target and rendered images.

    Args:
        target: (H, W, 3) float32 in [0, 1]
        rendered: (H, W, 3) float32 in [0, 1]

    Returns:
        MSE value in [0, 1]. Lower = better match.
    """
    if target.shape[-1] == 4:
        target = target[..., :3]
    if rendered.shape[-1] == 4:
        rendered = rendered[..., :3]
    return float(np.mean((target - rendered) ** 2))


def compute_edge_loss(
    target: np.ndarray,
    rendered: np.ndarray,
    size: int = 256,
) -> float:
    """
    L_edge: MSE between Sobel edge maps of target and rendered images.
    Captures structural/contour fidelity independent of color.

    Args:
        target: (H, W, 3) float32 in [0, 1]
        rendered: (H, W, 3) float32 in [0, 1]

    Returns:
        Edge MSE value. Lower = better edge alignment.
    """
    def _sobel_edges(img_np: np.ndarray) -> np.ndarray:
        """Apply Sobel-like edge detection."""
        gray = np.mean(img_np[..., :3], axis=-1)
        pil_gray = Image.fromarray((gray * 255).astype(np.uint8))
        pil_gray = pil_gray.resize((size, size))
        edges = pil_gray.filter(ImageFilter.FIND_EDGES)
        return np.array(edges).astype(np.float32) / 255.0

    target_edges = _sobel_edges(target)
    rendered_edges = _sobel_edges(rendered)

    return float(np.mean((target_edges - rendered_edges) ** 2))


def compute_code_efficiency(
    svg_code: str,
    max_tokens: int = 4096,
) -> float:
    """
    L_EN: Code efficiency penalty.
    Penalizes excessively long SVGs relative to the max token budget.

    L_EN = (token_count / max_tokens)^2

    Returns value in [0, 1]. Lower = more efficient code.
    """
    # Rough token estimate: ~4 chars per token for SVG code
    estimated_tokens = len(svg_code) / 4
    ratio = min(1.0, estimated_tokens / max_tokens)
    return ratio ** 2  # Quadratic penalty for approaching the limit


def compute_perceptual_loss(
    target_pil: Image.Image,
    rendered_pil: Image.Image,
    device: str = "cuda",
) -> Optional[float]:
    """
    L_perc: LPIPS perceptual distance using AlexNet backbone.

    Returns LPIPS value in [0, 1]. Lower = more perceptually similar.
    Returns None if LPIPS is not available.
    """
    global _lpips_model, _lpips_device

    try:
        import torch
        import lpips
    except ImportError:
        return None

    # Lazy-load LPIPS model
    if _lpips_model is None or _lpips_device != device:
        try:
            _lpips_model = lpips.LPIPS(net="alex", verbose=False).to(device)
            _lpips_device = device
        except Exception:
            return None

    # Convert PIL images to tensors: (1, 3, H, W) in [-1, 1]
    def _to_tensor(img: Image.Image) -> "torch.Tensor":
        img = img.convert("RGB").resize((256, 256))
        np_img = np.array(img).astype(np.float32) / 255.0
        tensor = torch.from_numpy(np_img).permute(2, 0, 1).unsqueeze(0)
        tensor = tensor * 2.0 - 1.0  # Scale to [-1, 1]
        return tensor.to(device)

    with torch.no_grad():
        t1 = _to_tensor(target_pil)
        t2 = _to_tensor(rendered_pil)
        distance = _lpips_model(t1, t2).item()

    return float(distance)


# ---------------------------------------------------------------------------
# Combined Feedback Computation
# ---------------------------------------------------------------------------

class FeedbackComputer:
    """
    Computes all rendering feedback losses for a single progressive iteration.

    Usage:
        computer = FeedbackComputer(use_perceptual=True, device="cuda")
        feedback = computer.compute(
            target_image=target_pil,
            rendered_image=rendered_pil,
            svg_code=svg_string,
            layer_idx=0,
            layer_type="background",
            prev_feedback=None,
        )
        print(feedback.summary())
    """

    def __init__(
        self,
        weights: Optional[dict] = None,
        use_perceptual: bool = False,
        max_tokens: int = 4096,
        device: str = "cuda",
    ):
        """
        Args:
            weights: Loss weights. Default: L_rec=0.4, L_perc=0.3, L_edge=0.2, L_EN=0.1
            use_perceptual: Whether to compute LPIPS (slower but more accurate)
            max_tokens: Max token budget for code efficiency loss
            device: Device for LPIPS model
        """
        self.weights = weights or {
            "L_rec": 0.4,
            "L_perc": 0.3,
            "L_edge": 0.2,
            "L_EN": 0.1,
        }
        self.use_perceptual = use_perceptual
        self.max_tokens = max_tokens
        self.device = device

    def compute(
        self,
        target_image: Image.Image,
        rendered_image: Image.Image,
        svg_code: str,
        layer_idx: int = 0,
        layer_type: str = "unknown",
        prev_feedback: Optional[RenderingFeedback] = None,
    ) -> RenderingFeedback:
        """
        Compute all feedback signals for one progressive iteration.

        Args:
            target_image: Original raster target (PIL Image)
            rendered_image: Rendered current SVG state (PIL Image)
            svg_code: Current accumulated SVG code
            layer_idx: Index of the current layer (0-based)
            layer_type: Type of the current layer (from LayerPlan)
            prev_feedback: Feedback from previous iteration (for delta computation)

        Returns:
            RenderingFeedback with all loss values and improvement delta.
        """
        # Convert to numpy
        target_np = np.array(target_image.convert("RGB").resize((256, 256))).astype(np.float32) / 255.0
        rendered_np = np.array(rendered_image.convert("RGB").resize((256, 256))).astype(np.float32) / 255.0

        # --- Compute individual losses ---
        L_rec = compute_reconstruction_loss(target_np, rendered_np)
        L_edge = compute_edge_loss(target_np, rendered_np)
        L_EN = compute_code_efficiency(svg_code, self.max_tokens)

        L_perc = None
        if self.use_perceptual:
            L_perc = compute_perceptual_loss(target_image, rendered_image, self.device)

        # --- Compute weighted total loss ---
        total = (
            self.weights["L_rec"] * L_rec +
            self.weights["L_edge"] * L_edge +
            self.weights["L_EN"] * L_EN
        )
        if L_perc is not None:
            total += self.weights["L_perc"] * L_perc
        else:
            # Redistribute perceptual weight to reconstruction
            total += self.weights["L_perc"] * L_rec

        # --- Compute improvement over previous iteration ---
        delta = 0.0
        if prev_feedback is not None:
            delta = prev_feedback.total_loss - total  # Positive = improved

        # --- Build feedback object ---
        feedback = RenderingFeedback(
            L_rec=L_rec,
            L_edge=L_edge,
            L_EN=L_EN,
            L_perc=L_perc,
            total_loss=total,
            coverage=max(0.0, 1.0 - L_rec),
            delta=delta,
            layer_idx=layer_idx,
            layer_type=layer_type,
            svg_tokens=len(svg_code) // 4,
        )

        return feedback
