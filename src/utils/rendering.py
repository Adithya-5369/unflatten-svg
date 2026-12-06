"""
Rendering Utilities - Convert SVG code to raster images and compute visual diffs.
Uses CairoSVG for SVG-to-PNG rendering (with Windows GTK auto-detection).
"""

import io
import os
import sys
import numpy as np
from PIL import Image
from typing import Optional, Tuple

# Auto-detect GTK path on Windows (needed for CairoSVG)
if sys.platform == 'win32':
    _gtk_paths = [
        r'C:\Program Files\GTK3-Runtime Win64\bin',
        r'C:\Program Files\GTK3-Runtime\bin',
        r'C:\msys64\mingw64\bin',
        os.path.expandvars(r'%LOCALAPPDATA%\gtk-3.24\bin'),
    ]
    for _gp in _gtk_paths:
        if os.path.isdir(_gp):
            os.environ['PATH'] = _gp + os.pathsep + os.environ.get('PATH', '')
            if hasattr(os, 'add_dll_directory'):
                try:
                    os.add_dll_directory(_gp)
                except OSError:
                    pass
            break

try:
    import cairosvg
    CAIROSVG_AVAILABLE = True
except (ImportError, OSError):
    CAIROSVG_AVAILABLE = False
    print("WARNING: cairosvg not available. SVG rendering will use fallback method."
          "\n  To fix: Install GTK3 runtime from "
          "https://github.com/tschoonj/GTK-for-Windows-Runtime-Environment-Installer/releases"
          "\n  Then restart your Python/IDE.")


def render_svg_to_image(
    svg_string: str,
    width: int = 256,
    height: int = 256,
) -> Optional[Image.Image]:
    """
    Render SVG string to a PIL Image.
    
    Args:
        svg_string: Valid SVG code string
        width: Output width in pixels
        height: Output height in pixels
    
    Returns:
        PIL Image or None if rendering fails
    """
    if not CAIROSVG_AVAILABLE:
        raise RuntimeError("cairosvg is required for rendering. pip install cairosvg")

    try:
        png_data = cairosvg.svg2png(
            bytestring=svg_string.encode("utf-8"),
            output_width=width,
            output_height=height,
        )
        image = Image.open(io.BytesIO(png_data)).convert("RGBA")
        # Composite onto white background to get clean RGB
        white_bg = Image.new("RGB", image.size, (255, 255, 255))
        white_bg.paste(image, mask=image.split()[3])  # Use alpha as mask
        return white_bg
    except Exception as e:
        print(f"SVG rendering failed: {e}")
        return None


def ensure_rgb_on_white(image: Image.Image) -> Image.Image:
    """
    Safely convert any PIL image (especially RGBA/LA/palette-with-alpha) to RGB
    by compositing transparent pixels onto pure white (255, 255, 255).

    Unlike `.convert('RGB')` which discards alpha (turning black-on-transparent
    icons into completely solid black squares), this preserves the rendered shapes
    and matches `render_svg_to_image()`.
    """
    if image.mode in ("RGBA", "LA") or (
        image.mode == "P" and "transparency" in image.info
    ):
        rgba = image.convert("RGBA")
        white_bg = Image.new("RGB", rgba.size, (255, 255, 255))
        white_bg.paste(rgba, mask=rgba.split()[3])
        return white_bg
    return image.convert("RGB")


def load_raster_target(image_path: str) -> Image.Image:
    """Load a raster PNG/image and composite transparency cleanly onto white."""
    with Image.open(str(image_path)) as im:
        return ensure_rgb_on_white(im)


def render_svg_to_numpy(
    svg_string: str,
    width: int = 256,
    height: int = 256,
) -> Optional[np.ndarray]:
    """
    Render SVG to numpy array (H, W, 4) with RGBA channels, values in [0, 1].
    """
    image = render_svg_to_image(svg_string, width, height)
    if image is None:
        return None
    return np.array(image).astype(np.float32) / 255.0


def compute_visual_diff(
    original: np.ndarray,
    rendered: np.ndarray,
) -> np.ndarray:
    """
    Compute per-pixel difference between original image and rendered SVG.
    This is the core of the rendering-aware feedback mechanism.
    
    The diff image highlights what still needs to be generated
    in the next progressive stage.
    
    Args:
        original: (H, W, C) original raster image, values in [0, 1]
        rendered: (H, W, C) rendered partial SVG, values in [0, 1]
    
    Returns:
        diff: (H, W, C) absolute difference image
    """
    # Ensure same number of channels (use RGB only for diff)
    if original.shape[-1] == 4:
        original = original[..., :3]
    if rendered.shape[-1] == 4:
        rendered = rendered[..., :3]

    diff = np.abs(original - rendered)
    return diff


def compute_coverage_mask(
    rendered: np.ndarray,
    threshold: float = 0.01,
) -> np.ndarray:
    """
    Compute a binary mask of which regions the partial SVG has already covered.
    
    Args:
        rendered: (H, W, 4) RGBA rendered image, values in [0, 1]
        threshold: Alpha threshold for considering a pixel as "covered"
    
    Returns:
        mask: (H, W) binary mask, 1 = covered, 0 = uncovered
    """
    if rendered.shape[-1] == 4:
        alpha = rendered[..., 3]
    else:
        # For RGB, consider non-white pixels as covered
        alpha = 1.0 - np.mean(rendered, axis=-1)
    return (alpha > threshold).astype(np.float32)


def composite_layers(
    background: np.ndarray,
    foreground: np.ndarray,
) -> np.ndarray:
    """
    Alpha-composite foreground over background (RGBA images).
    Implements the ⊕ operator from ShapeAR paper.
    
    I ⊕ I' := (1 - α_I') · I + α_I' · I'
    """
    if background.shape[-1] == 3:
        # Add alpha channel to background
        alpha = np.ones((*background.shape[:2], 1), dtype=background.dtype)
        background = np.concatenate([background, alpha], axis=-1)

    bg_rgb = background[..., :3]
    fg_rgb = foreground[..., :3]
    fg_alpha = foreground[..., 3:4]

    # Alpha compositing
    out_rgb = (1 - fg_alpha) * bg_rgb + fg_alpha * fg_rgb
    out_alpha = background[..., 3:4] + fg_alpha * (1 - background[..., 3:4])

    return np.concatenate([out_rgb, out_alpha], axis=-1)


def save_comparison_grid(
    images: list,
    labels: list,
    output_path: str,
    figsize: Tuple[int, int] = None,
) -> None:
    """
    Save a side-by-side comparison of images with labels.
    Useful for visualizing baseline vs progressive results.
    """
    import matplotlib.pyplot as plt

    n = len(images)
    if figsize is None:
        figsize = (4 * n, 4)

    fig, axes = plt.subplots(1, n, figsize=figsize)
    if n == 1:
        axes = [axes]

    for ax, img, label in zip(axes, images, labels):
        if isinstance(img, np.ndarray):
            if img.shape[-1] == 4:
                # Show RGBA on white background
                white_bg = np.ones_like(img[..., :3])
                alpha = img[..., 3:4]
                display_img = alpha * img[..., :3] + (1 - alpha) * white_bg
            else:
                display_img = img
            ax.imshow(np.clip(display_img, 0, 1))
        elif isinstance(img, Image.Image):
            ax.imshow(img)
        ax.set_title(label, fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved comparison grid to {output_path}")
