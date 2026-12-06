"""
Comparison Script: Baseline vs Progressive Feedback Loop
Generates a side-by-side visual and metric comparison to demonstrate the 
rendering-aware feedback loop advantage for your professor.
"""

import sys
import os
import warnings

warnings.filterwarnings("ignore")

from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

if sys.platform == 'win32':
    _gtk_path = r'C:\Program Files\GTK3-Runtime Win64\bin'
    if os.path.isdir(_gtk_path):
        os.environ['PATH'] = _gtk_path + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_gtk_path)

import torch
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

from src.models.starvector_wrapper import StarVectorWrapper
from src.models.progressive_generator import ProgressiveSVGGenerator
from src.evaluation.metrics import SVGMetrics
from src.utils.rendering import render_svg_to_image

print("=" * 70)
print("  COMPARISON: BASELINE vs RENDERING-AWARE FEEDBACK")
print("=" * 70)

output_dir = Path(PROJECT_ROOT) / "data" / "results" / "comparison"
output_dir.mkdir(parents=True, exist_ok=True)

# 1. Create a complex test image that tests composition
img_path = output_dir / "complex_test.png"
img = Image.new("RGB", (256, 256), "white")
draw = ImageDraw.Draw(img)
draw.rectangle([30, 30, 226, 226], fill="#e0f7fa") # Background
draw.ellipse([50, 50, 150, 150], fill="#ff5252")    # Red circle
draw.rectangle([120, 120, 200, 200], fill="#4caf50") # Green square
draw.line([30, 30, 226, 226], fill="black", width=4) # Cross line 1
draw.line([30, 226, 226, 30], fill="black", width=4) # Cross line 2
img.save(str(img_path))
test_image = Image.open(str(img_path)).convert("RGB")
print("1. Created complex test image.")

# 2. Load Model
print("\n2. Loading StarVector-1B...")
model = StarVectorWrapper(device="cuda")
model.load()
metrics = SVGMetrics(device="cuda")

# 3. Run Baseline
print("\n3. Running Standard Baseline (Single-Shot)...")
baseline_svg = model.generate_svg(image=test_image, max_new_tokens=2048)[0]
baseline_render = render_svg_to_image(baseline_svg, 256, 256)
if baseline_render is None:
    baseline_render = Image.new("RGB", (256, 256), "gray")
    
baseline_metrics = metrics.compute_all(test_image, baseline_render, baseline_svg)
print(f"  Baseline DinoScore: {baseline_metrics['dino_score']:.3f}")
print(f"  Baseline SSIM:      {baseline_metrics['ssim']:.3f}")

# 4. Run Progressive Feedback Loop
print("\n4. Running Progressive Feedback Loop (5 Candidates)...")
generator = ProgressiveSVGGenerator(model=model, num_stages=5, render_size=256)
prog_results = generator.generate(test_image, temperature=0.6, verbose=True)

prog_render = prog_results['stage_renders'][0]
if prog_render is None:
    prog_render = Image.new("RGB", (256, 256), "gray")
    
prog_metrics = metrics.compute_all(test_image, prog_render, prog_results['final_svg'])
print(f"\n  Progressive DinoScore: {prog_metrics['dino_score']:.3f}")
print(f"  Progressive SSIM:      {prog_metrics['ssim']:.3f}")

# 5. Create Presentation Graphic for Professor
print("\n5. Generating Visualization Grid...")
grid_width = 256 * 3 + 40
grid_height = 300
grid = Image.new("RGB", (grid_width, grid_height), "white")
draw = ImageDraw.Draw(grid)

# Helper to paste RGBA images onto RGB grid properly
def paste_rgba(img, box):
    if img.mode == 'RGBA':
        # Create a white background of the same size
        bg = Image.new("RGB", img.size, (255, 255, 255))
        bg.paste(img, mask=img.split()[3])
        grid.paste(bg, box)
    else:
        grid.paste(img, box)

# Paste images
paste_rgba(test_image, (10, 30))
paste_rgba(baseline_render, (256 + 20, 30))
paste_rgba(prog_render, (512 + 30, 30))

# Add titles and metrics
draw.text((10, 10), "Original Target Image", fill="black")
draw.text((256 + 20, 10), f"Standard Baseline\nDino: {baseline_metrics['dino_score']:.3f} | SSIM: {baseline_metrics['ssim']:.3f}", fill="red")
draw.text((512 + 30, 10), f"Rendering-Aware Feedback\nDino: {prog_metrics['dino_score']:.3f} | SSIM: {prog_metrics['ssim']:.3f}", fill="green")

grid_path = output_dir / "professor_comparison_report.png"
grid.save(str(grid_path))

print(f"\nDone! Show this image to your professor: {grid_path}")
print("=" * 70)
