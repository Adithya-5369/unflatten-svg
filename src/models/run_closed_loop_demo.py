"""
Demo Runner: Test Closed-Loop Progressive Layered Architecture v2.

Visualizes every block of the Architecture Diagram cleanly:
  - Target Raster I (composited properly on white)
  - Dual Patch Extraction [I | P_t]
  - Layer Planner + Planned Layer Tokens
  - Canvas Progression: P_1 → P_2 → P_3
  - Visual Difference Map: Δ = |I - P_final|
  - Feedback Metrics: DinoScore, SSIM, LPIPS, Syntax Check

Usage:
    python -m src.models.run_closed_loop_demo
    python -m src.models.run_closed_loop_demo --image data/raw/mini_dataset/images/sample_00004.png
"""

import os
import sys
import json
import warnings
from pathlib import Path
from PIL import Image
import numpy as np

warnings.filterwarnings("ignore")

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

if sys.platform == "win32":
    _gtk_path = r"C:\Program Files\GTK3-Runtime Win64\bin"
    if os.path.isdir(_gtk_path):
        os.environ["PATH"] = _gtk_path + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(_gtk_path)

from src.models.starvector_wrapper import StarVectorWrapper
from src.models.closed_loop_layered_generator import ClosedLoopLayeredGenerator
from src.evaluation.metrics import SVGMetrics
from src.utils.rendering import load_raster_target, save_comparison_grid


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Test Closed-Loop Layered Architecture v2")
    parser.add_argument("--image", default=None, help="Path to test image")
    parser.add_argument("--output-dir", default="data/results/closed_loop_demo")
    parser.add_argument("--no-dual", action="store_true", help="Disable dual encoding (ablation)")
    parser.add_argument(
        "--no-fallback",
        action="store_true",
        help="Disable residual contour fallback in Stages 2/3",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional path to LoRA/RLRF adapter checkpoint directory",
    )
    parser.add_argument(
        "--quality-threshold",
        type=float,
        default=0.92,
        help="Quality threshold τ for early stopping (default: 0.92)",
    )
    args = parser.parse_args()

    out_dir = Path(PROJECT_ROOT) / args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.image:
        test_path = Path(args.image)
    else:
        test_path = Path(PROJECT_ROOT) / "data" / "raw" / "mini_dataset" / "images" / "sample_00002.png"

    sample_name = test_path.stem
    orig_img = load_raster_target(str(test_path))

    use_dual = not args.no_dual
    mode_str = "DUAL [I|P_t]" if use_dual else "SINGLE IMAGE (ablation)"

    print("=" * 70)
    print("  ARCHITECTURE v2: CLOSED-LOOP LAYERED SVG GENERATOR")
    print(f"  Encoding Mode: {mode_str}")
    if args.checkpoint:
        print(f"  Adapter Checkpoint: {args.checkpoint}")
    print(f"  Sample: {sample_name} | Path: {test_path}")
    print(f"  Target Size: {orig_img.size}")
    print(f"  Quality Threshold τ = {args.quality_threshold:.0%}")
    print("=" * 70)

    # 1. Load StarVector with full VRAM available
    print("\n[1/3] Loading StarVector-1B Backbone...")
    model = StarVectorWrapper(device="cuda", lora_checkpoint=args.checkpoint)
    model.load()

    # 2. Generate Closed-Loop Layered SVG (metrics computed after unload to avoid 4GB VRAM spill)
    generator = ClosedLoopLayeredGenerator(
        model=model,
        num_layers=3,
        metrics_evaluator=None,
        quality_threshold=args.quality_threshold,
        use_dual_encoding=use_dual,
        use_residual_fallback=not args.no_fallback,
    )

    print("\n[2/3] Running Closed-Loop Layer Generation (t → t+1)...")
    result = generator.generate(orig_img, verbose=True)

    # Free StarVector VRAM before loading DINOv2 & LPIPS
    model.unload()

    # 3. Evaluate Stage Snapshots with DINOv2 / SSIM / LPIPS
    print("\n[3/3] Computing DINOv2 / SSIM / LPIPS Feedback Metrics...")
    metrics_evaluator = SVGMetrics(device="cuda")
    for idx, fb in enumerate(result["feedback_history"]):
        snap = result["canvas_snapshots"][idx + 1]
        m = metrics_evaluator.compute_all(orig_img, snap, result["layered_svg"])
        dino_v = m.get("dino_score")
        ssim_v = m.get("ssim")
        lpips_v = m.get("lpips")
        fb["DinoScore"] = round(dino_v if dino_v is not None else 0.0, 4)
        fb["SSIM"] = round(ssim_v if ssim_v is not None else 0.0, 4)
        fb["LPIPS"] = round(lpips_v if lpips_v is not None else 1.0, 4)
        print(
            f"  Stage {fb['stage']} ({fb['layer']}): DinoScore={fb['DinoScore']:.4f} | "
            f"SSIM={fb['SSIM']:.4f} | LPIPS={fb['LPIPS']:.4f} | FG-Qual={fb['fg_quality']:.1%}"
        )

    # 4. Save Outputs & Visualizations
    suffix = "_dual" if use_dual else "_single"
    final_svg_path = out_dir / f"{sample_name}_architecture_v2{suffix}.svg"
    with open(final_svg_path, "w", encoding="utf-8") as f:
        f.write(result["layered_svg"])

    final_diff_np = result["diff_maps"][-1]
    diff_pil = Image.fromarray((np.clip(final_diff_np, 0, 1) * 255).astype(np.uint8))
    diff_map_path = out_dir / f"{sample_name}_visual_difference_delta{suffix}.png"
    diff_pil.save(diff_map_path)

    grid_images = [orig_img] + result["canvas_snapshots"][1:] + [diff_pil]
    grid_labels = ["Target Image I"]
    for i in range(1, len(result["canvas_snapshots"])):
        grid_labels.append(f"Canvas P_{i}\n({result['layers'][i-1]['name']})")
    grid_labels.append("Visual Difference\nΔ = |I - P_final|")

    grid_path = out_dir / f"{sample_name}_closed_loop_progression{suffix}.png"
    save_comparison_grid(grid_images, grid_labels, str(grid_path))

    log_path = out_dir / f"{sample_name}_feedback_log{suffix}.json"
    with open(log_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "sample": sample_name,
                "encoding_mode": "dual" if use_dual else "single",
                "quality_threshold": args.quality_threshold,
                "final_coverage": round(result["final_coverage"], 4),
                "layers": [
                    {
                        "name": l["name"],
                        "type": l["type"],
                        "num_elements": len(l["elements"]),
                    }
                    for l in result["layers"]
                ],
                "feedback_history": result["feedback_history"],
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 70)
    print("  EXPERIMENT COMPLETE — DELIVERABLES:")
    print("=" * 70)
    print(f"  • Encoding Mode:               {mode_str}")
    print(f"  • Final Layered SVG:           {final_svg_path}")
    print(f"  • Visual Difference Map (Δ):   {diff_map_path}")
    print(f"  • Progression Grid:            {grid_path}")
    print(f"  • Feedback Metrics Log:        {log_path}")
    print("=" * 70)


if __name__ == "__main__":
    main()
