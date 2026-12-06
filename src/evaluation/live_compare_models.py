"""
Live Side-by-Side Comparison: Baseline StarVector vs. Progressive Layered (Ours)
Runs BOTH models fresh on the same samples back-to-back (no historical cache).

Usage:
    python -m src.evaluation.live_compare_models --samples 30
"""

import os
import sys
import csv
import json
import time
import warnings
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm

warnings.filterwarnings("ignore")

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

if sys.platform == 'win32':
    _gtk_path = r'C:\Program Files\GTK3-Runtime Win64\bin'
    if os.path.isdir(_gtk_path):
        os.environ['PATH'] = _gtk_path + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_gtk_path)

from src.models.starvector_wrapper import StarVectorWrapper
from src.models.progressive_layered_generator import ProgressiveLayeredSVGGenerator
from src.evaluation.metrics import SVGMetrics
from src.utils.rendering import load_raster_target, render_svg_to_image, save_comparison_grid
from src.data.svg_utils import fix_incomplete_svg


def run_live_comparison(num_samples: int = 30):
    dataset_dir = Path(PROJECT_ROOT) / "data" / "raw" / "mini_dataset" / "images"
    results_dir = Path(PROJECT_ROOT) / "data" / "results" / "live_comparison_30"
    results_dir.mkdir(parents=True, exist_ok=True)
    svg_dir = results_dir / "svgs"
    svg_dir.mkdir(exist_ok=True)
    grids_dir = results_dir / "visual_grids"
    grids_dir.mkdir(exist_ok=True)

    image_files = sorted(list(dataset_dir.glob("*.png")))[:num_samples]

    if not image_files:
        print(f"Error: No images found in {dataset_dir}")
        return

    print("=" * 75)
    print("  LIVE SIDE-BY-SIDE BENCHMARK: BASELINE vs. PROGRESSIVE LAYERED (OURS)")
    print(f"  Samples: {len(image_files)} | Direct Execution (No Historical Cache)")
    print("=" * 75)

    # 1. Load Base Model Once (Shared by both to save VRAM)
    print("\n[1/3] Loading StarVector-1B model onto GPU...")
    model = StarVectorWrapper(device="cuda")
    model.load()

    # Initialize Progressive Layered Generator
    prog_generator = ProgressiveLayeredSVGGenerator(
        model=model,
        num_candidates=3,
        num_refine_candidates=2,
    )

    # 2. Load Evaluation Metrics
    print("\n[2/3] Initializing DINOv2 and perceptual metric suite...")
    metrics = SVGMetrics(device="cuda")

    # 3. Run Both Models on Every Sample
    print(f"\n[3/3] Evaluating {len(image_files)} samples live...\n")
    all_results = []
    base_wins = 0
    ours_wins = 0
    ties = 0

    pbar = tqdm(image_files, desc="Comparing", unit="sample")
    for idx, img_path in enumerate(pbar):
        sample_name = img_path.stem
        orig_img = load_raster_target(str(img_path))
        row = {"Sample": sample_name}

        # -------------------------------------------------------------
        # A. RUN BASELINE STARVECTOR (Single Blind Pass)
        # -------------------------------------------------------------
        try:
            base_raw = model.generate_svg(orig_img, temperature=0.8, num_samples=1)[0]
            base_svg = fix_incomplete_svg(base_raw)
            base_render = render_svg_to_image(base_svg, 256, 256)

            if base_render is None:
                base_render = Image.new("RGB", (256, 256), "gray")
                row["Base_Render"] = "fail"
                base_m = {"dino_score": 0.0, "ssim": 0.0, "lpips": 1.0, "mse": 1.0}
            else:
                row["Base_Render"] = "ok"
                base_m = metrics.compute_all(orig_img, base_render, base_svg)

            row["Base_Dino"] = round(base_m.get("dino_score", 0) or 0, 4)
            row["Base_SSIM"] = round(base_m.get("ssim", 0) or 0, 4)
            row["Base_LPIPS"] = round(base_m.get("lpips", 1) or 1, 4)
            row["Base_MSE"] = round(base_m.get("mse", 1) or 1, 4)
            row["Base_Chars"] = len(base_svg)

            with open(svg_dir / f"{sample_name}_baseline.svg", "w", encoding="utf-8") as f:
                f.write(base_svg)

        except Exception as e:
            row["Base_Render"] = "error"
            row["Base_Dino"] = 0.0
            row["Base_SSIM"] = 0.0
            row["Base_LPIPS"] = 1.0
            row["Base_MSE"] = 1.0
            row["Base_Chars"] = 0
            base_render = Image.new("RGB", (256, 256), "gray")

        # -------------------------------------------------------------
        # B. RUN PROGRESSIVE LAYERED (OURS) (Multi-Stage Feedback Loop)
        # -------------------------------------------------------------
        try:
            ours_res = prog_generator.generate(orig_img, temperature=0.8, verbose=False)
            ours_svg = ours_res["layered_svg"]
            ours_render = render_svg_to_image(ours_svg, 256, 256)

            elem_stats = ours_res.get("elements_per_layer", {})
            row["Ours_L1_Elems"] = elem_stats.get("layer_1_base", 0)
            row["Ours_L2_Elems"] = elem_stats.get("layer_2_objects", 0)
            row["Ours_L3_Elems"] = elem_stats.get("layer_3_details", 0)
            row["Ours_Total_Elems"] = elem_stats.get("total_elements", 0)

            if ours_render is None:
                ours_render = Image.new("RGB", (256, 256), "gray")
                row["Ours_Render"] = "fail"
                ours_m = {"dino_score": 0.0, "ssim": 0.0, "lpips": 1.0, "mse": 1.0}
            else:
                row["Ours_Render"] = "ok"
                ours_m = metrics.compute_all(orig_img, ours_render, ours_svg)

            row["Ours_Dino"] = round(ours_m.get("dino_score", 0) or 0, 4)
            row["Ours_SSIM"] = round(ours_m.get("ssim", 0) or 0, 4)
            row["Ours_LPIPS"] = round(ours_m.get("lpips", 1) or 1, 4)
            row["Ours_MSE"] = round(ours_m.get("mse", 1) or 1, 4)
            row["Ours_Chars"] = len(ours_svg)

            with open(svg_dir / f"{sample_name}_ours_layered.svg", "w", encoding="utf-8") as f:
                f.write(ours_svg)

        except Exception as e:
            row["Ours_Render"] = "error"
            row["Ours_Dino"] = 0.0
            row["Ours_SSIM"] = 0.0
            row["Ours_LPIPS"] = 1.0
            row["Ours_MSE"] = 1.0
            row["Ours_Chars"] = 0
            row["Ours_L1_Elems"] = 0
            row["Ours_L2_Elems"] = 0
            row["Ours_L3_Elems"] = 0
            row["Ours_Total_Elems"] = 0
            ours_render = Image.new("RGB", (256, 256), "gray")

        # -------------------------------------------------------------
        # C. DETERMINE WINNER FOR THIS SAMPLE
        # -------------------------------------------------------------
        diff = row["Ours_Dino"] - row["Base_Dino"]
        if diff > 0.01:
            row["Winner"] = "Ours (Layered)"
            ours_wins += 1
        elif diff < -0.01:
            row["Winner"] = "Baseline"
            base_wins += 1
        else:
            row["Winner"] = "Tie"
            ties += 1

        all_results.append(row)

        # Save side-by-side visual comparison grid: [Target | Baseline | Ours]
        save_comparison_grid(
            images=[orig_img, base_render, ours_render],
            labels=[
                "Original Target",
                f"StarVector Baseline\nDino: {row['Base_Dino']:.2f} | SSIM: {row['Base_SSIM']:.2f}",
                f"Progressive Layered (Ours)\nDino: {row['Ours_Dino']:.2f} | SSIM: {row['Ours_SSIM']:.2f}",
            ],
            output_path=str(grids_dir / f"{sample_name}_comparison.png"),
        )

        pbar.set_postfix({
            "Ours Dino": f"{row['Ours_Dino']:.3f}",
            "Base Dino": f"{row['Base_Dino']:.3f}",
            "Score": f"O:{ours_wins} B:{base_wins} T:{ties}",
        })

        if (idx + 1) % 5 == 0:
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------
    # SUMMARY REPORT
    # -----------------------------------------------------------------
    n = len(all_results)
    base_dinos = [r["Base_Dino"] for r in all_results]
    ours_dinos = [r["Ours_Dino"] for r in all_results]
    base_ssims = [r["Base_SSIM"] for r in all_results]
    ours_ssims = [r["Ours_SSIM"] for r in all_results]

    avg_base_d = sum(base_dinos) / n
    avg_ours_d = sum(ours_dinos) / n
    avg_base_s = sum(base_ssims) / n
    avg_ours_s = sum(ours_ssims) / n

    base_ok = sum(1 for r in all_results if r["Base_Render"] == "ok")
    ours_ok = sum(1 for r in all_results if r["Ours_Render"] == "ok")

    gain_dino = (avg_ours_d - avg_base_d) / max(avg_base_d, 1e-6) * 100
    gain_ssim = (avg_ours_s - avg_base_s) / max(avg_base_s, 1e-6) * 100
    decisive_matches = ours_wins + base_wins
    win_rate = (100 * ours_wins / decisive_matches) if decisive_matches > 0 else 0

    print("\n" + "=" * 75)
    print(" LIVE BENCHMARK RESULTS (30 SAMPLES DIRECT COMPARISON) ".center(75, "="))
    print("=" * 75)
    print(f"  {'Metric':<25} {'Baseline (StarVector)':>22} {'Progressive Layered (Ours)':>25}")
    print(f"  {'─'*25} {'─'*22} {'─'*25}")
    print(f"  {'DinoScore (Mean)':<25} {avg_base_d:>22.4f} {avg_ours_d:>25.4f}  ({gain_dino:+.1f}%)")
    print(f"  {'SSIM (Structural)':<25} {avg_base_s:>22.4f} {avg_ours_s:>25.4f}  ({gain_ssim:+.1f}%)")
    print(f"  {'Render Success':<25} {f'{base_ok}/{n} ({100*base_ok/n:.0f}%)':>22} {f'{ours_ok}/{n} ({100*ours_ok/n:.0f}%)':>25}")
    print(f"\n  Head-to-Head Record: Ours Wins={ours_wins} | Baseline Wins={base_wins} | Ties={ties}")
    print(f"  Win Rate (excl. ties): {win_rate:.1f}%")
    print("=" * 75)

    # Save CSV
    csv_path = results_dir / "live_comparison_30.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nDetailed CSV results saved to: {csv_path}")

    # Save JSON summary
    summary_path = results_dir / "live_comparison_summary.json"
    with open(summary_path, mode="w", encoding="utf-8") as f:
        json.dump({
            "samples": n,
            "baseline": {"dino": round(avg_base_d, 4), "ssim": round(avg_base_s, 4), "render_ok": base_ok},
            "ours_progressive_layered": {"dino": round(avg_ours_d, 4), "ssim": round(avg_ours_s, 4), "render_ok": ours_ok},
            "gains": {"dino_gain_pct": round(gain_dino, 2), "ssim_gain_pct": round(gain_ssim, 2)},
            "record": {"ours_wins": ours_wins, "base_wins": base_wins, "ties": ties, "win_rate_pct": round(win_rate, 2)},
        }, f, indent=2)
    print(f"Summary JSON saved to: {summary_path}")
    print(f"Visual comparison PNG grids saved to: {grids_dir}/")

    model.unload()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Live side-by-side comparison of Baseline vs Ours")
    parser.add_argument("--samples", type=int, default=30)
    args = parser.parse_args()

    run_live_comparison(num_samples=args.samples)
