"""
Benchmark: Progressive Layered SVG Generator vs Baseline StarVector
Evaluates the unified Progressive + Layered generator on a chosen sample size.

Usage:
    python -m src.evaluation.benchmark_progressive_layered --samples 20
    python -m src.evaluation.benchmark_progressive_layered --samples 100
"""

import os
import sys
import csv
import json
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
from src.utils.rendering import render_svg_to_image


def run_benchmark(num_samples: int = 20):
    dataset_dir = Path(PROJECT_ROOT) / "data" / "raw" / "mini_dataset"
    results_dir = Path(PROJECT_ROOT) / "data" / "results" / "progressive_layered_eval"
    results_dir.mkdir(parents=True, exist_ok=True)

    images_dir = dataset_dir / "images"
    image_files = sorted(list(images_dir.glob("*.png")))[:num_samples]

    if not image_files:
        print(f"Error: No images found in {images_dir}")
        return

    print("=" * 70)
    print("  PROGRESSIVE LAYERED SVG BENCHMARK")
    print(f"  Evaluating {len(image_files)} samples")
    print("=" * 70)

    # 1. Load StarVector Base Model
    print("\n[1/3] Loading StarVector-1B (FP16)...")
    model = StarVectorWrapper(device="cuda")
    model.load()

    generator = ProgressiveLayeredSVGGenerator(
        model=model,
        num_candidates=3,
        num_refine_candidates=2,
    )

    # 2. Load Evaluation Metrics
    print("\n[2/3] Loading evaluation metrics (DINOv2 & SSIM)...")
    metrics = SVGMetrics(device="cuda")

    # Load baseline results for direct 1-to-1 comparison
    baseline_csv = Path(PROJECT_ROOT) / "data" / "results" / "comprehensive_eval" / "accuracy_report_corrected.csv"
    baseline_data = {}
    if baseline_csv.exists():
        with open(baseline_csv, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                baseline_data[row["Sample"]] = row
        print(f"  Loaded {len(baseline_data)} historical baseline results for comparison")

    # 3. Run Benchmark
    print(f"\n[3/3] Benchmarking {len(image_files)} samples...")
    all_results = []
    success_count = 0
    fail_count = 0

    pbar = tqdm(image_files, desc="Evaluating")
    for img_path in pbar:
        sample_name = img_path.stem
        orig_img = Image.open(str(img_path)).convert("RGB")
        row = {"Sample": sample_name}

        try:
            result = generator.generate(
                image=orig_img,
                temperature=0.8,
                verbose=False,
            )

            svg = result["layered_svg"]
            rendered = render_svg_to_image(svg, 256, 256)

            elem_stats = result.get("elements_per_layer", {})
            row["Layer1_Elements"] = elem_stats.get("layer_1_base", 0)
            row["Layer2_Elements"] = elem_stats.get("layer_2_objects", 0)
            row["Layer3_Elements"] = elem_stats.get("layer_3_details", 0)
            row["Total_Elements"] = elem_stats.get("total_elements", 0)

            if rendered is None:
                rendered = Image.new("RGB", (256, 256), "gray")
                row["Render"] = "fail"
                fail_count += 1
            else:
                row["Render"] = "ok"
                success_count += 1

            m = metrics.compute_all(orig_img, rendered, svg)
            row["Ours_Dino"] = round(m.get("dino_score", 0) or 0, 4)
            row["Ours_SSIM"] = round(m.get("ssim", 0) or 0, 4)
            row["Ours_LPIPS"] = round(m.get("lpips", 1) or 1, 4)
            row["Ours_MSE"] = round(m.get("mse", 1) or 1, 4)
            row["Ours_Chars"] = len(svg)

            # Save SVG
            svgs_out = results_dir / "svgs"
            svgs_out.mkdir(exist_ok=True)
            with open(svgs_out / f"{sample_name}_layered.svg", "w", encoding="utf-8") as f:
                f.write(svg)

        except Exception as e:
            row["Ours_Dino"] = 0.0
            row["Ours_SSIM"] = 0.0
            row["Ours_LPIPS"] = 1.0
            row["Ours_MSE"] = 1.0
            row["Ours_Chars"] = 0
            row["Render"] = "error"
            fail_count += 1
            tqdm.write(f"  Error on {sample_name}: {e}")

        # Baseline comparison
        if sample_name in baseline_data:
            bd = baseline_data[sample_name]
            row["Base_Dino"] = float(bd.get("Base_Dino", 0))
            row["Base_SSIM"] = float(bd.get("Base_SSIM", 0))
            row["Winner"] = "Ours" if row["Ours_Dino"] > row["Base_Dino"] + 0.01 else (
                "Base" if row["Base_Dino"] > row["Ours_Dino"] + 0.01 else "Tie"
            )

        all_results.append(row)

        if len(all_results) % 5 == 0:
            torch.cuda.empty_cache()

    # 4. Compute Summary Statistics
    n = len(all_results)
    dinos = [r["Ours_Dino"] for r in all_results]
    ssims = [r["Ours_SSIM"] for r in all_results]
    valid = [r for r in all_results if r["Ours_Dino"] > 0]

    avg_dino_all = sum(dinos) / n
    avg_ssim_all = sum(ssims) / n
    avg_dino_valid = sum(r["Ours_Dino"] for r in valid) / max(1, len(valid))
    avg_ssim_valid = sum(r["Ours_SSIM"] for r in valid) / max(1, len(valid))

    print("\n" + "=" * 70)
    print(" PROGRESSIVE LAYERED RESULTS ".center(70, "="))
    print("=" * 70)
    print(f"  Total Samples:        {n}")
    print(f"  Render Success:       {success_count}/{n} ({100*success_count/n:.1f}%)")
    print()
    print(f"  Ours DinoScore (all):   {avg_dino_all:.4f}")
    print(f"  Ours SSIM (all):        {avg_ssim_all:.4f}")
    print(f"  Ours DinoScore (valid): {avg_dino_valid:.4f} ({len(valid)} samples)")
    print(f"  Ours SSIM (valid):      {avg_ssim_valid:.4f}")

    if baseline_data:
        matched = [r for r in all_results if "Base_Dino" in r]
        if matched:
            avg_base_d = sum(r["Base_Dino"] for r in matched) / len(matched)
            avg_base_s = sum(r["Base_SSIM"] for r in matched) / len(matched)
            avg_ours_d = sum(r["Ours_Dino"] for r in matched) / len(matched)
            avg_ours_s = sum(r["Ours_SSIM"] for r in matched) / len(matched)

            wins = sum(1 for r in matched if r.get("Winner") == "Ours")
            losses = sum(1 for r in matched if r.get("Winner") == "Base")
            ties = sum(1 for r in matched if r.get("Winner") == "Tie")

            gain_dino = (avg_ours_d - avg_base_d) / max(avg_base_d, 1e-6) * 100
            gain_ssim = (avg_ours_s - avg_base_s) / max(avg_base_s, 1e-6) * 100

            print(f"\n{'─' * 70}")
            print(f"  COMPARISON WITH STARVECTOR BASELINE ({len(matched)} matched samples):")
            print(f"  {'Method':<28} {'DinoScore':>12} {'SSIM':>12}")
            print(f"  {'─'*28} {'─'*12} {'─'*12}")
            print(f"  {'StarVector Baseline':<28} {avg_base_d:>12.4f} {avg_base_s:>12.4f}")
            print(f"  {'Progressive Layered (Ours)':<28} {avg_ours_d:>12.4f} {avg_ours_s:>12.4f}")
            print(f"\n  Gain vs Baseline: DinoScore {gain_dino:+.1f}% | SSIM {gain_ssim:+.1f}%")
            print(f"  Head-to-head Win Rate: Wins={wins} | Losses={losses} | Ties={ties}")
            if (wins + losses) > 0:
                print(f"  Win Rate (excl. ties): {100 * wins / (wins + losses):.1f}%")

    print("=" * 70)

    # Save to CSV
    csv_path = results_dir / "progressive_layered_benchmark.csv"
    fieldnames = [
        "Sample", "Ours_Dino", "Ours_SSIM", "Ours_LPIPS", "Ours_MSE", "Ours_Chars", "Render",
        "Layer1_Elements", "Layer2_Elements", "Layer3_Elements", "Total_Elements",
    ]
    if baseline_data:
        fieldnames += ["Base_Dino", "Base_SSIM", "Winner"]

    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nCSV report saved to: {csv_path}")

    # Save Summary JSON
    summary = {
        "samples": n,
        "render_success_rate": round(100 * success_count / n, 2),
        "avg_dino_all": round(avg_dino_all, 4),
        "avg_ssim_all": round(avg_ssim_all, 4),
        "avg_dino_valid": round(avg_dino_valid, 4),
        "avg_ssim_valid": round(avg_ssim_valid, 4),
    }
    if baseline_data and matched:
        summary["baseline_dino"] = round(avg_base_d, 4)
        summary["dino_gain_pct"] = round(gain_dino, 2)
        summary["wins"] = wins
        summary["losses"] = losses
        summary["ties"] = ties

    summary_file = results_dir / "benchmark_summary.json"
    with open(summary_file, mode="w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary JSON saved to: {summary_file}")

    model.unload()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark Progressive Layered SVG Generator")
    parser.add_argument("--samples", type=int, default=20, help="Number of samples to evaluate")
    args = parser.parse_args()

    run_benchmark(num_samples=args.samples)
