"""
Benchmark: Closed-Loop Layered Architecture v2 vs. StarVector Baseline.
Direct side-by-side live execution on identical cleaned target images (RGBA composited cleanly onto white).

Uses two-phase GPU execution to prevent 4GB VRAM contention/PCIe swapping:
  Phase 1: StarVector-1B generates Baseline & Closed-Loop Layered SVGs for all samples → unloads model.
  Phase 2: DINOv2 / SSIM / LPIPS evaluates all rendered outputs & saves comparison grids.

Usage:
    python -m src.evaluation.benchmark_closed_loop --samples 20
"""

import os
import sys
import csv
import json
import warnings
from pathlib import Path

from PIL import Image
from tqdm import tqdm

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
from src.utils.rendering import load_raster_target, render_svg_to_image, save_comparison_grid
from src.data.svg_utils import fix_incomplete_svg


def _safe_metric(val, default: float) -> float:
    return float(val) if val is not None else default


def run_benchmark(num_samples: int = 20, checkpoint: str = None):
    dataset_dir = Path(PROJECT_ROOT) / "data" / "raw" / "mini_dataset" / "images"
    results_dir = Path(PROJECT_ROOT) / "data" / "results" / "closed_loop_eval_20"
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
    print("  ARCHITECTURE V2 BENCHMARK: CLOSED-LOOP LAYERED vs. BASELINE")
    print(f"  Evaluating {len(image_files)} samples (RGBA composited on white)")
    if checkpoint:
        print(f"  Using LoRA/RLRF Adapter: {checkpoint}")
    print("=" * 75)

    # -----------------------------------------------------------------
    # PHASE 1: SVG GENERATION (Full 4GB VRAM dedicated to StarVector-1B)
    # -----------------------------------------------------------------
    print("\n[Phase 1/2] Loading StarVector-1B for generation...")
    model = StarVectorWrapper(device="cuda", lora_checkpoint=checkpoint)
    model.load()

    generator = ClosedLoopLayeredGenerator(
        model=model,
        num_layers=3,
        metrics_evaluator=None,
        quality_threshold=0.92,
        use_dual_encoding=True,
    )

    generated_records = []
    for img_path in tqdm(image_files, desc="Phase 1: Generating SVGs", unit="sample"):
        sample_name = img_path.stem
        orig_img = load_raster_target(str(img_path))

        rec = {
            "Sample": sample_name,
            "img_path": str(img_path),
            "base_svg": "",
            "ours_svg": "",
            "Ours_L1_Elems": 0,
            "Ours_L2_Elems": 0,
            "Ours_L3_Elems": 0,
            "Ours_Total_Elems": 0,
        }

        # A. Baseline StarVector (Single Blind Pass)
        try:
            base_raw = model.generate_svg(orig_img, temperature=0.8, max_new_tokens=2048, num_samples=1)[0]
            base_svg = fix_incomplete_svg(base_raw)
        except Exception:
            base_svg = ""
        rec["base_svg"] = base_svg
        with open(svg_dir / f"{sample_name}_baseline.svg", "w", encoding="utf-8") as f:
            f.write(base_svg)

        # B. Architecture v2 Closed-Loop Layered (Ours)
        try:
            ours_res = generator.generate(orig_img, verbose=False)
            ours_svg = ours_res["layered_svg"]
            layers_info = ours_res.get("layers", [])
            rec["Ours_L1_Elems"] = len(layers_info[0]["elements"]) if len(layers_info) > 0 else 0
            rec["Ours_L2_Elems"] = len(layers_info[1]["elements"]) if len(layers_info) > 1 else 0
            rec["Ours_L3_Elems"] = len(layers_info[2]["elements"]) if len(layers_info) > 2 else 0
            rec["Ours_Total_Elems"] = rec["Ours_L1_Elems"] + rec["Ours_L2_Elems"] + rec["Ours_L3_Elems"]
        except Exception:
            ours_svg = ""
        rec["ours_svg"] = ours_svg
        with open(svg_dir / f"{sample_name}_ours_closed_loop.svg", "w", encoding="utf-8") as f:
            f.write(ours_svg)

        generated_records.append(rec)

    # Unload StarVector before loading evaluation backbones
    model.unload()

    # -----------------------------------------------------------------
    # PHASE 2: METRIC EVALUATION & VISUAL GRIDS (DINOv2 / SSIM / LPIPS)
    # -----------------------------------------------------------------
    print("\n[Phase 2/2] Running DINOv2 / SSIM / LPIPS evaluation...")
    metrics = SVGMetrics(device="cuda")

    all_results = []
    ours_wins = 0
    base_wins = 0
    ties = 0

    for rec in tqdm(generated_records, desc="Phase 2: Evaluating", unit="sample"):
        sample_name = rec["Sample"]
        orig_img = load_raster_target(rec["img_path"])
        base_svg = rec["base_svg"]
        ours_svg = rec["ours_svg"]

        row = {
            "Sample": sample_name,
            "Base_Render": "fail",
            "Base_Dino": 0.0,
            "Base_SSIM": 0.0,
            "Base_LPIPS": 1.0,
            "Base_MSE": 1.0,
            "Base_Chars": len(base_svg),
            "Ours_L1_Elems": rec["Ours_L1_Elems"],
            "Ours_L2_Elems": rec["Ours_L2_Elems"],
            "Ours_L3_Elems": rec["Ours_L3_Elems"],
            "Ours_Total_Elems": rec["Ours_Total_Elems"],
            "Ours_Render": "fail",
            "Ours_Dino": 0.0,
            "Ours_SSIM": 0.0,
            "Ours_LPIPS": 1.0,
            "Ours_MSE": 1.0,
            "Ours_Chars": len(ours_svg),
        }

        base_render = render_svg_to_image(base_svg, 256, 256) if base_svg else None
        if base_render is not None:
            row["Base_Render"] = "ok"
            bm = metrics.compute_all(orig_img, base_render, base_svg)
            row["Base_Dino"] = round(_safe_metric(bm.get("dino_score"), 0.0), 4)
            row["Base_SSIM"] = round(_safe_metric(bm.get("ssim"), 0.0), 4)
            row["Base_LPIPS"] = round(_safe_metric(bm.get("lpips"), 1.0), 4)
            row["Base_MSE"] = round(_safe_metric(bm.get("mse"), 1.0), 4)
        else:
            base_render = Image.new("RGB", (256, 256), "gray")

        ours_render = render_svg_to_image(ours_svg, 256, 256) if ours_svg else None
        if ours_render is not None:
            row["Ours_Render"] = "ok"
            om = metrics.compute_all(orig_img, ours_render, ours_svg)
            row["Ours_Dino"] = round(_safe_metric(om.get("dino_score"), 0.0), 4)
            row["Ours_SSIM"] = round(_safe_metric(om.get("ssim"), 0.0), 4)
            row["Ours_LPIPS"] = round(_safe_metric(om.get("lpips"), 1.0), 4)
            row["Ours_MSE"] = round(_safe_metric(om.get("mse"), 1.0), 4)
        else:
            ours_render = Image.new("RGB", (256, 256), "gray")

        diff = row["Ours_Dino"] - row["Base_Dino"]
        if diff > 0.01:
            row["Winner"] = "Ours (Closed-Loop)"
            ours_wins += 1
        elif diff < -0.01:
            row["Winner"] = "Baseline"
            base_wins += 1
        else:
            row["Winner"] = "Tie"
            ties += 1

        all_results.append(row)

        save_comparison_grid(
            images=[orig_img, base_render, ours_render],
            labels=[
                "Target Raster I",
                f"Baseline StarVector\nDino: {row['Base_Dino']:.2f} | SSIM: {row['Base_SSIM']:.2f}",
                f"Closed-Loop Layered (Ours)\nDino: {row['Ours_Dino']:.2f} | SSIM: {row['Ours_SSIM']:.2f}",
            ],
            output_path=str(grids_dir / f"{sample_name}_comparison.png"),
        )

    # -----------------------------------------------------------------
    # SUMMARY REPORT
    # -----------------------------------------------------------------
    n = len(all_results)
    avg_base_d = sum(r["Base_Dino"] for r in all_results) / n
    avg_ours_d = sum(r["Ours_Dino"] for r in all_results) / n
    avg_base_s = sum(r["Base_SSIM"] for r in all_results) / n
    avg_ours_s = sum(r["Ours_SSIM"] for r in all_results) / n
    avg_base_l = sum(r["Base_LPIPS"] for r in all_results) / n
    avg_ours_l = sum(r["Ours_LPIPS"] for r in all_results) / n

    base_ok = sum(1 for r in all_results if r["Base_Render"] == "ok")
    ours_ok = sum(1 for r in all_results if r["Ours_Render"] == "ok")

    gain_dino = (avg_ours_d - avg_base_d) / max(avg_base_d, 1e-6) * 100
    gain_ssim = (avg_ours_s - avg_base_s) / max(avg_base_s, 1e-6) * 100
    decisive_matches = ours_wins + base_wins
    win_rate = (100 * ours_wins / decisive_matches) if decisive_matches > 0 else 0.0

    print("\n" + "=" * 75)
    print(f" CLOSED-LOOP LAYERED BENCHMARK RESULTS ({n} SAMPLES) ".center(75, "="))
    print("=" * 75)
    print(f"  {'Metric':<25} {'Baseline (StarVector)':>22} {'Closed-Loop Layered (Ours)':>25}")
    print(f"  {'─'*25} {'─'*22} {'─'*25}")
    print(f"  {'DinoScore (Mean)':<25} {avg_base_d:>22.4f} {avg_ours_d:>25.4f}  ({gain_dino:+.1f}%)")
    print(f"  {'SSIM (Structural)':<25} {avg_base_s:>22.4f} {avg_ours_s:>25.4f}  ({gain_ssim:+.1f}%)")
    print(f"  {'LPIPS (Lower better)':<25} {avg_base_l:>22.4f} {avg_ours_l:>25.4f}")
    print(f"  {'Render Success':<25} {f'{base_ok}/{n} ({100*base_ok/n:.0f}%)':>22} {f'{ours_ok}/{n} ({100*ours_ok/n:.0f}%)':>25}")
    print(f"\n  Head-to-Head Record: Ours Wins={ours_wins} | Baseline Wins={base_wins} | Ties={ties}")
    print(f"  Win Rate (excl. ties): {win_rate:.1f}%")
    print("=" * 75)

    csv_path = results_dir / "closed_loop_benchmark_20.csv"
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_results[0].keys()))
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nCSV results saved to: {csv_path}")

    summary_path = results_dir / "closed_loop_summary_20.json"
    with open(summary_path, mode="w", encoding="utf-8") as f:
        json.dump(
            {
                "samples": n,
                "baseline": {
                    "dino": round(avg_base_d, 4),
                    "ssim": round(avg_base_s, 4),
                    "lpips": round(avg_base_l, 4),
                    "render_ok": base_ok,
                },
                "ours_closed_loop": {
                    "dino": round(avg_ours_d, 4),
                    "ssim": round(avg_ours_s, 4),
                    "lpips": round(avg_ours_l, 4),
                    "render_ok": ours_ok,
                },
                "gains": {"dino_gain_pct": round(gain_dino, 2), "ssim_gain_pct": round(gain_ssim, 2)},
                "record": {
                    "ours_wins": ours_wins,
                    "base_wins": base_wins,
                    "ties": ties,
                    "win_rate_pct": round(win_rate, 2),
                },
            },
            f,
            indent=2,
        )
    print(f"Summary JSON saved to: {summary_path}")
    print(f"Visual grids saved to: {grids_dir}/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark Closed-Loop Architecture v2 vs Baseline")
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--checkpoint", default=None, help="Optional path to LoRA/RLRF checkpoint")
    args = parser.parse_args()

    run_benchmark(num_samples=args.samples, checkpoint=args.checkpoint)
