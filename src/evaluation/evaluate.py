"""
Evaluate baseline StarVector on the curated mini dataset.
Computes DinoScore, SSIM, LPIPS, and token length.
"""

import os
import sys
import csv
from pathlib import Path
from PIL import Image
import torch
import warnings
from tqdm import tqdm
import json
import gc

warnings.filterwarnings("ignore", message=".*copying from a non-meta.*")

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

if sys.platform == 'win32':
    _gtk_path = r'C:\Program Files\GTK3-Runtime Win64\bin'
    if os.path.isdir(_gtk_path):
        os.environ['PATH'] = _gtk_path + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_gtk_path)

from src.models.starvector_wrapper import StarVectorWrapper
from src.models.progressive_generator import ProgressiveSVGGenerator
from src.evaluation.metrics import SVGMetrics
from src.utils.rendering import render_svg_to_image

def evaluate_models(num_samples: int = 100):
    dataset_dir = Path(PROJECT_ROOT) / "data" / "raw" / "mini_dataset"
    results_dir = Path(PROJECT_ROOT) / "data" / "results" / "comprehensive_eval"
    results_dir.mkdir(parents=True, exist_ok=True)
    
    images_dir = dataset_dir / "images"
    image_files = sorted(list(images_dir.glob("*.png")))[:num_samples]
    
    if not image_files:
        print(f"No images found in {images_dir}. Did you run download_subset.py?")
        return

    print(f"Evaluating {len(image_files)} samples across BOTH Baseline and Progressive models...")

    # Load Model & Tools
    model = StarVectorWrapper(device="cuda")
    model.load()
    generator = ProgressiveSVGGenerator(model=model, num_stages=3, render_size=256)
    metrics = SVGMetrics(device="cuda")

    all_results = []
    
    pbar = tqdm(total=len(image_files), desc="Benchmarking")
    for img_path in image_files:
        sample_name = img_path.stem
        orig_img = Image.open(str(img_path)).convert("RGB")
        
        row_data = {"Sample": sample_name}
        
        # ---------------------------------------------------------
        # 1. RUN BASELINE
        # ---------------------------------------------------------
        try:
            base_svg = model.generate_svg(image=orig_img, max_new_tokens=2048)[0]
            base_render = render_svg_to_image(base_svg, 256, 256)
            if base_render is None:
                base_render = Image.new("RGB", (256, 256), "gray")
                
            base_metrics = metrics.compute_all(orig_img, base_render, base_svg)
            row_data["Base_Dino"] = round(base_metrics['dino_score'], 4)
            row_data["Base_SSIM"] = round(base_metrics['ssim'], 4)
        except Exception as e:
            row_data["Base_Dino"] = 0.0
            row_data["Base_SSIM"] = 0.0
            
        # ---------------------------------------------------------
        # 2. RUN PROGRESSIVE (Feedback)
        # ---------------------------------------------------------
        try:
            prog_results = generator.generate(orig_img, temperature=0.6, verbose=False)
            prog_render = prog_results['stage_renders'][0]
            if prog_render is None:
                prog_render = Image.new("RGB", (256, 256), "gray")
                
            prog_metrics = metrics.compute_all(orig_img, prog_render, prog_results['final_svg'])
            row_data["Prog_Dino"] = round(prog_metrics['dino_score'], 4)
            row_data["Prog_SSIM"] = round(prog_metrics['ssim'], 4)
        except Exception as e:
            row_data["Prog_Dino"] = 0.0
            row_data["Prog_SSIM"] = 0.0
            
        # Calculate who won (handle ties and both-failed cases)
        if row_data["Prog_Dino"] == row_data["Base_Dino"] and row_data["Prog_SSIM"] == row_data["Base_SSIM"]:
            row_data["Winner"] = "Tie"
        elif row_data["Prog_Dino"] > row_data["Base_Dino"]:
            row_data["Winner"] = "Progressive"
        else:
            row_data["Winner"] = "Baseline"
        
        all_results.append(row_data)
        pbar.update(1)
        
    pbar.close()
    model.unload()

    # Aggregate Results
    if all_results:
        avg_base_dino = sum(r["Base_Dino"] for r in all_results) / len(all_results)
        avg_prog_dino = sum(r["Prog_Dino"] for r in all_results) / len(all_results)
        avg_base_ssim = sum(r["Base_SSIM"] for r in all_results) / len(all_results)
        avg_prog_ssim = sum(r["Prog_SSIM"] for r in all_results) / len(all_results)
        
        print("\n" + "="*50)
        print(" FINAL BENCHMARK AVERAGES ".center(50, "="))
        print(f" Baseline DinoScore:    {avg_base_dino:.4f}")
        print(f" Progressive DinoScore: {avg_prog_dino:.4f}  <--")
        print(f" Baseline SSIM:         {avg_base_ssim:.4f}")
        print(f" Progressive SSIM:      {avg_prog_ssim:.4f}  <--")
        print("="*50)
        
        # Save to CSV for easy spreadsheet/documentation use
        csv_path = results_dir / "accuracy_report.csv"
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["Sample", "Base_Dino", "Base_SSIM", "Prog_Dino", "Prog_SSIM", "Winner"])
            writer.writeheader()
            writer.writerows(all_results)
            
        print(f"\nNeat documentation CSV saved to: {csv_path}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate and Compare Models")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to evaluate")
    args = parser.parse_args()
    
    evaluate_models(num_samples=args.samples)
