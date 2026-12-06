"""
Benchmark: Finetuned QLoRA Model vs Baseline vs Progressive
Evaluates all three approaches on the 100-sample test set.
Outputs CSV report + summary statistics.
"""

import os
import sys
import csv
import gc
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

from src.evaluation.metrics import SVGMetrics
from src.utils.rendering import render_svg_to_image


def load_finetuned_model(checkpoint_dir, device="cuda"):
    """Load the finetuned model with all fixes applied."""
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    model_name = "starvector/starvector-1b-im2svg"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
        llm_int8_skip_modules=["image_encoder", "image_projection"],
    )
    base_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        torch_dtype=torch.float16,
        trust_remote_code=True,
        device_map="auto",
    )

    # Fix lm_head (replace broken Linear4bit with Linear tied to wte)
    inner_tf = base_model.model.svg_transformer.transformer
    if hasattr(inner_tf, 'lm_head') and hasattr(inner_tf, 'transformer'):
        wte = inner_tf.transformer.wte
        new_lm_head = torch.nn.Linear(
            wte.weight.shape[1], wte.weight.shape[0],
            bias=False, device='meta',
        )
        new_lm_head.weight = wte.weight
        inner_tf.lm_head = new_lm_head
        print("  Fixed lm_head (tied to wte)")

    # Force image encoder/projection to float16
    inner = base_model.model
    if hasattr(inner, 'image_encoder'):
        inner.image_encoder = inner.image_encoder.to(dtype=torch.float16)
    if hasattr(inner, 'image_projection'):
        inner.image_projection = inner.image_projection.to(dtype=torch.float16)

    processor = base_model.model.processor
    tokenizer = base_model.model.svg_transformer.tokenizer

    # Load LoRA adapters
    print(f"  Loading LoRA from: {checkpoint_dir}")
    model = PeftModel.from_pretrained(base_model, checkpoint_dir)
    model.eval()

    return model, processor, tokenizer


@torch.no_grad()
def generate_finetuned_svg(model, processor, image, temperature=0.8, max_new_tokens=4096):
    """Generate SVG using the finetuned 2-stage pipeline."""
    import cairosvg
    import io

    if hasattr(model, 'base_model'):
        gen_model = model.base_model.model
    else:
        gen_model = model

    target_img = image.convert("RGB").resize((256, 256))

    # Stage 1: Target + Empty Canvas
    feedback_empty = Image.new("RGB", (256, 256), "white")
    concat_s1 = Image.new('RGB', (512, 256))
    concat_s1.paste(target_img, (0, 0))
    concat_s1.paste(feedback_empty, (256, 0))

    img_t1 = processor(images=concat_s1)["pixel_values"].unsqueeze(0).to(dtype=torch.float16).cuda()
    raw1 = gen_model.model.generate_im2svg({"image": img_t1}, max_length=max_new_tokens, temperature=temperature)[0]

    svg1 = raw1
    if "<svg" in svg1: svg1 = svg1[svg1.index("<svg"):]
    if "</svg>" in svg1: svg1 = svg1[:svg1.index("</svg>") + len("</svg>")]

    # Render Stage 1 for feedback
    try:
        png_data = cairosvg.svg2png(bytestring=svg1.encode('utf-8'), output_width=256, output_height=256)
        feedback_rendered = Image.open(io.BytesIO(png_data)).convert("RGB")
    except Exception:
        feedback_rendered = feedback_empty

    # Stage 2: Target + Rendered Stage 1
    concat_s2 = Image.new('RGB', (512, 256))
    concat_s2.paste(target_img, (0, 0))
    concat_s2.paste(feedback_rendered, (256, 0))

    img_t2 = processor(images=concat_s2)["pixel_values"].unsqueeze(0).to(dtype=torch.float16).cuda()
    raw2 = gen_model.model.generate_im2svg({"image": img_t2}, max_length=max_new_tokens, temperature=temperature)[0]

    svg2 = raw2
    if "<svg" in svg2: svg2 = svg2[svg2.index("<svg"):]
    if "</svg>" in svg2: svg2 = svg2[:svg2.index("</svg>") + len("</svg>")]

    return {
        "stage1_svg": svg1,
        "stage2_svg": svg2,
        "final_svg": svg2,
    }


def run_benchmark(num_samples=100, checkpoint_dir=None):
    dataset_dir = Path(PROJECT_ROOT) / "data" / "raw" / "mini_dataset"
    results_dir = Path(PROJECT_ROOT) / "data" / "results" / "finetuned_eval"
    results_dir.mkdir(parents=True, exist_ok=True)

    if checkpoint_dir is None:
        checkpoint_dir = os.path.join(PROJECT_ROOT, "checkpoints", "qlora_v1", "best_model")

    images_dir = dataset_dir / "images"
    image_files = sorted(list(images_dir.glob("*.png")))[:num_samples]

    if not image_files:
        print(f"No images found in {images_dir}")
        return

    print("=" * 65)
    print("  FINETUNED MODEL BENCHMARK")
    print(f"  Samples: {len(image_files)} | Checkpoint: {checkpoint_dir}")
    print("=" * 65)

    # ── Load finetuned model ──
    print("\n[1/3] Loading finetuned model (4-bit + LoRA)...")
    ft_model, processor, tokenizer = load_finetuned_model(checkpoint_dir)
    vram = torch.cuda.memory_allocated() / 1024**3
    print(f"  Model loaded: {vram:.2f} GB VRAM")

    # ── Load metrics ──
    print("\n[2/3] Loading evaluation metrics...")
    metrics = SVGMetrics(device="cuda")

    # ── Run benchmark ──
    print(f"\n[3/3] Evaluating {len(image_files)} samples...")
    all_results = []
    success_count = 0
    fail_count = 0

    # Also load baseline results if available
    baseline_csv = Path(PROJECT_ROOT) / "data" / "results" / "comprehensive_eval" / "accuracy_report_corrected.csv"
    baseline_data = {}
    if baseline_csv.exists():
        with open(baseline_csv) as f:
            reader = csv.DictReader(f)
            for row in reader:
                baseline_data[row["Sample"]] = row
        print(f"  Loaded {len(baseline_data)} baseline results for comparison")

    pbar = tqdm(total=len(image_files), desc="Benchmarking")
    for img_path in image_files:
        sample_name = img_path.stem
        orig_img = Image.open(str(img_path)).convert("RGB")

        row = {"Sample": sample_name}

        # ── Run finetuned model ──
        try:
            result = generate_finetuned_svg(ft_model, processor, orig_img, temperature=0.8)
            svg = result["final_svg"]
            rendered = render_svg_to_image(svg, 256, 256)

            if rendered is None:
                rendered = Image.new("RGB", (256, 256), "gray")
                row["FT_Render"] = "fail"
                fail_count += 1
            else:
                row["FT_Render"] = "ok"
                success_count += 1

            m = metrics.compute_all(orig_img, rendered, svg)
            row["FT_Dino"] = round(m.get("dino_score", 0) or 0, 4)
            row["FT_SSIM"] = round(m.get("ssim", 0) or 0, 4)
            row["FT_LPIPS"] = round(m.get("lpips", 1) or 1, 4)
            row["FT_MSE"] = round(m.get("mse", 1) or 1, 4)
            row["FT_Tokens"] = len(svg)

            # Save individual SVGs
            svg_dir = results_dir / "svgs"
            svg_dir.mkdir(exist_ok=True)
            with open(svg_dir / f"{sample_name}_ft.svg", "w") as f:
                f.write(svg)

        except Exception as e:
            row["FT_Dino"] = 0.0
            row["FT_SSIM"] = 0.0
            row["FT_LPIPS"] = 1.0
            row["FT_MSE"] = 1.0
            row["FT_Tokens"] = 0
            row["FT_Render"] = "error"
            fail_count += 1

        # ── Pull baseline data if available ──
        if sample_name in baseline_data:
            bd = baseline_data[sample_name]
            row["Base_Dino"] = float(bd.get("Base_Dino", 0))
            row["Base_SSIM"] = float(bd.get("Base_SSIM", 0))
            row["Prog_Dino"] = float(bd.get("Prog_Dino", 0))
            row["Prog_SSIM"] = float(bd.get("Prog_SSIM", 0))

            # Determine winner (Finetuned vs Baseline)
            if row["FT_Dino"] > row["Base_Dino"] + 0.01:
                row["FT_vs_Base"] = "Finetuned"
            elif row["Base_Dino"] > row["FT_Dino"] + 0.01:
                row["FT_vs_Base"] = "Baseline"
            else:
                row["FT_vs_Base"] = "Tie"

            # Determine winner (Finetuned vs Progressive)
            if row["FT_Dino"] > row["Prog_Dino"] + 0.01:
                row["FT_vs_Prog"] = "Finetuned"
            elif row["Prog_Dino"] > row["FT_Dino"] + 0.01:
                row["FT_vs_Prog"] = "Progressive"
            else:
                row["FT_vs_Prog"] = "Tie"

        all_results.append(row)
        pbar.update(1)

        # Periodic VRAM cleanup
        if len(all_results) % 20 == 0:
            torch.cuda.empty_cache()

    pbar.close()

    # ── Compute summary statistics ──
    n = len(all_results)
    ft_dinos = [r["FT_Dino"] for r in all_results]
    ft_ssims = [r["FT_SSIM"] for r in all_results]

    avg_ft_dino = sum(ft_dinos) / n
    avg_ft_ssim = sum(ft_ssims) / n

    # Valid only (non-zero)
    valid = [r for r in all_results if r["FT_Dino"] > 0]
    avg_ft_dino_valid = sum(r["FT_Dino"] for r in valid) / max(1, len(valid))
    avg_ft_ssim_valid = sum(r["FT_SSIM"] for r in valid) / max(1, len(valid))

    print("\n" + "=" * 65)
    print(" FINETUNED MODEL RESULTS ".center(65, "="))
    print("=" * 65)
    print(f"  Samples evaluated:   {n}")
    print(f"  Render success:      {success_count}/{n} ({100*success_count/n:.1f}%)")
    print(f"  Render failures:     {fail_count}/{n}")
    print(f"")
    print(f"  FT DinoScore (all):   {avg_ft_dino:.4f}")
    print(f"  FT SSIM (all):        {avg_ft_ssim:.4f}")
    print(f"  FT DinoScore (valid): {avg_ft_dino_valid:.4f}  ({len(valid)} samples)")
    print(f"  FT SSIM (valid):      {avg_ft_ssim_valid:.4f}")

    # Compare with baseline if available
    if baseline_data:
        base_dinos = [r.get("Base_Dino", 0) for r in all_results if "Base_Dino" in r]
        prog_dinos = [r.get("Prog_Dino", 0) for r in all_results if "Prog_Dino" in r]

        if base_dinos:
            avg_base = sum(base_dinos) / len(base_dinos)
            avg_prog = sum(prog_dinos) / len(prog_dinos)

            ft_vs_base_wins = sum(1 for r in all_results if r.get("FT_vs_Base") == "Finetuned")
            ft_vs_base_loss = sum(1 for r in all_results if r.get("FT_vs_Base") == "Baseline")
            ft_vs_base_tie = sum(1 for r in all_results if r.get("FT_vs_Base") == "Tie")

            ft_vs_prog_wins = sum(1 for r in all_results if r.get("FT_vs_Prog") == "Finetuned")
            ft_vs_prog_loss = sum(1 for r in all_results if r.get("FT_vs_Prog") == "Progressive")
            ft_vs_prog_tie = sum(1 for r in all_results if r.get("FT_vs_Prog") == "Tie")

            print(f"\n{'─' * 65}")
            print(f"  COMPARISON (DinoScore averages):")
            print(f"    Baseline:     {avg_base:.4f}")
            print(f"    Progressive:  {avg_prog:.4f}")
            print(f"    Finetuned:    {avg_ft_dino:.4f}  {'⬆' if avg_ft_dino > avg_base else '⬇'}")
            print(f"\n  FT vs Baseline:    W={ft_vs_base_wins} L={ft_vs_base_loss} T={ft_vs_base_tie}")
            print(f"  FT vs Progressive: W={ft_vs_prog_wins} L={ft_vs_prog_loss} T={ft_vs_prog_tie}")

    print("=" * 65)

    # ── Save CSV ──
    csv_path = results_dir / "finetuned_benchmark.csv"
    fieldnames = ["Sample", "FT_Dino", "FT_SSIM", "FT_LPIPS", "FT_MSE", "FT_Tokens", "FT_Render"]
    if baseline_data:
        fieldnames += ["Base_Dino", "Base_SSIM", "Prog_Dino", "Prog_SSIM", "FT_vs_Base", "FT_vs_Prog"]

    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        writer.writeheader()
        writer.writerows(all_results)
    print(f"\nCSV saved: {csv_path}")

    # ── Save summary JSON ──
    summary = {
        "total_samples": n,
        "render_success": success_count,
        "render_failures": fail_count,
        "avg_dino_all": round(avg_ft_dino, 4),
        "avg_ssim_all": round(avg_ft_ssim, 4),
        "avg_dino_valid": round(avg_ft_dino_valid, 4),
        "avg_ssim_valid": round(avg_ft_ssim_valid, 4),
    }
    if baseline_data and base_dinos:
        summary["baseline_avg_dino"] = round(avg_base, 4)
        summary["progressive_avg_dino"] = round(avg_prog, 4)
        summary["ft_vs_base"] = {"win": ft_vs_base_wins, "loss": ft_vs_base_loss, "tie": ft_vs_base_tie}
        summary["ft_vs_prog"] = {"win": ft_vs_prog_wins, "loss": ft_vs_prog_loss, "tie": ft_vs_prog_tie}

    summary_path = results_dir / "finetuned_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved: {summary_path}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Benchmark Finetuned StarVector")
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    run_benchmark(num_samples=args.samples, checkpoint_dir=args.checkpoint)
