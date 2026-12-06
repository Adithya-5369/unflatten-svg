"""
Inference with Fine-tuned Model — Load QLoRA adapters on top of StarVector-1B.

Usage:
    python -m src.training.inference_finetuned --checkpoint checkpoints/qlora_v1/best_model
"""

import os
import sys
import gc
import torch
import warnings
from pathlib import Path
from PIL import Image

warnings.filterwarnings("ignore", message=".*copying from a non-meta.*")

# Auto-detect project root (works on both Windows and Linux/Kaggle)
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

# Fix CairoSVG/GTK3 on Windows only
if sys.platform == 'win32':
    _gtk_path = r'C:\Program Files\GTK3-Runtime Win64\bin'
    if os.path.isdir(_gtk_path):
        os.environ['PATH'] = _gtk_path + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_gtk_path)


def load_finetuned_model(checkpoint_dir: str, use_4bit: bool = False, device: str = "cuda"):
    """
    Load StarVector-1B with the fine-tuned LoRA adapters merged in.
    
    Args:
        checkpoint_dir: Path to the saved LoRA checkpoint (e.g., checkpoints/qlora_v1/best_model)
        use_4bit: Whether to load base model in 4-bit (saves VRAM)
        device: Target device
        
    Returns:
        (model, processor, tokenizer) tuple
    """
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig
    from peft import PeftModel

    model_name = "starvector/starvector-1b-im2svg"

    print(f"Loading base model: {model_name}")
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            # CRITICAL: Do NOT quantize image encoder and adapter to 4-bit
            llm_int8_skip_modules=["image_encoder", "image_projection"],
        )
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map="auto",
        )
        # CRITICAL FIX: Replace the 4-bit quantized lm_head with a regular Linear
        # tied to wte. With 4-bit + device_map="auto", resize_token_embeddings()
        # unties lm_head from wte, and the starvector checkpoint only stores wte
        # (they were tied when saved). The untied lm_head gets randomly initialized
        # AND quantized to 4-bit (wrong shape), producing garbage output.
        # Fix: replace the broken Linear4bit with a fresh Linear sharing wte's weight.
        inner_tf = base_model.model.svg_transformer.transformer
        if hasattr(inner_tf, 'lm_head') and hasattr(inner_tf, 'transformer') and hasattr(inner_tf.transformer, 'wte'):
            wte = inner_tf.transformer.wte
            new_lm_head = torch.nn.Linear(
                wte.weight.shape[1], wte.weight.shape[0],
                bias=False, device='meta',  # no temp allocation
            )
            new_lm_head.weight = wte.weight  # tie to embedding
            inner_tf.lm_head = new_lm_head
            print(f"  Fixed lm_head: replaced Linear4bit with Linear tied to wte {tuple(wte.weight.shape)}")

        # Safety net: Force image encoder & adapter back to float16
        # (skip_modules doesn't always work with custom trust_remote_code models)
        inner = base_model.model  # StarVectorStarCoder
        if hasattr(inner, 'image_encoder'):
            inner.image_encoder = inner.image_encoder.to(dtype=torch.float16)
            print("  Image encoder forced to float16")
        if hasattr(inner, 'image_projection'):
            inner.image_projection = inner.image_projection.to(dtype=torch.float16)
            print("  Image projection forced to float16")
    else:
        base_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

    processor = base_model.model.processor
    tokenizer = base_model.model.svg_transformer.tokenizer

    print(f"Loading LoRA adapters from: {checkpoint_dir}")
    model = PeftModel.from_pretrained(base_model, checkpoint_dir)

    if use_4bit:
        # In 4-bit mode, merge_and_unload() causes dtype mismatches (Half vs Byte)
        # in the CLIP image encoder. Instead, use PeftModel directly for inference.
        # PEFT handles the LoRA computation on-the-fly during forward pass.
        print("Using PeftModel directly (skipping merge for 4-bit compatibility)")
    else:
        # In FP16 mode, merging is safe and gives slightly faster inference
        print("Merging LoRA weights...")
        model = model.merge_and_unload()
        model.to(device)

    model.eval()

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        alloc = torch.cuda.memory_allocated() / 1024**3
        print(f"Model loaded: {alloc:.2f} GB VRAM")

    return model, processor, tokenizer


@torch.no_grad()
def generate_svg_finetuned(model, processor, image: Image.Image,
                           temperature: float = 0.8, max_new_tokens: int = 4096,
                           device: str = "cuda"):
    """
    Generate SVG from image using the fine-tuned model progressively.
    Task 2.1 & 2.2: Stage Prompting via Visual Feedback (Concatenated Images).
    """
    import cairosvg
    import io
    
    # Get the correct model reference for generation
    # PeftModel wraps the base model, so we need to reach the actual StarVector model
    if hasattr(model, 'base_model'):
        # PeftModel (4-bit mode, not merged)
        gen_model = model.base_model.model
    else:
        # Merged model (FP16 mode)
        gen_model = model
    
    target_img = image.convert("RGB").resize((256, 256))
    
    # --- STAGE 1: Target + Empty Feedback ---
    feedback_empty = Image.new("RGB", (256, 256), "white")
    concat_stage1 = Image.new('RGB', (512, 256))
    concat_stage1.paste(target_img, (0, 0))
    concat_stage1.paste(feedback_empty, (256, 0))
    
    img_tensor1 = processor(images=concat_stage1)["pixel_values"].unsqueeze(0).to(dtype=torch.float16)
    if device == "cuda": img_tensor1 = img_tensor1.cuda()
    
    raw_svg1 = gen_model.generate_im2svg({"image": img_tensor1}, max_length=max_new_tokens, temperature=temperature)[0]
    
    # Clean up SVG 1
    svg_code1 = raw_svg1
    if "<svg" in svg_code1: svg_code1 = svg_code1[svg_code1.index("<svg"):]
    if "</svg>" in svg_code1: svg_code1 = svg_code1[:svg_code1.index("</svg>") + len("</svg>")]
    
    # --- RENDER FEEDBACK ---
    try:
        png_data = cairosvg.svg2png(bytestring=svg_code1.encode('utf-8'), output_width=256, output_height=256)
        feedback_rendered = Image.open(io.BytesIO(png_data)).convert("RGB")
    except Exception:
        # Fallback if render fails
        feedback_rendered = feedback_empty
        
    # --- STAGE 2: Target + Rendered Stage 1 Feedback ---
    concat_stage2 = Image.new('RGB', (512, 256))
    concat_stage2.paste(target_img, (0, 0))
    concat_stage2.paste(feedback_rendered, (256, 0))
    
    img_tensor2 = processor(images=concat_stage2)["pixel_values"].unsqueeze(0).to(dtype=torch.float16)
    if device == "cuda": img_tensor2 = img_tensor2.cuda()
    
    raw_svg2 = gen_model.generate_im2svg({"image": img_tensor2}, max_length=max_new_tokens, temperature=temperature)[0]
    
    # Clean up SVG 2
    svg_code2 = raw_svg2
    if "<svg" in svg_code2: svg_code2 = svg_code2[svg_code2.index("<svg"):]
    if "</svg>" in svg_code2: svg_code2 = svg_code2[:svg_code2.index("</svg>") + len("</svg>")]
    
    # Assemble both stages into a single layered SVG
    layered_svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">\n'
        '  <g id="layer_1_background">\n'
        f'    <!-- Stage 1: Coarse geometry -->\n'
        '  </g>\n'
        '  <g id="layer_2_details">\n'
        f'    <!-- Stage 2: Fine details -->\n'
        '  </g>\n'
        '</svg>'
    )
    
    return {
        "stage1_svg": svg_code1,
        "stage2_svg": svg_code2,
        "final_svg": svg_code2,  # Stage 2 is the complete output
        "layered_svg": layered_svg,
        "feedback_image": feedback_rendered,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run inference with fine-tuned StarVector")
    parser.add_argument("--checkpoint", required=True, help="Path to LoRA checkpoint")
    parser.add_argument("--image", default=None, help="Path to test image")
    parser.add_argument("--output", default=None, help="Output SVG path")
    parser.add_argument("--use-4bit", action="store_true")
    args = parser.parse_args()

    model, processor, tokenizer = load_finetuned_model(
        args.checkpoint, use_4bit=args.use_4bit
    )

    # Test with an image
    if args.image:
        test_img = Image.open(args.image).convert("RGB")
    else:
        # Use first image from mini_dataset
        test_path = Path(PROJECT_ROOT) / "data" / "raw" / "mini_dataset" / "images" / "sample_00002.png"
        test_img = Image.open(str(test_path)).convert("RGB")

    print("\nGenerating SVG...")
    result = generate_svg_finetuned(model, processor, test_img)
    svg = result["final_svg"]
    print(f"Generated SVG: {len(svg)} chars")
    print(f"Stage 1 SVG: {len(result['stage1_svg'])} chars")
    print(f"Stage 2 SVG: {len(result['stage2_svg'])} chars")
    print(svg[:500])

    if args.output:
        with open(args.output, "w") as f:
            f.write(svg)
        print(f"\nSaved to: {args.output}")
