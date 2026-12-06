"""
QLoRA Fine-tuning Script for StarVector-1B.

Fine-tunes the StarCoder LLM backbone of StarVector-1B using QLoRA (4-bit quantized base + FP16 LoRA adapters).

Architecture:
    Image → CLIP Encoder (frozen) → Adapter/Projection (frozen) → StarCoder LLM (LoRA trainable) → SVG tokens

Key design decisions:
    1. Only the LLM (StarCoder-1B) gets LoRA adapters — image encoder + adapter stay frozen
    2. 4-bit quantization of the base model keeps VRAM under 10 GB (fits Colab T4 16GB)
    3. LoRA rank=16 trains only ~10M params out of 1B (1%)
    4. Gradient checkpointing further reduces memory

Usage:
    # On Colab/Kaggle T4 (16GB VRAM):
    python -m src.training.train_qlora --epochs 3 --batch-size 1 --grad-accum 8

    # Local RTX 3050 (4GB VRAM) — just for validation/testing:
    python -m src.training.train_qlora --epochs 1 --batch-size 1 --grad-accum 4 --max-samples 50
"""

import os
import sys
import gc
import json
import math
import time
import warnings
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore", message=".*copying from a non-meta.*")
warnings.filterwarnings("ignore", message=".*torch_dtype.*deprecated.*")

# Auto-detect project root (works on both Windows and Linux/Kaggle)
from pathlib import Path as _Path
PROJECT_ROOT = str(_Path(__file__).resolve().parent.parent.parent)
sys.path.insert(0, PROJECT_ROOT)

# Fix CairoSVG/GTK3 on Windows only
if sys.platform == 'win32':
    _gtk_path = r'C:\Program Files\GTK3-Runtime Win64\bin'
    if os.path.isdir(_gtk_path):
        os.environ['PATH'] = _gtk_path + os.pathsep + os.environ.get('PATH', '')
        if hasattr(os, 'add_dll_directory'):
            os.add_dll_directory(_gtk_path)


def collate_fn(batch):
    """Custom collate: stack image tensors, keep SVG strings as list."""
    images = torch.stack([item["image"] for item in batch])
    svgs = [item["svg"] for item in batch]
    stages = [item["stage"] for item in batch]
    return {"image": images, "svg": svgs, "stage": stages}


def train_qlora(
    data_dir: str = None,
    output_dir: str = None,
    model_name: str = "starvector/starvector-1b-im2svg",
    epochs: int = 3,
    batch_size: int = 1,
    grad_accum: int = 8,
    learning_rate: float = 2e-4,
    lora_rank: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    max_svg_tokens: int = 4096,
    progressive: bool = True,
    use_4bit: bool = True,
    max_samples: int = -1,
    save_steps: int = 200,
    warmup_steps: int = 50,
    log_steps: int = 10,
):
    """
    Main QLoRA fine-tuning function.
    """
    if data_dir is None:
        data_dir = os.path.join(PROJECT_ROOT, "data", "raw", "mini_dataset")
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, "checkpoints", "qlora_v1")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print("  STARVECTOR-1B QLoRA FINE-TUNING")
    print("=" * 60)
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        free, total = torch.cuda.mem_get_info()
        print(f"  VRAM: {free/1024**3:.1f}/{total/1024**3:.1f} GB free")
    print(f"  LoRA rank: {lora_rank}, alpha: {lora_alpha}")
    print(f"  Quantization: {'4-bit (QLoRA)' if use_4bit else 'FP16 (LoRA)'}")
    print(f"  Epochs: {epochs}, Batch: {batch_size}, Grad Accum: {grad_accum}")
    print(f"  Effective batch size: {batch_size * grad_accum}")
    print(f"  Learning rate: {learning_rate}")
    print(f"  Progressive data: {progressive}")
    print("=" * 60)

    # ──────────────────────────────────────────────────────────
    # 1. LOAD MODEL (with optional 4-bit quantization)
    # ──────────────────────────────────────────────────────────
    print("\n[1/5] Loading StarVector-1B model...")

    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=["image_encoder", "image_projection"],
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            trust_remote_code=True,
            device_map="auto",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )
        model.to(device)

    processor = model.model.processor
    tokenizer = model.model.svg_transformer.tokenizer

    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024**3
        print(f"  Base model loaded: {alloc:.2f} GB VRAM")

    # ──────────────────────────────────────────────────────────
    # 2. APPLY LoRA ADAPTERS
    # ──────────────────────────────────────────────────────────
    from peft import LoraConfig, get_peft_model, TaskType

    if use_4bit:
        # Manual equivalent of prepare_model_for_kbit_training()
        # (The built-in version fails because StarVectorForCausalLM 
        #  doesn't implement get_input_embeddings)
        
        # 1. Disable input/output caching (incompatible with gradient checkpointing)
        model.config.use_cache = False
        
        # 2. Enable gradient checkpointing on the LLM backbone
        try:
            model.model.model.svg_transformer.transformer.gradient_checkpointing_enable()
            print("  Gradient checkpointing enabled on StarCoder LLM")
        except Exception as e:
            print(f"  Gradient checkpointing skipped: {e}")
        
        # 4. Ensure all parameters accept gradients through the graph
        for param in model.parameters():
            if param.dtype in (torch.float16, torch.bfloat16):
                param.data = param.data.float()  # Upcast for stable training
                # Actually keep in half for memory, peft handles this
                param.data = param.data.half()

    # Identify the target modules in StarCoder (GPTBigCode architecture)
    # The LLM is at: model.model.svg_transformer.transformer
    # Attention layers: transformer.h[i].attn.c_attn, transformer.h[i].attn.c_proj
    # MLP layers: transformer.h[i].mlp.c_fc, transformer.h[i].mlp.c_proj
    lora_config = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=[
            "c_attn",      # Attention QKV projection
            "c_proj",      # Attention output projection
            "c_fc",        # MLP first layer (only in attention blocks)
        ],
        modules_to_save=None,  # Don't modify image encoder or adapter
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Freeze image encoder and adapter explicitly
    for name, param in model.named_parameters():
        if "image_encoder" in name or "image_projection" in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"  Trainable: {trainable:,} / {total_params:,} ({100*trainable/total_params:.2f}%)")

    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024**3
        print(f"  After LoRA: {alloc:.2f} GB VRAM")

    # ──────────────────────────────────────────────────────────
    # 3. PREPARE DATASET
    # ──────────────────────────────────────────────────────────
    print("\n[3/5] Loading training data...")

    from src.training.prepare_data import SVGFineTuneDataset

    train_dataset = SVGFineTuneDataset(
        data_dir=data_dir,
        processor=processor,
        max_svg_tokens=max_svg_tokens,
        progressive=progressive,
        split="train",
    )

    val_dataset = SVGFineTuneDataset(
        data_dir=data_dir,
        processor=processor,
        max_svg_tokens=max_svg_tokens,
        progressive=progressive,
        split="val",
    )

    if max_samples > 0:
        train_dataset.samples = train_dataset.samples[:max_samples]
        val_dataset.samples = val_dataset.samples[:max(10, max_samples // 10)]
        print(f"  Limited to {len(train_dataset)} train / {len(val_dataset)} val samples")

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
        pin_memory=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=0,
    )

    # ──────────────────────────────────────────────────────────
    # 4. SETUP OPTIMIZER & SCHEDULER
    # ──────────────────────────────────────────────────────────
    print("\n[4/5] Setting up optimizer...")

    from torch.optim import AdamW
    from transformers import get_cosine_schedule_with_warmup

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=learning_rate,
        weight_decay=0.01,
        betas=(0.9, 0.999),
    )

    total_steps = len(train_loader) * epochs // grad_accum
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    print(f"  Total optimization steps: {total_steps}")
    print(f"  Warmup steps: {warmup_steps}")

    # ──────────────────────────────────────────────────────────
    # 5. TRAINING LOOP
    # ──────────────────────────────────────────────────────────
    print("\n[5/5] Starting training...")
    print("=" * 60)

    # Save training config
    config = {
        "model_name": model_name,
        "epochs": epochs,
        "batch_size": batch_size,
        "grad_accum": grad_accum,
        "effective_batch_size": batch_size * grad_accum,
        "learning_rate": learning_rate,
        "lora_rank": lora_rank,
        "lora_alpha": lora_alpha,
        "lora_dropout": lora_dropout,
        "max_svg_tokens": max_svg_tokens,
        "progressive": progressive,
        "use_4bit": use_4bit,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "total_steps": total_steps,
    }
    with open(output_path / "training_config.json", "w") as f:
        json.dump(config, f, indent=2)

    model.train()
    global_step = 0
    best_val_loss = float("inf")
    training_log = []

    for epoch in range(epochs):
        epoch_loss = 0.0
        epoch_steps = 0
        optimizer.zero_grad()

        pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch+1}/{epochs}",
            total=len(train_loader),
        )

        for step, batch in enumerate(pbar):
            try:
                # Move image to device
                batch["image"] = batch["image"].to(device, dtype=torch.float16)

                # Forward pass through StarVector's native training pipeline
                # Navigate the PEFT-wrapped model hierarchy:
                #   PeftModel -> base_model (StarVectorForCausalLM) -> model (StarVectorStarCoder)
                inner_model = model.base_model.model.model if hasattr(model, 'base_model') else model.model.model
                loss = inner_model.forward(batch)

                loss = loss / grad_accum
                loss.backward()

                epoch_loss += loss.item() * grad_accum
                epoch_steps += 1

                if (step + 1) % grad_accum == 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1

                    if global_step % log_steps == 0:
                        avg_loss = epoch_loss / epoch_steps
                        lr = scheduler.get_last_lr()[0]
                        pbar.set_postfix(
                            loss=f"{avg_loss:.4f}",
                            lr=f"{lr:.2e}",
                            step=global_step,
                        )
                        training_log.append({
                            "step": global_step,
                            "epoch": epoch + 1,
                            "loss": avg_loss,
                            "lr": lr,
                        })

                    if global_step % save_steps == 0:
                        # Save checkpoint
                        ckpt_dir = output_path / f"checkpoint-{global_step}"
                        model.save_pretrained(str(ckpt_dir))
                        print(f"\n  Checkpoint saved: {ckpt_dir}")

            except RuntimeError as e:
                if "out of memory" in str(e):
                    print(f"\n  [WARNING] OOM at step {step}! Clearing cache...")
                    torch.cuda.empty_cache()
                    gc.collect()
                    optimizer.zero_grad()
                    continue
                else:
                    raise e

        # End of epoch
        avg_train_loss = epoch_loss / max(1, epoch_steps)
        print(f"\n  Epoch {epoch+1} train loss: {avg_train_loss:.4f}")

        # Validation
        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating", leave=False):
                try:
                    batch["image"] = batch["image"].to(device, dtype=torch.float16)
                    val_inner = model.base_model.model.model if hasattr(model, 'base_model') else model.model.model
                    loss = val_inner.forward(batch)
                    val_loss += loss.item()
                    val_steps += 1
                except RuntimeError:
                    torch.cuda.empty_cache()
                    continue

        avg_val_loss = val_loss / max(1, val_steps)
        print(f"  Epoch {epoch+1} val loss: {avg_val_loss:.4f}")

        training_log.append({
            "step": global_step,
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "type": "epoch_end",
        })

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_dir = output_path / "best_model"
            model.save_pretrained(str(best_dir))
            print(f"  ✓ New best model saved! Val loss: {best_val_loss:.4f}")

        model.train()

    # ──────────────────────────────────────────────────────────
    # DONE
    # ──────────────────────────────────────────────────────────
    # Save final model
    final_dir = output_path / "final_model"
    model.save_pretrained(str(final_dir))

    # Save training log
    with open(output_path / "training_log.json", "w") as f:
        json.dump(training_log, f, indent=2)

    print("\n" + "=" * 60)
    print("  TRAINING COMPLETE!")
    print("=" * 60)
    print(f"  Final train loss: {avg_train_loss:.4f}")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Best model: {output_path / 'best_model'}")
    print(f"  Final model: {final_dir}")
    print(f"  Training log: {output_path / 'training_log.json'}")
    print("=" * 60)

    return str(final_dir)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="QLoRA Fine-tuning for StarVector-1B")
    parser.add_argument("--data-dir", default=None, help="Path to mini_dataset")
    parser.add_argument("--output-dir", default=None, help="Path to save checkpoints")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--max-samples", type=int, default=-1, help="Limit training samples (for testing)")
    parser.add_argument("--no-progressive", action="store_true")
    parser.add_argument("--no-4bit", action="store_true", help="Use FP16 instead of 4-bit")
    parser.add_argument("--save-steps", type=int, default=200)

    args = parser.parse_args()

    train_qlora(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        progressive=not args.no_progressive,
        use_4bit=not args.no_4bit,
        max_samples=args.max_samples,
        save_steps=args.save_steps,
    )
