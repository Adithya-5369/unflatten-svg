"""
Training Data Preparation for QLoRA Fine-tuning.

Creates training pairs from our curated mini_dataset:
  - Input: Rendered PNG image of an SVG
  - Target: The original SVG code

For the "progressive" aspect, we create MULTI-STAGE training data:
  - Stage 1 target: Simplified SVG (fewer elements)
  - Stage 2 target: Full SVG
  
This teaches the model to generate SVGs in stages, which is our core contribution.
"""

import os
import sys
import json
import random
from pathlib import Path
from typing import List, Dict, Optional

import torch
import numpy as np
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from lxml import etree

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


def simplify_svg(svg_string: str, keep_ratio: float = 0.5) -> Optional[str]:
    """
    Create a simplified version of an SVG by keeping only a fraction of elements.
    Used to create Stage 1 training targets (background / large shapes).
    
    Args:
        svg_string: Full SVG code
        keep_ratio: Fraction of elements to keep (0.0 to 1.0)
    
    Returns:
        Simplified SVG string, or None if parsing fails
    """
    try:
        root = etree.fromstring(svg_string.encode("utf-8"))
    except etree.XMLSyntaxError:
        return None

    # Collect all drawable child elements
    drawable_tags = {"path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text", "use"}
    children = []
    for child in root:
        tag = etree.QName(child.tag).localname if "}" in str(child.tag) else child.tag
        if tag in drawable_tags:
            children.append(child)

    if not children:
        return svg_string  # No drawable elements, return as-is

    # Keep the first N elements (typically background/large shapes come first)
    keep_count = max(1, int(len(children) * keep_ratio))
    
    # Remove elements we don't want to keep
    elements_to_remove = children[keep_count:]
    for elem in elements_to_remove:
        root.remove(elem)

    return etree.tostring(root, encoding="unicode", pretty_print=True)


class SVGFineTuneDataset(Dataset):
    """
    Dataset for QLoRA fine-tuning of StarVector-1B.
    
    Each sample contains:
        - image: Preprocessed image tensor (from processor)
        - svg: Target SVG code string
        - stage_tag: Optional stage prefix ("<stage1>" or "<stage2>")
    
    For progressive training, we create two entries per SVG:
        1. (image, simplified_svg) with tag <stage1>
        2. (image, full_svg) with tag <stage2>
    """

    def __init__(
        self,
        data_dir: str,
        processor,
        max_svg_tokens: int = 4096,
        progressive: bool = True,
        split: str = "train",
        train_ratio: float = 0.9,
    ):
        """
        Args:
            data_dir: Path to mini_dataset directory (with images/ and svgs/ subdirs)
            processor: StarVector's SimpleStarVectorProcessor instance
            max_svg_tokens: Maximum SVG token length (will truncate)
            progressive: If True, create multi-stage training data
            split: "train" or "val"
            train_ratio: Fraction of data to use for training
        """
        self.data_dir = Path(data_dir)
        self.processor = processor
        self.max_svg_tokens = max_svg_tokens
        self.progressive = progressive

        images_dir = self.data_dir / "images"
        svgs_dir = self.data_dir / "svgs"

        # Gather all matched pairs
        all_pairs = []
        for img_path in sorted(images_dir.glob("*.png")):
            svg_path = svgs_dir / f"{img_path.stem}.svg"
            if svg_path.exists():
                all_pairs.append((str(img_path), str(svg_path)))

        # Split into train/val
        random.seed(42)
        shuffled = all_pairs.copy()
        random.shuffle(shuffled)
        split_idx = int(len(shuffled) * train_ratio)

        if split == "train":
            self.pairs = shuffled[:split_idx]
        else:
            self.pairs = shuffled[split_idx:]

        # Build samples list
        self.samples = []
        for img_path, svg_path in self.pairs:
            with open(svg_path, "r", encoding="utf-8") as f:
                svg_code = f.read()

            # Skip SVGs that are too long
            if len(svg_code) // 4 > max_svg_tokens:
                continue

            if progressive:
                # Task 2.1 & 2.2: Stage Prompting via Visual Feedback
                # We concatenate images side-by-side: [Target | Current State]
                
                # Create Stage 1: Target + Empty background
                simple_svg = simplify_svg(svg_code, keep_ratio=0.4)
                if simple_svg and len(simple_svg) // 4 <= max_svg_tokens:
                    # Render Stage 1 (we need it for Stage 2 feedback)
                    import cairosvg
                    import io
                    try:
                        png_data = cairosvg.svg2png(bytestring=simple_svg.encode('utf-8'), output_width=256, output_height=256)
                        stage1_img = Image.open(io.BytesIO(png_data)).convert("RGB")
                    except Exception:
                        stage1_img = None
                    
                    if stage1_img:
                        self.samples.append({
                            "image_path": img_path,
                            "svg": simple_svg,
                            "stage": 1,
                            "feedback_img": Image.new("RGB", (256, 256), "white") # Empty for Stage 1
                        })

                        # Create Stage 2: Target + Stage 1 Render
                        self.samples.append({
                            "image_path": img_path,
                            "svg": svg_code,
                            "stage": 2,
                            "feedback_img": stage1_img # The rendered Stage 1 is the feedback
                        })
            else:
                # Standard: full SVG only (Target + Empty)
                self.samples.append({
                    "image_path": img_path,
                    "svg": svg_code,
                    "stage": 0,
                    "feedback_img": Image.new("RGB", (256, 256), "white")
                })

        print(f"[{split}] Loaded {len(self.samples)} training samples "
              f"from {len(self.pairs)} image-SVG pairs")
        if progressive:
            s1 = sum(1 for s in self.samples if s["stage"] == 1)
            s2 = sum(1 for s in self.samples if s["stage"] == 2)
            print(f"  Stage 1 (simplified): {s1}, Stage 2 (full): {s2}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        # Load target image
        target_image = Image.open(sample["image_path"]).convert("RGB")
        target_image = target_image.resize((256, 256))
        
        # Get feedback image (white for Stage 1, rendered SVG for Stage 2)
        feedback_img = sample["feedback_img"].resize((256, 256))

        # CONCATENATE [Target | Feedback] side-by-side
        # This is our visual stage-prompting mechanism (Tasks 2.1 & 2.2)
        concat_img = Image.new('RGB', (512, 256))
        concat_img.paste(target_image, (0, 0))
        concat_img.paste(feedback_img, (256, 0))
        
        # StarVector's processor expects the default size (which it resizes to its own config anyway)
        # We let the processor handle the final sizing of this combined image
        image_tensor = self.processor(images=concat_img)["pixel_values"]

        # Prepare SVG text (the model target)
        svg_text = sample["svg"]

        return {
            "image": image_tensor,
            "svg": svg_text,
            "stage": sample["stage"],
        }


def prepare_training_data(
    data_dir: str = None,
    output_dir: str = None,
    progressive: bool = True,
):
    """
    Validate and prepare the training data directory structure.
    Returns stats about the dataset.
    """
    if data_dir is None:
        data_dir = os.path.join(PROJECT_ROOT, "data", "raw", "mini_dataset")
    if output_dir is None:
        output_dir = os.path.join(PROJECT_ROOT, "data", "processed", "finetune")

    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    images_dir = data_path / "images"
    svgs_dir = data_path / "svgs"

    # Count valid pairs
    valid_pairs = 0
    total_svg_tokens = 0
    stage1_count = 0
    too_long = 0

    for img_path in sorted(images_dir.glob("*.png")):
        svg_path = svgs_dir / f"{img_path.stem}.svg"
        if svg_path.exists():
            with open(svg_path, "r", encoding="utf-8") as f:
                svg_code = f.read()
            
            token_est = len(svg_code) // 4
            if token_est > 4096:
                too_long += 1
                continue
                
            valid_pairs += 1
            total_svg_tokens += token_est

            if progressive:
                simple = simplify_svg(svg_code, keep_ratio=0.4)
                if simple:
                    stage1_count += 1

    stats = {
        "total_valid_pairs": valid_pairs,
        "avg_svg_tokens": total_svg_tokens / max(1, valid_pairs),
        "too_long_skipped": too_long,
        "stage1_simplifiable": stage1_count if progressive else 0,
        "progressive_mode": progressive,
        "total_training_samples": valid_pairs + stage1_count if progressive else valid_pairs,
    }

    # Save stats
    stats_path = output_path / "dataset_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print("\n" + "=" * 50)
    print("  TRAINING DATA PREPARATION COMPLETE")
    print("=" * 50)
    print(f"  Valid pairs: {stats['total_valid_pairs']}")
    print(f"  Avg SVG tokens: {stats['avg_svg_tokens']:.0f}")
    print(f"  Skipped (too long): {stats['too_long_skipped']}")
    if progressive:
        print(f"  Stage 1 samples: {stats['stage1_simplifiable']}")
        print(f"  Total training samples: {stats['total_training_samples']}")
    print(f"  Stats saved to: {stats_path}")
    print("=" * 50)

    return stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Prepare training data for QLoRA fine-tuning")
    parser.add_argument("--data-dir", default=None, help="Path to mini_dataset")
    parser.add_argument("--output-dir", default=None, help="Path to output processed data")
    parser.add_argument("--no-progressive", action="store_true", help="Disable progressive data creation")
    args = parser.parse_args()

    prepare_training_data(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        progressive=not args.no_progressive,
    )
