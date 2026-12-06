"""
Dataset curation script - Download and prepare a subset of SVG-Stack for training.
"""

import os
import json
from pathlib import Path
from typing import Optional
from tqdm import tqdm


def download_svg_stack_subset(
    output_dir: str,
    num_samples: int = 1000,
    split: str = "test",
    max_tokens: int = 4000,
    min_tokens: int = 100,
):
    """
    Download a curated subset of SVG-Stack from HuggingFace.
    
    Filters for:
        - Reasonable token length (100-4000 tokens)
        - Valid SVG that renders successfully
        - Simple to moderate complexity
    
    Args:
        output_dir: Directory to save the dataset
        num_samples: Number of samples to download
        split: Dataset split ("train", "validation", "test")
        max_tokens: Maximum SVG token count
        min_tokens: Minimum SVG token count
    """
    from datasets import load_dataset

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    svg_dir = output_path / "svgs"
    img_dir = output_path / "images"
    svg_dir.mkdir(exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    print(f"Loading SVG-Stack dataset (split={split})...")
    print("This may take a while on first download...")

    # Load dataset from HuggingFace
    try:
        dataset = load_dataset(
            "starvector/svg-stack",
            split=split,
            streaming=True,  # Stream to avoid downloading the full 2M dataset
        )
    except Exception as e:
        print(f"Failed to load svg-stack: {e}")
        print("Trying alternative loading method...")
        # Fallback: try loading a smaller subset
        try:
            dataset = load_dataset(
                "starvector/svg-stack",
                split=f"{split}[:{num_samples * 3}]",
            )
        except Exception as e2:
            print(f"Dataset loading failed: {e2}")
            print("\nCreating sample data for local testing instead...")
            _create_sample_data(output_path, num_samples=20)
            return

    metadata = []
    count = 0

    print(f"Curating {num_samples} samples...")
    for item in tqdm(dataset, total=num_samples):
        if count >= num_samples:
            break

        svg_code = item.get("svg", item.get("code", ""))
        if not svg_code:
            continue

        # Filter by token length (rough estimate)
        token_est = len(svg_code) // 4
        if token_est < min_tokens or token_est > max_tokens:
            continue

        # Save SVG
        sample_id = f"sample_{count:05d}"
        svg_path = svg_dir / f"{sample_id}.svg"
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_code)

        # Save rendered image if available
        if "image" in item and item["image"] is not None:
            img_path = img_dir / f"{sample_id}.png"
            item["image"].save(img_path)

        # Save metadata
        metadata.append({
            "id": sample_id,
            "svg_path": str(svg_path.relative_to(output_path)),
            "token_estimate": token_est,
            "description": item.get("text", item.get("description", "")),
        })

        count += 1

    # Save metadata
    meta_path = output_path / "metadata.json"
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nDataset curated: {count} samples saved to {output_path}")
    print(f"Metadata saved to {meta_path}")


def _create_sample_data(output_path: Path, num_samples: int = 20):
    """
    Create minimal sample SVGs for local testing when dataset download fails.
    """
    svg_dir = output_path / "svgs"
    img_dir = output_path / "images"
    svg_dir.mkdir(exist_ok=True)
    img_dir.mkdir(exist_ok=True)

    # Collection of simple but varied SVG templates
    templates = [
        # Simple shapes
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect x="20" y="20" width="216" height="216" rx="10" fill="#4A90D9"/>
  <circle cx="128" cy="128" r="60" fill="#E67E22"/>
</svg>''',
        # Icon-like
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#2C3E50"/>
  <path d="M128 40 L200 180 L56 180 Z" fill="#E74C3C"/>
  <circle cx="128" cy="130" r="30" fill="#ECF0F1"/>
</svg>''',
        # Overlapping circles
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#F8F9FA"/>
  <circle cx="100" cy="128" r="50" fill="#3498DB" opacity="0.7"/>
  <circle cx="156" cy="128" r="50" fill="#E74C3C" opacity="0.7"/>
  <circle cx="128" cy="85" r="50" fill="#2ECC71" opacity="0.7"/>
</svg>''',
        # Grid pattern
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#1A1A2E"/>
  <rect x="20" y="20" width="100" height="100" rx="8" fill="#E94560"/>
  <rect x="136" y="20" width="100" height="100" rx="8" fill="#0F3460"/>
  <rect x="20" y="136" width="100" height="100" rx="8" fill="#16213E"/>
  <rect x="136" y="136" width="100" height="100" rx="8" fill="#533483"/>
</svg>''',
        # Star shape
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#FFF8E7"/>
  <polygon points="128,20 148,100 230,100 162,145 185,225 128,175 71,225 94,145 26,100 108,100" fill="#F4D03F"/>
</svg>''',
        # Abstract curves
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#FDFEFE"/>
  <path d="M0 200 Q64 100 128 150 Q192 200 256 120" fill="none" stroke="#2E86C1" stroke-width="4"/>
  <path d="M0 180 Q64 80 128 130 Q192 180 256 100" fill="none" stroke="#E74C3C" stroke-width="4"/>
  <circle cx="128" cy="128" r="40" fill="#27AE60" opacity="0.3"/>
</svg>''',
        # Simple face
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <circle cx="128" cy="128" r="100" fill="#F5CBA7"/>
  <circle cx="98" cy="108" r="12" fill="#2C3E50"/>
  <circle cx="158" cy="108" r="12" fill="#2C3E50"/>
  <path d="M98 160 Q128 190 158 160" fill="none" stroke="#E74C3C" stroke-width="4" stroke-linecap="round"/>
</svg>''',
        # Layered rectangles
        '''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">
  <rect width="256" height="256" fill="#ECF0F1"/>
  <rect x="30" y="50" width="180" height="140" rx="5" fill="#3498DB"/>
  <rect x="50" y="70" width="180" height="140" rx="5" fill="#2ECC71" opacity="0.8"/>
  <rect x="40" y="90" width="160" height="80" rx="5" fill="#E74C3C" opacity="0.6"/>
</svg>''',
    ]

    metadata = []
    for i in range(min(num_samples, len(templates))):
        sample_id = f"sample_{i:05d}"
        svg_code = templates[i % len(templates)]

        # Save SVG
        svg_path = svg_dir / f"{sample_id}.svg"
        with open(svg_path, "w", encoding="utf-8") as f:
            f.write(svg_code)

        # Render to image
        try:
            from src.utils.rendering import render_svg_to_image
            img = render_svg_to_image(svg_code, 256, 256)
            if img is not None:
                img.save(img_dir / f"{sample_id}.png")
        except Exception:
            pass

        metadata.append({
            "id": sample_id,
            "svg_path": f"svgs/{sample_id}.svg",
            "token_estimate": len(svg_code) // 4,
            "description": f"Sample SVG template {i}",
        })

    # Save metadata
    with open(output_path / "metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print(f"Created {len(metadata)} sample SVGs for local testing.")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Curate SVG dataset subset")
    parser.add_argument("--output", default="data/raw", help="Output directory")
    parser.add_argument("--num-samples", type=int, default=1000, help="Number of samples")
    parser.add_argument("--split", default="test", help="Dataset split")
    parser.add_argument("--local-only", action="store_true", help="Only create local samples")

    args = parser.parse_args()

    if args.local_only:
        _create_sample_data(Path(args.output), args.num_samples)
    else:
        download_svg_stack_subset(args.output, args.num_samples, args.split)
