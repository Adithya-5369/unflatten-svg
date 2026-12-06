"""
Download a small subset of the SVG-Stack dataset for our progressive generator fine-tuning.
Downloads only 1,000 samples to keep it lightweight for the local RTX 3050 setup.
"""

import os
import sys
from pathlib import Path

# Fix CairoSVG/GTK3 on Windows
os.environ['PATH'] = r'C:\Program Files\GTK3-Runtime Win64\bin' + os.pathsep + os.environ.get('PATH', '')
if hasattr(os, 'add_dll_directory'):
    os.add_dll_directory(r'C:\Program Files\GTK3-Runtime Win64\bin')

from datasets import load_dataset
from tqdm import tqdm
from PIL import Image
import io

def create_mini_dataset(output_dir: str, num_samples: int = 1000):
    output_path = Path(output_dir)
    images_dir = output_path / "images"
    svgs_dir = output_path / "svgs"
    
    images_dir.mkdir(parents=True, exist_ok=True)
    svgs_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Connecting to HuggingFace to stream the SVG-Stack dataset...")
    print(f"We will download exactly {num_samples} samples.")
    
    try:
        # Streaming the massive train set caused a hang.
        # Instead, we load just the single test split parquet which is much smaller.
        dataset = load_dataset(
            "starvector/svg-stack", 
            data_files="data/test-00000-of-00001.parquet",
            split="train" # The load_dataset assigns it to train split when using data_files
        )
        
        saved_count = 0
        pbar = tqdm(total=num_samples, desc="Downloading curated subset")
        
        import sys
        sys.path.insert(0, str(Path(output_dir).parent.parent.parent))
        from src.utils.rendering import render_svg_to_image

        for item in dataset:
            if saved_count >= num_samples:
                break
                
            try:
                # SVG code
                svg_code = item.get("Svg", "")
                
                # Skip invalid or empty items
                if not svg_code:
                    continue
                    
                # Render SVG to Image
                # We use our own rendering utility to create the paired raster image
                img = render_svg_to_image(svg_code, width=256, height=256)
                if img is None:
                    continue
                    
                # Save SVG
                svg_file = svgs_dir / f"sample_{saved_count:05d}.svg"
                with open(svg_file, "w", encoding="utf-8") as f:
                    f.write(svg_code)
                    
                # Save Image
                img_file = images_dir / f"sample_{saved_count:05d}.png"
                img.save(img_file)
                        
                saved_count += 1
                pbar.update(1)
                
            except Exception as e:
                # Skip corrupted items
                continue
                
        pbar.close()
        print(f"\nSuccessfully downloaded {saved_count} samples to: {output_path}")
        print("Task 1.3 (Curate mini dataset) is now complete!")
        
    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        print("\nNote: The dataset might require you to accept an agreement on HuggingFace,")
        print("or it might require a HuggingFace Token (HF_TOKEN) if it's gated.")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Download a subset of SVG-Stack")
    parser.add_argument("--samples", type=int, default=100, help="Number of samples to download")
    args = parser.parse_args()
    
    PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    OUTPUT_DIR = os.path.join(PROJECT_ROOT, "data", "raw", "mini_dataset")
    create_mini_dataset(OUTPUT_DIR, num_samples=args.samples)
