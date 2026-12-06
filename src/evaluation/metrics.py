"""
Evaluation Metrics - DinoScore, SSIM, LPIPS, and token-based metrics for SVG quality.
Implements the metrics from SVG-Bench (StarVector paper).
"""

import torch
import numpy as np
from PIL import Image
from typing import Optional, Dict
from pathlib import Path


class SVGMetrics:
    """
    Computes standard SVG evaluation metrics as defined in SVG-Bench.
    
    Metrics:
        - DinoScore: L2 distance between DINOv2 features (perceptual similarity)
        - SSIM: Structural Similarity Index
        - LPIPS: Learned Perceptual Image Patch Similarity
        - MSE: Mean Squared Error (baseline metric, known to be misleading for SVGs)
        - Token Count: Number of tokens in SVG code
    """

    def __init__(self, device: str = "auto"):
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self._dino_model = None
        self._dino_transform = None
        self._lpips_model = None

    def _load_dino(self):
        """Lazy-load DINOv2 model for DinoScore computation."""
        if self._dino_model is not None:
            return

        import timm
        from torchvision import transforms

        print("Loading DINOv2 model for DinoScore...")
        self._dino_model = timm.create_model(
            "vit_small_patch14_dinov2.lvd142m",
            pretrained=True,
            num_classes=0,  # Remove classification head, get features
        ).to(self.device).eval()

        self._dino_transform = transforms.Compose([
            transforms.Resize((518, 518)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])
        print(f"DINOv2 loaded on {self.device}")

    def _load_lpips(self):
        """Lazy-load LPIPS model."""
        if self._lpips_model is not None:
            return

        import lpips

        print("Loading LPIPS model...")
        self._lpips_model = lpips.LPIPS(net="alex").to(self.device).eval()
        print(f"LPIPS loaded on {self.device}")

    @torch.no_grad()
    def dino_score(
        self,
        image1: Image.Image,
        image2: Image.Image,
    ) -> float:
        """
        Compute DinoScore between two images.
        Higher is better (closer to 1.0 = more similar).
        
        DinoScore = 1 - L2_distance(dino_features(img1), dino_features(img2))
        """
        self._load_dino()

        # Ensure RGB
        img1 = image1.convert("RGB")
        img2 = image2.convert("RGB")

        t1 = self._dino_transform(img1).unsqueeze(0).to(self.device)
        t2 = self._dino_transform(img2).unsqueeze(0).to(self.device)

        feat1 = self._dino_model(t1)
        feat2 = self._dino_model(t2)

        # Normalize features
        feat1 = feat1 / feat1.norm(dim=-1, keepdim=True)
        feat2 = feat2 / feat2.norm(dim=-1, keepdim=True)

        # L2 distance, converted to similarity
        l2_dist = torch.norm(feat1 - feat2, dim=-1).item()
        # Clamp to [0, 1] range
        score = max(0.0, 1.0 - l2_dist)
        return score

    @torch.no_grad()
    def lpips_score(
        self,
        image1: Image.Image,
        image2: Image.Image,
    ) -> float:
        """
        Compute LPIPS distance between two images.
        Lower is better (0 = identical).
        """
        self._load_lpips()

        from torchvision import transforms

        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
        ])

        # LPIPS expects images in [-1, 1]
        t1 = transform(image1.convert("RGB")).unsqueeze(0).to(self.device) * 2 - 1
        t2 = transform(image2.convert("RGB")).unsqueeze(0).to(self.device) * 2 - 1

        return self._lpips_model(t1, t2).item()

    def ssim_score(
        self,
        image1: Image.Image,
        image2: Image.Image,
    ) -> float:
        """
        Compute SSIM between two images.
        Higher is better (1.0 = identical).
        """
        from skimage.metrics import structural_similarity

        # Convert to numpy grayscale or RGB
        img1 = np.array(image1.convert("RGB")).astype(np.float64) / 255.0
        img2 = np.array(image2.convert("RGB")).astype(np.float64) / 255.0

        # Resize to same shape if needed
        if img1.shape != img2.shape:
            from PIL import Image as PILImage
            image2 = image2.resize(image1.size, PILImage.LANCZOS)
            img2 = np.array(image2.convert("RGB")).astype(np.float64) / 255.0

        return structural_similarity(
            img1, img2,
            channel_axis=2,
            data_range=1.0,
        )

    def mse_score(
        self,
        image1: Image.Image,
        image2: Image.Image,
    ) -> float:
        """
        Compute MSE between two images.
        Lower is better (0 = identical).
        Note: As shown in StarVector paper, MSE is misleading for SVG quality.
        """
        img1 = np.array(image1.convert("RGB")).astype(np.float64) / 255.0
        img2 = np.array(image2.convert("RGB")).astype(np.float64) / 255.0

        if img1.shape != img2.shape:
            image2 = image2.resize(image1.size, Image.LANCZOS)
            img2 = np.array(image2.convert("RGB")).astype(np.float64) / 255.0

        return np.mean((img1 - img2) ** 2)

    def compute_all(
        self,
        original: Image.Image,
        generated: Image.Image,
        svg_string: str = None,
        tokenizer=None,
    ) -> Dict[str, float]:
        """
        Compute all metrics at once.
        
        Args:
            original: Ground truth raster image
            generated: Rendered SVG image
            svg_string: Optional SVG code for token counting
            tokenizer: Optional tokenizer for accurate token counting
        
        Returns:
            Dict with all metric values
        """
        results = {}

        # Pixel-based metrics (fast, CPU)
        results["mse"] = self.mse_score(original, generated)
        results["ssim"] = self.ssim_score(original, generated)

        # Perceptual metrics (need GPU)
        try:
            results["dino_score"] = self.dino_score(original, generated)
        except Exception as e:
            print(f"DinoScore computation failed: {e}")
            results["dino_score"] = None

        try:
            results["lpips"] = self.lpips_score(original, generated)
        except Exception as e:
            print(f"LPIPS computation failed: {e}")
            results["lpips"] = None

        # Token count
        if svg_string is not None:
            from src.data.svg_utils import count_svg_tokens
            results["token_count"] = count_svg_tokens(svg_string, tokenizer)

        return results

    def print_results(self, results: Dict[str, float], label: str = "Results"):
        """Pretty-print metric results."""
        print(f"\n{'=' * 50}")
        print(f"  {label}")
        print(f"{'=' * 50}")
        for key, value in results.items():
            if value is None:
                print(f"  {key:>15s}: N/A")
            elif isinstance(value, float):
                print(f"  {key:>15s}: {value:.6f}")
            else:
                print(f"  {key:>15s}: {value}")
        print(f"{'=' * 50}\n")
