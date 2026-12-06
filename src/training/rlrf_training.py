"""
RLRF Training Module — Reinforcement Learning with Rendering Feedback (Architecture v3).

Implements true differentiable GRPO (Group Relative Policy Optimization) + Hybrid CE Loss
matching Architecture Diagram v2/v3:
  1. Rollout Sampling: StarVector generates G candidate SVGs per image (or [I | P_t] canvas).
  2. Rendering & Multi-Metric Feedback Reward R:
       R = w_dino * DinoScore + w_ssim * SSIM + w_edge * EdgeAcc - w_lpips * LPIPS + SyntaxBonus
     with anti-blank-canvas penalty so empty SVGs cannot hack white-background SSIM.
  3. Group Normalization: Â_i = (R_i - mean(R)) / (std(R) + eps).
  4. True Policy Gradient (GRPO) + KL Regularization:
       L_GRPO = -(1/G) * Σ Â_i * mean_k log π_θ(y_{i,k} | h_v, y_{i,<k}) + β * KL(π_θ || π_ref)
     plus optional Hybrid Supervised CE anchor L_LM against ground-truth SVG (red-dashed
     block in Architecture Diagram v2) and optional Dual-Stage [I | P_1] conditioning.

Runtime Safety Features:
  - Auto-detects StarCoder1 (`c_attn, c_proj, c_fc`) vs StarCoder2 (`q_proj, k_proj, v_proj, o_proj`)
  - Includes Kaggle/Transformers compatibility patches (`starcoder.py` kwargs forwarding,
    CPU init context, meta device removal, `lm_head` ↔ `wte` re-tying)
  - Properly handles RGBA PNGs by compositing on white (`ensure_rgb_on_white`)
  - Gradient accumulation per rollout inside each group so 16GB Kaggle T4 never OOMs.
"""

import os
import gc
import sys
import json
import time
import warnings
import importlib
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageFilter

PROJECT_ROOT = str(Path(__file__).resolve().parent.parent.parent)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.utils.rendering import ensure_rgb_on_white, load_raster_target, render_svg_to_image
from src.data.svg_utils import fix_incomplete_svg


# ---------------------------------------------------------------------------
# StarVector Runtime & PEFT Compatibility Helpers (Kaggle + Local Safe)
# ---------------------------------------------------------------------------

def apply_starvector_runtime_patches(verbose: bool = True) -> None:
    """
    Apply compatibility patches required when loading `starvector/starvector-1b-im2svg`
    with modern `transformers` / `peft` / `bitsandbytes` (proven on Kaggle T4).
    """
    import torch
    import transformers.modeling_utils

    # 1. Patch starcoder.py to forward quantization_config & device_map instead of dropping kwargs
    try:
        import starvector.model.llm.starcoder as sc_mod
        with open(sc_mod.__file__, "r", encoding="utf-8") as f:
            sc_code = f.read()

        old_block = (
            "        kwargs = {}\n"
            "        kwargs['trust_remote_code'] = True\n"
            "        kwargs['torch_dtype'] = config.torch_dtype"
        )
        new_block = (
            "        parent_kwargs = kwargs.copy()\n"
            "        kwargs = {}\n"
            "        kwargs['trust_remote_code'] = True\n"
            "        kwargs['torch_dtype'] = config.torch_dtype\n"
            "        if 'quantization_config' in parent_kwargs:\n"
            "            kwargs['quantization_config'] = parent_kwargs['quantization_config']\n"
            "        if 'device_map' in parent_kwargs:\n"
            "            kwargs['device_map'] = parent_kwargs['device_map']"
        )
        if old_block in sc_code and "parent_kwargs" not in sc_code:
            sc_code = sc_code.replace(old_block, new_block)
            with open(sc_mod.__file__, "w", encoding="utf-8") as f:
                f.write(sc_code)
            importlib.reload(sc_mod)
            if verbose:
                print("  [Patch 1] Applied kwargs forwarding in starcoder.py")
    except Exception as e:
        if verbose:
            print(f"  [Patch 1] Skipped starcoder.py patch ({e})")

    # 2. Wrap StarVectorStarCoder.__init__ in CPU context to prevent meta tensor errors
    try:
        from starvector.model.models.starvector_v1 import StarVectorStarCoder
        if not getattr(StarVectorStarCoder.__init__, "_sv_cpu_patched", False):
            orig_init = StarVectorStarCoder.__init__

            def _safe_sv_init(self, config, **kwargs):
                with torch.device("cpu"):
                    orig_init(self, config, **kwargs)

            _safe_sv_init._sv_cpu_patched = True
            StarVectorStarCoder.__init__ = _safe_sv_init
            if verbose:
                print("  [Patch 2] Wrapped StarVectorStarCoder.__init__ in CPU context")
    except Exception as e:
        if verbose:
            print(f"  [Patch 2] Skipped CPU init patch ({e})")

    # 3. Strip torch.device('meta') from PreTrainedModel.get_init_context if present
    _PTM = transformers.modeling_utils.PreTrainedModel
    if hasattr(_PTM, "get_init_context") and not getattr(_PTM.get_init_context, "_sv_meta_patched", False):
        orig_gic = _PTM.get_init_context

        @classmethod
        def _safe_gic(cls, *args, **kwargs):
            ctxs = orig_gic.__func__(cls, *args, **kwargs)
            return [c for c in ctxs if not (isinstance(c, torch.device) and c.type == "meta")]

        _safe_gic._sv_meta_patched = True
        _PTM.get_init_context = _safe_gic
        if verbose:
            print("  [Patch 3] Removed meta device from PreTrainedModel.get_init_context")

    # 4. Default all_tied_weights_keys
    if "all_tied_weights_keys" not in _PTM.__dict__:
        _PTM.all_tied_weights_keys = {}
        if verbose:
            print("  [Patch 4] Set PreTrainedModel.all_tied_weights_keys = {}")


def repair_starvector_quantized_submodules(causal_lm, verbose: bool = True) -> None:
    """
    Fix two known BitsAndBytes issues on `StarVectorForCausalLM`:
      1. `lm_head` becomes Linear4bit untied from `wte` -> replace with regular Linear tied to `wte`.
      2. Ensure `image_encoder` and `image_projection` stay FP16.
    """
    import torch
    import torch.nn as nn

    sv_base = causal_lm.model
    inner_tf = sv_base.svg_transformer.transformer
    if hasattr(inner_tf, "lm_head") and hasattr(inner_tf, "transformer") and hasattr(inner_tf.transformer, "wte"):
        wte = inner_tf.transformer.wte
        lm_head = inner_tf.lm_head
        needs_fix = hasattr(lm_head, "quant_type") or (
            hasattr(lm_head, "weight") and lm_head.weight.data_ptr() != wte.weight.data_ptr()
        )
        if needs_fix:
            vocab_size, hidden_size = wte.weight.shape
            new_lm_head = nn.Linear(hidden_size, vocab_size, bias=False, device="meta")
            new_lm_head.weight = wte.weight
            inner_tf.lm_head = new_lm_head
            if verbose:
                print(f"  [Repair] Fixed lm_head -> Linear tied to wte ({vocab_size}, {hidden_size})")

    if hasattr(sv_base, "image_encoder"):
        sv_base.image_encoder = sv_base.image_encoder.to(dtype=torch.float16)
    if hasattr(sv_base, "image_projection"):
        sv_base.image_projection = sv_base.image_projection.to(dtype=torch.float16)


def detect_lora_target_modules(model) -> List[str]:
    """
    Auto-detect transformer linear layer names for PEFT LoRA:
      - StarCoder v1 (GPTBigCode): c_attn, c_proj, c_fc
      - StarCoder2 / LLaMA:        q_proj, k_proj, v_proj, o_proj
    """
    module_names = {name.split(".")[-1] for name, _ in model.named_modules()}
    if "c_attn" in module_names:
        targets = [m for m in ("c_attn", "c_proj", "c_fc") if m in module_names]
        return targets
    targets = [m for m in ("q_proj", "k_proj", "v_proj", "o_proj") if m in module_names]
    return targets or ["c_attn", "c_proj"]


def unwrap_starvector(model):
    """
    Return `(peft_or_none, causal_lm, sv_base, inner_tf)` cleanly regardless of
    whether `model` is wrapped in `PeftModel` or plain `StarVectorForCausalLM`.
    """
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        peft_model = model
        causal_lm = model.base_model.model
    else:
        peft_model = None
        causal_lm = model

    sv_base = causal_lm.model  # StarVectorStarCoder (StarVectorBase)
    inner_tf = sv_base.svg_transformer.transformer
    return peft_model, causal_lm, sv_base, inner_tf


# ---------------------------------------------------------------------------
# Reward Function — Visual + Edge + Perceptual + Syntax Signal
# ---------------------------------------------------------------------------

@dataclass
class RenderingReward:
    """Reward signal computed from rendered SVG quality."""
    dino_score: float = 0.0       # Semantic similarity (DINOv2 embeddings)
    ssim: float = 0.0             # Structural similarity
    edge_acc: float = 0.0         # Sobel edge structural accuracy
    lpips: float = 1.0            # Perceptual distance (lower = better)
    syntax_valid: bool = False    # SVG parses without XML errors
    non_blank: bool = False       # Rendered SVG is not an empty white canvas
    coverage: float = 0.0         # 1 - mean_pixel_diff
    total_reward: float = 0.0     # Composite reward

    def __repr__(self):
        return (
            f"Reward(dino={self.dino_score:.3f}, ssim={self.ssim:.3f}, "
            f"edge={self.edge_acc:.3f}, lpips={self.lpips:.3f}, "
            f"syntax={'✓' if self.syntax_valid else '✗'}, total={self.total_reward:.3f})"
        )


def _sobel_edge_map(img_np: np.ndarray) -> np.ndarray:
    gray = np.mean(img_np[..., :3], axis=-1)
    pil_gray = Image.fromarray((np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8))
    edges = pil_gray.filter(ImageFilter.FIND_EDGES)
    return np.array(edges, dtype=np.float32) / 255.0


class RenderingRewardFunction:
    """
    Computes scalar reward R for a generated SVG by rendering it and comparing to Target I.

    Unlike naive SSIM on blank canvases (where an empty <svg/> scores ~0.85 on icons),
    this detects blank/empty SVGs and penalizes them, while rewarding semantic (DINOv2),
    structural (SSIM), edge alignment, and valid XML syntax.
    """

    def __init__(
        self,
        render_size: int = 256,
        weights: Optional[Dict[str, float]] = None,
        device: str = "cuda",
    ):
        self.render_size = render_size
        self.device = device
        self.weights = weights or {
            "dino": 0.40,
            "ssim": 0.25,
            "edge": 0.20,
            "lpips": 0.15,
            "syntax": 0.10,
        }

        self._dino_model = None
        self._dino_transform = None
        self._lpips_model = None

    def _load_dino(self):
        if self._dino_model is not None:
            return
        try:
            import timm
            from torchvision import transforms

            self._dino_model = timm.create_model(
                "vit_small_patch14_dinov2.lvd142m",
                pretrained=True,
                num_classes=0,
            ).to(self.device).eval()
            self._dino_transform = transforms.Compose([
                transforms.Resize((518, 518)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ])
        except Exception as e:
            print(f"  Warning: timm DINOv2 load failed ({e}), using pixel fallback")
            self._dino_model = "fallback"

    def _load_lpips(self):
        if self._lpips_model is not None:
            return
        try:
            import lpips
            self._lpips_model = lpips.LPIPS(net="alex", verbose=False).to(self.device).eval()
        except Exception:
            self._lpips_model = "fallback"

    def compute_dino_score(self, target: Image.Image, rendered: Image.Image) -> float:
        self._load_dino()
        if self._dino_model == "fallback":
            t = np.array(target.resize((self.render_size, self.render_size)).convert("RGB"), dtype=np.float32) / 255.0
            r = np.array(rendered.resize((self.render_size, self.render_size)).convert("RGB"), dtype=np.float32) / 255.0
            return float(max(0.0, 1.0 - np.mean(np.abs(t - r))))

        import torch
        with torch.no_grad():
            t1 = self._dino_transform(target.convert("RGB")).unsqueeze(0).to(self.device)
            t2 = self._dino_transform(rendered.convert("RGB")).unsqueeze(0).to(self.device)
            f1 = self._dino_model(t1)
            f2 = self._dino_model(t2)
            f1 = f1 / (f1.norm(dim=-1, keepdim=True) + 1e-8)
            f2 = f2 / (f2.norm(dim=-1, keepdim=True) + 1e-8)
            l2_dist = torch.norm(f1 - f2, dim=-1).item()
        return float(max(0.0, 1.0 - l2_dist))

    def compute_ssim(self, target_np: np.ndarray, rendered_np: np.ndarray) -> float:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(target_np, rendered_np, channel_axis=2, data_range=1.0))

    def compute_lpips(self, target: Image.Image, rendered: Image.Image) -> float:
        self._load_lpips()
        if self._lpips_model == "fallback":
            t = np.array(target.resize((self.render_size, self.render_size)).convert("RGB"), dtype=np.float32) / 255.0
            r = np.array(rendered.resize((self.render_size, self.render_size)).convert("RGB"), dtype=np.float32) / 255.0
            return float(np.mean(np.abs(t - r)))

        import torch

        def _to_tensor(img: Image.Image):
            im = img.convert("RGB").resize((256, 256))
            arr = np.array(im, dtype=np.float32) / 255.0
            ten = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
            return (ten * 2.0 - 1.0).to(self.device)

        with torch.no_grad():
            return float(self._lpips_model(_to_tensor(target), _to_tensor(rendered)).item())

    @staticmethod
    def validate_syntax(svg_code: str) -> bool:
        try:
            from lxml import etree
            etree.fromstring(svg_code.encode("utf-8"))
            return True
        except Exception:
            return False

    def compute_reward(
        self,
        target_image: Image.Image,
        svg_code: str,
        compute_deep_metrics: bool = True,
    ) -> RenderingReward:
        """Compute composite rendering reward for a generated SVG."""
        target_rgb = ensure_rgb_on_white(target_image).resize((self.render_size, self.render_size), Image.LANCZOS)
        raw_syntax_ok = self.validate_syntax(svg_code)

        # Try exact SVG first; if truncated, attempt XML recovery so partial geometry gets graded fairly
        render_svg = svg_code if raw_syntax_ok else fix_incomplete_svg(svg_code)
        rendered = render_svg_to_image(render_svg, self.render_size, self.render_size)

        if rendered is None:
            return RenderingReward(syntax_valid=raw_syntax_ok, total_reward=-1.0)

        t_np = np.asarray(target_rgb, dtype=np.float32) / 255.0
        r_np = np.asarray(rendered.convert("RGB"), dtype=np.float32) / 255.0

        # Anti-blank-canvas reward-hacking guard
        t_ink = float(np.mean(np.max(np.abs(1.0 - t_np), axis=-1) > 0.05))
        r_ink = float(np.mean(np.max(np.abs(1.0 - r_np), axis=-1) > 0.05))
        if r_ink < 0.005 and t_ink > 0.02:
            return RenderingReward(
                syntax_valid=raw_syntax_ok,
                non_blank=False,
                total_reward=-0.75,
            )

        # Compute structural & edge metrics
        ssim_val = self.compute_ssim(t_np, r_np)
        t_edges = _sobel_edge_map(t_np)
        r_edges = _sobel_edge_map(r_np)
        edge_union = (t_edges > 0.08) | (r_edges > 0.08)
        if np.any(edge_union):
            edge_acc = float(max(0.0, 1.0 - np.mean(np.abs(t_edges[edge_union] - r_edges[edge_union]))))
        else:
            edge_acc = 1.0

        if compute_deep_metrics:
            dino_val = self.compute_dino_score(target_rgb, rendered)
            lpips_val = self.compute_lpips(target_rgb, rendered)
        else:
            fg_mask = (np.max(np.abs(1.0 - t_np), axis=-1) > 0.05) | (np.max(np.abs(1.0 - r_np), axis=-1) > 0.05)
            fg_err = float(np.mean(np.abs(t_np - r_np)[fg_mask])) if np.any(fg_mask) else float(np.mean(np.abs(t_np - r_np)))
            dino_val = float(max(0.0, 1.0 - fg_err))
            lpips_val = float(np.mean(np.abs(t_np - r_np)))

        coverage = float(max(0.0, 1.0 - np.mean(np.abs(t_np - r_np))))

        total = (
            self.weights["dino"] * dino_val
            + self.weights["ssim"] * ssim_val
            + self.weights["edge"] * edge_acc
            - self.weights["lpips"] * lpips_val
            + self.weights["syntax"] * (1.0 if raw_syntax_ok else -0.25)
        )

        return RenderingReward(
            dino_score=dino_val,
            ssim=ssim_val,
            edge_acc=edge_acc,
            lpips=lpips_val,
            syntax_valid=raw_syntax_ok,
            non_blank=True,
            coverage=coverage,
            total_reward=float(total),
        )


# ---------------------------------------------------------------------------
# GRPO + Hybrid CE Trainer — Real Differentiable Policy Gradient
# ---------------------------------------------------------------------------

class GRPOTrainer:
    """
    Group Relative Policy Optimization (GRPO) + Optional Hybrid Supervised CE (L_LM).

    For each image (optionally paired with Stage 2 canvas state P_t and Ground Truth SVG):
      1. Generate G diverse candidate SVG rollouts (sampling under current policy π_θ).
      2. Render & score every candidate with `RenderingRewardFunction`.
      3. Normalize group advantages: Â_i = (R_i - mean(R)) / (std(R) + eps).
      4. Compute actual token-level log π_θ(y_i | h_v, prompt) + reference KL via adapter toggling.
      5. Accumulate gradients cleanly across the group (+ optional λ * L_LM against gt_svg)
         and take one optimizer step per group.
    """

    def __init__(
        self,
        model,
        reward_fn: RenderingRewardFunction,
        group_size: int = 4,
        learning_rate: float = 1e-5,
        kl_coef: float = 0.02,
        ce_weight: float = 0.10,
        max_new_tokens: int = 1536,
        device: str = "cuda",
    ):
        self.model = model
        self.reward_fn = reward_fn
        self.group_size = group_size
        self.lr = learning_rate
        self.kl_coef = kl_coef
        self.ce_weight = ce_weight
        self.max_new_tokens = max_new_tokens
        self.device = device

        self.optimizer = None
        self.training_log: List[Dict] = []

    def setup_optimizer(self):
        import torch

        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        if not trainable_params:
            raise RuntimeError(
                "No trainable parameters found in model! Apply PEFT/LoRA adapters before training."
            )
        self.optimizer = torch.optim.AdamW(trainable_params, lr=self.lr, weight_decay=0.01)
        total = sum(p.numel() for p in trainable_params)
        print(f"  GRPO Optimizer ready: {total:,} trainable params | lr={self.lr} | kl={self.kl_coef} | ce_w={self.ce_weight}")

    @staticmethod
    def _clean_svg(raw_svg: str) -> str:
        svg = raw_svg
        if "<svg" in svg:
            svg = svg[svg.index("<svg"):]
        if "</svg>" in svg:
            svg = svg[:svg.index("</svg>") + len("</svg>")]
        return svg

    def _encode_visual_prefix(
        self,
        sv_base,
        target_img: Image.Image,
        canvas_img: Optional[Image.Image] = None,
        planned_layer_token: str = "",
    ):
        """Encode target (and optional canvas) via frozen ViT+Adapter cleanly on no_grad."""
        import torch

        processor = sv_base.processor
        precision = getattr(sv_base, "model_precision", torch.float16)

        t_tensor = processor(images=ensure_rgb_on_white(target_img))["pixel_values"].unsqueeze(0)
        t_tensor = t_tensor.to(device=self.device, dtype=precision)

        with torch.no_grad():
            h_target = sv_base.image_projection(sv_base.image_encoder(t_tensor))
            parts = [h_target]
            if canvas_img is not None:
                c_tensor = processor(images=ensure_rgb_on_white(canvas_img))["pixel_values"].unsqueeze(0)
                c_tensor = c_tensor.to(device=self.device, dtype=precision)
                h_canvas = sv_base.image_projection(sv_base.image_encoder(c_tensor))
                parts.append(h_canvas)

            if planned_layer_token:
                tok = sv_base.svg_transformer.tokenizer(
                    [planned_layer_token], add_special_tokens=False, return_tensors="pt"
                ).input_ids.to(self.device)
                parts.append(sv_base._get_embeddings(tok))

            prefix_embeds = torch.cat(parts, dim=1)
        return t_tensor, prefix_embeds

    def _compute_completion_logprobs(
        self,
        sv_base,
        inner_tf,
        prefix_embeds,
        comp_ids,
        requires_grad: bool = True,
    ):
        """
        Compute per-token log-probabilities log P(comp_ids | prefix_embeds + '<svg')
        using exact causal-LM alignment.
        """
        import torch
        import torch.nn.functional as F

        tokenizer = sv_base.svg_transformer.tokenizer
        prompt_str = sv_base.svg_transformer.prompt  # '<svg'
        prompt_ids = tokenizer(
            [prompt_str], add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

        prompt_len = prompt_ids.shape[1]
        comp_len = comp_ids.shape[1]
        if comp_len == 0:
            return None

        tok_seq = torch.cat([prompt_ids, comp_ids], dim=1)
        with torch.no_grad():
            tok_embeds = sv_base._get_embeddings(tok_seq)

        full_inputs_embeds = torch.cat([prefix_embeds, tok_embeds], dim=1)
        if requires_grad:
            # Essential for gradient checkpointing when inputs_embeds comes from frozen ViT/wte:
            # ensures checkpointed transformer blocks trace gradients to LoRA weights.
            full_inputs_embeds = full_inputs_embeds.detach().requires_grad_(True)
        attn_mask = torch.ones(full_inputs_embeds.shape[:2], dtype=torch.long, device=self.device)

        ctx = torch.enable_grad() if requires_grad else torch.no_grad()
        with ctx:
            out = inner_tf(
                inputs_embeds=full_inputs_embeds,
                attention_mask=attn_mask,
                use_cache=False,
                return_dict=True,
            )
            prefix_len = prefix_embeds.shape[1]
            start = prefix_len + prompt_len - 1
            end = start + comp_len
            pred_logits = out.logits[:, start:end, :].float()
            log_probs_vocab = F.log_softmax(pred_logits, dim=-1)
            token_lp = log_probs_vocab.gather(2, comp_ids.unsqueeze(-1)).squeeze(-1)

        return token_lp  # [1, comp_len]

    def train_step(
        self,
        image: Image.Image,
        gt_svg: Optional[str] = None,
        canvas_image: Optional[Image.Image] = None,
        planned_layer_token: str = "",
        step_idx: int = 0,
        compute_deep_metrics: bool = False,
    ) -> Dict:
        """
        Execute one full GRPO (+ optional Hybrid CE) optimization step for a single image.
        """
        import torch
        from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList

        if self.optimizer is None:
            self.setup_optimizer()

        peft_model, _, sv_base, inner_tf = unwrap_starvector(self.model)
        tokenizer = sv_base.svg_transformer.tokenizer

        target_rgb = ensure_rgb_on_white(image)
        _, prefix_embeds = self._encode_visual_prefix(
            sv_base, target_rgb, canvas_img=canvas_image, planned_layer_token=planned_layer_token
        )

        # Prompt setup ('<svg')
        prompt_str = sv_base.svg_transformer.prompt
        prompt_ids = tokenizer([prompt_str], add_special_tokens=False, return_tensors="pt").input_ids.to(self.device)
        prompt_embeds = sv_base._get_embeddings(prompt_ids)
        gen_inputs_embeds = torch.cat([prefix_embeds, prompt_embeds], dim=1)
        gen_attn_mask = torch.ones(gen_inputs_embeds.shape[:2], dtype=torch.long, device=self.device)

        end_seq = tokenizer("</svg>", add_special_tokens=False)["input_ids"]

        class _StopSVG(StoppingCriteria):
            def __init__(self, stop_ids):
                self.stop_ids = stop_ids

            def __call__(self, input_ids, scores, **kwargs):
                if input_ids.shape[1] >= len(self.stop_ids):
                    if input_ids[0][-len(self.stop_ids):].tolist() == self.stop_ids:
                        return True
                return False

        stopping_criteria = StoppingCriteriaList([_StopSVG(end_seq)])

        # -----------------------------------------------------------------
        # Phase 1: Rollout Generation (eval mode + KV cache ON, no grad)
        # -----------------------------------------------------------------
        self.model.eval()
        if hasattr(inner_tf, "gradient_checkpointing_disable"):
            inner_tf.gradient_checkpointing_disable()

        rollouts: List[Tuple[str, torch.Tensor]] = []
        temps = [0.75 + 0.10 * g for g in range(self.group_size)]

        with torch.no_grad():
            for temp in temps:
                try:
                    gen_ids = inner_tf.generate(
                        inputs_embeds=gen_inputs_embeds,
                        attention_mask=gen_attn_mask,
                        do_sample=True,
                        top_p=0.92,
                        temperature=temp,
                        num_beams=1,
                        max_length=self.max_new_tokens,
                        min_length=4,
                        use_cache=True,
                        stopping_criteria=stopping_criteria,
                        pad_token_id=tokenizer.pad_token_id,
                    )
                    # Extract actual completion tokens (exclude prompt_ids prepended if any)
                    # Note: with inputs_embeds, HF generate() returns ONLY generated tokens!
                    comp_ids = gen_ids[:, : self.max_new_tokens].detach()
                    full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
                    raw_svg = tokenizer.batch_decode(full_ids, skip_special_tokens=True)[0]
                    clean_svg = self._clean_svg(raw_svg)
                    rollouts.append((clean_svg, comp_ids))
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        torch.cuda.empty_cache()
                        gc.collect()
                    rollouts.append(('<svg xmlns="http://www.w3.org/2000/svg"></svg>', torch.empty((1, 0), dtype=torch.long, device=self.device)))

        # -----------------------------------------------------------------
        # Phase 2: Render & Compute Rewards R_1..R_G
        # -----------------------------------------------------------------
        rewards = [
            self.reward_fn.compute_reward(target_rgb, svg_str, compute_deep_metrics=compute_deep_metrics)
            for svg_str, _ in rollouts
        ]
        r_vals = np.array([r.total_reward for r in rewards], dtype=np.float32)
        mean_r = float(np.mean(r_vals))
        std_r = float(np.std(r_vals))
        advantages = (r_vals - mean_r) / (std_r + 1e-6) if std_r > 1e-5 else np.zeros_like(r_vals)
        best_idx = int(np.argmax(r_vals))

        # -----------------------------------------------------------------
        # Phase 3: Differentiable GRPO Policy Gradient + Optional CE Anchor
        # -----------------------------------------------------------------
        self.model.train()
        if hasattr(inner_tf, "gradient_checkpointing_enable"):
            inner_tf.gradient_checkpointing_enable()

        self.optimizer.zero_grad()

        active_indices = [
            i for i, (_, cids) in enumerate(rollouts)
            if cids.shape[1] >= 4 and (abs(advantages[i]) > 1e-4 or self.kl_coef > 0)
        ]

        num_terms = len(active_indices)
        accum_loss_val = 0.0
        did_backward = False

        for i in active_indices:
            _, comp_ids = rollouts[i]
            # Truncate sequence length safely for backward VRAM budget on T4
            comp_ids_fit = comp_ids[:, : min(comp_ids.shape[1], 1400)]
            adv_i = float(np.clip(advantages[i], -2.5, 2.5))

            try:
                token_lp = self._compute_completion_logprobs(
                    sv_base, inner_tf, prefix_embeds, comp_ids_fit, requires_grad=True
                )
                if token_lp is None:
                    continue

                seq_lp = token_lp.mean()

                kl_term = 0.0
                if self.kl_coef > 0 and peft_model is not None and hasattr(peft_model, "disable_adapter_layers"):
                    try:
                        peft_model.disable_adapter_layers()
                        ref_token_lp = self._compute_completion_logprobs(
                            sv_base, inner_tf, prefix_embeds, comp_ids_fit, requires_grad=False
                        )
                    finally:
                        peft_model.enable_adapter_layers()

                    if ref_token_lp is not None:
                        log_ratio = torch.clamp(ref_token_lp - token_lp, -8.0, 8.0)
                        kl_term = (torch.exp(log_ratio) - log_ratio - 1.0).mean()

                loss_i = (-adv_i * seq_lp + self.kl_coef * kl_term) / max(1, num_terms)
                if torch.isfinite(loss_i):
                    loss_i.backward()
                    accum_loss_val += float(loss_i.item())
                    did_backward = True

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    gc.collect()
                    continue
                raise

        # Optional Hybrid Supervised CE Anchor L_LM (prevents reward collapse when std_r == 0)
        ce_loss_val = 0.0
        if gt_svg and self.ce_weight > 0:
            try:
                eos = tokenizer.eos_token or ""
                gt_clean = gt_svg[gt_svg.index("<svg"):] if "<svg" in gt_svg else gt_svg
                if gt_clean.startswith(prompt_str):
                    gt_body = gt_clean[len(prompt_str):] + eos
                else:
                    gt_body = gt_clean + eos
                gt_ids = tokenizer(
                    [gt_body],
                    truncation=True,
                    max_length=min(1400, self.max_new_tokens),
                    add_special_tokens=False,
                    return_tensors="pt",
                ).input_ids.to(self.device)
                if gt_ids.shape[1] >= 4:
                    gt_lp = self._compute_completion_logprobs(
                        sv_base, inner_tf, prefix_embeds, gt_ids, requires_grad=True
                    )
                    if gt_lp is not None:
                        ce_loss = -gt_lp.mean() * self.ce_weight
                        if torch.isfinite(ce_loss):
                            ce_loss.backward()
                            ce_loss_val = float(ce_loss.item())
                            accum_loss_val += ce_loss_val
                            did_backward = True
            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    torch.cuda.empty_cache()
                    gc.collect()
                else:
                    raise

        if did_backward:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                max_norm=1.0,
            )
            self.optimizer.step()
            self.optimizer.zero_grad()

        step_info = {
            "step": step_idx,
            "loss": round(accum_loss_val, 5),
            "ce_loss": round(ce_loss_val, 5),
            "mean_reward": round(mean_r, 4),
            "max_reward": round(float(np.max(r_vals)), 4),
            "min_reward": round(float(np.min(r_vals)), 4),
            "reward_std": round(std_r, 4),
            "best_dino": round(rewards[best_idx].dino_score, 4),
            "best_ssim": round(rewards[best_idx].ssim, 4),
            "best_edge": round(rewards[best_idx].edge_acc, 4),
            "syntax_rate": round(sum(1 for r in rewards if r.syntax_valid) / len(rewards), 3),
            "non_blank_rate": round(sum(1 for r in rewards if r.non_blank) / len(rewards), 3),
        }
        self.training_log.append(step_info)
        return step_info


# ---------------------------------------------------------------------------
# End-to-End RLRF Training Pipeline
# ---------------------------------------------------------------------------

class RLRFTrainingPipeline:
    """Complete RLRF + Dual-Stage training pipeline ready for Kaggle T4 (16GB VRAM)."""

    def __init__(
        self,
        model_name: str = "starvector/starvector-1b-im2svg",
        dataset_dir: str = "data/raw/mini_dataset",
        output_dir: str = "data/results/rlrf_training",
        device: str = "cuda",
        use_4bit: bool = True,
        group_size: int = 4,
        learning_rate: float = 1e-5,
        kl_coef: float = 0.02,
        ce_weight: float = 0.10,
        dual_stage: bool = False,
        max_new_tokens: int = 1536,
    ):
        self.model_name = model_name
        self.dataset_dir = Path(dataset_dir)
        self.output_dir = Path(output_dir)
        self.device = device
        self.use_4bit = use_4bit
        self.group_size = group_size
        self.lr = learning_rate
        self.kl_coef = kl_coef
        self.ce_weight = ce_weight
        self.dual_stage = dual_stage
        self.max_new_tokens = max_new_tokens

        self.model = None
        self.trainer: Optional[GRPOTrainer] = None
        self.reward_fn: Optional[RenderingRewardFunction] = None

    def setup(self):
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        from peft import LoraConfig, get_peft_model, TaskType

        print("=" * 65)
        print("  RLRF + DUAL-CONDITIONING TRAINING PIPELINE SETUP")
        print("=" * 65)

        apply_starvector_runtime_patches(verbose=True)

        print(f"\n  Loading {self.model_name} ({'4-bit QLoRA' if self.use_4bit else 'FP16 LoRA'})...")
        if self.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                llm_int8_skip_modules=["image_encoder", "image_projection"],
            )
            base_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                quantization_config=bnb_config,
                torch_dtype=torch.float16,
                trust_remote_code=True,
                device_map="auto",
            )
            repair_starvector_quantized_submodules(base_model, verbose=True)
        else:
            base_model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                torch_dtype=torch.float16,
                trust_remote_code=True,
            )
            if self.device == "cuda":
                base_model.cuda()

        base_model.config.use_cache = False

        # Auto-detect exact LLM module names (c_attn/c_proj/c_fc for StarCoder1)
        target_modules = detect_lora_target_modules(base_model)
        print(f"  Detected LoRA target modules: {target_modules}")

        lora_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=target_modules,
            lora_dropout=0.05,
            bias="none",
            task_type=TaskType.CAUSAL_LM,
        )
        self.model = get_peft_model(base_model, lora_config)

        # Keep visual encoder & projection strictly frozen
        for name, param in self.model.named_parameters():
            if "image_encoder" in name or "image_projection" in name:
                param.requires_grad = False

        self.model.print_trainable_parameters()

        self.reward_fn = RenderingRewardFunction(device=self.device)
        self.trainer = GRPOTrainer(
            model=self.model,
            reward_fn=self.reward_fn,
            group_size=self.group_size,
            learning_rate=self.lr,
            kl_coef=self.kl_coef,
            ce_weight=self.ce_weight,
            max_new_tokens=self.max_new_tokens,
            device=self.device,
        )
        self.trainer.setup_optimizer()

        if torch.cuda.is_available():
            alloc = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"  GPU Memory: {alloc:.2f} GB allocated | {reserved:.2f} GB reserved")

    def _load_dataset_pairs(self) -> List[Tuple[str, Optional[str]]]:
        """Support both `dataset_dir/images/*.png + svgs/*.svg` and plain image folder."""
        img_dir = self.dataset_dir / "images" if (self.dataset_dir / "images").is_dir() else self.dataset_dir
        svg_dir = self.dataset_dir / "svgs"

        exts = {".png", ".jpg", ".jpeg", ".webp"}
        pairs: List[Tuple[str, Optional[str]]] = []
        for f in sorted(img_dir.iterdir()):
            if f.suffix.lower() not in exts:
                continue
            svg_file = svg_dir / f"{f.stem}.svg" if svg_dir.is_dir() else None
            pairs.append((str(f), str(svg_file) if (svg_file and svg_file.exists()) else None))
        return pairs

    def train(
        self,
        epochs: int = 2,
        samples_per_epoch: Optional[int] = 200,
        log_every: int = 10,
        save_every: int = 50,
        compute_deep_metrics: bool = True,
        max_hours: float = 10.5,
    ):
        if self.trainer is None:
            self.setup()

        pairs = self._load_dataset_pairs()
        if not pairs:
            raise RuntimeError(f"No training images found under {self.dataset_dir}")
        if samples_per_epoch:
            pairs = pairs[:samples_per_epoch]

        self.output_dir.mkdir(parents=True, exist_ok=True)
        start_time = time.time()
        best_avg_reward = -float("inf")
        global_step = 0

        print(f"\n{'=' * 65}")
        print("  RLRF TRAINING START")
        print(f"  Epochs: {epochs} | Images/Epoch: {len(pairs)} | Group Size: {self.group_size}")
        print(f"  Deep Metrics (DINOv2/LPIPS): {compute_deep_metrics} | Dual Stage: {self.dual_stage}")
        print(f"  Output: {self.output_dir}")
        print(f"{'=' * 65}")

        for epoch in range(epochs):
            print(f"\n  ── Epoch {epoch + 1}/{epochs} ──")
            epoch_rewards = []
            rng = np.random.default_rng(epoch + 42)
            order = rng.permutation(len(pairs))

            for idx in order:
                if (time.time() - start_time) > max_hours * 3600:
                    print(f"\n  ⏰ Time budget {max_hours:.1f}h reached. Stopping cleanly.")
                    break

                img_path, svg_path = pairs[idx]
                target_img = load_raster_target(img_path)
                gt_svg = None
                if svg_path:
                    with open(svg_path, "r", encoding="utf-8") as f:
                        gt_svg = f.read()

                # Stage 1 GRPO + CE step
                info = self.trainer.train_step(
                    image=target_img,
                    gt_svg=gt_svg,
                    canvas_image=None,
                    step_idx=global_step,
                    compute_deep_metrics=compute_deep_metrics,
                )
                epoch_rewards.append(info["mean_reward"])
                global_step += 1

                # Optional Stage 2 Dual-Conditioning step (uses partial GT coarse canvas P_1)
                if self.dual_stage and gt_svg and global_step % 2 == 1:
                    try:
                        from src.training.prepare_data import simplify_svg
                        coarse_svg = simplify_svg(gt_svg, keep_ratio=0.45)
                        if coarse_svg:
                            p1_img = render_svg_to_image(coarse_svg, 256, 256)
                            if p1_img is not None:
                                _ = self.trainer.train_step(
                                    image=target_img,
                                    gt_svg=gt_svg,
                                    canvas_image=p1_img,
                                    planned_layer_token='<g id="layer_2_objects" data-type="main_objects">',
                                    step_idx=global_step,
                                    compute_deep_metrics=compute_deep_metrics,
                                )
                    except Exception:
                        pass

                if global_step % log_every == 0:
                    avg_r = float(np.mean(epoch_rewards[-log_every:]))
                    print(
                        f"    Step {global_step:4d} | Reward={info['mean_reward']:.3f} (avg={avg_r:.3f}) "
                        f"| BestDino={info['best_dino']:.3f} | SSIM={info['best_ssim']:.3f} "
                        f"| Syntax={info['syntax_rate']:.0%} | Loss={info['loss']:.4f}"
                    )

                if global_step % save_every == 0:
                    self._save_checkpoint(f"step_{global_step}")
                    self._save_training_log()

            avg_epoch_r = float(np.mean(epoch_rewards)) if epoch_rewards else 0.0
            print(f"\n  ✓ Epoch {epoch + 1} complete: Avg Reward = {avg_epoch_r:.4f} ({len(epoch_rewards)} steps)")
            if avg_epoch_r > best_avg_reward:
                best_avg_reward = avg_epoch_r
                self._save_checkpoint("best_model")

            if (time.time() - start_time) > max_hours * 3600:
                break

        self._save_checkpoint("final_model")
        self._save_training_log()
        print(f"\n{'=' * 65}")
        print(f"  RLRF TRAINING COMPLETE ({global_step} steps)")
        print(f"  Best Epoch Avg Reward: {best_avg_reward:.4f}")
        print(f"  Saved to: {self.output_dir}")
        print(f"{'=' * 65}")

    def _save_checkpoint(self, tag: str):
        ckpt_dir = self.output_dir / tag
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        try:
            self.model.save_pretrained(str(ckpt_dir))
            print(f"    💾 Saved checkpoint: {ckpt_dir}")
        except Exception as e:
            print(f"    ⚠ Checkpoint save failed: {e}")

    def _save_training_log(self):
        log_path = self.output_dir / "training_log.json"
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(self.trainer.training_log, f, indent=2)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RLRF GRPO Training for StarVector-1B")
    parser.add_argument("--model", default="starvector/starvector-1b-im2svg")
    parser.add_argument("--dataset", default="data/raw/mini_dataset")
    parser.add_argument("--output", default="checkpoints/rlrf_v1")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--group-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--kl-coef", type=float, default=0.02)
    parser.add_argument("--ce-weight", type=float, default=0.10)
    parser.add_argument("--no-4bit", action="store_true")
    parser.add_argument("--dual-stage", action="store_true", help="Also train dual [I|P_1] conditioning steps")
    parser.add_argument("--fast-reward", action="store_true", help="Skip DINOv2/LPIPS for fast pixel+SSIM rewards")
    args = parser.parse_args()

    pipeline = RLRFTrainingPipeline(
        model_name=args.model,
        dataset_dir=args.dataset,
        output_dir=args.output,
        use_4bit=not args.no_4bit,
        group_size=args.group_size,
        learning_rate=args.lr,
        kl_coef=args.kl_coef,
        ce_weight=args.ce_weight,
        dual_stage=args.dual_stage,
    )
    pipeline.train(
        epochs=args.epochs,
        samples_per_epoch=args.samples,
        compute_deep_metrics=not args.fast_reward,
    )
