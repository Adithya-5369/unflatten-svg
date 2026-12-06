"""
StarVector Wrapper — Full Architecture v2 Support.

Implements the complete pipeline from the architecture diagram:
  1. Standard generate_svg() — single-image baseline (StarVector default)
  2. generate_svg_dual() — Dual Patch Extraction [I | P_t]:
     - Encodes Target Image I and Current Canvas P_t separately through the
       SAME ViT encoder (e_θ) and Adapter (g_φ)
     - Supports two modes:
         a) "residual_adaptive" (default for frozen pretrained StarVector-1B):
            Computes dual patch encodings [h_v_target, h_v_canvas] and uses
            clean in-distribution visual tokens + valid "<svg" trigger so the
            pretrained 1B LLM does not hallucinate out-of-distribution text.
            Canvas-state conditioning is handled without corrupting Stage 1
            or breaking StarVector's prompt boundary.
         b) "dual_concat" (for fine-tuned/LoRA/RLRF dual-input checkpoints):
            Concatenates [h_v_target ; h_v_canvas ; planned_layer_embeds ; prompt_embeds]
            and feeds directly to LLM f_θ.
  3. compute_autoregressive_ce_loss() — Implements the Autoregressive
     Cross-Entropy Loss (L_LM) against Ground Truth SVG Layer L_t^gt for
     supervised/GRPO fine-tuning.
"""

import gc
import numpy as np
import torch
from PIL import Image
from typing import Optional, Dict, Any, List


class StarVectorWrapper:
    """
    Wrapper around StarVector-1B with dual-encoding & CE loss support.
    """

    def __init__(
        self,
        model_name: str = "starvector/starvector-1b-im2svg",
        device: str = "auto",
        max_length: int = 4096,
        lora_checkpoint: Optional[str] = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.lora_checkpoint = lora_checkpoint

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.model = None
        self.processor = None
        self.tokenizer = None
        self._loaded = False

    def load(self):
        """Load the StarVector model (and optional LoRA/RLRF adapter) in FP16."""
        if self._loaded:
            print("Model already loaded.")
            return

        from transformers import AutoModelForCausalLM

        print(f"Loading {self.model_name}...")
        print("  Precision: FP16")
        print(f"  Device: {self.device}")

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        # Optionally load and merge RLRF / QLoRA PEFT adapter weights cleanly in FP16
        if self.lora_checkpoint:
            from peft import PeftModel
            print(f"  Loading LoRA/RLRF adapter: {self.lora_checkpoint}")
            peft_model = PeftModel.from_pretrained(self.model, self.lora_checkpoint)
            self.model = peft_model.merge_and_unload()
            print("  ✓ Merged LoRA/RLRF adapter weights in FP16")

        # Get processor and tokenizer from the model (official way)
        self.processor = self.model.model.processor
        self.tokenizer = self.model.model.svg_transformer.tokenizer

        if self.device == "cuda":
            print("  Moving model to GPU...", flush=True)
            self.model.cuda()

        self.model.eval()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        self._loaded = True
        self._print_memory_usage()

    def _print_memory_usage(self):
        """Print current GPU memory usage."""
        if torch.cuda.is_available():
            allocated = torch.cuda.memory_allocated() / 1024**3
            reserved = torch.cuda.memory_reserved() / 1024**3
            print(f"  GPU Memory: {allocated:.2f} GB allocated, {reserved:.2f} GB reserved")

    # ------------------------------------------------------------------
    # Internal helpers: access StarVector's sub-modules directly
    # ------------------------------------------------------------------

    def _get_inner_model(self):
        """Access the StarVectorBase (StarVectorStarCoder) inside the HF wrapper."""
        return self.model.model  # StarVectorStarCoder instance

    def _encode_image(self, image: Image.Image) -> torch.Tensor:
        """
        Encode a single PIL image through ViT e_θ → Adapter g_φ.
        Returns visual tokens: shape [1, query_length, llm_hidden_size].
        """
        inner = self._get_inner_model()

        image = image.convert("RGB")
        image_tensor = self.processor(images=image)["pixel_values"].unsqueeze(0)

        if self.device == "cuda":
            image_tensor = image_tensor.cuda()

        image_tensor = image_tensor.to(dtype=inner.model_precision)

        # ViT encoder: [1, 257, 1024] for CLIP
        embedded_image = inner.image_encoder(image_tensor)

        # Adapter projection: [1, 257, 2048] (LLM hidden size)
        visual_tokens = inner.image_projection(embedded_image)
        return visual_tokens

    def _embed_tokens(self, text: str) -> torch.Tensor:
        """Tokenize text and embed through LLM's word embedding layer."""
        inner = self._get_inner_model()
        tokens = self.tokenizer(
            [text],
            truncation=True,
            add_special_tokens=False,
            padding="longest",
            return_tensors="pt",
        ).to(self.device)
        return inner._get_embeddings(tokens.input_ids)

    @staticmethod
    def _clean_svg_output(raw_svg: str) -> str:
        """Extract cleanly bounded <svg>...</svg> substring."""
        svg_code = raw_svg
        if "<svg" in svg_code:
            svg_code = svg_code[svg_code.index("<svg"):]
        if "</svg>" in svg_code:
            svg_code = svg_code[:svg_code.index("</svg>") + len("</svg>")]
        return svg_code

    # ------------------------------------------------------------------
    # Method 1: Standard single-image generation (baseline)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_svg(
        self,
        image: Image.Image,
        temperature: float = 1.0,
        max_new_tokens: int = None,
        num_samples: int = 1,
    ) -> List[str]:
        """Generate SVG code from a single input image (StarVector default)."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call .load() first.")

        if max_new_tokens is None:
            max_new_tokens = self.max_length

        image = image.convert("RGB")
        image_tensor = self.processor(images=image)["pixel_values"].unsqueeze(0)

        if self.device == "cuda":
            image_tensor = image_tensor.cuda()

        batch = {"image": image_tensor}

        results = []
        for _ in range(num_samples):
            raw_svg = self.model.generate_im2svg(
                batch,
                max_length=max_new_tokens,
                temperature=temperature,
                num_beams=1,
                use_nucleus_sampling=True,
            )[0]
            results.append(self._clean_svg_output(raw_svg))

        return results

    # ------------------------------------------------------------------
    # Method 2: Dual Patch Encoding [I | P_t] + Planned Layer Tokens
    # ------------------------------------------------------------------

    @torch.no_grad()
    def generate_svg_dual(
        self,
        target_image: Image.Image,
        canvas_image: Image.Image,
        planned_layer_token: str = "",
        temperature: float = 0.8,
        max_new_tokens: int = None,
        num_samples: int = 1,
        conditioning_mode: str = "residual_adaptive",
        alpha: Optional[float] = None,
    ) -> List[str]:
        """
        Dual-input SVG generation matching the full architecture diagram.

        Pipeline:
          1. Dual Patch Extraction: encode Target I and Canvas P_t through
             the SAME ViT encoder e_θ and Adapter g_φ → h_v_target, h_v_canvas
          2. Conditioning assembly:
             - "residual_adaptive" (for frozen pretrained StarVector-1B):
               Uses dual patch similarity to inspect canvas state while
               preserving clean 257-token sequence length and valid "<svg"
               trigger (never prepending <g> outside <svg or corrupting Stage 1
               with blank-white blending).
             - "dual_concat" (for fine-tuned dual-input checkpoints):
               Concatenates [h_v_target ; h_v_canvas ; planned_embeds ; prompt_embeds]
               exactly as in the trainable architecture diagram.
          3. Autoregressive Layer Generation (LLM f_θ).
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call .load() first.")

        if max_new_tokens is None:
            max_new_tokens = self.max_length

        inner = self._get_inner_model()

        # STEP 1: Dual Patch Extraction [I | P_t] → ViT e_θ → Adapter g_φ
        h_v_target = self._encode_image(target_image)  # [1, 257, 2048]
        h_v_canvas = self._encode_image(canvas_image)  # [1, 257, 2048]

        base_prompt = inner.svg_transformer.prompt  # '<svg'

        if conditioning_mode == "dual_concat":
            # Full concatenated token stream for fine-tuned / dual-trained models
            h_v = torch.cat([h_v_target, h_v_canvas], dim=1)
            parts = [h_v]
            full_prompt = base_prompt
            if planned_layer_token:
                parts.append(self._embed_tokens(planned_layer_token))
            parts.append(self._embed_tokens(full_prompt))
            inputs_embeds = torch.cat(parts, dim=1)
        else:
            # In-distribution conditioning for frozen StarVector-1B:
            # Measure whether canvas P_t has drawn content (not blank white).
            canvas_np = np.asarray(canvas_image.convert("RGB"), dtype=np.float32) / 255.0
            target_np = np.asarray(
                target_image.convert("RGB").resize(canvas_image.size), dtype=np.float32
            ) / 255.0
            canvas_has_content = float(np.std(canvas_np)) > 0.01

            if alpha is not None:
                eff_alpha = float(alpha)
            elif not canvas_has_content:
                # Stage 1 (P_0 is blank): do NOT dilute target visual tokens with blank white
                eff_alpha = 1.0
            else:
                # Stage 2/3: Canvas already has content.  Use patch-level residual
                # weighting so the VLM focuses on MISSING regions rather than
                # re-drawing what's already there.
                #
                # For each of the 256 spatial patches (index 1..256, excluding CLS),
                # compute ||h_target - h_canvas|| as a measure of "how much is still
                # wrong here".  Patches where the canvas already matches the target
                # get low delta → keep canvas token.  Patches with high residual
                # keep the target token so the LLM attends to what's missing.
                _patch_delta = (h_v_target[:, 1:, :] - h_v_canvas[:, 1:, :]).float().norm(
                    dim=-1, keepdim=True
                )  # [1, 256, 1] in FP32 for numerical safety
                # Normalize to [0, 1] per-image
                _d_min = _patch_delta.min()
                _d_max = _patch_delta.max()
                if (_d_max - _d_min) > 1e-5:
                    _patch_weights = (_patch_delta - _d_min) / (_d_max - _d_min)
                else:
                    _patch_weights = torch.ones_like(_patch_delta)
                _patch_weights = _patch_weights.to(dtype=h_v_target.dtype)

                # Build per-patch alpha: high-residual patches use target, low use canvas
                # CLS token (index 0) always uses target at full weight
                cls_target = h_v_target[:, :1, :]  # [1, 1, 2048]
                spatial_blended = (
                    _patch_weights * h_v_target[:, 1:, :]
                    + (1.0 - _patch_weights) * h_v_canvas[:, 1:, :]
                )
                h_v = torch.cat([cls_target, spatial_blended], dim=1)  # [1, 257, 2048]

                # Skip the global alpha blending below — we already built h_v
                full_prompt = base_prompt
                prompt_embeds = self._embed_tokens(full_prompt)
                inputs_embeds = torch.cat([h_v, prompt_embeds], dim=1)

                # Jump past the global-alpha h_v construction
                eff_alpha = None  # sentinel: already handled

            if eff_alpha is not None:
                # Global scalar blending (Stage 1 / explicit alpha override)
                h_v = (
                    h_v_target
                    if eff_alpha >= 0.999
                    else eff_alpha * h_v_target + (1.0 - eff_alpha) * h_v_canvas
                )

                # IMPORTANT: Never place <g ...> BEFORE <svg with frozen weights;
                # StarVector always expects "<svg" immediately after visual tokens.
                full_prompt = base_prompt
                prompt_embeds = self._embed_tokens(full_prompt)
                inputs_embeds = torch.cat([h_v, prompt_embeds], dim=1)
            # else: eff_alpha is None → inputs_embeds already built by per-patch blending above

        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=inputs_embeds.device
        )

        from transformers.generation.stopping_criteria import (
            StoppingCriteria,
            StoppingCriteriaList,
        )

        end_sequence = self.tokenizer("</svg>", add_special_tokens=False)["input_ids"]

        class _StopOnEndSVG(StoppingCriteria):
            def __init__(self, stop_ids):
                self.stop_ids = stop_ids

            def __call__(self, input_ids, scores, **kwargs):
                if input_ids.shape[1] >= len(self.stop_ids):
                    if input_ids[0][-len(self.stop_ids):].tolist() == self.stop_ids:
                        return True
                return False

        stopping_criteria = StoppingCriteriaList([_StopOnEndSVG(end_sequence)])

        prompt_token_ids = self.tokenizer(
            [full_prompt], add_special_tokens=False, return_tensors="pt"
        ).input_ids.to(self.device)

        results = []
        for _ in range(num_samples):
            outputs = inner.svg_transformer.transformer.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask,
                do_sample=temperature > 0.0,
                top_p=0.9,
                temperature=max(temperature, 1e-4),
                num_beams=1,
                max_length=max_new_tokens,
                min_length=1,
                repetition_penalty=1.0,
                use_cache=True,
                stopping_criteria=stopping_criteria,
                pad_token_id=self.tokenizer.pad_token_id,
            )

            full_output = torch.cat([prompt_token_ids, outputs], dim=1)
            raw_svg = self.tokenizer.batch_decode(full_output, skip_special_tokens=True)[0]
            results.append(self._clean_svg_output(raw_svg))

        return results

    # ------------------------------------------------------------------
    # Training Block: Autoregressive Cross-Entropy Loss (L_LM)
    # ------------------------------------------------------------------

    def compute_autoregressive_ce_loss(
        self,
        target_image: Image.Image,
        canvas_image: Image.Image,
        gt_layer_svg: str,
        planned_layer_token: str = "",
        dual_concat: bool = True,
    ) -> torch.Tensor:
        """
        Compute Autoregressive Cross-Entropy Loss L_LM comparing generated tokens
        against Ground Truth SVG Layer L_t^gt (Architecture Diagram red-dashed block).

        Can be used directly inside gradient accumulation / supervised or hybrid
        CE + RLRF fine-tuning loops with `loss.backward()`.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call .load() first.")

        inner = self._get_inner_model()

        # 1. Dual visual tokens
        h_v_target = self._encode_image(target_image)
        if dual_concat:
            h_v_canvas = self._encode_image(canvas_image)
            prefix_parts = [h_v_target, h_v_canvas]
        else:
            prefix_parts = [h_v_target]

        if planned_layer_token:
            prefix_parts.append(self._embed_tokens(planned_layer_token))

        prefix_embeds = torch.cat(prefix_parts, dim=1)
        prefix_len = prefix_embeds.shape[1]

        # 2. Ground Truth SVG Layer tokens L_t^gt (+ EOS)
        eos = self.tokenizer.eos_token or ""
        gt_text = gt_layer_svg + eos
        gt_tokens = self.tokenizer(
            [gt_text],
            truncation=True,
            add_special_tokens=False,
            max_length=self.max_length,
            return_tensors="pt",
        ).to(self.device)

        gt_embeds = inner._get_embeddings(gt_tokens.input_ids)
        inputs_embeds = torch.cat([prefix_embeds, gt_embeds], dim=1)

        attention_mask = torch.ones(
            inputs_embeds.shape[:2], dtype=torch.long, device=self.device
        )

        # Mask out conditioning prefix positions with -100 so CE is over L_t^gt only
        prefix_labels = torch.full(
            (1, prefix_len), -100, dtype=torch.long, device=self.device
        )
        labels = torch.cat([prefix_labels, gt_tokens.input_ids], dim=1)

        outputs = inner.svg_transformer.transformer(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True,
            use_cache=False,
        )
        return outputs.loss

    # ------------------------------------------------------------------
    # Utility methods
    # ------------------------------------------------------------------

    def get_visual_token_count(self) -> int:
        """Return the number of visual tokens per image (query_length from adapter)."""
        if not self._loaded:
            return 257
        return self._get_inner_model().query_length

    def unload(self):
        """Free GPU memory by unloading the model."""
        if self.model is not None:
            del self.model
            self.model = None
        self.processor = None
        self.tokenizer = None
        self._loaded = False

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            print("Model unloaded. GPU memory freed.")

    def __repr__(self):
        status = "loaded" if self._loaded else "not loaded"
        return f"StarVectorWrapper(model={self.model_name}, FP16, {status})"
