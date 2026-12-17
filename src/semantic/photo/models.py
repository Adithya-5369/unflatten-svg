"""The pretrained models the photo route uses, loaded once on first use (GPU when there is one).

Model ids can be changed with environment variables: UNFLATTEN_DEPTH_MODEL, UNFLATTEN_PANOPTIC_MODEL,
UNFLATTEN_SAM_MODEL, UNFLATTEN_CLIP_MODEL. All are downloaded from the Hugging Face Hub on first use.
"""

from __future__ import annotations

import os
import threading

import numpy as np

DEPTH = os.environ.get("UNFLATTEN_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Base-hf")
PANOPTIC = os.environ.get("UNFLATTEN_PANOPTIC_MODEL", "facebook/mask2former-swin-large-coco-panoptic")
CLIP = os.environ.get("UNFLATTEN_CLIP_MODEL", "openai/clip-vit-base-patch32")
COCO_THINGS = 80  # COCO panoptic: label ids below this are things (cup, person), the rest stuff (table, sky)

_models: dict = {}
_lock = threading.Lock()


def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


def _sam_id() -> str:
    # The large model is much better at small parts; on a CPU the base model keeps the time reasonable.
    return os.environ.get(
        "UNFLATTEN_SAM_MODEL", "facebook/sam-vit-large" if device() == "cuda" else "facebook/sam-vit-base"
    )


def _get(key, load):
    with _lock:
        if key not in _models:
            _models[key] = load()
        return _models[key]


def depth_map(rgb: np.ndarray) -> np.ndarray:
    """Relative nearness, H x W, scaled to 0..1 (larger = nearer)."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    proc, model = _get(
        "depth",
        lambda: (
            AutoImageProcessor.from_pretrained(DEPTH),
            AutoModelForDepthEstimation.from_pretrained(DEPTH).to(device()).eval(),
        ),
    )
    with torch.no_grad():
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(device())
        pred = model(**inputs).predicted_depth[None]
        pred = torch.nn.functional.interpolate(pred, size=rgb.shape[:2], mode="bicubic", align_corners=False)[0, 0]
    depth = pred.float().cpu().numpy()
    lo, hi = np.percentile(depth, 1), np.percentile(depth, 99)
    return np.clip((depth - lo) / max(hi - lo, 1e-6), 0, 1)


def panoptic(rgb: np.ndarray) -> tuple[np.ndarray, list[dict]]:
    """Panoptic segmentation: a label map (-1 = unlabelled) and per segment {"label", "thing"}."""
    import torch
    from PIL import Image
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    proc, model = _get(
        "panoptic",
        lambda: (
            AutoImageProcessor.from_pretrained(PANOPTIC),
            Mask2FormerForUniversalSegmentation.from_pretrained(PANOPTIC).to(device()).eval(),
        ),
    )
    with torch.no_grad():
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(device())
        out = model(**inputs)
    result = proc.post_process_panoptic_segmentation(
        out, threshold=0.4, overlap_mask_area_threshold=0.7, target_sizes=[rgb.shape[:2]], label_ids_to_fuse=set()
    )[0]
    seg = result["segmentation"].cpu().numpy().astype(np.int32)
    names = model.config.id2label
    infos = [
        {"id": s["id"], "label": names[s["label_id"]], "thing": s["label_id"] < COCO_THINGS}
        for s in result["segments_info"]
    ]
    seg[seg == 0] = -1
    return seg, infos


def sam_masks(rgb: np.ndarray) -> list[np.ndarray]:
    """Every mask SAM finds when prompted with a grid of points ("segment everything"), largest first."""
    import torch
    from PIL import Image
    from transformers import pipeline

    generator = _get(
        "sam", lambda: pipeline("mask-generation", model=_sam_id(), device=0 if device() == "cuda" else -1)
    )
    with torch.no_grad():
        out = generator(
            Image.fromarray(rgb),
            points_per_batch=64,
            pred_iou_thresh=0.86,
            stability_score_thresh=0.9,
            crops_nms_thresh=0.7,
            points_per_crop=32,
        )
    masks = [np.asarray(m, bool) for m in out["masks"]]
    return sorted(masks, key=lambda m: -m.sum())


def clip_names(rgb: np.ndarray, masks: list[np.ndarray], vocab: list[str]) -> list[tuple[str, float]]:
    """Name each mask by CLIP zero-shot over `vocab`: the masked crop on grey. Returns (name, probability) pairs."""
    import torch
    from PIL import Image
    from transformers import CLIPModel, CLIPProcessor

    proc, model = _get(
        "clip", lambda: (CLIPProcessor.from_pretrained(CLIP), CLIPModel.from_pretrained(CLIP).to(device()).eval())
    )
    crops = []
    for mask in masks:
        ys, xs = np.nonzero(mask)
        pad = int(0.1 * max(np.ptp(ys), np.ptp(xs))) + 4
        y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, mask.shape[0])
        x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad + 1, mask.shape[1])
        crop = np.where(mask[y0:y1, x0:x1, None], rgb[y0:y1, x0:x1], 128).astype(np.uint8)
        crops.append(Image.fromarray(crop))
    templates = ("a photo of a {}", "an illustration of a {}", "a drawing of a {}")
    with torch.no_grad():
        # each name's text embedding is averaged over photo and drawing phrasings, so drawn objects are named too
        text = proc(text=[t.format(v) for v in vocab for t in templates], return_tensors="pt", padding=True)
        words = model.get_text_features(**text.to(device()))
        words = words / words.norm(dim=-1, keepdim=True)
        words = words.view(len(vocab), len(templates), -1).mean(1)
        words = words / words.norm(dim=-1, keepdim=True)
        pics = model.get_image_features(**proc(images=crops, return_tensors="pt").to(device()))
        pics = pics / pics.norm(dim=-1, keepdim=True)
        probs = (model.logit_scale.exp() * pics @ words.T).softmax(-1).cpu().numpy()
    return [(vocab[int(row.argmax())], float(row.max())) for row in probs]
