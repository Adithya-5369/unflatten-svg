"""The pretrained models the photo route uses, loaded once on first use (GPU when there is one).

Model ids can be changed with environment variables: UNFLATTEN_DEPTH_MODEL, UNFLATTEN_PANOPTIC_MODEL,
UNFLATTEN_SAM_MODEL, UNFLATTEN_CLIP_MODEL, UNFLATTEN_DETECT_MODEL. All are downloaded from the Hugging Face Hub on
first use. Peak GPU memory stays under 4 GB: the detector is loaded for its one call and freed again.
"""

from __future__ import annotations

import os
import threading

import numpy as np

DEPTH = os.environ.get("UNFLATTEN_DEPTH_MODEL", "depth-anything/Depth-Anything-V2-Small-hf")  # Apache-2.0; Base is CC-BY-NC-4.0
PANOPTIC = os.environ.get("UNFLATTEN_PANOPTIC_MODEL", "facebook/mask2former-swin-large-coco-panoptic")
CLIP = os.environ.get("UNFLATTEN_CLIP_MODEL", "openai/clip-vit-base-patch32")
DETECT = os.environ.get("UNFLATTEN_DETECT_MODEL", "microsoft/Florence-2-large")
DETECT_REVISION = "21a599d414c4d928c9032694c424fb94458e3594"  # pinned: the model ships its own code
SCENE_SHARE = 0.6  # a detection box this large is the whole picture ("poster", "painting"), not an object
SURE_CLIP_PROB = 0.3  # CLIP replaces a detector name only with a noun it is this sure of ...
WRONG_CLIP_PROB = 0.05  # ... and only when it gives the detector's name less than this (a sun called "egg")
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


def pipeline(*args, **kwargs):
    from transformers import pipeline as make

    return make(*args, **kwargs)


def sam_masks(rgb: np.ndarray) -> list[np.ndarray]:
    """Every mask SAM finds when prompted with a grid of points ("segment everything"), largest first."""
    import torch
    from PIL import Image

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
    probs = clip_probs(rgb, masks, vocab)
    return [(vocab[int(row.argmax())], float(row.max())) for row in probs]


def clip_probs(rgb: np.ndarray, masks: list[np.ndarray], vocab: list[str]) -> np.ndarray:
    """CLIP's probability of every name in `vocab` for each mask (masks x names), the masked crop on grey."""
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
        return (model.logit_scale.exp() * pics @ words.T).softmax(-1).cpu().numpy()


def _park(where: str) -> None:
    """Move every loaded model to `where` ("cpu" frees the GPU for the detector, "cuda" brings them back)."""
    import torch

    for value in _models.values():
        for item in value if isinstance(value, tuple) else (value,):
            module = getattr(item, "model", item)
            if isinstance(module, torch.nn.Module):
                module.to(where)
    if where == "cpu":
        torch.cuda.empty_cache()


def detect(rgb: np.ndarray) -> list[tuple[str, tuple[float, float, float, float]]]:
    """Objects Florence-2 finds in the picture (its <OD> task): (name, (x0, y0, x1, y1)) pairs.

    The detector names whole objects from what it sees (deer, cake, mobile phone) instead of picking from a fixed
    word list. It is loaded for this call only and freed afterwards, so the other models keep the GPU memory.
    """
    import torch
    from PIL import Image
    from transformers import AutoModelForCausalLM, AutoProcessor

    on_gpu = device() == "cuda"
    dtype = torch.float16 if on_gpu else torch.float32
    if on_gpu:
        _park("cpu")  # the other models wait in RAM, so the GPU never holds more than one large model
    proc = AutoProcessor.from_pretrained(DETECT, trust_remote_code=True, revision=DETECT_REVISION)
    model = (
        AutoModelForCausalLM.from_pretrained(
            DETECT, trust_remote_code=True, revision=DETECT_REVISION, torch_dtype=dtype
        )
        .to(device())
        .eval()
    )
    image = Image.fromarray(rgb)
    try:
        with torch.no_grad():
            inputs = proc(text="<OD>", images=image, return_tensors="pt").to(device(), dtype)
            ids = model.generate(
                input_ids=inputs["input_ids"], pixel_values=inputs["pixel_values"], max_new_tokens=1024, num_beams=3
            )
        text = proc.batch_decode(ids, skip_special_tokens=False)[0]
        found = proc.post_process_generation(text, task="<OD>", image_size=image.size)["<OD>"]
    finally:
        del model
        if on_gpu:
            torch.cuda.empty_cache()
            _park("cuda")
    H, W = rgb.shape[:2]
    out = []
    for label, (x0, y0, x1, y1) in zip(found["labels"], found["bboxes"]):
        if (x1 - x0) * (y1 - y0) < SCENE_SHARE * H * W:
            out.append((label.strip().lower(), (x0, y0, x1, y1)))
    return out


def box_masks(rgb: np.ndarray, boxes: list[tuple[float, float, float, float]]) -> list[np.ndarray]:
    """SAM's mask of the object in each box (box prompts, one best mask each)."""
    if not boxes:
        return []
    import torch
    from PIL import Image
    from transformers import SamProcessor

    generator = _get(
        "sam", lambda: pipeline("mask-generation", model=_sam_id(), device=0 if device() == "cuda" else -1)
    )
    proc = _get("sam_processor", lambda: SamProcessor.from_pretrained(_sam_id()))
    inputs = proc(Image.fromarray(rgb), input_boxes=[[list(map(float, b)) for b in boxes]], return_tensors="pt")
    inputs = inputs.to(device())
    with torch.no_grad():
        out = generator.model(**inputs, multimask_output=False)
    masks = proc.image_processor.post_process_masks(
        out.pred_masks.cpu(), inputs["original_sizes"].cpu(), inputs["reshaped_input_sizes"].cpu()
    )[0]
    H, W = rgb.shape[:2]
    out = []
    for m, (x0, y0, x1, y1) in zip(masks, boxes):
        # SAM may spill past the box onto a backdrop behind the object; the object stays in its box (+2 px)
        inside = np.zeros((H, W), bool)
        inside[max(0, int(y0) - 2) : min(H, int(y1) + 3), max(0, int(x0) - 2) : min(W, int(x1) + 3)] = True
        out.append(np.asarray(m[0], bool) & inside)
    return out


def named_masks(rgb: np.ndarray, with_boxes: bool = False) -> list[tuple]:
    """The detector's objects as (name, SAM mask) pairs (with `with_boxes`, (name, mask, box)), names checked by CLIP.

    The detector is trained mostly on photos and can misname a drawing (a lighthouse called "rocket"). CLIP then
    compares the name with a general noun list on the object's pixels: the name stays unless CLIP finds it very
    unlikely and is sure of another noun.
    """
    from .objects import EXTRA_NAMES

    found = detect(rgb)
    masks = box_masks(rgb, [box for _, box in found])
    keep = [(name, m, box) for (name, box), m in zip(found, masks) if m.any()]
    if not keep:
        return []
    vocab = sorted(set(EXTRA_NAMES) | {name for name, _, _ in keep})
    if with_boxes:  # drawings: SAM's mask may hold only a part (a boat's sail), so CLIP looks at the whole box
        H, W = rgb.shape[:2]
        looks = []
        for _, _, (x0, y0, x1, y1) in keep:
            m = np.zeros((H, W), bool)
            m[max(0, int(y0)) : int(y1) + 1, max(0, int(x0)) : int(x1) + 1] = True
            looks.append(m)
    else:
        looks = [m for _, m, _ in keep]
    probs = clip_probs(rgb, looks, vocab)
    out = []
    for (name, mask, box), row in zip(keep, probs):
        top = int(row.argmax())
        if row[top] >= SURE_CLIP_PROB and row[vocab.index(name)] < WRONG_CLIP_PROB:
            name = vocab[top]
        out.append((name, mask, box) if with_boxes else (name, mask))
    return out
