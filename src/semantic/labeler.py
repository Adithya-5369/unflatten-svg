"""
Semantic labelling: decide what each segment shows, for example whether it is part of a tree.

ClipLabeler
    Open-vocabulary zero-shot labelling with CLIP. For a query such as "tree" it returns, for each segment,
    P(tree) from a softmax over the query and a list of distractor prompts. The result is a calibrated
    "tree or not tree" decision rather than a raw similarity score. Needs `transformers` and the Hugging Face
    model weights.
StubLabeler
    A rule-based stand-in with the same interface, used by the tests so the plumbing can be checked offline.

group_objects() merges touching segments that answer "yes" to the same query into one object (trunk and crown
become one "tree"). This is what turns a layer into an editable object instead of a loose blob.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image

DEFAULT_DISTRACTORS = [
    "a background",
    "plain geometric shape",
    "text",
    "a person",
    "an animal",
    "a building",
    "a vehicle",
    "a flower or plant that is not a tree",
    "a chain",
    "a logo or emblem",
    "a tool",
    "an abstract pattern",
    "a face",
    "food",
    "furniture",
    "a symbol or icon",
]


def segment_crop(rgb: np.ndarray, mask: np.ndarray, pad: int = 6, size: int = 224) -> Image.Image:
    """Crop one segment out of the image for a classifier.

    The crop is the segment's bounding box plus `pad` pixels, with everything outside the mask painted white,
    resized so that its longer side is `size` pixels.
    """
    ys, xs = np.nonzero(mask)
    y0 = max(ys.min() - pad, 0)
    y1 = min(ys.max() + pad + 1, rgb.shape[0])
    x0 = max(xs.min() - pad, 0)
    x1 = min(xs.max() + pad + 1, rgb.shape[1])
    crop = rgb[y0:y1, x0:x1].copy()
    crop_mask = mask[y0:y1, x0:x1]
    crop[~crop_mask] = (255, 255, 255)
    im = Image.fromarray(crop)
    scale = size / max(im.size)
    return im.resize((max(1, int(im.width * scale)), max(1, int(im.height * scale))), Image.LANCZOS)


class ClipLabeler:
    """Zero-shot segment labeller built on a CLIP model."""

    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)

    def probs(self, crops: Sequence[Image.Image], prompts: Sequence[str]) -> np.ndarray:
        """Return an (n_crops, n_prompts) array of softmax probabilities over the prompts for each crop."""
        torch = self.torch
        with torch.no_grad():
            inputs = self.proc(text=list(prompts), images=list(crops), return_tensors="pt", padding=True).to(
                self.device
            )
            logits = self.model(**inputs).logits_per_image  # n_crops x n_prompts
            return logits.softmax(-1).cpu().numpy()

    def query(self, rgb, segments, query: str, distractors: Sequence[str] = DEFAULT_DISTRACTORS) -> dict[int, float]:
        """Return {segment id: probability that the segment shows `query`} against the distractor prompts."""
        prompts = [f"a flat vector illustration of {query}"] + [
            f"a flat vector illustration of {d}" for d in distractors
        ]
        crops = [segment_crop(rgb, s.mask) for s in segments]
        query_probs = self.probs(crops, prompts)[:, 0]
        return {s.id: float(v) for s, v in zip(segments, query_probs)}


class StubLabeler:
    """Rule-based labeller for tests.

    `rule_fn(segment, rgb)` returns a {query: probability} dict for one segment; queries it does not mention
    get probability 0.
    """

    def __init__(self, rule_fn: Callable):
        self.rule_fn = rule_fn

    def query(self, rgb, segments, query: str, **_) -> dict[int, float]:
        return {s.id: float(self.rule_fn(s, rgb).get(query, 0.0)) for s in segments}


def group_objects(rgb, segments, labeler, queries: Sequence[str], thresh: float = 0.5) -> list[dict]:
    """Label segments with their best query and merge touching segments with the same label into objects.

    A segment takes the query with the highest probability, if that probability is at least `thresh`.
    Each segment's `label` and `scores` attributes are set as a side effect.

    Returns a list of {"query", "member_ids", "p"} dicts, where "p" is the mean probability of the members.
    """
    import cv2

    best: dict[int, tuple] = {}
    for query in queries:
        for sid, p in labeler.query(rgb, segments, query).items():
            if p >= thresh and (sid not in best or p > best[sid][1]):
                best[sid] = (query, p)
    for s in segments:
        if s.id in best:
            s.label, s.scores = best[s.id][0], {best[s.id][0]: best[s.id][1]}
        else:
            s.label, s.scores = None, {}
    by_id = {s.id: s for s in segments}
    groups, seen = [], set()
    for sid, (query, _) in best.items():
        if sid in seen:
            continue
        stack, members = [sid], []
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            members.append(cur)
            ring = cv2.dilate(by_id[cur].mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
            for other, (other_query, _) in best.items():
                if other not in seen and other_query == query and (ring & by_id[other].mask).any():
                    stack.append(other)
        groups.append(
            {"query": query, "member_ids": sorted(members), "p": float(np.mean([best[m][1] for m in members]))}
        )
    return groups
