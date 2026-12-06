"""
Semantic labeler  (the "brain", part 2: WHAT is each region — "tree or not?").

ClipLabeler : open-vocabulary zero-shot CLIP. For a query like "tree" it returns, per segment,
              P(tree) from a softmax over [query + distractors], so the answer is a calibrated
              "tree vs not-tree" decision rather than a raw similarity.
              (needs `transformers` + HF weights; NOT exercised in the sandbox, which has no HF access.)
StubLabeler : rule-based stand-in (used by the tests so the plumbing is verified offline).

group_objects() merges touching segments that all say "yes" to the same query into ONE object
(trunk + crown -> "tree"), which is what makes a layer an *editable object* instead of a blob.
"""
from __future__ import annotations
from typing import Callable, Dict, List, Sequence
import numpy as np
from PIL import Image

DEFAULT_DISTRACTORS = ["a background", "plain geometric shape", "text", "a person", "an animal", "a building", "a vehicle", "a flower or plant that is not a tree",
                       "a chain", "a logo or emblem", "a tool", "an abstract pattern", "a face", "food", "furniture", "a symbol or icon"]


def segment_crop(rgb: np.ndarray, mask: np.ndarray, pad: int = 6, size: int = 224) -> Image.Image:
    ys, xs = np.nonzero(mask)
    y0, y1, x0, x1 = max(ys.min() - pad, 0), min(ys.max() + pad + 1, rgb.shape[0]), max(xs.min() - pad, 0), min(xs.max() + pad + 1, rgb.shape[1])
    crop = rgb[y0:y1, x0:x1].copy()
    m = mask[y0:y1, x0:x1]
    crop[~m] = (255, 255, 255)
    im = Image.fromarray(crop)
    s = size / max(im.size)
    return im.resize((max(1, int(im.width * s)), max(1, int(im.height * s))), Image.LANCZOS)


class ClipLabeler:
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32", device: str | None = None):
        import torch
        from transformers import CLIPModel, CLIPProcessor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device).eval()
        self.proc = CLIPProcessor.from_pretrained(model_name)

    def probs(self, crops: Sequence[Image.Image], prompts: Sequence[str]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad():
            inp = self.proc(text=list(prompts), images=list(crops), return_tensors="pt", padding=True).to(self.device)
            logits = self.model(**inp).logits_per_image          # n_crops x n_prompts
            return logits.softmax(-1).cpu().numpy()

    def query(self, rgb, segments, query: str, distractors: Sequence[str] = DEFAULT_DISTRACTORS) -> Dict[int, float]:
        prompts = [f"a flat vector illustration of {query}"] + [f"a flat vector illustration of {d}" for d in distractors]
        crops = [segment_crop(rgb, s.mask) for s in segments]
        p = self.probs(crops, prompts)[:, 0]
        return {s.id: float(v) for s, v in zip(segments, p)}


class StubLabeler:
    """rule_fn(segment, rgb) -> {query: prob}"""
    def __init__(self, rule_fn: Callable):
        self.rule_fn = rule_fn

    def query(self, rgb, segments, query: str, **_) -> Dict[int, float]:
        return {s.id: float(self.rule_fn(s, rgb).get(query, 0.0)) for s in segments}


def group_objects(rgb, segments, labeler, queries: Sequence[str], thresh: float = 0.5) -> List[dict]:
    """Returns [{'query','member_ids','p'}...]. Segment -> its best query if p>=thresh; touching members of the same query merge."""
    import cv2
    best: Dict[int, tuple] = {}
    for q in queries:
        for sid, p in labeler.query(rgb, segments, q).items():
            if p >= thresh and (sid not in best or p > best[sid][1]):
                best[sid] = (q, p)
    for s in segments:
        s.label, s.scores = (best[s.id][0], {best[s.id][0]: best[s.id][1]}) if s.id in best else (None, {})
    by = {s.id: s for s in segments}
    groups, seen = [], set()
    for sid, (q, p) in best.items():
        if sid in seen:
            continue
        stack, members = [sid], []
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur); members.append(cur)
            ring = cv2.dilate(by[cur].mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(bool)
            for o, (qo, _) in best.items():
                if o not in seen and qo == q and (ring & by[o].mask).any():
                    stack.append(o)
        groups.append({"query": q, "member_ids": sorted(members), "p": float(np.mean([best[m][1] for m in members]))})
    return groups
