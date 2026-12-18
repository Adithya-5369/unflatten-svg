"""Photo editability benchmark: can a designer select each real object of a photo in a few clicks?

Held-out photos: COCO val2017 images with human-drawn instance masks (never used while developing the photo route).
For every method the SVG is scored on:

- Pass@k: a ground-truth object passes at k when at most k top-level selectable units (a top-level <g> or a loose
  shape: what one click selects in Illustrator or Figma) together cover at least 80% of the object's pixels with at
  least 80% precision. Units are picked greedily (the best-helping unit first), so the count is a lower bound for both
  methods alike. Clicks: the number needed (51 = not reachable within 50).
- best single-unit IoU with the object;
- name accuracy: the label of the unit that selects the object in one click matches the COCO class (ours only;
  traditional tracers have no names);
- fidelity: SSIM and mean L1 of the rendered SVG against the photo; file size; shape count.

Unit ownership of each pixel comes from an ID render: every unit is recoloured with its own index, without
anti-aliasing, so the render says which unit is visible where.

    python -m src.evaluation.photo_editability prepare --n 30
    python -m src.evaluation.photo_editability run ours
    python -m src.evaluation.photo_editability run vtracer
    python -m src.evaluation.photo_editability score
"""

from __future__ import annotations

import argparse
import io
import json
import random
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COCO_JSON = Path("D:/Technical Works/Major Project/data/raw/coco_val2017/instances_val2017.json")
DATA = ROOT / "data" / "raw" / "coco_photo_edit"
OUT = ROOT / "data" / "results" / "photo_edit"
MIN_SHARE = 0.01  # objects smaller than this share of the photo are not scored
RECALL, PRECISION, MAX_CLICKS = 0.8, 0.8, 50
SHAPES = ("path", "circle", "ellipse", "rect", "polygon", "polyline", "line", "text", "use")

# COCO class -> names that count as correct (besides the class name itself)
SYNONYMS = {
    "person": {"man", "woman", "boy", "girl", "child", "kid", "people", "human", "lady", "player", "baby"},
    "cell phone": {"phone", "mobile phone", "smartphone", "telephone"},
    "dining table": {"table", "desk"},
    "couch": {"sofa"},
    "motorcycle": {"motorbike", "scooter"},
    "airplane": {"aeroplane", "plane", "aircraft", "jet"},
    "tv": {"television", "monitor", "screen"},
    "potted plant": {"plant", "houseplant", "flowerpot", "flower pot"},
    "cup": {"mug", "glass", "coffee cup"},
    "bicycle": {"bike"},
    "laptop": {"computer", "notebook"},
    "sports ball": {"ball", "football", "tennis ball", "soccer ball"},
    "wine glass": {"glass"},
    "hot dog": {"sausage"},
    "donut": {"doughnut"},
    "teddy bear": {"bear", "toy", "teddy"},
    "handbag": {"bag", "purse"},
    "backpack": {"bag"},
    "suitcase": {"bag", "luggage"},
    "car": {"vehicle", "taxi"},
    "truck": {"vehicle", "lorry"},
    "bus": {"vehicle"},
    "boat": {"ship", "sailboat"},
    "bird": {"duck", "seagull", "pigeon", "parrot"},
    "dog": {"puppy"},
    "cat": {"kitten"},
    "cow": {"cattle", "bull"},
    "sheep": {"lamb"},
    "horse": {"pony"},
    "bed": {"mattress"},
    "chair": {"seat", "stool"},
    "remote": {"remote control"},
    "mouse": {"computer mouse"},
    "keyboard": {"computer keyboard"},
    "refrigerator": {"fridge"},
    "oven": {"stove"},
    "toilet": {"toilet seat"},
    "skis": {"ski"},
    "surfboard": {"board"},
    "skateboard": {"board"},
    "snowboard": {"board"},
    "frisbee": {"disc"},
}


def name_ok(label: str | None, cls: str) -> bool:
    if not label:
        return False
    label = label.lower().replace("_", " ").strip()
    for suffix in (" pieces", "s"):
        if label.endswith(suffix) and label[: -len(suffix)] in ({cls} | SYNONYMS.get(cls, set())):
            return True
    return label == cls or label in SYNONYMS.get(cls, set()) or cls in label.split() or label in cls.split()


# ---------------------------------------------------------------------------------------------------- prepare
def prepare(n: int, seed: int = 0) -> None:
    import cv2

    coco = json.loads(COCO_JSON.read_text())
    cats = {c["id"]: c["name"] for c in coco["categories"]}
    images = {im["id"]: im for im in coco["images"]}
    by_image: dict[int, list] = {}
    for a in coco["annotations"]:
        by_image.setdefault(a["image_id"], []).append(a)
    pool = []
    for iid, anns in sorted(by_image.items()):
        im = images[iid]
        if any(a["iscrowd"] for a in anns):
            continue
        big = [a for a in anns if a["area"] >= MIN_SHARE * im["width"] * im["height"]]
        if 2 <= len(big) <= 8:
            pool.append(iid)
    random.Random(seed).shuffle(pool)
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = []
    for iid in pool[:n]:
        im = images[iid]
        W, H = im["width"], im["height"]
        path = DATA / im["file_name"]
        if not path.exists():
            with urllib.request.urlopen(f"http://images.cocodataset.org/val2017/{im['file_name']}", timeout=60) as r:
                path.write_bytes(r.read())
        objs = []
        masks = []
        for a in by_image[iid]:
            if a["area"] < MIN_SHARE * W * H:
                continue
            m = np.zeros((H, W), np.uint8)
            for poly in a["segmentation"]:
                pts = np.asarray(poly, np.float32).reshape(-1, 2).round().astype(np.int32)
                cv2.fillPoly(m, [pts], 1)
            masks.append(m.astype(bool))
            objs.append(cats[a["category_id"]])
        np.savez_compressed(DATA / f"{iid}_masks.npz", masks=np.stack(masks))
        manifest.append({"id": iid, "file": im["file_name"], "width": W, "height": H, "objects": objs})
        print(iid, objs, flush=True)
    (DATA / "manifest.json").write_text(json.dumps(manifest, indent=1))


# ---------------------------------------------------------------------------------------------------- run
def run(method: str) -> None:
    manifest = json.loads((DATA / "manifest.json").read_text())
    out = OUT / method
    out.mkdir(parents=True, exist_ok=True)
    times = json.loads((out / "times.json").read_text()) if (out / "times.json").exists() else {}
    for item in manifest:
        svg_path = out / f"{item['id']}.svg"
        if svg_path.exists():
            continue
        src = DATA / item["file"]
        t = time.time()
        if method == "ours":
            sys.path.insert(0, str(ROOT / "src"))
            from semantic.convert import convert

            svg = convert(src.read_bytes(), mode="photo")["svg"]
            svg_path.write_text(svg, encoding="utf8")
        elif method == "vtracer":
            import vtracer

            svg_path.write_text(vtracer.convert_bytes(src.read_bytes()), encoding="utf8")
        else:
            raise SystemExit(f"unknown method {method}")
        times[str(item["id"])] = round(time.time() - t, 2)
        (out / "times.json").write_text(json.dumps(times, indent=1))
        print(method, item["id"], times[str(item["id"])], "s", flush=True)


# ---------------------------------------------------------------------------------------------------- score
def _render(svg: bytes, W: int, H: int, background: str) -> np.ndarray:
    import cairosvg
    from PIL import Image

    png = cairosvg.svg2png(bytestring=svg, output_width=W, output_height=H, background_color=background)
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def id_map(svg_text: str, W: int, H: int) -> tuple[np.ndarray, list[dict]]:
    """Which top-level unit is visible at each pixel (-1: none), and the units (tag, id, label)."""
    from lxml import etree

    root = etree.fromstring(svg_text.encode())
    ns = "{http://www.w3.org/2000/svg}"
    skip = {"defs", "style", "title", "desc", "metadata", "linearGradient", "radialGradient", "symbol"}
    units = [e for e in root if isinstance(e.tag, str) and e.tag.replace(ns, "") not in skip]
    for e in root.iter():  # shared definitions (motif symbols) follow the colour of the <use> that draws them
        if not isinstance(e.tag, str):
            continue
        if any(a.tag.replace(ns, "") in ("symbol", "defs") for a in e.iterancestors()):
            if e.get("fill") not in (None, "none"):
                e.set("fill", "currentColor")
            if e.get("stroke") not in (None, "none"):
                e.set("stroke", "currentColor")
            for a in ("opacity", "fill-opacity", "stroke-opacity", "style"):
                e.attrib.pop(a, None)
    info = []
    for i, u in enumerate(units):
        colour = f"#{i + 1:06x}"
        for e in [u, *u.iter()]:
            if not isinstance(e.tag, str):
                continue
            for a in ("opacity", "fill-opacity", "stroke-opacity", "style", "filter", "mask", "clip-path"):
                e.attrib.pop(a, None)
            if e is u or e.get("fill") not in (None, "none"):
                if e is u and e.get("fill") == "none":
                    pass
                else:
                    e.set("fill", colour)
            if e.get("stroke") not in (None, "none"):
                e.set("stroke", colour)
            e.set("color", colour)
        info.append(
            {"tag": u.tag.replace(ns, ""), "id": u.get("id"), "label": u.get("data-label") or u.get("data-object")}
        )
    root.set("shape-rendering", "crispEdges")
    img = _render(etree.tostring(root), W, H, "#000000").astype(np.int64)
    ids = (img[..., 0] << 16) | (img[..., 1] << 8) | img[..., 2]
    ids = ids - 1
    ids[(ids < 0) | (ids >= len(units))] = -1
    return ids, info


def clicks_for(ids: np.ndarray, mask: np.ndarray, n_units: int) -> tuple[int, int]:
    """(clicks needed or MAX_CLICKS + 1, unit picked first)."""
    flat = ids.ravel() + 1
    total = np.bincount(flat, minlength=n_units + 1)[1:].astype(np.int64)
    inside = np.bincount(flat[mask.ravel()], minlength=n_units + 1)[1:].astype(np.int64)
    need = mask.sum()
    chosen, cover, size = [], 0, 0
    gain = 2 * inside - total
    for step in range(1, MAX_CLICKS + 1):
        if chosen:
            gain[chosen[-1]] = -(10**12)
        u = int(np.argmax(gain))
        if gain[u] <= 0:
            break
        chosen.append(u)
        cover += inside[u]
        size += total[u]
        if cover >= RECALL * need and cover >= PRECISION * size:
            return step, chosen[0]
    return MAX_CLICKS + 1, (chosen[0] if chosen else -1)


def score(methods: list[str]) -> None:
    from PIL import Image
    from skimage.metrics import structural_similarity

    manifest = json.loads((DATA / "manifest.json").read_text())
    summary, rows = {}, []
    for method in methods:
        times = json.loads((OUT / method / "times.json").read_text())
        per_obj, per_img = [], []
        for item in manifest:
            svg_path = OUT / method / f"{item['id']}.svg"
            if not svg_path.exists():
                continue
            W, H = item["width"], item["height"]
            text = svg_path.read_text(encoding="utf8")
            photo = np.asarray(Image.open(DATA / item["file"]).convert("RGB"))
            ren = _render(text.encode(), W, H, "white")
            ssim = structural_similarity(photo, ren, channel_axis=2, data_range=255)
            l1 = float(np.abs(photo.astype(float) - ren.astype(float)).mean() / 255)
            n_shapes = sum(text.count(f"<{t} ") + text.count(f"<{t}>") for t in SHAPES)
            ids, units = id_map(text, W, H)
            masks = np.load(DATA / f"{item['id']}_masks.npz")["masks"]
            for cls, m in zip(item["objects"], masks):
                k, first = clicks_for(ids, m, len(units))
                inter = np.bincount(ids[m] + 1, minlength=len(units) + 1)[1:]
                tot = np.bincount(ids.ravel() + 1, minlength=len(units) + 1)[1:]
                iou = inter / np.maximum(tot + m.sum() - inter, 1)
                best = int(np.argmax(iou))
                label = units[first]["label"] if (k == 1 and first >= 0) else None
                per_obj.append(
                    {
                        "image": item["id"],
                        "class": cls,
                        "clicks": k,
                        "best_iou": float(iou[best]),
                        "label": label,
                        "name_ok": name_ok(label, cls) if k == 1 else False,
                    }
                )
            per_img.append(
                {
                    "image": item["id"],
                    "ssim": ssim,
                    "l1": l1,
                    "kb": len(text.encode()) / 1024,
                    "shapes": n_shapes,
                    "units": len(units),
                    "sec": times.get(str(item["id"])),
                }
            )
        clicks = np.array([o["clicks"] for o in per_obj])
        summary[method] = {
            "images": len(per_img),
            "objects": len(per_obj),
            "pass@1": float((clicks <= 1).mean()),
            "pass@3": float((clicks <= 3).mean()),
            "pass@10": float((clicks <= 10).mean()),
            "median_clicks": float(np.median(clicks)),
            "best_unit_iou": float(np.mean([o["best_iou"] for o in per_obj])),
            "named_right_of_all": float(np.mean([o["name_ok"] for o in per_obj])),
            "ssim": float(np.mean([r["ssim"] for r in per_img])),
            "l1": float(np.mean([r["l1"] for r in per_img])),
            "kb": float(np.mean([r["kb"] for r in per_img])),
            "shapes": float(np.mean([r["shapes"] for r in per_img])),
            "top_units": float(np.mean([r["units"] for r in per_img])),
            "sec": float(np.mean([r["sec"] for r in per_img if r["sec"] is not None])),
        }
        rows.append((method, per_obj, per_img))
    report = {"summary": summary, "detail": {m: {"objects": o, "images": i} for m, o, i in rows}}
    if len(rows) == 2:
        from scipy.stats import wilcoxon

        a = {(o["image"], i): o["clicks"] for i, o in enumerate(rows[0][1])}
        b = {(o["image"], i): o["clicks"] for i, o in enumerate(rows[1][1])}
        keys = sorted(set(a) & set(b))
        x, y = np.array([a[k] for k in keys]), np.array([b[k] for k in keys])
        diff = x != y
        report["paired_clicks"] = {
            "n": len(keys),
            f"{rows[0][0]}_fewer": int((x < y).sum()),
            f"{rows[1][0]}_fewer": int((x > y).sum()),
            "ties": int((~diff).sum()),
            "wilcoxon_p": float(wilcoxon(x[diff], y[diff]).pvalue) if diff.sum() >= 5 else None,
        }
        sa = {r["image"]: r["ssim"] for r in rows[0][2]}
        sb = {r["image"]: r["ssim"] for r in rows[1][2]}
        common = sorted(set(sa) & set(sb))
        report["paired_ssim_wilcoxon_p"] = float(wilcoxon([sa[c] for c in common], [sb[c] for c in common]).pvalue)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(report, indent=1))
    print(
        json.dumps(
            {
                "summary": summary,
                "paired_clicks": report.get("paired_clicks"),
                "paired_ssim_p": report.get("paired_ssim_wilcoxon_p"),
            },
            indent=1,
        )
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--n", type=int, default=30)
    r = sub.add_parser("run")
    r.add_argument("method", choices=["ours", "vtracer"])
    s = sub.add_parser("score")
    s.add_argument("methods", nargs="*", default=["ours", "vtracer"])
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare(args.n)
    elif args.cmd == "run":
        run(args.method)
    else:
        score(args.methods)


if __name__ == "__main__":
    main()
