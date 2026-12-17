# Progressive Layered SVG

**Images back into the layers they were drawn with.** Upload an icon, emoji, logo or drawing; get an SVG a designer
could have made: real geometric shapes, hidden parts drawn whole, every layer named and in back-to-front order.

[Live demo](https://unflatten-svg.vercel.app) · [Website](https://adithya-5369.github.io/unflatten-svg/) · [Architecture](docs/ARCHITECTURE.md) · [Results](docs/RESULTS.md) · [Code](#inference) · [Host it](deploy/README.md) · [Contribute](CONTRIBUTING.md) · [License](#license)

![Architecture](docs/architecture_final.png)

## Takeaways

- **Covered parts come back.** When one shape covers another, the one underneath is still drawn complete
  (occlusion-constrained shape synthesis: must / forbidden / free pixels, fitted front to back).
- **Shapes are geometry, not tracings.** Circles, rectangles, polygons, exact straight lines and few-node curves,
  checked to sub-pixel accuracy against the anti-aliased input.
- **Layers you can edit.** Shapes are grouped into objects and stacked back to front; every layer is rendered and
  checked as it is added, and a layer that makes the picture worse is undone.
- **It knows what it is looking at.** A one-colour icon becomes one path (one layer); line art keeps full detail with
  strokes grouped into rings, text and parts; colour artwork gets the full layered treatment.
- **Small and local.** Runs on a laptop CPU, from a few seconds for a simple icon to under a minute for detailed artwork. No GPU needed: the one learned part, a 1 MB shape recogniser, ships in the repo and runs through OpenCV.

## Results

500 held-out designer SVGs from SVG-Stack, rendered and converted back, so every hidden shape has a ground truth.

| Method | Pixel match (SSIM) | Hidden-shape IoU | Layer order | Coordinates |
|---|---|---|---|---|
| **Ours** | **0.9855** | **0.683** | **0.937** | **203** |
| Open Vectorizer | 0.9846 | 0.522 | 0.808 | 638 |
| VTracer | 0.9627 | 0.614 | 0.937 | 789 |

Same pixel accuracy as the best flat vectoriser, with hidden shapes recovered and a third of the coordinates.
On a re-built Underdraw-protocol emoji benchmark (200 icons, 860 covered shapes) our completions are better than
VTracer's where both find the shape (p-hIoU 0.306 vs 0.236); touching parts of exactly the same colour still merge.
Full numbers, ablations and the history of every change: [docs/RESULTS.md](docs/RESULTS.md).

## Inference

Python 3.11+ on Windows, macOS or Linux. `cairosvg` needs the Cairo library (on Windows the GTK runtime or a
`cairo` wheel; on macOS `brew install cairo`; on Linux `apt install libcairo2`).

```bash
git clone https://github.com/Adithya-5369/unflatten-svg.git
cd unflatten-svg
python -m venv venv
venv\Scripts\activate            # macOS / Linux: source venv/bin/activate
pip install -r requirements.txt
```

### Command line

```bash
# auto-detects one-colour icon / line art / colour artwork
python -m src.semantic.convert input.png output.svg

# force a route and save the stats (kind, layers, shapes, colours, seconds)
python -m src.semantic.convert logo.png logo.svg --mode mono --json stats.json
```

Modes: `auto` (default), `mono` (one path), `lineart` (stroke groups), `layered` (amodal colour layers),
`photo` (objects in depth order). Add `--detail high` to work on a larger copy (keeps small parts, slower).

### Photos

```bash
pip install -r requirements-photo.txt
python -m src.semantic.convert photo.jpg photo.svg
```

With `torch` and `transformers` installed, photos are rebuilt as objects rather than traced as colour patches:
a panoptic segmenter and SAM find and name the objects, a depth model and occlusion cues decide which lies over
which, hidden parts are completed (an envelope under a card comes back as one rectangle, plank seams continue under
objects), and each object is drawn with a few smooth gradient shapes. Textured objects such as a flower cluster
become one motif repeated with `<use>`. Each object is a `<g data-role="object">` with its parts inside. A GPU is
used when present. The first run downloads about 3 GB of models. Set `UNFLATTEN_PHOTO=0` to keep the older route.

### Python

```python
from src.semantic.convert import convert

result = convert(open("emoji.png", "rb").read(), mode="auto")
open("emoji.svg", "w").write(result["svg"])
print(result["kind"], result["layers"], "layers,", result["shapes"], "shapes")
```

### Local web app

```bash
python website/serve.py           # open http://localhost:8000
# POST /api/vectorize?mode=auto|mono|layered|lineart   (body = image bytes) -> JSON with "svg" and stats
```

The site (examples, architecture, results) is in [`website/`](website/). It is published on GitHub Pages and, together
with the converter, on Vercel at https://unflatten-svg.vercel.app (see [deploy/README.md](deploy/README.md)).

## Reproducing the benchmarks

```bash
# real designer SVGs from SVG-Stack (download with src/evaluation/prepare_real_svgs.py)
python -m src.evaluation.dev_bench --build-cache real200.pkl --svg-dir data/raw/real_occ_svgs
python -m src.evaluation.dev_bench --cache real200.pkl --svg-dir data/raw/real_occ_svgs --split all \
       --variants "ours_pro,vtracer,ours_pro:synth_free=0,ours_pro:shape_synth=0"

# Underdraw-protocol emoji benchmark (set included in data/raw/underdraw_like)
python -m src.evaluation.underdraw_protocol run --variants ours_pro,vtracer
```

## Repository layout

| Path | What it is |
|---|---|
| `src/semantic/convert.py` | entry point: recognition, routing, cropping, transparency, stats |
| `src/semantic/designer_pro.py`, `layered.py`, `flat.py`, `designer.py` | layered method: regions, occlusion order, amodal completion, grouping, progressive build |
| `src/semantic/shape_synth.py` | occlusion-constrained shape synthesis and exact primitive refits |
| `src/semantic/shape_net.py`, `models/` | learned shape recogniser (CPU): names a shape (circle, ring, star...) so it can be rebuilt from a dirty or partly hidden outline; every proposal is still checked |
| `tools/shape_net/` | its training data generator and trainer (GPU optional, minutes) |
| `src/semantic/progressive.py` | outline fitter: exact lines, sharp corners, sub-pixel edges |
| `src/semantic/lineart.py` | line-art route |
| `src/evaluation/` | benchmarks, metrics, statistics |
| `website/` | project page and local server |
| `docs/` | architecture figure (and its generator), results log |

## Acknowledgements

The website examples are original artwork drawn for this project (`examples/art`) and input images from the
Qwen-Image-Layered and Qwen-SVG blogs (Qwen team, Alibaba) and the Stable-Layers page (Stability AI), credited on the
page next to each one; every SVG shown is this project's own conversion. The benchmarks used scenes from
SVG-Stack (StarVector); emoji from Twemoji (CC-BY 4.0), FXEmoji (CC-BY 4.0), EmojiOne 2
(CC-BY 4.0), Fluent Emoji (MIT) and Noto Emoji (Apache 2.0). Baselines: VTracer and Open Vectorizer.

## License

Not open source. Copyright (c) 2026 Adithya-5369. All rights reserved. The code is public so it can be read and
reviewed. Using, copying, changing or redistributing it, in whole or in part, needs written permission from the
author: ask through a GitHub issue. See [LICENSE](LICENSE).
