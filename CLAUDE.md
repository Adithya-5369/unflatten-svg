# unflatten.svg: notes for contributors and coding agents

Raster image to editable, layered SVG on a CPU. Site: https://unflatten-svg.vercel.app (also GitHub Pages).

## Layout
- `src/semantic/convert.py`: converter entry point `convert(data, mode, fast, deadline, progress, detail)`.
  Routes: mono, lineart, layered, photo (`src/semantic/photo/`), sketch. Do not rewrite the engine for UI work.
  The photo route ends with a lettering pass (`photo/details.py`): where the render misses the picture it finds real
  text lines (text.find_lines plus stroke and contrast checks) and redraws them as one sharp `text` group per line,
  and it drops seam strokes that make the match worse. It must never add loose colour patches (no pixel copying):
  the output stays object groups of designer shapes.
  Grouping (`photo/objects.py`): one `<g data-role="object">` per whole object (blends split, pieces joined,
  CLIP-named or colour-named), `data-role="set"` for many small alike pieces, background parts under the
  background group. Empty groups are not written. Objects the detector (Florence-2, `photo/models.py` `detect`)
  finds come first and keep its name; the detector runs alone on the GPU (other models parked in RAM) so the peak
  stays under 4 GB. Illustrations use the same detector where the photo models are installed
  (`layered.py` `_named_groups`, kind "named"): the shapes of a found object become one named group.
  Sketch route (`sketch.py`): a hand-made drawing on paper is recognised on the uncleaned upload (paper, thin
  strokes, hand-made look, areas the ink closes off; no false hits on the gallery, references or COCO photos) and
  is redrawn, never traced: each closed area becomes the simplest fitting circle / ellipse / rect / polygon / smooth
  path with one flat colour and the ink as its stroke, loose ink becomes clean lines, touching areas form objects
  named by the detector. Needs no models (the detector only names); test drawings live outside the repo.
- `src/service/jobs.py`: durable job queue (SQLite plus worker threads). Contract: `docs/jobs.md`.
- `website/`: static site, vanilla JS, no build step, no dependencies.
  - `index.html`/`app.js`/`style.css`: landing page. It does not convert: its buttons and drop box open the studio
    (a dropped image is handed over through IndexedDB `unflatten-studio`). `extras.js`: extra sections.
  - `jobs-client.js`: conversion client (job API or NDJSON stream fallback, IndexedDB recovery).
  - `studio.html`/`studio.js`/`studio.css`: the editor (canvas views, layer tree, inspector, history, export).
    Its workspace is in IndexedDB `unflatten-studio`. `?example=<case id>` opens a precomputed example.
  - `svg-tools.js`: sanitize untrusted SVG (allowlist), id scoping (`ufs-` prefix on the page, removed on
    export), optimize, single-layer SVG, PNG, ZIP writer.
  - `cases.js` + `cases/`: precomputed examples, written by `website/build_cases.py` from `examples/manifest.json`.
    Examples are original artwork (`examples/art/`) or input images from the Qwen-Image-Layered, Qwen-SVG and
    Stable-Layers pages (`examples/reference/`, approved by the owner, always shown with a credit and source link).
    Every SVG is this engine's own conversion. SVGs over 40 KB are fetched on demand (`svg_url`), not inlined.
  - `serve.py`: local and Docker server (static files, `/api/vectorize`, `/api/jobs`).
- `api/`: Vercel Python functions (`vectorize.py` streams; there is no durable job API on Vercel).
  The public site runs on Vercel only. Hugging Face Docker Spaces need PRO since July 2026, so they are not used.
  On Vercel, a reload restarts a running conversion from the image saved in IndexedDB (`pending` flag).
- `deploy/`: hosting guide, Vercel build script, Hugging Face Space builder (needs PRO).

## Run and check
- `venv/Scripts/python.exe website/serve.py --port 8765` (add `--no-jobs` to test the Vercel-style stream path).
- Lint: `python -m ruff check src website/serve.py api`.

## Rules
- Free, open-source tools only. No paid services, no keep-alive pings.
- Vercel installs dependencies from `requirements.txt` only because `pyproject.toml` is listed in `.vercelignore`.
  Keep it there. Keep heavy dependencies out of `requirements.txt` (Vercel limit is 500 MB).
- The UI shows only real progress (converter status lines, "layer i of n"). Never show invented percentages.
- Example outputs must come from this engine. Never show another project's output as ours. A third-party input
  image needs the owner's approval and a visible credit (`credit` and `source` in the manifest).
- The project is not open source (all rights reserved, see `LICENSE`). Do not call it open source anywhere, and do
  not add a citation block.
- The landing page design is fixed: no pills, no eyebrow labels, no CTA band.
- Commits: author Adithya-5369 with the GitHub noreply email. No co-author or tool attribution lines.
