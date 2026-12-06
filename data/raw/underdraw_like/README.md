# Underdraw-like amodal benchmark (re-built 2026-12-06)

Underdraw (arXiv 2611.36075) did not release code or data. This folder re-builds their test set by their recipe:
200 flat icons sampled (seed 0) from Twemoji 75 / FXEmoji 61 / EmojiOne 2.x 42 / Fluent Emoji flat 20 / Noto 2,
keeping SVGs with opaque fills, 2-40 drawable elements, no strokes/clip/mask/use, and >= 1 occluded element.
Result: 200 icons, 860 occluded targets (Underdraw: 732). `manifest.json` lists source path, layers and targets per icon.
Built and scored by `python -m src.evaluation.underdraw_protocol prepare|run|report`.

Sources (shallow sparse clones, deleted after sampling; re-clone at these commits to rebuild exactly):
| lib | repo | commit | licence |
|---|---|---|---|
| twemoji | github.com/jdecked/twemoji (assets/svg) | b6b55fef1e86 | CC-BY 4.0 |
| fxemoji | github.com/mozilla/fxemoji (svgs/FirefoxEmoji) | 270af343bee3 | CC-BY 4.0 |
| emojione | github.com/emojione/emojione tag v2.2.7 (assets/svg) | 0aad7f9f7969 | CC-BY 4.0 |
| fluent | github.com/microsoft/fluentui-emoji (assets/*/Flat/*.svg) | 1ffb34c752ec | MIT |
| noto | github.com/googlefonts/noto-emoji (2D/svg) | 99701e07d3d1 | Apache 2.0 |
