---
title: unflatten.svg
emoji: 🧅
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
short_description: Image to SVG, layer by layer.
---

# unflatten.svg

Image to SVG, layer by layer: real shapes, hidden parts filled in, every layer ready to edit.

This Space runs the website and the converter API from
[github.com/Adithya-5369/progressive-layered-svg](https://github.com/Adithya-5369/progressive-layered-svg).

API: `POST /api/vectorize?mode=auto|mono|lineart|layered` with the image bytes as the body; `GET /api/health`.

A product by [Baffling Labs](https://www.linkedin.com/company/bafflinglabs/).
