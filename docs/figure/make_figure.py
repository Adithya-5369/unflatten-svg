"""Architecture figure of the converter, drawn as SVG and also exported to PNG and PDF (mountain-lake example).

The figure shows the pipeline: regions, whole-shape (amodal) reasoning, grouping, the progressive layer builder
with its render feedback loop, and the final layered SVG. Thumbnails and numbers come from a real run, stored in
docs/figure/assets_v2/ (images and feedback.json). Writes architecture_final_v3.svg/.png/.pdf next to this script.

    python docs/figure/make_assets.py      # real run -> thumbnails
    python docs/figure/make_feedback.py    # ΔE maps + palette
    python docs/figure/make_figure.py      # -> architecture_final_v3.svg/.png/.pdf
"""

import base64
import json
import math
import os
import re

import cairosvg

D = os.path.dirname(os.path.abspath(__file__))
A = os.path.join(D, "assets_v2")
W, H = 1800, 800
F = "Helvetica, Arial, sans-serif"
with open(os.path.join(A, "feedback.json")) as _fh:
    FB = json.load(_fh)


# Helvetica glyph advance widths (1/1000 em), used to measure text for centring: _R regular, _B bold lowercase.
_LOWER = "abcdefghijklmnopqrstuvwxyz"
_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
# fmt: off
_R = dict(zip(_LOWER, (556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833,
                       556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500)))
_R.update(zip(_UPPER, (667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833,
                       722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611)))
# fmt: on
_R.update(
    {
        **{d: 556 for d in "0123456789"},
        " ": 278,
        "(": 333,
        ")": 333,
        ",": 278,
        ".": 278,
        "=": 584,
        "+": 584,
        "−": 584,
        "Δ": 668,
        "Ω": 560,
        "α": 578,
        "≤": 549,
        "≥": 549,
        "·": 278,
        "/": 278,
        ":": 278,
        "-": 333,
        "<": 584,
        ">": 584,
    }
)
# fmt: off
_B = dict(zip(_LOWER, (556, 611, 556, 611, 556, 333, 611, 611, 278, 278, 556, 278, 889,
                       611, 611, 611, 611, 389, 556, 333, 611, 556, 778, 556, 556, 500)))
# fmt: on


def tw(s, size, bold=False):
    """Approximate rendered width in pixels of text ``s`` (XML entities count as their character)."""
    s = s.replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    return sum((_B.get(c) if bold and c in _B else _R.get(c, 556) * (1.07 if bold else 1)) for c in s) * size / 1000


def mt(x, y, src, size=13, anchor="middle", color="#222", weight="normal", italic=False):
    """Mini math text: ``*italic*`` and ``_{subscript}`` markup, positioned by measured width.

    Each piece is its own <text> element, because cairosvg does not handle nested <tspan> styling reliably.
    """
    toks = re.findall(r"_\{[^}]*\}|\*[^*]*\*|[^_*]+", src)
    pieces = []
    for t in toks:
        if t.startswith("_{"):
            pieces.append((t[2:-1], size * 0.72, True, True))
        elif t.startswith("*"):
            pieces.append((t[1:-1], size, True, False))
        else:
            pieces.append((t, size, italic, False))
    bold = weight == "bold"
    total = sum(tw(p[0], p[1], bold) for p in pieces)
    cx = x - (total / 2 if anchor == "middle" else total if anchor == "end" else 0)
    out = []
    for t, sz, it, sb in pieces:
        st = ' font-style="italic"' if it else ""
        yy = y + (size * 0.28 if sb else 0)
        out.append(
            f'<text x="{cx:.1f}" y="{yy:.1f}" font-family="{F}" font-size="{sz:.1f}" font-weight="{weight}" '
            f'fill="{color}"{st} xml:space="preserve">{t}</text>'
        )
        cx += tw(t, sz, bold)
    return "".join(out)


def vdots(x, y, color="#444"):
    return "".join(f'<circle cx="{x}" cy="{y + i * 6}" r="1.6" fill="{color}"/>' for i in range(3))


def img(name, x, y, s, extra=""):
    with open(os.path.join(A, name + ".png"), "rb") as fh:
        b = base64.b64encode(fh.read()).decode()
    return f'<image x="{x}" y="{y}" width="{s}" height="{s}" href="data:image/png;base64,{b}" {extra}/>'


def frame(name, x, y, s, hatch=False):
    o = [
        f'<rect x="{x - 2}" y="{y - 2}" width="{s + 4}" height="{s + 4}" '
        f'fill="{"url(#hatch)" if hatch else "white"}" stroke="#999" stroke-width="1"/>'
    ]
    o.append(img(name, x, y, s))
    return "".join(o)


def box(x, y, w, h, fill, stroke, dash=True, r=10, sw=1.5):
    d = ' stroke-dasharray="6 4"' if dash else ""
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" '
        f'stroke-width="{sw}"{d}/>'
    )


def text(x, y, s, size=13, weight="normal", anchor="middle", color="#222", italic=False):
    st = ' font-style="italic"' if italic else ""
    return (
        f'<text x="{x}" y="{y}" font-family="{F}" font-size="{size}" font-weight="{weight}" fill="{color}" '
        f'text-anchor="{anchor}"{st}>{s}</text>'
    )


def lines(x, y, ls, size=12, lh=15, anchor="middle", color="#333", weight="normal", italic=False):
    return "".join(text(x, y + i * lh, s, size, weight, anchor, color, italic) for i, s in enumerate(ls))


def star(cx, cy, r=6.5, color="#c0392b"):
    pts = []
    for i in range(10):
        a = -math.pi / 2 + i * math.pi / 5
        rr = r if i % 2 == 0 else r * 0.45
        pts.append(f"{cx + rr * math.cos(a):.2f},{cy + rr * math.sin(a):.2f}")
    return f'<polygon points="{" ".join(pts)}" fill="{color}"/>'


def arrow(pts, color="#333", sw=1.8, dash=False, mk="ah"):
    d = "M" + " L".join(f"{x} {y}" for x, y in pts)
    da = ' stroke-dasharray="6 4"' if dash else ""
    return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{da} marker-end="url(#{mk})"/>'


def sub(x, y, w, h, fill, stroke, title, body, novel=False, tsize=13.5):
    o = [box(x, y, w, h, fill, stroke, dash=False, r=8, sw=1.3)]
    o.append(text(x + w / 2, y + 19, title, tsize, "bold"))
    o.append(lines(x + w / 2, y + 35, body, 11.5, 14, color="#444"))
    if novel:
        o.append(star(x + w - 11, y + 12))
    return "".join(o)


P = [
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
    "<defs>"
    '<marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#333"/></marker>'
    '<marker id="ahr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#d0312d"/></marker>'
    '<marker id="ahg" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
    'orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" fill="#555"/></marker>'
    '<pattern id="hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
    '<rect width="8" height="8" fill="#fff"/>'
    '<line x1="0" y1="0" x2="0" y2="8" stroke="#ddd" stroke-width="3"/></pattern>'
    "</defs>",
    f'<rect width="{W}" height="{H}" fill="white"/>',
]

# ============================================================ inputs (top-left)
P.append(box(15, 40, 150, 190, "white", "#777"))
P.append(mt(90, 62, "Target Image *I*", 15, weight="bold"))
P.append(text(90, 79, "(raster, any source)", 12.5, color="#444"))
P.append(frame("target", 30, 92, 120))
P.append(box(175, 40, 150, 190, "white", "#777"))
P.append(mt(250, 62, "Current Canvas *P*_{t}", 15, weight="bold"))
P.append(text(250, 79, "(rendered partial SVG)", 12.5, color="#444", italic=True))
P.append(frame("trace_06", 190, 92, 120))

# ============================================================ A regions (below inputs)
x, y, w, h = 15, 268, 310, 200
P.append(box(x, y, w, h, "#f6f9fd", "#4a7fc1"))
P.append(text(x + w / 2, y + 22, "Recognise + Designer-exact Regions", 14, "bold", color="#1f4f8f"))
P.append(star(x + w - 12, y + 14))
chips = [
    ("one colour", "1 path", "#efe6f8", "#8a63c4"),
    ("line art", "stroke groups", "#e6f4e4", "#4b9a4b"),
    ("colour", "layers", "#dbe8f8", "#4a7fc1"),
]
for i, (a, b, f, st_) in enumerate(chips):
    cx0 = x + 12 + i * 98
    P.append(box(cx0, y + 32, 92, 34, f, st_, dash=False, r=6, sw=1.1))
    P.append(text(cx0 + 46, y + 46, a, 11, "bold", color="#333"))
    P.append(text(cx0 + 46, y + 60, b, 10.5, color="#444"))
P.append(frame("regions", x + 14, y + 76, 80))
P.append(
    lines(
        x + 108,
        y + 88,
        [
            "crop object · keep transparency",
            "Adaptive Lab palette (ΔE ≤ 2.5)",
            "blur / JPEG halo bands merged",
            "colour ramps = one gradient",
        ],
        11,
        14,
        anchor="start",
        color="#333",
    )
)
pal = ["#b9e0f4"] + FB["palette"][:9]
for i, c in enumerate(pal):
    P.append(
        f'<rect x="{x + 14 + i * 28.5}" y="{y + 162}" width="24" height="20" rx="3" fill="{c}" '
        f'stroke="#888" stroke-width="0.8"/>'
    )
P.append(
    text(
        x + w / 2, y + 196, f"{FB['n_regions']} regions · palette of {len(pal)} colours", 11, color="#555", italic=True
    )
)
P.append(arrow([(90, 230), (90, 266)]))

# ============================================================ B amodal reasoning
x, y, w, h = 360, 40, 270, 428
P.append(box(x, y, w, h, "#fdf3f5", "#c8506a"))
P.append(text(x + w / 2, y + 24, "Whole-shape (Amodal) Reasoning", 15, "bold", color="#9b2c45"))
P.append(frame("amodal", x + (w - 128) / 2, y + 40, 128))
P.append(text(x + w / 2, y + 186, "red = completed hidden parts", 11, color="#a33", italic=True))
P.append(
    sub(
        x + 14,
        y + 198,
        w - 28,
        66,
        "#e3edfa",
        "#4a7fc1",
        "Occluder-bounded completion",
        ["ring · mirror · rect · bridge · hull, then the", "simplest shape, growing only behind fronts"],
        True,
    )
)
P.append(
    sub(
        x + 14,
        y + 272,
        w - 28,
        66,
        "#fbe1e6",
        "#c8506a",
        "See-through &amp; gap / inlay",
        ["c(A over G) − c(O) = (1−α)(c(G) − c(B))", "windows stay open, inlays filled"],
        True,
    )
)
P.append(
    sub(
        x + 14,
        y + 346,
        w - 28,
        66,
        "#f1f1f1",
        "#888",
        "Occlusion graph and z-order",
        ["who-covers-whom edges, cycles", "broken: back-to-front order"],
    )
)
P.append(arrow([(325, 368), (358, 368)]))

# ============================================================ C grouping
x, y, w, h = 660, 40, 250, 428
P.append(box(x, y, w, h, "#f3faf2", "#4b9a4b"))
P.append(text(x + w / 2, y + 24, "Semantic Designer Grouping", 15, "bold", color="#2f6f2f"))
P.append(frame("groups", x + (w - 128) / 2, y + 40, 128))
P.append(text(x + w / 2, y + 186, "colour = one editable group", 11, color="#2f6f2f", italic=True))
P.append(
    sub(
        x + 14,
        y + 198,
        w - 28,
        66,
        "#e6f4e4",
        "#4b9a4b",
        "Structure rules",
        ["rings, text runs, illustrations,", "repeated look-alikes, rims"],
    )
)
P.append(
    sub(
        x + 14,
        y + 272,
        w - 28,
        66,
        "#efe6f8",
        "#8a63c4",
        "Learned grouping prior",
        ["pairwise MLP on 5,465 SVG-Stack", "designer files + avg. linkage"],
    )
)
P.append(
    sub(
        x + 14,
        y + 346,
        w - 28,
        66,
        "#e6f4e4",
        "#4b9a4b",
        "Figure claim",
        ["a person / statue / tree stays", "ONE object (never split as text)"],
        True,
    )
)
P.append(arrow([(630, 220), (658, 220)]))

# group "tokens" column
tx, ty = 930, 150
P.append(text(tx + 12, ty - 26, "Groups", 12.5, color="#333"))
P.append(mt(tx + 12, ty - 11, "(*G*_{k})", 12.5, color="#333"))
gcols = ["#e74c3c", "#3c8ce0", "#5ab45a", "#f0aa28", "#9a5ac8", "#28b4b4", "#dc5aa0"]
for i, c in enumerate(gcols):
    P.append(
        f'<rect x="{tx}" y="{ty + i * 20}" width="24" height="20" fill="{c}" fill-opacity="0.8" '
        f'stroke="#555" stroke-width="0.8"/>'
    )
P.append(vdots(tx + 12, ty + 150))
P.append(arrow([(910, 220), (928, 220)]))

# ============================================================ builder (big dashed box)
bx, by, bw, bh = 975, 40, 633, 428
P.append(box(bx, by, bw, bh, "#f7f9fd", "#6f8fbf"))
P.append(text(bx + 18, by + 24, "Progressive Render-aware Layer Builder", 16, "bold", anchor="start", color="#1f3f6f"))
P.append(
    text(
        bx + 18,
        by + 42,
        "one semantic layer per step,  t = 1 … L,  back to front",
        12,
        anchor="start",
        color="#555",
        italic=True,
    )
)

# layer emitter (LLM analogue)
ex, ey, ew, eh = 1000, 150, 190, 118
P.append(box(ex, ey, ew, eh, "#dbe8f8", "#4a7fc1", dash=False, r=12, sw=1.6))
P.append(text(ex + ew / 2, ey + 34, "Layer Emitter", 16, "bold"))
P.append(mt(ex + ew / 2, ey + 56, "*E*(*B*_{t}, *P*_{t})", 14))
P.append(
    lines(
        ex + ew / 2,
        ey + 76,
        ["designer shapes, not traced:", "circle·rect·polygon·exact lines", "+ few-node Bézier, sub-pixel edges"],
        11,
        13,
        color="#444",
    )
)
P.append(star(ex + ew - 12, ey + 13))
P.append(arrow([(956, 232), (998, 232)]))  # groups -> emitter

# generated SVG layer code
cx_, cy_ = 1220, 150
P.append(text(cx_ + 92, cy_ - 22, "Generated SVG Layer", 13, "bold"))
P.append(mt(cx_ + 92, cy_ - 6, "*L*_{t}", 14))
P.append(box(cx_, cy_, 184, 118, "white", "#999", dash=True, r=6, sw=1.2))
code = [
    ('&lt;g id="object_5"&gt;', "#2a7a2a"),
    ("  &lt;polygon points=", "#c0392b"),
    ('   "442,344 431,343…"', "#c0392b"),
    ("  &lt;polygon data-amodal=", "#c0392b"),
    ('   "bridge" points=', "#c0392b"),
    ('   "480,322 393,321…"/&gt;', "#c0392b"),
    ("&lt;/g&gt;", "#2a7a2a"),
]
for i, (c, col) in enumerate(code):
    P.append(
        f'<text x="{cx_ + 8}" y="{cy_ + 20 + i * 15}" font-family="Courier New, monospace" font-size="11.5" '
        f'fill="{col}" xml:space="preserve">{c}</text>'
    )
P.append(arrow([(1190, 209), (1218, 209)]))

# renderer
rx, ry = 1430, 177
P.append(box(rx, ry, 64, 64, "#e8dcf6", "#7a5bb5", dash=False, r=8, sw=1.5))
P.append(text(rx + 32, ry + 28, "SVG", 13, "bold"))
P.append(mt(rx + 32, ry + 44, "(*R*)", 13))
P.append(arrow([(1404, 209), (1428, 209)]))

# rendered layer I_t
ix, iy = 1510, 150
P.append(text(ix + 46, iy - 22, "Rendered Layer", 13, "bold"))
P.append(mt(ix + 46, iy - 6, "*I*_{t}", 14))
P.append(frame("el_object_5", ix, iy, 92, hatch=True))
P.append(arrow([(1494, 209), (1508, 209)]))

# composite -> updated canvas
P.append(arrow([(ix + 46, iy + 96), (ix + 46, 310)]))
P.append(text(ix + 40, 276, "Composite", 11.5, anchor="end", color="#444", italic=True))
P.append(mt(ix + 40, 292, "*P*_{t+1} = *P*_{t} + *I*_{t}", 11.5, anchor="end", color="#444"))
P.append(text(ix + 42, 326, "Updated Canvas", 13, "bold"))
P.append(mt(ix + 46, 343, "*P*_{t+1}", 14))
P.append(frame("trace_07", ix, 352, 92))

# acceptance rules (loss analogue) – red, top
P.append(box(1220, 330, 184, 118, "#fdecec", "#d0312d", dash=False, r=8, sw=1.4))
P.append(text(1312, 350, "Layer acceptance", 13.5, "bold", color="#a01f1f"))
P.append(star(1393, 342))
P.append(
    lines(
        1312,
        366,
        [
            "simplify: merge similar shapes",
            "if ΔE rises ≤ 1 (render budget)",
            "detail sub-group only if",
            "ΔE gain ≥ max(1, 1.5·n)",
        ],
        10.5,
        13,
        color="#333",
    )
)
P.append('<line x1="1232" y1="417" x2="1392" y2="417" stroke="#e3a5a5" stroke-width="1"/>')
P.append(
    lines(
        1312, 430, ["guard: earlier pixels stay intact,", "else tight refit / visible-only"], 10.5, 13, color="#a01f1f"
    )
)
P.append(arrow([(1312, 330), (1312, 270)], color="#d0312d", dash=True, mk="ahr"))
P.append(mt(1318, 296, "refine *L*_{t}", 11.5, anchor="start", color="#d0312d", weight="bold"))
P.append(text(1318, 311, "(simplify / add detail)", 10.5, anchor="start", color="#d0312d"))

# layer planner (green) under emitter
px, py, pw, ph = 990, 300, 215, 148
P.append(box(px, py, pw, ph, "#eef8ec", "#4b9a4b", dash=True, r=8, sw=1.4))
P.append(text(px + pw / 2, py + 19, "Layer Planner", 14, "bold", color="#2f6f2f"))
P.append(star(px + pw - 12, py + 13))
P.append(text(px + pw / 2, py + 34, "block-atomic arrangement", 11.5, color="#2f6f2f", italic=True))
cs = ["#e74c3c", "#3c8ce0", "#e74c3c", "#5ab45a", "#3c8ce0"]
for i, c in enumerate(cs):
    P.append(f'<rect x="{px + 18}" y="{py + 44 + i * 11}" width="46" height="9" rx="2" fill="{c}" opacity="0.85"/>')
for i, c in enumerate(["#5ab45a", "#e74c3c", "#e74c3c", "#3c8ce0", "#3c8ce0"]):
    P.append(f'<rect x="{px + 104}" y="{py + 44 + i * 11}" width="46" height="9" rx="2" fill="{c}" opacity="0.85"/>')
P.append(arrow([(px + 70, py + 70), (px + 98, py + 70)]))
P.append(text(px + 180, py + 66, "one", 10.5, color="#444"))
P.append(text(px + 180, py + 78, "block", 10.5, color="#444"))
P.append(text(px + 180, py + 90, "/ group", 10.5, color="#444"))
P.append(
    lines(
        px + pw / 2,
        py + 116,
        ["stage: background, then main", "objects, then details (render-safe)"],
        11,
        14,
        color="#333",
    )
)
P.append(arrow([(px + 100, py), (px + 100, 270)]))
P.append(mt(px + 106, 288, "next block *B*_{t}", 11, anchor="start", color="#333"))

# ============================================================ feedback (pink, bottom)
fx, fy, fw, fh = 175, 520, 1433, 168
P.append(box(fx, fy, fw, fh, "#fdf0f0", "#d0312d"))
P.append(
    mt(
        fx + fw / 2,
        fy + 24,
        "Rendering-Aware Visual Feedback (measured only inside the new layer's own pixels)",
        15,
        color="#a01f1f",
        weight="bold",
    )
)
P.append(frame("target", fx + 20, fy + 48, 78))
P.append(mt(fx + 59, fy + 143, "Target *I*", 11.5))
P.append(arrow([(fx + 103, fy + 87), (fx + 128, fy + 87)]))
# ΔE before/after
P.append(box(fx + 132, fy + 40, 380, 118, "white", "#c88", dash=False, r=8, sw=1.2))
P.append(mt(fx + 322, fy + 58, "Colour difference ΔE(*I*, ·) inside Ω_{t}", 13, weight="bold"))
P.append(frame("hm_before", fx + 148, fy + 68, 72))
P.append(lines(fx + 230, fy + 92, ["before layer", f"ΔE = {FB['before']:.1f}"], 11.5, 15, anchor="start"))
P.append(frame("hm_after", fx + 340, fy + 68, 72))
P.append(lines(fx + 422, fy + 92, ["after layer", f"ΔE = {FB['after']:.1f}"], 11.5, 15, anchor="start"))
P.append(arrow([(fx + 312, fy + 104), (fx + 334, fy + 104)], color="#555", mk="ahg"))
# other signals
sigs = [
    ("Gain test", ["error before minus after:", "is the layer worth it?"]),
    ("Edit cost", ["#paths per layer,", "render budget"]),
    ("Structural Similarity", ["(SSIM) of whole", "canvas vs. I"]),
    ("Order validity", ["blocks move only where", "nothing overlaps"]),
]
sx = fx + 530
for i, (t, b) in enumerate(sigs):
    xx = sx + i * 165
    P.append(box(xx, fy + 52, 152, 82, "white", "#c88", dash=False, r=8, sw=1.2))
    P.append(text(xx + 76, fy + 76, t, 13, "bold"))
    P.append(lines(xx + 76, fy + 96, b, 11.5, 15, color="#444"))
# feedback -> acceptance
P.append(arrow([(1312, fy), (1312, 450)], color="#d0312d", mk="ahr"))
# updated canvas -> feedback
P.append(arrow([(ix + 46, 446), (ix + 46, fy - 2)]))

# next iteration loop
P.append(arrow([(ix + 46, fy + fh), (ix + 46, 735), (160, 735), (160, 492), (342, 492), (342, 135), (327, 135)]))
P.append(mt(900, 755, "Next Iteration  (*t* to *t* + 1):  *P*_{t+1} becomes the current canvas", 13.5))
# current canvas -> emitter (top lane)
P.append(arrow([(250, 40), (250, 20), (964, 20), (964, 178), (998, 178)], color="#555", mk="ahg"))
P.append(text(700, 15, "canvas so far (used by the gain test)", 11.5, color="#555", italic=True))

# ============================================================ final output
ox, oy, ow, oh = 1628, 40, 165, 650
P.append(box(ox, oy, ow, oh, "white", "#777"))
P.append(text(ox + ow / 2, oy + 24, "Final Output", 15, "bold"))
P.append(text(ox + ow / 2, oy + 42, "Layered SVG", 15, "bold"))
stack = [
    ("shape_4", "trees"),
    ("shape_2", "lake"),
    ("object_1", "hills"),
    ("shape_5", "sun"),
    ("ring_1", "mountain"),
    ("canvas", "sky"),
]
for i, (n, lab) in enumerate(stack):
    yy = oy + 60 + i * 68
    P.append(
        f'<g transform="translate({ox + 4} {yy}) matrix(1 0 -0.5 0.55 0 0)">'
        '<rect x="52" y="0" width="100" height="100" fill="url(#hatch)" fill-opacity="0.9" '
        'stroke="#999" stroke-width="1.5"/>'
        f"{img('el_' + n, 52, 0, 100)}</g>"
    )
    P.append(text(ox + ow - 8, yy + 66, lab, 10.5, anchor="end", color="#666", italic=True))
P.append(vdots(ox + ow / 2, oy + 478))
MONO = 'font-family="Courier New, monospace"'
P.append(f'<text x="{ox + 14}" y="{oy + 530}" {MONO} font-size="12" fill="#333">&lt;svg&gt;</text>')
P.append(
    f'<text x="{ox + 14}" y="{oy + 548}" {MONO} font-size="11" fill="#333" xml:space="preserve"> … (ordered,</text>'
)
P.append(
    f'<text x="{ox + 14}" y="{oy + 564}" {MONO} font-size="11" fill="#333" '
    'xml:space="preserve">  grouped layers)</text>'
)
P.append(f'<text x="{ox + 14}" y="{oy + 582}" {MONO} font-size="12" fill="#333">&lt;/svg&gt;</text>')
P.append(
    lines(ox + ow / 2, oy + 608, ["one &lt;g&gt; per object,", "hidden parts kept"], 11, 14, color="#555", italic=True)
)
P.append(arrow([(bx + bw, 254), (ox - 2, 254)]))

# legend
P.append(star(26, 552))
P.append(text(38, 556, "novel", 12, anchor="start"))
P.append(text(20, 576, "component", 12, anchor="start"))
P.append(
    lines(
        20,
        604,
        ["ΔE: CIELAB", "colour difference", "", "Ωt: pixels owned", "by layer t"],
        11,
        14,
        anchor="start",
        color="#555",
    )
)
P.append("</svg>")

svg = "\n".join(P)
with open(os.path.join(D, "architecture_final_v3.svg"), "w", encoding="utf-8") as fh:
    fh.write(svg)
cairosvg.svg2png(
    bytestring=svg.encode(),
    write_to=os.path.join(D, "architecture_final_v3.png"),
    output_width=W * 2,
    output_height=H * 2,
)
cairosvg.svg2pdf(bytestring=svg.encode(), write_to=os.path.join(D, "architecture_final_v3.pdf"))
print("written", D)
