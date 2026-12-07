"""
Text drawn as text: read the letters, choose the font, write a live <text> element a designer can retype.

Training-free reading by synthesis (no OCR model): the letters are matched against the same letters rendered from a
set of open fonts (bundled in fonts/, OFL), and the font that, set with the read words, covers the letters best is
chosen. Only written when the rendered text really matches the picture; otherwise the letters stay drawn as shapes.

  1. lines   ink pieces of letter size, side by side on one baseline with letter gaps between them;
  2. read    cut points (piece edges and thin columns inside merged letters), then the best chain of letters by
             dynamic programming; each letter scored by overlap with its best-matching font rendering;
  3. font    the read words set in every font and weight, squeezed to the line's width; best overlap wins;
  4. check   overlap of the set line with the letters >= TEXT_MIN_IOU, otherwise nothing is replaced.

The picture behind the letters is filled from around them (so a letter on a ring leaves the ring whole), and the
<text> goes on top with its font, weight, size, width (textLength) and colour per letter.
"""
from __future__ import annotations
import functools
import glob
import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2

FONT_DIR = os.path.join(os.path.dirname(__file__), "fonts")
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz&"
TEXT_MIN_IOU = 0.72                                     # and every word real (else 0.86): the font matches
TEXT_LOOSE_IOU = 0.35                                   # real words read clearly, font unknown: still live text, in
TEXT_LOOSE_READ = 0.75                                  # the closest font (the letter outlines are kept, hidden)
SLANTS = (0.0, 0.2, 0.3)                                # italic: shear (tan of the slant angle) tried per font
CHAR_MIN_IOU = 0.5


@functools.lru_cache(maxsize=1)
def _fonts() -> List[Tuple[str, str, int, str]]:
    """(file, family, weight, css name) for every bundled font and the weights it can show"""
    out = []
    for f in sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf"))):
        base = os.path.basename(f)
        fam = re.sub(r"(\[.*\])?\.ttf$", "", base)
        if "[" in base:                                   # variable font: several weights
            fam = fam.split("[")[0]
            for w in (500, 700, 800, 900):
                out.append((f, fam, w, fam))
        else:
            fam, _, style = fam.partition("-")
            w = {"Regular": 400, "Bold": 700, "ExtraBold": 800, "Black": 900}.get(style, 400)
            out.append((f, fam, w, fam))
    pretty = {"BebasNeue": "Bebas Neue", "ArchivoBlack": "Archivo Black", "OpenSans": "Open Sans",
              "PlayfairDisplay": "Playfair Display"}
    return [(f, fam, w, pretty.get(css, css)) for f, fam, w, css in out]


def _font(path: str, weight: int, size: int):
    from PIL import ImageFont
    ft = ImageFont.truetype(path, size)
    if "[" in os.path.basename(path):
        try:
            axes = ft.get_variation_axes()
            vals = []
            for a in axes:
                nm = a.get("name", b"")
                nm = nm.decode() if isinstance(nm, bytes) else str(nm)
                if nm.lower().startswith("weight") or nm == "wght":
                    vals.append(max(a["minimum"], min(a["maximum"], weight)))
                else:
                    vals.append(a.get("default", a["minimum"]))
            ft.set_variation_by_axes(vals)
        except Exception:
            pass
    return ft


@functools.lru_cache(maxsize=64)
def _metrics(path: str, weight: int):
    """cap height of the font as a share of the font size"""
    from PIL import Image, ImageDraw
    ft = _font(path, weight, 200)
    im = Image.new("L", (400, 400), 0)
    ImageDraw.Draw(im).text((50, 300), "H", font=ft, fill=255, anchor="ls")
    ys = np.nonzero(np.asarray(im))[0]
    return (300 - ys.min()) / 200.0 if len(ys) else 0.7


def _render_line(text: str, path: str, weight: int, cap: float, width: Optional[float] = None, pad: int = 0):
    """the text set on a baseline, cap height = cap px, optionally squeezed to a width; returns (mask, baseline y)"""
    from PIL import Image, ImageDraw
    ch = _metrics(path, weight)
    size = max(4, int(round(cap / ch)))
    ft = _font(path, weight, size)
    l, t, r, b = ft.getbbox(text, anchor="ls")
    W, H = int(r - l + 4), int(b - t + 4)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((2 - l, 2 - t), text, font=ft, fill=255, anchor="ls")
    m = np.asarray(im) > 127
    base = 2 - t
    xs = np.nonzero(m.any(0))[0]
    if not len(xs):
        return None, 0
    m = m[:, xs[0]:xs[-1] + 1]
    if width is not None and m.shape[1] > 0:
        m = cv2.resize(m.astype(np.uint8), (max(1, int(round(width))), m.shape[0]), interpolation=cv2.INTER_NEAREST) > 0
    return m, base


@functools.lru_cache(maxsize=4096)
def _glyph(c: str, path: str, weight: int, cap: int):
    """one letter rendered at cap height cap, tight in x, rows from cap top - 0.25 cap to baseline + 0.35 cap"""
    m, base = _render_line(c, path, weight, cap)
    if m is None:
        return None
    top = int(round(base - 1.25 * cap))
    bot = int(round(base + 0.35 * cap))
    out = np.zeros((bot - top, m.shape[1]), bool)
    y0, y1 = max(0, top), min(m.shape[0], bot)
    out[y0 - top:y1 - top] = m[y0:y1]
    return out


GRID = (20, 28)                                         # (w, h) every letter is compared on


def _holes(m: np.ndarray) -> int:
    """closed holes in a letter (O has 1, C has 0, B has 2): topology tells look-alikes apart"""
    if not m.any():
        return 0
    bgm = np.pad(~m, 1, constant_values=True).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(bgm, 4)
    return int(sum(1 for j in range(2, n) if st[j, 4] >= 3))


def _bank(fonts, chars: str, cap: int):
    """all letters of all fonts on one grid: (matrix, areas, widths, chars, holes)"""
    rows, ws, cs, hs = [], [], [], []
    for c in chars:
        for path, fam, w, css in fonts:
            g = _glyph(c, path, w, cap)
            if g is None or not g.any():
                continue
            rows.append(cv2.resize(g.astype(np.uint8), GRID, interpolation=cv2.INTER_AREA).astype(np.float32).ravel())
            ws.append(g.shape[1]); cs.append(c); hs.append(_holes(g))
    T = np.array(rows, np.float32)
    return T, T.sum(1), np.array(ws, np.float32), cs, np.array(hs)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 0.0


def find_lines(lbl: np.ndarray, bg: int, min_h: int = 7) -> List[Dict]:
    """groups of letter-sized ink pieces on one baseline"""
    H, W = lbl.shape
    pieces = []
    for k in np.unique(lbl):
        if k == bg:
            continue
        n, cc, st, cen = cv2.connectedComponentsWithStats((lbl == k).astype(np.uint8), 8)
        for j in range(1, n):
            x, y, w, h, a = st[j]
            if h < min_h or h > 0.98 * H or w > 4.5 * h or a < 0.12 * w * h:
                continue
            pieces.append({"x": x, "y": y, "w": w, "h": h, "ink": int(k), "cc": cc, "id": j})
    pieces.sort(key=lambda p: p["x"])
    lines: List[List[Dict]] = []
    for p in pieces:
        for L in lines:
            q = L[-1]
            hm = np.median([r["h"] for r in L])
            bot = np.median([r["y"] + r["h"] for r in L])
            pb = p["y"] + p["h"]
            on_base = abs(pb - bot) < 0.18 * hm and 0.55 < p["h"] / hm < 1.6
            if on_base and p["x"] - (q["x"] + q["w"]) < 1.2 * hm and p["x"] >= q["x"]:
                L.append(p)
                break
        else:
            lines.append([p])
    # letters hanging below the baseline (g p q y j) join the line they stand next to
    multi = [L for L in lines if len(L) >= 2]
    for L in lines:
        if len(L) != 1:
            continue
        p = L[0]
        for M in multi:
            hm = np.median([r["h"] for r in M]); bot = np.median([r["y"] + r["h"] for r in M])
            x0 = min(r["x"] for r in M); x1 = max(r["x"] + r["w"] for r in M)
            pb = p["y"] + p["h"]
            if (0.1 * hm < pb - bot < 0.75 * hm and bot - 1.5 * hm < p["y"] < bot - 0.3 * hm
                    and x0 - 1.2 * hm < p["x"] + p["w"] and p["x"] < x1 + 1.2 * hm):
                M.append(p); M.sort(key=lambda r: r["x"]); L.clear()
                break
    lines = [L for L in lines if L]
    out = []
    for L in lines:
        if len(L) < 3:
            continue
        x0 = min(p["x"] for p in L); x1 = max(p["x"] + p["w"] for p in L)
        y0 = min(p["y"] for p in L); y1 = max(p["y"] + p["h"] for p in L)
        mask = np.zeros((H, W), bool)
        for p in L:
            mask[p["y"]:p["y"] + p["h"], p["x"]:p["x"] + p["w"]] |= p["cc"][p["y"]:p["y"] + p["h"], p["x"]:p["x"] + p["w"]] == p["id"]
        bots = sorted(p["y"] + p["h"] for p in L)
        base = int(np.median(bots))
        # capitals and ascenders are the tallest letters standing on the baseline (lowercase is only x-high)
        on = [p["h"] for p in L if abs(p["y"] + p["h"] - base) < 0.15 * p["h"]] or [L[0]["h"]]
        lo, hi = np.percentile(on, 15), np.percentile(on, 85)
        cap = float(hi if hi > 1.2 * lo else np.median(on))   # mixed case: the tall letters; capitals: their median
        out.append({"box": (x0, y0, x1, y1), "mask": mask, "base": base, "cap": cap, "pieces": L})
    return out


def _read(line: Dict, fonts, chars: str = CHARS) -> Tuple[str, float, List[Tuple[int, int, str, float]]]:
    """read one line by dynamic programming over cut points; returns (text, mean letter overlap, letters)"""
    x0, y0, x1, y1 = line["box"]
    cap = int(round(line["cap"]))
    top = int(round(line["base"] - 1.25 * cap)); bot = int(round(line["base"] + 0.35 * cap))
    M = np.zeros((bot - top, x1 - x0), bool)
    H = line["mask"].shape[0]
    ya, yb = max(0, top), min(H, bot)
    M[ya - top:yb - top] = line["mask"][ya:yb, x0:x1]
    col = M.sum(0)
    cuts = {0, M.shape[1]}
    for p in line["pieces"]:
        cuts.add(p["x"] - x0); cuts.add(p["x"] + p["w"] - x0)
    thin = 0.35 * cap
    for x in range(2, M.shape[1] - 2):                  # thin columns inside merged letters
        if col[x] <= col[x - 1] and col[x] <= col[x + 1] and col[x] < thin:
            cuts.add(x)
    for p in line["pieces"]:                            # a wide piece is letters that touch: try every 2nd column
        if p["w"] > 1.05 * cap:
            cuts.update(range(p["x"] - x0 + 3, p["x"] + p["w"] - x0 - 2, 2))
    cuts = sorted(cuts)
    gaps = sorted(q["x"] - (p["x"] + p["w"]) for p, q in zip(line["pieces"], line["pieces"][1:]))
    space = max(0.25 * cap, 1.7 * (np.median(gaps) if gaps else 0) + 1)
    n = len(cuts)
    Tm, Ta, Tw, Tc, Th = _bank(tuple(fonts), chars, cap)
    best = [(-1e9, None)] * n
    best[0] = (0.0, None)
    for i in range(n):
        if best[i][0] <= -1e8:
            continue
        for j in range(i + 1, n):
            a, b = cuts[i], cuts[j]
            if b - a > 2.2 * cap:
                break
            seg = M[:, a:b]
            if seg.shape[1] == 0:
                continue
            if not seg.any():                            # empty: a gap (a space when wider than letter gaps)
                gain = 0.0
                ch = " " if (b - a) > space else ""
                sc = best[i][0] + gain
                if sc > best[j][0]:
                    best[j] = (sc, (i, ch, 1.0, [(ch, 1.0)]))
                continue
            xs = np.nonzero(seg.any(0))[0]
            if xs[0] > 0 or xs[-1] < seg.shape[1] - 1:   # a letter starts and ends with ink
                continue
            if (b - a) > 2.2 * cap:
                continue
            emp = ~seg.any(0)                            # one letter never has a gap through it
            if emp.any() and np.max(np.diff(np.flatnonzero(np.r_[True, ~emp, True])) - 1) >= max(2, 0.08 * cap):
                continue
            v = cv2.resize(seg.astype(np.uint8), GRID, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            inter = Tm @ v
            ious = inter / (Ta + v.sum() - inter + 1e-6)
            ratio = seg.shape[1] / Tw
            ious[(ratio < 0.72) | (ratio > 1.38)] = 0
            top = np.argsort(-ious)[:6]
            if ious[top[0]] > 0.3 and len(set(Th[top])) > 1:   # look-alikes disagree on holes: count them
                ious[top[Th[top] != _holes(seg)]] *= 0.75
            k = int(ious.argmax())
            bs, bc = float(ious[k]), (Tc[k] if ious[k] > 0 else None)
            alts, seen = [], set()
            for q in np.argsort(-ious)[:40]:
                if Tc[q] not in seen and ious[q] > 0:
                    seen.add(Tc[q]); alts.append((Tc[q], float(ious[q])))
                if len(alts) == 4:
                    break
            if bc is None:
                continue
            sc = best[i][0] + bs * (b - a) - 0.2 * cap  # weighted by width, and each letter costs a little
            if sc > best[j][0]:
                best[j] = (sc, (i, bc, bs, alts))
    if best[-1][1] is None:
        return "", 0.0, [], []
    letters, alts = [], []
    j = n - 1
    while j > 0:
        i, ch, s, al = best[j][1]
        if ch:
            letters.append((cuts[i] + x0, cuts[j] + x0, ch, s))
            alts.append(al)
        j = i
    letters.reverse()
    alts.reverse()
    text = "".join(c for _, _, c, _ in letters)
    text = re.sub(r" +", " ", text).strip()
    scores = [s for _, _, c, s in letters if c != " "]
    return text, float(np.mean(scores)) if scores else 0.0, letters, alts


READ_CAP = 36
READ_CAPS = (30, 36, 44)                                           # every line is read at this cap height


def _normalised(line: Dict, cap: float = None) -> Dict:
    """the line scaled so its capitals are READ_CAP px tall (reading does not depend on the picture's size)"""
    cap = cap or READ_CAP
    f = cap / line["cap"]
    x0, y0, x1, y1 = line["box"]
    pad = int(line["cap"] * 0.5) + 2
    H, W = line["mask"].shape
    ya, yb = max(0, y0 - pad), min(H, y1 + pad)
    sub = line["mask"][ya:yb, x0:x1].astype(np.float32)
    w, h = max(1, int(round((x1 - x0) * f))), max(1, int(round((yb - ya) * f)))
    m = cv2.resize(sub, (w, h), interpolation=cv2.INTER_AREA if f < 1 else cv2.INTER_LINEAR) > 0.5
    big = np.zeros((h + 2, int(round(x1 * f)) + 2), bool)
    ox = int(round(x0 * f))
    big[:h, ox:ox + w] = m[:, :big.shape[1] - ox]
    n, cc, st, _ = cv2.connectedComponentsWithStats(big.astype(np.uint8), 8)
    pieces = sorted(({"x": int(st[j, 0]), "w": int(st[j, 2])} for j in range(1, n) if st[j, 4] >= 3), key=lambda p: p["x"])
    return {"box": (ox, 0, ox + w, h), "mask": big, "base": int(round((line["base"] - ya) * f)), "cap": float(cap),
            "pieces": pieces}


LOOKALIKE = {"0": "O", "1": "I", "5": "S", "2": "Z", "8": "B", "6": "G"}


def _context(letters):
    """a digit inside a word of letters is the letter it looks like (0 -> O, 1 -> I ...), and back in numbers"""
    out = list(letters)
    words, cur = [], []
    for k, l in enumerate(out):
        if l[2] == " ":
            words.append(cur); cur = []
        else:
            cur.append(k)
    words.append(cur)
    for w in words:
        al = sum(out[k][2].isalpha() for k in w)
        if al >= len(w) / 2:
            for k in w:
                a, b, c, s = out[k]
                if c in LOOKALIKE:
                    out[k] = (a, b, LOOKALIKE[c], s)
        low = sum(out[k][2].islower() for k in w)
        if low and low >= sum(out[k][2].isupper() for k in w):
            for k in w[1:] if out[w[0]][2].isupper() else w:      # (a capital first letter stays)
                a, b, c, s = out[k]
                if c in "IL":
                    out[k] = (a, b, "l", s)
    return out


@functools.lru_cache(maxsize=1)
def _words():
    import gzip
    by_len: Dict[int, List[str]] = {}
    try:
        with gzip.open(os.path.join(FONT_DIR, "words.txt.gz"), "rt") as fh:
            for w in fh.read().split():
                by_len.setdefault(len(w), []).append(w)
    except OSError:
        pass
    return by_len, {w for ws in by_len.values() for w in ws}


def _lexicon(letters, alts):
    """a word that is not a word, but would be one with a close second guess for some letters, becomes that word
    (WOEK -> WORK when R was the next best match for the 4th letter); the dictionary only chooses among letters
    the picture already allows"""
    by_len, vocab = _words()
    if not vocab:
        return letters
    out = list(letters)
    k = 0
    while k < len(out):
        if out[k][2] == " ":
            k += 1
            continue
        e = k
        while e < len(out) and out[e][2] != " ":
            e += 1
        word = "".join(out[q][2] for q in range(k, e))
        if word.isalpha() and word.lower() in vocab and not (word.isupper() or word.islower() or word.istitle()):
            fixed = word.title() if word[0].isupper() else word.lower()      # CLoud -> Cloud
            for q, ch in zip(range(k, e), fixed):
                a, b, c, s = out[q]
                out[q] = (a, b, ch, s)
        elif word.isalpha() and len(word) >= 3 and word.lower() not in vocab:
            opts = [{c.lower(): s for c, s in alts[q] if c.isalpha()} for q in range(k, e)]
            mine = sum(out[q][3] for q in range(k, e))
            best, bsc = None, -1.0
            for w in by_len.get(len(word), []):
                sc = 0.0
                for ch, o in zip(w, opts):
                    v = o.get(ch)
                    if v is None:
                        break
                    sc += v
                else:
                    if sc > bsc:
                        best, bsc = w, sc
            if best is not None and bsc >= mine - 0.12 * len(word):
                up = word.isupper()
                for q, ch in zip(range(k, e), best):
                    a, b, c, s = out[q]
                    out[q] = (a, b, ch.upper() if up or c.isupper() else ch, dict((x.lower(), y) for x, y in alts[q]).get(ch, s))
        k = e
    return out


def _shear(m: np.ndarray, base: int, t: float) -> np.ndarray:
    """slant a set line to the right by tan t about its baseline (an italic), keeping its width"""
    H, W = m.shape
    extra = int(np.ceil(t * base)) + 1
    M = np.float32([[1, -t, t * base], [0, 1, 0]])
    out = cv2.warpAffine(m.astype(np.uint8), M, (W + extra, H), flags=cv2.INTER_NEAREST) > 0
    xs = np.nonzero(out.any(0))[0]
    if not len(xs):
        return m
    out = out[:, xs[0]:xs[-1] + 1]
    return cv2.resize(out.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


def _place_iou(line: Dict, m: np.ndarray, base: int) -> float:
    """overlap of a set line, placed on the line's baseline, with the letters"""
    x0, y0, x1, y1 = line["box"]
    canvas = np.zeros((y1 - y0 + int(line["cap"]), x1 - x0), bool)
    oy = line["base"] - y0 - base
    ys0, ys1 = max(0, oy), min(canvas.shape[0], oy + m.shape[0])
    if ys1 <= ys0:
        return 0.0
    canvas[ys0:ys1, :m.shape[1]] = m[ys0 - oy:ys1 - oy, :canvas.shape[1]]
    tgt = np.zeros_like(canvas)
    tgt[:y1 - y0] = line["mask"][y0:y1, x0:x1]
    return _iou(canvas, tgt)


def _fit_font(line: Dict, text: str, fonts, lean: float = 0.0):
    """the read words set in every font (upright and slanted), squeezed to the line width; (score, font, slant) of
    the best"""
    x0, y0, x1, y1 = line["box"]
    best = (0.0, None, 0.0)
    for path, fam, w, css in fonts:
        m0, base = _render_line(text, path, w, line["cap"], width=x1 - x0)
        if m0 is None:
            continue
        for t in sorted(set(SLANTS) | ({round(lean, 2)} if lean else set())):
            m = m0 if t == 0 else _shear(m0, base, t)
            sc = _place_iou(line, m, base)
            # upright unless the slant clearly fits better, or the letters themselves were seen to lean that way
            margin = 0.0 if (t == 0 or (lean and abs(t - lean) <= 0.1)) else 0.02
            if sc > best[0] + margin:
                best = (sc, (path, fam, w, css), t)
    return best


def _slant(line: Dict) -> float:
    """how far the letters lean (tan of the angle): the shear that makes their vertical strokes sharpest"""
    x0, y0, x1, y1 = line["box"]
    m = line["mask"][y0:y1, x0:x1]
    base = line["base"] - y0
    best, bt = -1.0, 0.0
    for t in (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35):
        H, W = m.shape
        M = np.float32([[1, t, -t * base], [0, 1, 0]])          # leans right -> upright
        u = cv2.warpAffine(m.astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
        col = u.sum(0).astype(np.float32)
        sharp = float((col ** 2).sum() / max(1.0, col.sum()))
        if sharp > best * (1.03 if t else 1.0):
            best, bt = sharp, t
    return bt


def _upright(line: Dict, t: float) -> Dict:
    """the line with its lean taken out (same box, baseline and size)"""
    H, W = line["mask"].shape
    M = np.float32([[1, t, -t * line["base"]], [0, 1, 0]])
    m = cv2.warpAffine(line["mask"].astype(np.uint8), M, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    ys, xs = np.nonzero(m)
    if not len(xs):
        return line
    return {**line, "mask": m, "box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)}


def recognise(rgb: np.ndarray, palette: np.ndarray, lbl: np.ndarray, bg: int) -> List[Dict]:
    """text lines found in a flat picture (label map + its palette)"""
    fonts = _fonts()
    if not fonts:
        return []
    found = []
    for line in find_lines(lbl, bg):
        if line["cap"] < 7:
            continue
        # read with a small, varied font set (speed) at three letter sizes; the reading whose words, set in the
        # best font, cover the letters best wins
        readers = [f for f in fonts if f[2] in (700, 900) or f[1] in ("Anton", "BebasNeue")][:14]
        lean = _slant(line)
        vocab = _words()[1]
        cands = []
        # two readings of the letter size: as measured (capitals / ascenders present), and as lowercase letters with
        # no ascender ("wavy" is only x-high: read as capitals it becomes "WOV"); each as drawn and, when the letters
        # seem to lean, straightened (diagonal letters like v and w can look like a lean: both are read)
        views = [line] + ([_upright(line, lean)] if lean else [])
        for hyp, capf, view in [(h, c, v) for h, c in (("as-is", 1.0), ("lowercase", 1.38)) for v in views]:
            here = {**line, "cap": line["cap"] * capf}
            reading = {**view, "cap": view["cap"] * capf}
            for rc in READ_CAPS:
                norm = _normalised(reading, rc)
                f = norm["cap"] / here["cap"]
                if hyp == "lowercase":
                    text, conf, letters, alts = _read(norm, readers, "abcdefghijklmnopqrstuvwxyz")
                else:
                    text, conf, letters, alts = _read(norm, readers)
                    al = [c for c in text if c.isalpha()]   # an all-capitals line is read again in capitals and digits
                    if al and sum(c.isupper() for c in al) >= 0.6 * len(al):
                        text, conf, letters, alts = _read(norm, readers, CHARS[:36] + "&")
                if not text:
                    continue
                letters = _context(letters)
                letters = _lexicon(letters, alts)
                letters = [(int(round(a / f)), int(round(b / f)), c, sc) for a, b, c, sc in letters]
                # a lowercase line: an L or I starting a word is the look-alike l ("green Leaf" -> "green leaf")
                caps = [c for _, _, c, _ in letters if c.isupper()]
                if any(c.islower() for _, _, c, _ in letters) and caps and set(caps) <= {"L", "I"}:
                    letters = [(a, b, "l" if c in "LI" else c, sc) for a, b, c, sc in letters]
                text = re.sub(r" +", " ", "".join(c for _, _, c, _ in letters)).strip()
                if len(text.replace(" ", "")) < 2 or conf < CHAR_MIN_IOU:
                    continue
                # every separate piece of ink holds at least one letter: a reading with fewer letters skipped one
                if len(text.replace(" ", "")) < len(line["pieces"]):
                    continue
                score, font, slant = _fit_font(here, text, fonts, lean)
                if font is None:
                    continue
                words = [w for w in text.split() if any(c.isalpha() for c in w)]
                real = [w for w in words if w.isalpha() and (len(w) < 3 or w.lower() in vocab)]
                all_real = bool(words) and len(real) == len(words) and any(len(w) >= 3 for w in words)
                if os.environ.get("TEXT_DEBUG"):
                    print("read", hyp, rc, repr(text), round(conf, 3), "fit", round(score, 3), font[1:], "slant", slant,
                          "real" if all_real else "")
                cands.append((all_real and conf >= TEXT_LOOSE_READ, score, font, text, conf, letters, slant, all_real,
                              here["cap"]))
        if not cands:
            continue
        # real words first, then the best font fit
        ok, score, font, text, conf, letters, slant, all_real, cap = max(cands, key=lambda c: (c[0], c[1]))
        if score < TEXT_LOOSE_IOU:
            continue
        # shapes can look like letters (two triangles read as "NL"): a line is text when it has a real word of three
        # letters or more, or the font matches it very closely. With real words read clearly, an unknown font is no
        # reason to keep the letters as shapes: they become live text in the closest font
        if score >= TEXT_MIN_IOU:
            if not (all_real or score >= 0.86):
                continue
        elif not ok:
            continue
        line = {**line, "cap": cap}
        # colour per letter: the ink under each letter
        cols = []
        for a, b, ch, s in letters:
            if ch == " ":
                continue
            sub = lbl[line["box"][1]:line["box"][3], a:b][line["mask"][line["box"][1]:line["box"][3], a:b]]
            cols.append(int(np.bincount(sub).argmax()) if len(sub) else line["pieces"][0]["ink"])
        found.append({**line, "text": text, "read": round(conf, 3), "fit": round(score, 3), "font": font,
                      "inks": cols, "slant": slant, "exact": score >= TEXT_MIN_IOU})
    return found


def erase(rgb: np.ndarray, mask: np.ndarray, grow: int = 1) -> np.ndarray:
    """fill letter pixels from the nearest picture around them (what was behind the text); grow: px around each
    letter taken too (its soft edge, which would otherwise stay behind as a pale ghost of the word)"""
    m = cv2.dilate(mask.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    _, labels = cv2.distanceTransformWithLabels(m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(m == 0)
    lut = np.zeros((labels.max() + 1, 3), np.uint8)
    lut[labels[ys, xs]] = rgb[ys, xs]
    out = rgb.copy()
    sel = m > 0
    out[sel] = lut[labels[sel]]
    return out


def _outline_d(mask: np.ndarray) -> str:
    """path data of a letter mask (outer edges and holes), lightly simplified"""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in cs:
        if len(c) < 3:
            continue
        a = cv2.approxPolyDP(c, 0.6, True)[:, 0]
        out.append("M" + " ".join(f"{x} {y}" for x, y in a) + "Z")
    return "".join(out)


def erase_grow(lines: List[Dict]) -> int:
    """how far past the letter masks to erase: their soft edges, ~6% of the letter height"""
    return max(1, int(round(0.06 * max(L["cap"] for L in lines))))


def text_svg(lines: List[Dict], palette_hex: List[str]) -> Tuple[str, str]:
    """(<style> font imports, <g> with one <text> per line)"""
    fams = {}
    parts = []
    for i, L in enumerate(lines):
        path, fam, w, css = L["font"]
        fams.setdefault(css, set()).add(w)
        ch = _metrics(path, w)
        size = L["cap"] / ch
        x0, y0, x1, y1 = L["box"]
        chars = [c for c in L["text"]]
        inks = iter(L["inks"])
        runs: List[Tuple[str, str]] = []
        for c in chars:
            col = palette_hex[next(inks)] if c != " " else (runs[-1][1] if runs else palette_hex[L["inks"][0]])
            if runs and runs[-1][1] == col:
                runs[-1] = (runs[-1][0] + c, col)
            else:
                runs.append((c, col))
        tid = "text_" + re.sub(r"[^a-z0-9]+", "_", L["text"].lower()).strip("_")[:30]
        main = max(set(L["inks"]), key=L["inks"].count)
        body = "".join(r[0] if r[1] == palette_hex[main] else f'<tspan fill="{r[1]}">{r[0]}</tspan>' for r in runs)
        t = L.get("slant", 0.0)
        tf = ""
        if t:       # italic: the upright line slanted about its baseline (fonts load upright), shifted back in place
            tf = f' transform="translate({t * L["base"]:.1f} 0) skewX({-float(np.degrees(np.arctan(t))):.1f})"'
        exact = L.get("exact", True)
        parts.append(f'<text id="{tid}" data-role="text" x="{x0:.1f}" y="{L["base"]:.1f}" font-family="{css}, sans-serif" '
                     f'font-weight="{w}" font-size="{size:.1f}" textLength="{x1 - x0:.1f}" lengthAdjust="spacingAndGlyphs" '
                     f'fill="{palette_hex[main]}"{tf}' + ('' if exact else ' data-font="closest"') + f'>{body}</text>')
        if not exact:
            # the letters as drawn, kept hidden: switch them on if the closest font is not close enough
            parts.append(f'<g id="{tid}_outlines" data-role="outlines" display="none" fill="{palette_hex[main]}">'
                         f'<path fill-rule="evenodd" d="{_outline_d(L["mask"])}"/></g>')
    q = "&amp;".join("family=" + css.replace(" ", "+") + ":wght@" + ";".join(str(w) for w in sorted(ws)) for css, ws in fams.items())
    style = f"<style>@import url('https://fonts.googleapis.com/css2?{q}&amp;display=swap');</style>" if fams else ""
    group = '<g id="text" data-role="object" data-object="text">' + "".join(parts) + "</g>"
    return style, group
