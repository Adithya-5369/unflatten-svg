"""
Text as live text: read the letters, pick a font, and write a <text> element a designer can retype.

Reading works by synthesis, without an OCR model: each letter is compared with the same letters rendered from a
set of open fonts (bundled in fonts/, OFL licensed), and the font that best covers the letters when set with the
read words is chosen. Text is only written when the rendered words really match the picture; otherwise the letters
stay as drawn shapes.

  1. lines   ink pieces of letter size, side by side on one baseline with letter gaps between them;
  2. read    cut points (piece edges and thin columns inside touching letters), then the best chain of letters by
             dynamic programming; each letter is scored by its overlap with the best-matching font rendering;
  3. font    the read words are set in every font and weight and squeezed to the line's width; best overlap wins;
  4. check   the set line must overlap the letters by at least TEXT_MIN_IOU, otherwise nothing is replaced.

The picture behind the letters is filled in from the pixels around them (so a letter on a ring leaves the ring
whole), and the <text> goes on top with its font, weight, size, width (textLength) and a colour per letter.

Entry points: `recognise` finds and reads the text lines, `erase` and `erase_grow` remove the letters from the
picture, and `text_svg` writes the SVG for the lines.
"""

from __future__ import annotations

import functools
import glob
import os
import re

import cv2
import numpy as np

FONT_DIR = os.path.join(os.path.dirname(__file__), "fonts")
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789abcdefghijklmnopqrstuvwxyz&"
# Font fit needed to replace the letters when every word is a real word (otherwise 0.86 is needed).
TEXT_MIN_IOU = 0.72
# Real words read clearly but the font is unknown: the line still becomes live text in the closest font, with the
# letter outlines kept as a hidden fallback, when the fit reaches TEXT_LOOSE_IOU and the reading TEXT_LOOSE_READ.
TEXT_LOOSE_IOU = 0.35
TEXT_LOOSE_READ = 0.75
SLANTS = (0.0, 0.2, 0.3)  # italic shears (tan of the slant angle) tried for every font
CHAR_MIN_IOU = 0.5


@functools.lru_cache(maxsize=1)
def _fonts() -> list[tuple[str, str, int, str]]:
    """Return (file, family, weight, CSS name) for every bundled font and each weight it can show."""
    fonts = []
    for path in sorted(glob.glob(os.path.join(FONT_DIR, "*.ttf"))):
        filename = os.path.basename(path)
        family = re.sub(r"(\[.*\])?\.ttf$", "", filename)
        if "[" in filename:  # variable font: several weights from one file
            family = family.split("[")[0]
            for weight in (500, 700, 800, 900):
                fonts.append((path, family, weight, family))
        else:
            family, _, style = family.partition("-")
            weight = {"Regular": 400, "Bold": 700, "ExtraBold": 800, "Black": 900}.get(style, 400)
            fonts.append((path, family, weight, family))
    pretty = {
        "BebasNeue": "Bebas Neue",
        "ArchivoBlack": "Archivo Black",
        "OpenSans": "Open Sans",
        "PlayfairDisplay": "Playfair Display",
    }
    return [(path, family, weight, pretty.get(css, css)) for path, family, weight, css in fonts]


def _font(path: str, weight: int, size: int):
    """Load a font at a pixel size; for a variable font, set its weight axis to `weight`."""
    from PIL import ImageFont

    font = ImageFont.truetype(path, size)
    if "[" in os.path.basename(path):
        try:
            axes = font.get_variation_axes()
            values = []
            for axis in axes:
                name = axis.get("name", b"")
                name = name.decode() if isinstance(name, bytes) else str(name)
                if name.lower().startswith("weight") or name == "wght":
                    values.append(max(axis["minimum"], min(axis["maximum"], weight)))
                else:
                    values.append(axis.get("default", axis["minimum"]))
            font.set_variation_by_axes(values)
        except Exception:
            pass
    return font


@functools.lru_cache(maxsize=64)
def _metrics(path: str, weight: int):
    """Return the font's cap height as a fraction of its font size."""
    from PIL import Image, ImageDraw

    font = _font(path, weight, 200)
    im = Image.new("L", (400, 400), 0)
    ImageDraw.Draw(im).text((50, 300), "H", font=font, fill=255, anchor="ls")
    ys = np.nonzero(np.asarray(im))[0]
    return (300 - ys.min()) / 200.0 if len(ys) else 0.7


def _render_line(text: str, path: str, weight: int, cap: float, width: float | None = None, pad: int = 0):
    """Render text on a baseline with a cap height of `cap` px, optionally squeezed to `width`.

    Returns (mask, baseline y), or (None, 0) when nothing was drawn. `pad` is not used.
    """
    from PIL import Image, ImageDraw

    cap_ratio = _metrics(path, weight)
    size = max(4, int(round(cap / cap_ratio)))
    font = _font(path, weight, size)
    left, top, right, bottom = font.getbbox(text, anchor="ls")
    W, H = int(right - left + 4), int(bottom - top + 4)
    im = Image.new("L", (W, H), 0)
    ImageDraw.Draw(im).text((2 - left, 2 - top), text, font=font, fill=255, anchor="ls")
    mask = np.asarray(im) > 127
    baseline = 2 - top
    xs = np.nonzero(mask.any(0))[0]
    if not len(xs):
        return None, 0
    mask = mask[:, xs[0] : xs[-1] + 1]
    if width is not None and mask.shape[1] > 0:
        new_size = (max(1, int(round(width))), mask.shape[0])
        mask = cv2.resize(mask.astype(np.uint8), new_size, interpolation=cv2.INTER_NEAREST) > 0
    return mask, baseline


@functools.lru_cache(maxsize=4096)
def _glyph(c: str, path: str, weight: int, cap: int):
    """Render one letter at cap height `cap`, cropped tight in x.

    Rows run from 0.25 cap above the cap line to 0.35 cap below the baseline, so letters of all fonts line up.
    """
    mask, baseline = _render_line(c, path, weight, cap)
    if mask is None:
        return None
    top = int(round(baseline - 1.25 * cap))
    bottom = int(round(baseline + 0.35 * cap))
    out = np.zeros((bottom - top, mask.shape[1]), bool)
    y0, y1 = max(0, top), min(mask.shape[0], bottom)
    out[y0 - top : y1 - top] = mask[y0:y1]
    return out


GRID = (20, 28)  # (width, height) of the grid every letter is compared on


def _holes(mask: np.ndarray) -> int:
    """Count the closed holes in a letter (O has 1, C has 0, B has 2); this tells look-alikes apart."""
    if not mask.any():
        return 0
    background = np.pad(~mask, 1, constant_values=True).astype(np.uint8)
    n, _, stats, _ = cv2.connectedComponentsWithStats(background, 4)
    return int(sum(1 for j in range(2, n) if stats[j, 4] >= 3))


@functools.lru_cache(maxsize=4)
def _bank(fonts, chars: str, cap: int):
    """Render all letters of all fonts on one grid.

    Returns (matrix with one flattened letter per row, row areas, letter widths, letter per row, holes per row).
    """
    rows, widths, letters, holes = [], [], [], []
    for c in chars:
        for path, _family, weight, _css in fonts:
            glyph = _glyph(c, path, weight, cap)
            if glyph is None or not glyph.any():
                continue
            cell = cv2.resize(glyph.astype(np.uint8), GRID, interpolation=cv2.INTER_AREA)
            rows.append(cell.astype(np.float32).ravel())
            widths.append(glyph.shape[1])
            letters.append(c)
            holes.append(_holes(glyph))
    matrix = np.array(rows, np.float32)
    return matrix, matrix.sum(1), np.array(widths, np.float32), letters, np.array(holes)


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two boolean masks (0 when both are empty)."""
    union = (a | b).sum()
    return float((a & b).sum() / union) if union else 0.0


def find_lines(lbl: np.ndarray, bg: int, min_h: int = 7) -> list[dict]:
    """Find groups of letter-sized ink pieces that stand on one baseline.

    Args:
        lbl: label map of the flat picture (one label per palette colour).
        bg: label of the background, which is never ink.
        min_h: smallest piece height in px that can be a letter.

    Returns one dict per line with at least three pieces: "box" (x0, y0, x1, y1), "mask" (the line's ink),
    "base" (baseline y), "cap" (cap height in px) and "pieces" (the ink pieces, left to right).
    """
    H, W = lbl.shape
    pieces = []
    for ink in np.unique(lbl):
        if ink == bg:
            continue
        n, components, stats, _ = cv2.connectedComponentsWithStats((lbl == ink).astype(np.uint8), 8)
        for j in range(1, n):
            x, y, w, h, area = stats[j]
            # too small, as tall as the picture, too wide, or too sparse to be a letter
            if h < min_h or h > 0.98 * H or w > 4.5 * h or area < 0.12 * w * h:
                continue
            pieces.append({"x": x, "y": y, "w": w, "h": h, "ink": int(ink), "cc": components, "id": j})
    pieces.sort(key=lambda p: p["x"])
    lines: list[list[dict]] = []
    for piece in pieces:
        for line in lines:
            last = line[-1]
            median_h = np.median([r["h"] for r in line])
            baseline = np.median([r["y"] + r["h"] for r in line])
            piece_bottom = piece["y"] + piece["h"]
            on_base = abs(piece_bottom - baseline) < 0.18 * median_h and 0.55 < piece["h"] / median_h < 1.6
            if on_base and piece["x"] - (last["x"] + last["w"]) < 1.2 * median_h and piece["x"] >= last["x"]:
                line.append(piece)
                break
        else:
            lines.append([piece])
    # Letters hanging below the baseline (g p q y j) join the line they stand next to.
    multi = [line for line in lines if len(line) >= 2]
    for single in lines:
        if len(single) != 1:
            continue
        piece = single[0]
        for line in multi:
            median_h = np.median([r["h"] for r in line])
            baseline = np.median([r["y"] + r["h"] for r in line])
            x0 = min(r["x"] for r in line)
            x1 = max(r["x"] + r["w"] for r in line)
            piece_bottom = piece["y"] + piece["h"]
            if (
                0.1 * median_h < piece_bottom - baseline < 0.75 * median_h
                and baseline - 1.5 * median_h < piece["y"] < baseline - 0.3 * median_h
                and x0 - 1.2 * median_h < piece["x"] + piece["w"]
                and piece["x"] < x1 + 1.2 * median_h
            ):
                line.append(piece)
                line.sort(key=lambda r: r["x"])
                single.clear()
                break
    lines = [line for line in lines if line]
    out = []
    for line in lines:
        if len(line) < 3:
            continue
        x0 = min(p["x"] for p in line)
        x1 = max(p["x"] + p["w"] for p in line)
        y0 = min(p["y"] for p in line)
        y1 = max(p["y"] + p["h"] for p in line)
        mask = np.zeros((H, W), bool)
        for p in line:
            mask[p["y"] : p["y"] + p["h"], p["x"] : p["x"] + p["w"]] |= (
                p["cc"][p["y"] : p["y"] + p["h"], p["x"] : p["x"] + p["w"]] == p["id"]
            )
        bottoms = sorted(p["y"] + p["h"] for p in line)
        base = int(np.median(bottoms))
        # Capitals and ascenders are the tallest letters standing on the baseline (lowercase is only x-high).
        standing = [p["h"] for p in line if abs(p["y"] + p["h"] - base) < 0.15 * p["h"]] or [line[0]["h"]]
        lo, hi = np.percentile(standing, 15), np.percentile(standing, 85)
        # Mixed case: the height of the tall letters. All capitals: their median height.
        cap = float(hi if hi > 1.2 * lo else np.median(standing))
        out.append({"box": (x0, y0, x1, y1), "mask": mask, "base": base, "cap": cap, "pieces": line})
    return out


def _read(
    line: dict, fonts, chars: str = CHARS
) -> tuple[str, float, list[tuple[int, int, str, float]], list[list[tuple[str, float]]]]:
    """Read one line by dynamic programming over cut points.

    Returns (text, mean letter overlap, letters, alternatives). Each letter is (x start, x end, char, score);
    spaces are letters too. Each alternatives entry lists up to four (char, score) guesses for that letter.
    """
    x0, _, x1, _ = line["box"]
    cap = int(round(line["cap"]))
    top = int(round(line["base"] - 1.25 * cap))
    bottom = int(round(line["base"] + 0.35 * cap))
    ink = np.zeros((bottom - top, x1 - x0), bool)
    H = line["mask"].shape[0]
    ya, yb = max(0, top), min(H, bottom)
    ink[ya - top : yb - top] = line["mask"][ya:yb, x0:x1]
    column_ink = ink.sum(0)
    cuts = {0, ink.shape[1]}
    for p in line["pieces"]:
        cuts.add(p["x"] - x0)
        cuts.add(p["x"] + p["w"] - x0)
    thin = 0.35 * cap
    for x in range(2, ink.shape[1] - 2):  # thin columns inside letters that touch
        if column_ink[x] <= column_ink[x - 1] and column_ink[x] <= column_ink[x + 1] and column_ink[x] < thin:
            cuts.add(x)
    for p in line["pieces"]:  # a wide piece is several touching letters: try every 2nd column
        if p["w"] > 1.05 * cap:
            cuts.update(range(p["x"] - x0 + 3, p["x"] + p["w"] - x0 - 2, 2))
    cuts = sorted(cuts)
    gaps = sorted(q["x"] - (p["x"] + p["w"]) for p, q in zip(line["pieces"], line["pieces"][1:]))
    space = max(0.25 * cap, 1.7 * (np.median(gaps) if gaps else 0) + 1)
    n = len(cuts)
    bank_rows, bank_areas, bank_widths, bank_chars, bank_holes = _bank(tuple(fonts), chars, cap)
    # best[j] = (score of the best reading up to cut j, (previous cut, char, char score, alternatives))
    best = [(-1e9, None)] * n
    best[0] = (0.0, None)
    for i in range(n):
        if best[i][0] <= -1e8:
            continue
        for j in range(i + 1, n):
            a, b = cuts[i], cuts[j]
            if b - a > 2.2 * cap:
                break
            segment = ink[:, a:b]
            if segment.shape[1] == 0:
                continue
            if not segment.any():  # empty: a gap, and a space when wider than the letter gaps
                char = " " if (b - a) > space else ""
                score = best[i][0]
                if score > best[j][0]:
                    best[j] = (score, (i, char, 1.0, [(char, 1.0)]))
                continue
            xs = np.nonzero(segment.any(0))[0]
            if xs[0] > 0 or xs[-1] < segment.shape[1] - 1:  # a letter starts and ends with ink
                continue
            empty = ~segment.any(0)  # one letter never has a gap running through it
            if empty.any() and np.max(np.diff(np.flatnonzero(np.r_[True, ~empty, True])) - 1) >= max(2, 0.08 * cap):
                continue
            cell = cv2.resize(segment.astype(np.uint8), GRID, interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
            inter = bank_rows @ cell
            ious = inter / (bank_areas + cell.sum() - inter + 1e-6)
            ratio = segment.shape[1] / bank_widths
            ious[(ratio < 0.72) | (ratio > 1.38)] = 0
            top_matches = np.argsort(-ious)[:6]
            # look-alikes that disagree on the number of holes: count the holes to decide
            if ious[top_matches[0]] > 0.3 and len(set(bank_holes[top_matches])) > 1:
                ious[top_matches[bank_holes[top_matches] != _holes(segment)]] *= 0.75
            k = int(ious.argmax())
            best_score, best_char = float(ious[k]), (bank_chars[k] if ious[k] > 0 else None)
            alts, seen = [], set()
            for q in np.argsort(-ious)[:40]:
                if bank_chars[q] not in seen and ious[q] > 0:
                    seen.add(bank_chars[q])
                    alts.append((bank_chars[q], float(ious[q])))
                if len(alts) == 4:
                    break
            if best_char is None:
                continue
            # weighted by width, and each letter costs a little so a letter is not split in two
            score = best[i][0] + best_score * (b - a) - 0.2 * cap
            if score > best[j][0]:
                best[j] = (score, (i, best_char, best_score, alts))
    if best[-1][1] is None:
        return "", 0.0, [], []
    letters, alts = [], []
    j = n - 1
    while j > 0:
        i, char, score, alternatives = best[j][1]
        if char:
            letters.append((cuts[i] + x0, cuts[j] + x0, char, score))
            alts.append(alternatives)
        j = i
    letters.reverse()
    alts.reverse()
    text = "".join(c for _, _, c, _ in letters)
    text = re.sub(r" +", " ", text).strip()
    scores = [s for _, _, c, s in letters if c != " "]
    return text, float(np.mean(scores)) if scores else 0.0, letters, alts


READ_CAP = 36
READ_CAPS = (30, 36, 44)  # cap heights every line is read at


def _normalised(line: dict, cap: float | None = None) -> dict:
    """Return the line scaled so its capitals are `cap` px tall (READ_CAP by default).

    Reading at a fixed size makes it independent of the picture's size.
    """
    cap = cap or READ_CAP
    scale = cap / line["cap"]
    x0, y0, x1, y1 = line["box"]
    pad = int(line["cap"] * 0.5) + 2
    H, W = line["mask"].shape
    ya, yb = max(0, y0 - pad), min(H, y1 + pad)
    crop = line["mask"][ya:yb, x0:x1].astype(np.float32)
    w, h = max(1, int(round((x1 - x0) * scale))), max(1, int(round((yb - ya) * scale)))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    scaled = cv2.resize(crop, (w, h), interpolation=interpolation) > 0.5
    canvas = np.zeros((h + 2, int(round(x1 * scale)) + 2), bool)
    x_offset = int(round(x0 * scale))
    canvas[:h, x_offset : x_offset + w] = scaled[:, : canvas.shape[1] - x_offset]
    n, _, stats, _ = cv2.connectedComponentsWithStats(canvas.astype(np.uint8), 8)
    pieces = sorted(
        ({"x": int(stats[j, 0]), "w": int(stats[j, 2])} for j in range(1, n) if stats[j, 4] >= 3), key=lambda p: p["x"]
    )
    return {
        "box": (x_offset, 0, x_offset + w, h),
        "mask": canvas,
        "base": int(round((line["base"] - ya) * scale)),
        "cap": float(cap),
        "pieces": pieces,
    }


LOOKALIKE = {"0": "O", "1": "I", "5": "S", "2": "Z", "8": "B", "6": "G"}


def _context(letters):
    """Fix look-alike letters from the word around them.

    A digit inside a word of letters becomes the letter it looks like (0 -> O, 1 -> I, ...), and a capital I or L
    inside a lowercase word becomes l.
    """
    out = list(letters)
    words, current = [], []
    for k, letter in enumerate(out):
        if letter[2] == " ":
            words.append(current)
            current = []
        else:
            current.append(k)
    words.append(current)
    for word in words:
        n_alpha = sum(out[k][2].isalpha() for k in word)
        if n_alpha >= len(word) / 2:
            for k in word:
                a, b, c, s = out[k]
                if c in LOOKALIKE:
                    out[k] = (a, b, LOOKALIKE[c], s)
        n_lower = sum(out[k][2].islower() for k in word)
        if n_lower and n_lower >= sum(out[k][2].isupper() for k in word):
            for k in word[1:] if out[word[0]][2].isupper() else word:  # a capital first letter stays
                a, b, c, s = out[k]
                if c in "IL":
                    out[k] = (a, b, "l", s)
    return out


@functools.lru_cache(maxsize=1)
def _words():
    """Load the bundled word list: (words grouped by length, set of all words); empty when the file is missing."""
    import gzip

    by_len: dict[int, list[str]] = {}
    try:
        with gzip.open(os.path.join(FONT_DIR, "words.txt.gz"), "rt") as fh:
            for word in fh.read().split():
                by_len.setdefault(len(word), []).append(word)
    except OSError:
        pass
    return by_len, {word for words in by_len.values() for word in words}


def _lexicon(letters, alts):
    """Correct words with the dictionary, choosing only among letters the picture already allows.

    A word that is not a word, but would be one with a close second guess for some letters, becomes that word
    (WOEK -> WORK when R was the next best match for the 4th letter). A real word in mixed case gets regular
    casing (CLoud -> Cloud).
    """
    by_len, vocab = _words()
    if not vocab:
        return letters
    out = list(letters)
    start = 0
    while start < len(out):
        if out[start][2] == " ":
            start += 1
            continue
        end = start
        while end < len(out) and out[end][2] != " ":
            end += 1
        word = "".join(out[q][2] for q in range(start, end))
        if word.isalpha() and word.lower() in vocab and not (word.isupper() or word.islower() or word.istitle()):
            fixed = word.title() if word[0].isupper() else word.lower()
            for q, char in zip(range(start, end), fixed):
                a, b, c, s = out[q]
                out[q] = (a, b, char, s)
        elif word.isalpha() and len(word) >= 3 and word.lower() not in vocab:
            options = [{c.lower(): s for c, s in alts[q] if c.isalpha()} for q in range(start, end)]
            own_score = sum(out[q][3] for q in range(start, end))
            best, best_score = None, -1.0
            for candidate in by_len.get(len(word), []):
                score = 0.0
                for char, option in zip(candidate, options):
                    guess = option.get(char)
                    if guess is None:
                        break
                    score += guess
                else:
                    if score > best_score:
                        best, best_score = candidate, score
            if best is not None and best_score >= own_score - 0.12 * len(word):
                all_caps = word.isupper()
                for q, char in zip(range(start, end), best):
                    a, b, c, s = out[q]
                    out[q] = (
                        a,
                        b,
                        char.upper() if all_caps or c.isupper() else char,
                        {x.lower(): y for x, y in alts[q]}.get(char, s),
                    )
        start = end
    return out


def _shear(m: np.ndarray, base: int, t: float) -> np.ndarray:
    """Slant a set line to the right by `t` (tan of the angle) about its baseline, like an italic, keeping its size."""
    H, W = m.shape
    extra = int(np.ceil(t * base)) + 1
    matrix = np.float32([[1, -t, t * base], [0, 1, 0]])
    out = cv2.warpAffine(m.astype(np.uint8), matrix, (W + extra, H), flags=cv2.INTER_NEAREST) > 0
    xs = np.nonzero(out.any(0))[0]
    if not len(xs):
        return m
    out = out[:, xs[0] : xs[-1] + 1]
    return cv2.resize(out.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0


def _place_iou(line: dict, m: np.ndarray, base: int) -> float:
    """Overlap of a set line `m` (baseline at row `base`), placed on the line's baseline, with the line's letters."""
    x0, y0, x1, y1 = line["box"]
    canvas = np.zeros((y1 - y0 + int(line["cap"]), x1 - x0), bool)
    y_offset = line["base"] - y0 - base
    ys0, ys1 = max(0, y_offset), min(canvas.shape[0], y_offset + m.shape[0])
    if ys1 <= ys0:
        return 0.0
    canvas[ys0:ys1, : m.shape[1]] = m[ys0 - y_offset : ys1 - y_offset, : canvas.shape[1]]
    target = np.zeros_like(canvas)
    target[: y1 - y0] = line["mask"][y0:y1, x0:x1]
    return _iou(canvas, target)


def _fit_font(line: dict, text: str, fonts, lean: float = 0.0):
    """Set the read words in every font, upright and slanted, squeezed to the line width, and keep the best.

    `lean` is the slant measured on the letters (0 when upright); it is tried as an extra slant.
    Returns (overlap score, font, slant) of the best fit; the font is None when nothing could be set.
    """
    x0, _, x1, _ = line["box"]
    best = (0.0, None, 0.0)
    for path, family, weight, css in fonts:
        upright, baseline = _render_line(text, path, weight, line["cap"], width=x1 - x0)
        if upright is None:
            continue
        for slope in sorted(set(SLANTS) | ({round(lean, 2)} if lean else set())):
            mask = upright if slope == 0 else _shear(upright, baseline, slope)
            score = _place_iou(line, mask, baseline)
            # Upright wins unless a slant fits clearly better, or the letters themselves were seen to lean that way.
            margin = 0.0 if (slope == 0 or (lean and abs(slope - lean) <= 0.1)) else 0.02
            if score > best[0] + margin:
                best = (score, (path, family, weight, css), slope)
    return best


def _slant(line: dict) -> float:
    """Measure how far the letters lean (tan of the angle): the shear that makes their vertical strokes sharpest."""
    x0, y0, x1, y1 = line["box"]
    mask = line["mask"][y0:y1, x0:x1]
    base = line["base"] - y0
    best, best_slope = -1.0, 0.0
    for slope in (0.0, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35):
        H, W = mask.shape
        matrix = np.float32([[1, slope, -slope * base], [0, 1, 0]])  # shears a right lean back to upright
        straightened = cv2.warpAffine(mask.astype(np.uint8), matrix, (W, H), flags=cv2.INTER_NEAREST, borderValue=0)
        columns = straightened.sum(0).astype(np.float32)
        sharpness = float((columns**2).sum() / max(1.0, columns.sum()))
        # a slant must beat upright by 3% to count
        if sharpness > best * (1.03 if slope else 1.0):
            best, best_slope = sharpness, slope
    return best_slope


def _upright(line: dict, t: float) -> dict:
    """Return the line with a lean of `t` taken out (same baseline and size, box fitted to the new mask)."""
    H, W = line["mask"].shape
    matrix = np.float32([[1, t, -t * line["base"]], [0, 1, 0]])
    mask = cv2.warpAffine(line["mask"].astype(np.uint8), matrix, (W, H), flags=cv2.INTER_NEAREST, borderValue=0) > 0
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return line
    return {**line, "mask": mask, "box": (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)}


def recognise(rgb: np.ndarray, palette: np.ndarray, lbl: np.ndarray, bg: int) -> list[dict]:
    """Find and read the text lines in a flat picture.

    Args:
        rgb: the picture (not used; kept for the call signature).
        palette: the palette of the label map (not used; kept for the call signature).
        lbl: label map, one label per palette colour.
        bg: label of the background.

    Returns one dict per accepted line: the fields of `find_lines` plus "text", "read" (mean letter overlap),
    "fit" (font overlap), "font" (file, family, weight, CSS name), "inks" (label per non-space letter),
    "slant" and "exact" (True when the font fits closely; otherwise the closest font is used).
    """
    fonts = _fonts()
    if not fonts:
        return []
    found = []
    for line in find_lines(lbl, bg):
        if line["cap"] < 7:
            continue
        # Read with a small, varied font set (for speed) at three letter sizes. The reading whose words, set in the
        # best font, cover the letters best wins.
        readers = [f for f in fonts if f[2] in (700, 900) or f[1] in ("Anton", "BebasNeue")][:14]
        lean = _slant(line)
        vocab = _words()[1]
        candidates = []
        # Two guesses at the letter size: as measured (capitals or ascenders present), and as lowercase letters
        # with no ascender ("wavy" is only x-high; read as capitals it becomes "WOV"). Each is read as drawn and,
        # when the letters seem to lean, straightened too (diagonal letters like v and w can look like a lean).
        views = [line] + ([_upright(line, lean)] if lean else [])
        for hyp, cap_factor, view in [(h, c, v) for h, c in (("as-is", 1.0), ("lowercase", 1.38)) for v in views]:
            measured = {**line, "cap": line["cap"] * cap_factor}
            reading = {**view, "cap": view["cap"] * cap_factor}
            for read_cap in READ_CAPS:
                norm = _normalised(reading, read_cap)
                scale = norm["cap"] / measured["cap"]
                if hyp == "lowercase":
                    text, conf, letters, alts = _read(norm, readers, "abcdefghijklmnopqrstuvwxyz")
                else:
                    text, conf, letters, alts = _read(norm, readers)
                    # a line read as mostly capitals is read again with only capitals and digits
                    alpha = [c for c in text if c.isalpha()]
                    if alpha and sum(c.isupper() for c in alpha) >= 0.6 * len(alpha):
                        text, conf, letters, alts = _read(norm, readers, CHARS[:36] + "&")
                if not text:
                    continue
                letters = _context(letters)
                letters = _lexicon(letters, alts)
                letters = [(int(round(a / scale)), int(round(b / scale)), c, sc) for a, b, c, sc in letters]
                # In a lowercase line, an L or I starting a word is the look-alike l ("green Leaf" -> "green leaf").
                caps = [c for _, _, c, _ in letters if c.isupper()]
                if any(c.islower() for _, _, c, _ in letters) and caps and set(caps) <= {"L", "I"}:
                    letters = [(a, b, "l" if c in "LI" else c, sc) for a, b, c, sc in letters]
                text = re.sub(r" +", " ", "".join(c for _, _, c, _ in letters)).strip()
                if len(text.replace(" ", "")) < 2 or conf < CHAR_MIN_IOU:
                    continue
                # Every separate piece of ink holds at least one letter: a reading with fewer letters skipped one.
                if len(text.replace(" ", "")) < len(line["pieces"]):
                    continue
                score, font, slant = _fit_font(measured, text, fonts, lean)
                if font is None:
                    continue
                words = [w for w in text.split() if any(c.isalpha() for c in w)]
                real = [w for w in words if w.isalpha() and (len(w) < 3 or w.lower() in vocab)]
                all_real = bool(words) and len(real) == len(words) and any(len(w) >= 3 for w in words)
                if os.environ.get("TEXT_DEBUG"):
                    print(
                        "read",
                        hyp,
                        read_cap,
                        repr(text),
                        round(conf, 3),
                        "fit",
                        round(score, 3),
                        font[1:],
                        "slant",
                        slant,
                        "real" if all_real else "",
                    )
                candidates.append(
                    (
                        all_real and conf >= TEXT_LOOSE_READ,
                        score,
                        font,
                        text,
                        conf,
                        letters,
                        slant,
                        all_real,
                        measured["cap"],
                    )
                )
        if not candidates:
            continue
        # Clearly read real words first, then the best font fit.
        ok, score, font, text, conf, letters, slant, all_real, cap = max(candidates, key=lambda c: (c[0], c[1]))
        if score < TEXT_LOOSE_IOU:
            continue
        # Shapes can look like letters (two triangles read as "NL"), so a line counts as text only when it has a
        # real word of three letters or more, or the font matches it very closely. When real words are read
        # clearly, an unknown font is no reason to keep the letters as shapes: they become live text in the
        # closest font.
        if score >= TEXT_MIN_IOU:
            if not (all_real or score >= 0.86):
                continue
        elif not ok:
            continue
        line = {**line, "cap": cap}
        # colour per letter: the most common ink under it
        inks = []
        for a, b, char, _ in letters:
            if char == " ":
                continue
            box = line["box"]
            under = lbl[box[1] : box[3], a:b][line["mask"][box[1] : box[3], a:b]]
            inks.append(int(np.bincount(under).argmax()) if len(under) else line["pieces"][0]["ink"])
        found.append(
            {
                **line,
                "text": text,
                "read": round(conf, 3),
                "fit": round(score, 3),
                "font": font,
                "inks": inks,
                "slant": slant,
                "exact": score >= TEXT_MIN_IOU,
            }
        )
    return found


def erase(rgb: np.ndarray, mask: np.ndarray, grow: int = 1) -> np.ndarray:
    """Fill the letter pixels from the nearest picture pixels around them (what was behind the text).

    `grow` is how many px around each letter are filled too: the letter's soft edge, which would otherwise stay
    behind as a pale ghost of the word.
    """
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * grow + 1, 2 * grow + 1), np.uint8))
    _, labels = cv2.distanceTransformWithLabels(grown, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(grown == 0)
    lut = np.zeros((labels.max() + 1, 3), np.uint8)
    lut[labels[ys, xs]] = rgb[ys, xs]
    out = rgb.copy()
    inside = grown > 0
    out[inside] = lut[labels[inside]]
    return out


def _outline_d(mask: np.ndarray) -> str:
    """Return SVG path data for a letter mask (outer edges and holes), lightly simplified."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    out = []
    for contour in contours:
        if len(contour) < 3:
            continue
        points = cv2.approxPolyDP(contour, 0.6, True)[:, 0]
        out.append("M" + " ".join(f"{x} {y}" for x, y in points) + "Z")
    return "".join(out)


def erase_grow(lines: list[dict]) -> int:
    """Return how far past the letter masks to erase, in px: their soft edges, about 6% of the letter height."""
    return max(1, int(round(0.06 * max(line["cap"] for line in lines))))


def text_svg(lines: list[dict], palette_hex: list[str]) -> tuple[str, str]:
    """Write the SVG for recognised text lines.

    Returns (a <style> element importing the fonts, a <g> with one <text> per line). Lines whose font is only the
    closest match also get their drawn letter outlines as a hidden group.
    """
    families = {}
    parts = []
    for line in lines:
        path, _family, weight, css = line["font"]
        families.setdefault(css, set()).add(weight)
        cap_ratio = _metrics(path, weight)
        size = line["cap"] / cap_ratio
        x0, _, x1, _ = line["box"]
        inks = iter(line["inks"])
        # runs of letters that share a colour; a space takes the colour of the run it follows
        runs: list[tuple[str, str]] = []
        for c in line["text"]:
            if c != " ":
                colour = palette_hex[next(inks)]
            else:
                colour = runs[-1][1] if runs else palette_hex[line["inks"][0]]
            if runs and runs[-1][1] == colour:
                runs[-1] = (runs[-1][0] + c, colour)
            else:
                runs.append((c, colour))
        text_id = "text_" + re.sub(r"[^a-z0-9]+", "_", line["text"].lower()).strip("_")[:30]
        main_ink = max(set(line["inks"]), key=line["inks"].count)
        main_colour = palette_hex[main_ink]
        body = "".join(r[0] if r[1] == main_colour else f'<tspan fill="{r[1]}">{r[0]}</tspan>' for r in runs)
        slant = line.get("slant", 0.0)
        transform = ""
        if slant:
            # Fonts load upright, so an italic is the upright line skewed about its baseline, shifted back in place.
            angle = -float(np.degrees(np.arctan(slant)))
            transform = f' transform="translate({slant * line["base"]:.1f} 0) skewX({angle:.1f})"'
        exact = line.get("exact", True)
        parts.append(
            f'<text id="{text_id}" data-role="text" x="{x0:.1f}" y="{line["base"]:.1f}" '
            f'font-family="{css}, sans-serif" '
            f'font-weight="{weight}" font-size="{size:.1f}" textLength="{x1 - x0:.1f}" lengthAdjust="spacingAndGlyphs" '
            f'fill="{main_colour}"{transform}' + ("" if exact else ' data-font="closest"') + f">{body}</text>"
        )
        if not exact:
            # the letters as drawn, kept hidden: a designer can switch them on if the closest font is not close enough
            parts.append(
                f'<g id="{text_id}_outlines" data-role="outlines" display="none" fill="{main_colour}">'
                f'<path fill-rule="evenodd" d="{_outline_d(line["mask"])}"/></g>'
            )
    query = "&amp;".join(
        "family=" + css.replace(" ", "+") + ":wght@" + ";".join(str(w) for w in sorted(ws))
        for css, ws in families.items()
    )
    style = ""
    if families:
        style = f"<style>@import url('https://fonts.googleapis.com/css2?{query}&amp;display=swap');</style>"
    group = '<g id="text" data-role="object" data-object="text">' + "".join(parts) + "</g>"
    return style, group
