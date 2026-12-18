"""Objects, their parts, and which part lies in front of which."""

from __future__ import annotations

import cv2
import numpy as np

# Names CLIP may give an object that no panoptic class matches (the panoptic class names are added to these).
EXTRA_NAMES = (
    # people and animals
    "person", "face", "hair", "hand", "child", "dog", "cat", "bird", "horse", "deer", "cow", "sheep", "rabbit", "fox",
    "bear", "fish", "butterfly", "insect", "animal",
    # nature
    "tree", "tree trunk", "branch", "blossom", "flower", "petal", "leaf", "bush", "grass", "rock", "stone",
    "mountain", "hill", "cloud", "sun", "moon", "star", "water", "wave", "sky", "snow", "sand", "dust", "smoke",
    "fire", "splash", "shadow",
    # things
    "phone", "laptop", "screen", "camera lens", "cup", "mug", "glass", "bottle", "bowl", "plate", "saucer", "liquid",
    "foam", "ice cube", "fruit", "cake", "candle", "balloon", "gift box", "box", "bag", "hat", "shoe", "ball", "toy",
    "lamp", "chair", "table", "book", "envelope", "card", "sheet of paper", "notebook", "pen", "pencil", "sign",
    "ribbon", "pumpkin", "house", "building", "window", "door", "wall", "floor", "road", "pavement", "brick wall",
    "fence", "car", "boat", "sail", "ship", "bicycle", "airplane", "rocket", "train", "truck", "umbrella", "tower",
    "lighthouse", "bridge", "castle", "tent", "flag", "clock", "crown", "heart", "key", "guitar", "egg",
    # marks
    "text", "letter", "label", "frame", "ring", "dot", "stripe", "pattern",
)  # fmt: skip
MIN_CLIP_PROB = 0.2  # below this, CLIP's guess is not used and the object is named by its colour
BLEND_PROB = 0.35  # a mask CLIP names less surely than this may be a blend of several things
MIN_OBJECT = 0.0015  # share of the picture a lone object needs; smaller ones stay part of the background
COPY_PROB = 0.5  # pieces named this surely, all with the whole's name, are separate copies of it


def clean_name(label: str) -> str:
    """A COCO class name as an SVG id: "table-merged" -> "table", "wall-other" -> "wall"."""
    for junk in ("-merged", "-other", "-stuff"):
        label = label.replace(junk, "")
    return label.replace(" ", "_").replace("-", "_")


def fill_unlabelled(labels):
    """Give every pixel labelled -1 the label of the nearest labelled pixel."""
    known = labels >= 0
    if known.all() or not known.any():
        return np.where(known, labels, 0)
    _, idx = cv2.distanceTransformWithLabels((~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(known)
    lut = np.zeros(idx.max() + 1, np.int32)
    lut[idx[known]] = labels[ys, xs]
    return np.where(known, labels, lut[idx])


def clean_segments(seg, infos, min_share=0.002):
    """Give unlabelled pixels and tiny panoptic segments to their neighbours; renumber segments 0..n-1."""
    H, W = seg.shape
    seg = seg.copy()
    ids, counts = np.unique(seg[seg >= 0], return_counts=True)
    for i, c in zip(ids, counts):
        if c < min_share * H * W:
            seg[seg == i] = -1
    if not (seg >= 0).any():
        return np.zeros((H, W), np.int32), [{"label": "background", "thing": False}]
    seg = fill_unlabelled(seg)
    by_id = {s["id"]: s for s in infos}
    ids = np.unique(seg)
    remap = np.zeros(ids.max() + 1, np.int32)
    remap[ids] = np.arange(len(ids))
    new = [dict(by_id.get(int(o), {"label": "region", "thing": False})) for o in ids]
    return remap[seg], new


def split_parts(seg, sam, min_share=0.0002, max_share=0.5):
    """Partition the picture into parts: SAM masks (smaller ones drawn over bigger ones), the rest by segment.

    Every part is also cut along panoptic borders and into connected pieces. Returns a label map 0..n-1.
    """
    H, W = seg.shape
    labels = np.full((H, W), -1, np.int32)
    k = 0
    for mask in sam:  # largest first, so a mask inside another keeps its own label
        if min_share * H * W <= mask.sum() <= max_share * H * W:
            labels[mask] = k
            k += 1
    rest = labels < 0
    labels[rest] = k + seg[rest]
    combined = labels.astype(np.int64) * 1000 + seg
    out = np.full((H, W), -1, np.int32)
    n = 0
    for value in np.unique(combined):
        count, pieces = cv2.connectedComponents((combined == value).astype(np.uint8), connectivity=4)
        for j in range(1, count):
            piece = pieces == j
            if piece.sum() >= min_share * H * W:
                out[piece] = n
                n += 1
    out = fill_unlabelled(out)
    ids = np.unique(out)
    remap = np.zeros(ids.max() + 1, np.int32)
    remap[ids] = np.arange(len(ids))
    return remap[out]


def _is_object(mask, seg, infos, lab_img, back_id, back_colour):
    """Whether a SAM mask is a separate object rather than a chunk of the background.

    Masks running along much of the picture border are background. Otherwise a mask is an object when it is mostly
    a panoptic thing, mostly another class than the backdrop (a card on a table), or clearly another colour than
    the backdrop (an envelope, a pen).
    """
    kernel = np.ones((3, 3), np.uint8)
    m8 = mask.astype(np.uint8)
    outline = cv2.dilate(m8, kernel).astype(bool) & ~cv2.erode(m8, kernel).astype(bool)
    border = np.zeros(mask.shape, bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    if (outline & border).sum() > 0.35 * max(1, outline.sum()):
        return False
    ids, counts = np.unique(seg[mask], return_counts=True)
    main = int(ids[counts.argmax()])
    if counts.max() > 0.5 * mask.sum() and (infos[main]["thing"] or main != back_id):
        return True
    return float(np.linalg.norm(np.median(lab_img[mask], 0) - back_colour)) > 15


def _merge_split(objects, lab_img):
    """Join pieces of one object split by something lying across it (an envelope on both sides of a card).

    Two masks are joined when they have the same colour and both touch one other object.
    """
    kernel = np.ones((3, 3), np.uint8)
    grown = [cv2.dilate(t.astype(np.uint8), kernel, iterations=4).astype(bool) for t in objects]
    colour = [np.median(lab_img[t], 0) for t in objects]
    changed = True
    while changed:
        changed = False
        for a in range(len(objects)):
            for b in range(a + 1, len(objects)):
                if np.linalg.norm(colour[a] - colour[b]) > 10:
                    continue
                if any(
                    c not in (a, b) and (grown[a] & objects[c]).any() and (grown[b] & objects[c]).any()
                    for c in range(len(objects))
                ):
                    objects[a] = objects[a] | objects[b]
                    grown[a] = grown[a] | grown[b]
                    colour[a] = np.median(lab_img[objects[a]], 0)
                    del objects[b], grown[b], colour[b]
                    changed = True
                    break
            if changed:
                break
    return objects


def _contact(a, b, grown_a, grown_b):
    """Pixels on each side of the boundary two masks share (empty when they do not touch)."""
    return a & grown_b, b & grown_a


def _perimeter(mask):
    m8 = mask.astype(np.uint8)
    return max(1, int((m8 - cv2.erode(m8, np.ones((3, 3), np.uint8))).sum()))


def _solidity(mask):
    """Area over convex-hull area: near 1 for a blob, low for a branch or a ring."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.contourArea(cv2.convexHull(np.concatenate(contours))) if contours else 0.0
    return float(mask.sum() / hull) if hull > 0 else 1.0


class _Union:
    """Union-find that refuses to join two sets holding a pair that must stay apart."""

    def __init__(self, n, apart=()):
        self.up = list(range(n))
        self.members = {i: {i} for i in range(n)}
        self.apart = {(a, b) for a, b in apart} | {(b, a) for a, b in apart}

    def find(self, i):
        while self.up[i] != i:
            self.up[i] = self.up[self.up[i]]
            i = self.up[i]
        return i

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a == b or any((x, y) in self.apart for x in self.members[a] for y in self.members[b]):
            return
        self.up[a] = b
        self.members[b] |= self.members.pop(a)


def assemble(objects, sam, lab_img, depth, N, apart=(), keep=0):
    """Join object pieces into whole objects, and gather many small alike pieces into one set.

    SAM often returns an object as several masks (a deer's head, body and legs; a phone's case and its camera), and
    each would otherwise become an object of its own. Pieces are joined when:
      - one lies inside the other (an eye in a face: its outline is almost all on the other piece);
      - they share a long stretch of outline at the same depth (head and body), compared locally on both sides;
      - one SAM mask holds both and little else (SAM saw them as one thing at a coarser level).
    Then small pieces that look alike (colour, size, solidity) and number four or more become one set (fragments,
    petals, dots), crumbs join the piece they touch most, and lone pieces under MIN_OBJECT of the picture stay in the
    background. The first `keep` pieces are whole objects already (the detector's finds): a whole holding one is
    never put in a set nor left in the background. Returns a list of (mask, members, kind), kind "object" or "set";
    members index the pieces it holds.
    """
    n = len(objects)
    if n == 0:
        return []
    kernel = np.ones((3, 3), np.uint8)
    grown = [cv2.dilate(o.astype(np.uint8), kernel, iterations=3).astype(bool) for o in objects]
    area = [int(o.sum()) for o in objects]
    perim = [_perimeter(o) for o in objects]
    boxes = []
    for o in objects:
        ys, xs = np.nonzero(o)
        boxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
    joined = _Union(n, apart)

    def join(a, b):
        # a found object takes in its own pieces, never a larger neighbour (a cake does not swallow the table)
        for x, y in ((a, b), (b, a)):
            if x < keep <= y and area[y] > area[x]:
                return
        joined.join(a, b)

    for a in range(n):
        for b in range(a + 1, n):
            A, B = boxes[a], boxes[b]
            if A[0] > B[1] + 4 or B[0] > A[1] + 4 or A[2] > B[3] + 4 or B[2] > A[3] + 4:
                continue
            side_a, side_b = _contact(objects[a], objects[b], grown[a], grown[b])
            if side_a.sum() < 6 or side_b.sum() < 6:
                continue
            small = a if area[a] < area[b] else b
            ring = grown[small] & ~objects[small]
            if (ring & objects[b if small == a else a]).sum() > 0.8 * ring.sum():
                join(a, b)  # enclosed
                continue
            share = min(side_a.sum(), side_b.sum()) / (min(perim[a], perim[b]) * 3)
            step = abs(float(np.median(depth[side_a]) - np.median(depth[side_b])))
            if share > 0.25 and step < 0.04:
                join(a, b)  # long shared outline, no depth step
    for mask in sam:
        size = mask.sum()
        if size > 0.6 * N:
            continue
        inside = [i for i in range(n) if (objects[i] & mask).sum() > 0.85 * area[i]]
        if len(inside) >= 2 and sum(area[i] for i in inside) > 0.6 * size:
            for i in inside[1:]:
                join(inside[0], i)
    clusters: dict[int, list[int]] = {}
    for i in range(n):
        clusters.setdefault(joined.find(i), []).append(i)
    wholes = [(np.logical_or.reduce([objects[i] for i in m]), m) for m in clusters.values()]

    # small alike pieces -> sets
    found = {k for k, (_, m) in enumerate(wholes) if any(i < keep for i in m)}
    small = [k for k, (mask, _) in enumerate(wholes) if mask.sum() < 0.01 * N and k not in found]
    colour = {k: np.median(lab_img[wholes[k][0]], 0) for k in small}
    size = {k: int(wholes[k][0].sum()) for k in small}
    solid = {k: _solidity(wholes[k][0]) for k in small}
    taken, out = set(), []
    for k in sorted(small, key=lambda k: -size[k]):
        if k in taken:
            continue
        alike = [
            j
            for j in small
            if j not in taken
            and np.linalg.norm(colour[j] - colour[k]) < 8
            and 0.33 <= size[j] / size[k] <= 3
            and abs(solid[j] - solid[k]) < 0.15
        ]
        if len(alike) >= 4:
            taken.update(alike)
            mask = np.logical_or.reduce([wholes[j][0] for j in alike])
            out.append((mask, sorted(i for j in alike for i in wholes[j][1]), "set"))
    rest = [(mask, m) for k, (mask, m) in enumerate(wholes) if k not in taken]
    sure = [any(i < keep for i in m) for _, m in rest]

    # crumbs join the whole they touch most
    crumb = 0.0006 * N
    big = [(mask, list(m)) for (mask, m), s in zip(rest, sure) if s or mask.sum() >= crumb]
    for (mask, members), s in zip(rest, sure):
        if s or mask.sum() >= crumb:
            continue
        ring = cv2.dilate(mask.astype(np.uint8), kernel, iterations=2).astype(bool) & ~mask
        touch = [int((ring & other).sum()) for other, _ in big]
        if touch and max(touch) > 0:
            j = int(np.argmax(touch))
            big[j] = (big[j][0] | mask, big[j][1] + list(members))
    # what is still too small to be an object on its own stays part of the background
    out += [(mask, sorted(m), "object") for mask, m in big if mask.sum() >= MIN_OBJECT * N or any(i < keep for i in m)]
    return out


def _children(mask, sam):
    """The SAM masks that divide a mask: inside it, each a fair share of it, not overlapping each other."""
    size = mask.sum()
    kids: list = []
    for m in sam:  # largest first
        area = m.sum()
        if not (0.06 * size <= area <= 0.85 * size) or (m & mask).sum() < 0.85 * area:
            continue
        if any((m & k).sum() > 0.2 * area for k in kids):
            continue
        kids.append(m & mask)
    return kids


def split_mixed(objects, sam, name_fn, vocab, level=0):
    """Split a mask that holds several different things (a deer standing against a tree trunk) into them.

    SAM masks nest (whole, part, subpart), and the outermost one is sometimes a coarse blend of neighbours. A mask
    is replaced by the SAM masks that divide it when CLIP says it is not one thing:
      - a blend: the whole gets no confident name, its pieces get different names and one is named more surely;
      - copies: every piece is confidently named what the whole is named (two deer, one partly over the other).
    A part named differently from a confidently named whole (a phone's camera) keeps the whole together. Returns
    the masks and the pairs of them (indices) that were split apart, so they are not joined again later.
    """
    if level > 1 or not objects:
        return objects, []
    plans = []
    for t in objects:
        kids = _children(t, sam)
        enough = len(kids) >= 2 and np.logical_or.reduce(kids).sum() >= 0.6 * t.sum()
        plans.append(kids if enough else [])
    asks = [t for t, kids in zip(objects, plans) if kids] + [k for kids in plans for k in kids]
    if not asks:
        return objects, []
    names = iter(name_fn(asks, vocab))
    whole = {k: next(names) for k, kids in enumerate(plans) if kids}
    out, apart = [], []
    for k, (t, kids) in enumerate(zip(objects, plans)):
        if not kids:
            out.append(t)
            continue
        got = [next(names) for _ in kids]
        label, conf = whole[k]
        blend = conf < BLEND_PROB and len({n for n, _ in got}) >= 2 and max(p for _, p in got) > conf
        copies = all(n == label and p >= COPY_PROB for n, p in got)
        if blend or copies:
            rest = t & ~np.logical_or.reduce(kids)
            pieces, inner = split_mixed(kids, sam, name_fn, vocab, level + 1)
            pieces = pieces + ([rest] if rest.sum() >= 0.1 * t.sum() else [])
            base = len(out)
            apart += [(base + a, base + b) for a, b in inner]
            apart += [(base + a, base + b) for a in range(len(pieces)) for b in range(a + 1, len(pieces))]
            out += pieces
        else:
            out.append(t)
    return out, apart


def _detected(found, N, min_obj, max_share=0.5):
    """Whole objects the detector found, as disjoint masks with their names.

    A detection lying mostly inside a larger one is a part of it (a face on a person) and is left out. Where two
    overlap, the smaller one keeps the shared pixels (it is usually the one in front).
    """
    keep = []
    for label, mask in sorted(found, key=lambda f: -f[1].sum()):
        area = mask.sum()
        if not (min_obj * N <= area <= max_share * N):
            continue
        if any((mask & m).sum() > 0.5 * area for _, m in keep):
            continue
        keep.append((label, mask))
    claimed = None
    out = []
    for label, mask in sorted(keep, key=lambda f: f[1].sum()):
        mask = mask if claimed is None else mask & ~claimed
        claimed = mask.copy() if claimed is None else claimed | mask
        out.append((label, mask))
    return [m for _, m in out], [label for label, _ in out]


def _plural(name: str) -> str:
    return name if name.endswith("s") else name + "s"


def group_parts(rgb, lab_img, seg, infos, sam, parts, name_fn, depth=None, found=(), max_obj=0.3, min_obj=0.0002):
    """Group parts into objects plus one background.

    Objects are first the detector's finds (`found`: (name, mask) pairs, e.g. Florence-2 boxes turned into SAM
    masks): each is a whole, named object, and two of them are never joined. Then the outermost SAM masks that pass
    `_is_object` and panoptic things nothing else covered. Each part lying mostly inside an object belongs to it, so
    a cup keeps its liquid, rim and saucer together. All other parts form the background (group 0). Objects without
    a detector name are named by `name_fn(masks, vocab)` (CLIP), or by their colour when CLIP is unsure.

    Returns (groups, owner, part_names): groups are dicts {"label", "thing", "background"}, owner gives each part's
    group, part_names each part's class name.
    """
    H, W = seg.shape
    N = H * W
    border = np.concatenate([seg[0], seg[-1], seg[:, 0], seg[:, -1]])
    stuff = [i for i, s in enumerate(infos) if not s["thing"]] or list(range(len(infos)))
    on_border = np.bincount(border, minlength=len(infos))
    back_id = max(stuff, key=lambda i: on_border[i])
    back_colour = np.median(lab_img[seg == back_id], 0)
    det, det_names = _detected(found, N, min_obj)
    objects = []
    for mask in sam:  # largest first
        area = mask.sum()
        if not (min_obj * N <= area <= max_obj * N):
            continue
        if any((mask & t).sum() > 0.3 * area for t in det + objects):
            continue
        if _is_object(mask, seg, infos, lab_img, back_id, back_colour):
            objects.append(mask)
    objects = _merge_split(objects, lab_img)
    covered = np.logical_or.reduce(det) if det else np.zeros((H, W), bool)
    for k, t in enumerate(objects):  # pieces do not overlap: a later piece keeps only what is still free
        objects[k] = t & ~covered
        covered |= t
    for i, info in enumerate(infos):
        segment = seg == i
        if info["thing"] and segment.sum() >= min_obj * N and (segment & covered).sum() < 0.3 * segment.sum():
            objects.append(segment & ~covered)
            covered |= segment
    objects = [t for t in objects if t.any()]
    vocab = sorted({clean_name(s["label"]).replace("_", " ") for s in infos if s["thing"]} | set(EXTRA_NAMES))
    objects, apart = split_mixed(objects, sam, name_fn, vocab)
    d = len(det)
    apart = [(a, b) for a in range(d) for b in range(a + 1, d)] + [(a + d, b + d) for a, b in apart]
    objects = det + objects
    if depth is not None:
        wholes = assemble(objects, sam, lab_img, depth, N, apart, keep=d)
    else:
        wholes = [(t, [k], "object") for k, t in enumerate(objects)]
    n = int(parts.max()) + 1
    owner, part_names = [], []
    for i in range(n):
        part = parts == i
        inside = [float((part & t).sum()) / part.sum() for t, _, _ in wholes]
        ids, counts = np.unique(seg[part], return_counts=True)
        part_names.append(clean_name(infos[int(ids[counts.argmax()])]["label"]))
        owner.append(1 + int(np.argmax(inside)) if inside and max(inside) >= 0.6 else 0)
    groups = [{"label": "background", "thing": False, "background": True}]
    groups += [{"label": None, "thing": True, "set": kind == "set"} for _, _, kind in wholes]
    kept = sorted(set(owner) | {0})
    named = [g for g in kept if g > 0]
    seen = {}  # a whole holding a detected object takes the name of the largest one it holds
    for g in named:
        held = [i for i in wholes[g - 1][1] if i < d]
        if held:
            label = det_names[max(held, key=lambda i: objects[i].sum())]
            seen[g] = _plural(label) if groups[g]["set"] else label
    rest = [g for g in named if g not in seen]
    for g, label in seen.items():
        groups[g]["label"] = label
    if rest:
        for g, (label, prob) in zip(rest, name_fn([wholes[g - 1][0] for g in rest], vocab)):
            if prob < MIN_CLIP_PROB:
                label = colour_name(np.median(lab_img[wholes[g - 1][0]], 0)) + " shape"
            groups[g]["label"] = label + (" pieces" if groups[g]["set"] else "")
    remap = {o: k for k, o in enumerate(kept)}
    return [groups[o] for o in kept], [remap[o] for o in owner], part_names


def colour_name(lab) -> str:
    """A plain colour word for a Lab colour (used when an object cannot be named)."""
    light, a, b = (float(v) for v in lab)
    chroma = np.hypot(a, b)
    if chroma < 12:
        for limit, word in ((85, "white"), (65, "light grey"), (35, "grey"), (15, "dark grey")):
            if light > limit:
                return word
        return "black"
    hue = np.degrees(np.arctan2(b, a)) % 360
    name = "pink"
    for limit, word in ((20, "pink"), (50, "red"), (75, "orange"), (105, "yellow"), (170, "green"), (230, "teal"),
                        (290, "blue"), (335, "purple"), (360, "pink")):  # fmt: skip
        if hue < limit:
            name = word
            break
    if name in ("orange", "red") and light < 45:
        name = "brown"
    return ("dark " if light < 30 else "light " if light > 80 else "") + name


# ------------------------------------------------------------------ order
def _hull_gap_covered(a, b):
    """Share of A's concavities (its convex hull minus A) that B covers: high when A plausibly continues behind B."""
    contours, _ = cv2.findContours(a.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    hull = np.zeros(a.shape, np.uint8)
    cv2.fillPoly(hull, [cv2.convexHull(np.concatenate(contours))], 1)
    gap = hull.astype(bool) & ~a
    size = int(gap.sum())
    if size < 0.03 * a.sum() or size < 20:
        return 0.0
    return float((gap & b).sum() / size)


def front_votes(parts, n, depth, thing, band=4):
    """Evidence that one part lies in front of another, for every touching pair: {(front, back): weight}.

    Cues, added up:
      - depth: nearness compared in thin bands on both sides of the shared boundary (local, so a long table that
        is near at the bottom and far at the top is judged where it meets the cup);
      - completion: when B's convex-hull gaps are filled by A, B plausibly continues behind A;
      - enclosure: a part almost surrounded by another lies on it (a floret on a card);
      - semantics: a thing (cup, pen) is in front of stuff (table, wall) unless the other cues disagree.
    The weight grows with the length of the shared boundary.
    """
    kernel = np.ones((3, 3), np.uint8)
    masks = [parts == i for i in range(n)]
    boxes = []
    for m in masks:
        ys, xs = np.nonzero(m)
        boxes.append((ys.min(), ys.max(), xs.min(), xs.max()))
    grown = [cv2.dilate(m.astype(np.uint8), kernel, iterations=band).astype(bool) for m in masks]
    votes = {}
    for a in range(n):
        for b in range(a + 1, n):
            A, B = boxes[a], boxes[b]
            if A[0] > B[1] + band or B[0] > A[1] + band or A[2] > B[3] + band or B[2] > A[3] + band:
                continue
            side_a, side_b = masks[a] & grown[b], masks[b] & grown[a]
            if side_a.sum() < 8 or side_b.sum() < 8:
                continue
            score = 8.0 * float(np.median(depth[side_a]) - np.median(depth[side_b]))
            score += _hull_gap_covered(masks[b], grown[a] & ~masks[b])
            score -= _hull_gap_covered(masks[a], grown[b] & ~masks[a])
            if thing[a] != thing[b]:
                score += 0.25 if thing[a] else -0.25
            ring_a, ring_b = grown[a] & ~masks[a], grown[b] & ~masks[b]
            if ring_a.sum() and (ring_a & masks[b]).sum() > 0.85 * ring_a.sum():
                score += 0.5
            if ring_b.sum() and (ring_b & masks[a]).sum() > 0.85 * ring_b.sum():
                score -= 0.5
            if abs(score) > 0.02:
                weight = abs(score) * min(side_a.sum(), side_b.sum()) ** 0.5
                votes[(a, b) if score > 0 else (b, a)] = weight
    return votes


def back_to_front(nodes, votes, key):
    """Order `nodes` back to front, honouring the votes; a cycle is broken at its weakest vote.

    Among the nodes free to go next, the smallest `key` goes first.
    """
    nodes = set(nodes)
    edges = {e: w for e, w in votes.items() if e[0] in nodes and e[1] in nodes}
    covers = {i: set() for i in nodes}
    for front, back in edges:
        covers[front].add(back)
    order, left = [], set(nodes)
    while left:
        free = [i for i in left if not (covers[i] & left)]
        if not free:
            weakest = min((e for e in edges if e[0] in left and e[1] in left), key=edges.get)
            edges.pop(weakest)
            covers[weakest[0]].discard(weakest[1])
            continue
        pick = min(free, key=key)
        order.append(pick)
        left.remove(pick)
    return order


def surface_extent(i, visible, hidden, parts, order, surface):
    """Hidden extent of a background part: the hidden pixels nearer to it than to any other surface part behind.

    Only parts in `surface` (close to the main surface colour) continue under objects; a stray crumb of another
    colour keeps its own outline.
    """
    if not hidden.any() or i not in surface:
        return visible
    behind = [j for j in order[: order.index(i) + 1] if j in surface]
    known = np.isin(parts, behind) & ~hidden
    nearest = fill_unlabelled(np.where(known, parts, -1))
    return visible | (hidden & (nearest == i))
