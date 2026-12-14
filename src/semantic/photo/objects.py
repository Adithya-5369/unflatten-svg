"""Objects, their parts, and which part lies in front of which."""

from __future__ import annotations

import cv2
import numpy as np

# Names CLIP may give an object that no panoptic class matches (the panoptic class names are added to these).
EXTRA_NAMES = (
    "envelope", "pen", "pencil", "saucer", "plate", "card", "sheet of paper", "notebook", "leaf", "petal", "flower",
    "blossom", "plank", "shadow", "glass", "liquid", "tea", "beer", "foam", "ice cube", "label", "logo", "button",
    "window", "stone", "cloud", "sun", "tree", "bush", "grass", "sand", "water", "wall", "floor", "road", "sky",
    "table", "bottle", "cup", "mug", "bowl", "fruit", "spoon", "fork", "knife", "phone", "laptop", "book", "box",
    "bag", "hat", "shoe", "hand", "person", "cat", "dog", "bird", "car", "building", "mountain", "pavement",
    "brick wall", "concrete",
)  # fmt: skip
MIN_CLIP_PROB = 0.2  # below this, CLIP's guess is not used and the object is just "object"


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


def group_parts(rgb, lab_img, seg, infos, sam, parts, name_fn, max_obj=0.3, min_obj=0.0002):
    """Group parts into objects plus one background.

    Objects are the outermost SAM masks that pass `_is_object`, plus panoptic things SAM did not cover. Each part
    lying mostly inside an object belongs to it, so a cup keeps its liquid, rim and saucer together. All other parts
    form the background (group 0). Objects take the name of the panoptic thing they match, else `name_fn(masks,
    vocab)` (CLIP) names them.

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
    objects = []
    for mask in sam:  # largest first
        area = mask.sum()
        if not (min_obj * N <= area <= max_obj * N):
            continue
        if any((mask & t).sum() > 0.3 * area for t in objects):
            continue
        if _is_object(mask, seg, infos, lab_img, back_id, back_colour):
            objects.append(mask)
    objects = _merge_split(objects, lab_img)
    covered = np.zeros((H, W), bool)
    for t in objects:
        covered |= t
    for i, info in enumerate(infos):
        segment = seg == i
        if info["thing"] and segment.sum() >= min_obj * N and (segment & covered).sum() < 0.3 * segment.sum():
            objects.append(segment & ~covered)
    n = int(parts.max()) + 1
    owner, part_names = [], []
    for i in range(n):
        part = parts == i
        inside = [float((part & t).sum()) / part.sum() for t in objects]
        ids, counts = np.unique(seg[part], return_counts=True)
        part_names.append(clean_name(infos[int(ids[counts.argmax()])]["label"]))
        owner.append(1 + int(np.argmax(inside)) if inside and max(inside) >= 0.6 else 0)
    groups = [{"label": "background", "thing": False, "background": True}]
    unnamed = []
    for t in objects:
        ids, counts = np.unique(seg[t], return_counts=True)
        main = int(ids[counts.argmax()])
        if infos[main]["thing"] and counts.max() > 0.5 * t.sum():
            groups.append({"label": infos[main]["label"], "thing": True})
        else:
            groups.append({"label": None, "thing": True})
            unnamed.append(len(groups) - 1)
    kept = sorted(set(owner) | {0})
    unnamed = [g for g in unnamed if g in kept]
    if unnamed:
        vocab = sorted({clean_name(s["label"]).replace("_", " ") for s in infos} | set(EXTRA_NAMES))
        for g, (label, prob) in zip(unnamed, name_fn([objects[g - 1] for g in unnamed], vocab)):
            groups[g]["label"] = label if prob >= MIN_CLIP_PROB else "object"
    remap = {o: k for k, o in enumerate(kept)}
    return [groups[o] for o in kept], [remap[o] for o in owner], part_names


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
