"""
Closed-Loop Progressive Layered SVG Generator (Architecture v2).

Implements every component of the Architecture Diagram cleanly & accurately:
  1. Dual Patch Extraction [I | P_t] → Visual Encoder (ViT e_θ → Adapter g_φ → h_v)
  2. Layer Planner (Visual Δ + Edge analysis → Stage t, Layer Type, Planned Tokens)
  3. Autoregressive Layer Generator (LLM f_θ → SVG Layer L_t)
  4. SVG Renderer R → Composite → Updated Canvas P_{t+1}
  5. Rendering-Aware Visual Feedback (Δ = I - P_{t+1}, MSE, Sobel L_edge, DinoScore, SSIM, LPIPS, Syntax)
  6. Quality ≥ τ ? → Early stopping or progressive refinement (t → t+1)

Fixes critical failure modes in layered SVG assembly:
  - Preserves <defs>, <style> CSS classes (inlined onto elements), and inherited <g>
    fill/stroke/transform attributes (prevents multi-color SVGs turning black).
  - Normalizes coordinate spaces across different viewBoxes AND maps Δ-focused
    zoomed crops directly back into exact sub-rectangles of the base viewBox.
  - Uses foreground-normalized quality (so sparse white-bg diagrams don't falsely
    hit 99% on an empty canvas) and Strict Non-Destructive Residual Guarding.
"""

import re
import copy
import numpy as np
from PIL import Image, ImageFilter
from lxml import etree
from typing import List, Optional, Tuple, Dict

from src.utils.rendering import (
    render_svg_to_image,
    ensure_rgb_on_white,
)
from src.data.svg_utils import fix_incomplete_svg
from src.models.layer_planner import LayerPlanner


# Presentation attributes inherited from <svg> or parent <g> nodes
INHERITABLE_ATTRS = (
    "fill",
    "fill-opacity",
    "fill-rule",
    "stroke",
    "stroke-width",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-miterlimit",
    "stroke-opacity",
    "stroke-dasharray",
    "opacity",
    "clip-rule",
    "clip-path",
    "mask",
    "filter",
    "color",
    "font-family",
    "font-size",
    "font-weight",
    "text-anchor",
)

DRAWABLE_TAGS = {
    "path",
    "rect",
    "circle",
    "ellipse",
    "polygon",
    "polyline",
    "line",
    "text",
    "use",
}


# ---------------------------------------------------------------------------
# Visual Feedback & Spatial Analysis Helpers
# ---------------------------------------------------------------------------

def _sobel_edge_map(img_np: np.ndarray) -> np.ndarray:
    """Compute edge strength map in [0, 1] of shape (H, W)."""
    gray = np.mean(img_np[..., :3], axis=-1)
    h, w = gray.shape
    pil_gray = Image.fromarray((np.clip(gray, 0.0, 1.0) * 255.0).astype(np.uint8))
    edges = pil_gray.filter(ImageFilter.FIND_EDGES)
    return np.array(edges, dtype=np.float32) / 255.0


def compute_foreground_quality(
    target_np: np.ndarray,
    target_edges: np.ndarray,
    canvas_np: np.ndarray,
) -> Dict[str, float]:
    """
    Compute foreground-normalized visual quality score in [0, 1].

    Unlike `1 - mean(|I - P|)` which reads 96%+ on a blank white page when an
    architecture diagram covers only 15% of pixels, this focuses on active
    foreground regions + Sobel structural edges.
    """
    # Pixels differing from pure white background in either Target or Canvas
    fg_t = np.max(np.abs(1.0 - target_np), axis=-1) > 0.05
    fg_c = np.max(np.abs(1.0 - canvas_np), axis=-1) > 0.05
    fg_mask = fg_t | fg_c

    # Handle pure-white / dark-background target gracefully
    if np.mean(fg_mask) < 0.01:
        fg_mask = np.ones(target_np.shape[:2], dtype=bool)

    pix_err_map = np.mean(np.abs(target_np - canvas_np), axis=-1)
    fg_err = float(np.mean(pix_err_map[fg_mask]))
    fg_acc = max(0.0, 1.0 - fg_err)

    cand_edges = _sobel_edge_map(canvas_np)
    edge_union = (target_edges > 0.08) | (cand_edges > 0.08)
    if np.any(edge_union):
        edge_err = float(np.mean(np.abs(target_edges[edge_union] - cand_edges[edge_union])))
        edge_acc = max(0.0, 1.0 - edge_err)
    else:
        edge_acc = 1.0

    quality = 0.65 * fg_acc + 0.35 * edge_acc
    global_mse = float(np.mean((target_np - canvas_np) ** 2))
    edge_mse = float(np.mean((target_edges - cand_edges) ** 2))
    global_l1 = float(np.mean(pix_err_map))

    return {
        "quality": float(quality),
        "fg_acc": float(fg_acc),
        "edge_acc": float(edge_acc),
        "global_cov": max(0.0, 1.0 - global_l1),
        "global_mse": global_mse,
        "edge_mse": edge_mse,
        "global_l1": global_l1,
        "combined_loss": 0.50 * global_mse + 0.30 * edge_mse + 0.20 * global_l1,
    }


def _find_error_hotspots(
    target_np: np.ndarray,
    target_edges: np.ndarray,
    canvas_np: np.ndarray,
    render_size: int = 256,
    window_sizes: Tuple[int, ...] = (128, 96),
    top_k: int = 2,
) -> List[Tuple[int, int, int, int]]:
    """
    Locate top-K highest residual error square windows via integral image sums.
    Combines pixel residual |I - P_t| and Sobel edge residual |E(I) - E(P_t)|
    so thin diagram boxes/arrows are detected just as reliably as solid fills.
    """
    pix_err = np.mean(np.abs(target_np - canvas_np), axis=-1)
    edge_err = np.abs(target_edges - _sobel_edge_map(canvas_np))
    salience = (0.65 * pix_err + 0.35 * edge_err).astype(np.float64)

    h, w = salience.shape
    hotspots: List[Tuple[int, int, int, int]] = []

    work = salience.copy()
    for _ in range(top_k):
        best_score = -1.0
        best_bbox = (0, 0, w, h)

        # Prefix sum matrix (1-indexed padding) for O(1) window energy queries
        ps = np.zeros((h + 1, w + 1), dtype=np.float64)
        ps[1:, 1:] = np.cumsum(np.cumsum(work, axis=0), axis=1)

        stride = 8
        for win in window_sizes:
            win = min(win, h, w)
            # Maximize average + density weighted error energy so smaller tight
            # crops focus tightly on concentrated missed objects rather than noise
            for y1 in range(0, h - win + 1, stride):
                y2 = y1 + win
                for x1 in range(0, w - win + 1, stride):
                    x2 = x1 + win
                    energy = ps[y2, x2] - ps[y1, x2] - ps[y2, x1] + ps[y1, x1]
                    score = energy / (win ** 1.15)  # Gentle preference for tight hotspots
                    if score > best_score:
                        best_score = score
                        best_bbox = (x1, y1, x2, y2)

        if best_score <= 1e-5:
            break

        hotspots.append(best_bbox)
        # Suppress selected window so next hotspot picks a distinct uncovered region
        bx1, by1, bx2, by2 = best_bbox
        work[by1:by2, bx1:bx2] = 0.0

    return hotspots or [(0, 0, render_size // 2, render_size // 2)]


def analyze_visual_difference(
    target_np: np.ndarray,
    canvas_np: np.ndarray,
    grid_size: int = 2,
) -> Dict:
    """
    Computes visual difference Δ = |I - P_t| and analyzes spatial focus.
    Preserves backward-compatible return keys while adding hotspot localization.
    """
    diff_map = np.abs(target_np - canvas_np)
    mean_diff = float(np.mean(diff_map))

    h, w, _ = diff_map.shape
    half_h, half_w = h // 2, w // 2

    quads = {
        "top-left":     (np.mean(diff_map[:half_h, :half_w]), (0, 0, half_w, half_h)),
        "top-right":    (np.mean(diff_map[:half_h, half_w:]), (half_w, 0, w, half_h)),
        "bottom-left":  (np.mean(diff_map[half_h:, :half_w]), (0, half_h, half_w, h)),
        "bottom-right": (np.mean(diff_map[half_h:, half_w:]), (half_w, half_h, w, h)),
    }
    focus_region = max(quads, key=lambda k: quads[k][0])
    target_edges = _sobel_edge_map(target_np)
    hotspots = _find_error_hotspots(target_np, target_edges, canvas_np, render_size=w)
    focus_bbox = hotspots[0]

    return {
        "diff_map": diff_map,
        "mean_diff": mean_diff,
        "coverage": max(0.0, 1.0 - mean_diff),
        "focus_region": focus_region,
        "focus_bbox": focus_bbox,
        "hotspots": hotspots,
        "quad_errors": {k: round(float(v[0]), 4) for k, v in quads.items()},
    }


# ---------------------------------------------------------------------------
# Lossless SVG Parsing, Style Preservation & Coordinate Reprojection
# ---------------------------------------------------------------------------

def _parse_num(val: Optional[str]) -> Optional[float]:
    if not val:
        return None
    m = re.match(r"^\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", str(val))
    return float(m.group(1)) if m else None


def parse_svg_viewbox(root: etree._Element) -> Tuple[float, float, float, float]:
    """Extract (vx, vy, vw, vh) from root <svg>, falling back cleanly."""
    vb_str = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    if vb_str:
        nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", vb_str)
        if len(nums) == 4:
            vx, vy, vw, vh = [float(n) for n in nums]
            if vw > 0 and vh > 0:
                return (vx, vy, vw, vh)

    w = _parse_num(root.attrib.get("width"))
    h = _parse_num(root.attrib.get("height"))
    if w and h and w > 0 and h > 0:
        return (0.0, 0.0, w, h)
    return (0.0, 0.0, 256.0, 256.0)


def _extract_css_classes(root: etree._Element) -> Dict[str, str]:
    """Parse <style> rules like `.cls-1, .cls-2 { fill: #abc; }` into {cls: css_body}."""
    css_map: Dict[str, str] = {}
    for node in root.iter():
        tag = etree.QName(node.tag).localname if "}" in str(node.tag) else str(node.tag)
        if tag == "style" and node.text:
            css_text = re.sub(r"/\*.*?\*/", "", node.text, flags=re.S)
            for match in re.finditer(r"([^{}]+)\{([^{}]+)\}", css_text):
                selectors_raw, body = match.group(1), match.group(2).strip()
                if not body:
                    continue
                if not body.endswith(";"):
                    body += ";"
                for sel in selectors_raw.split(","):
                    sel = sel.strip()
                    if sel.startswith(".") and " " not in sel and ":" not in sel:
                        cls_name = sel[1:].strip()
                        prev = css_map.get(cls_name, "")
                        css_map[cls_name] = (prev + " " + body).strip()
    return css_map


def _style_keys_in_str(style_str: str) -> set:
    keys = set()
    for part in style_str.split(";"):
        if ":" in part:
            keys.add(part.split(":", 1)[0].strip().lower())
    return keys


def _strip_ns_and_serialize(node: etree._Element) -> str:
    """Serialize node cleanly, converting xlink:href -> href and dropping verbose xmlns."""
    clean = copy.deepcopy(node)
    for el in clean.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = etree.QName(el.tag).localname
        for k in list(el.attrib.keys()):
            if k.endswith("}href") and "xlink" in k:
                val = el.attrib.pop(k)
                if "href" not in el.attrib:
                    el.attrib["href"] = val
            elif k.startswith("{") or k == "xmlns" or k.startswith("xmlns:"):
                del el.attrib[k]
    etree.cleanup_namespaces(clean)
    return etree.tostring(clean, encoding="unicode").strip()


def sanitize_svg_header(svg_string: str) -> Tuple[str, Tuple[float, float, float, float], str]:
    """
    Sanitize SVG header & extract root viewBox + preserveAspectRatio.
    Returns (header_str, viewbox_tuple, preserve_aspect_ratio).
    """
    default_vb = (0.0, 0.0, 256.0, 256.0)
    try:
        root = etree.fromstring(svg_string.encode("utf-8"))
    except Exception:
        return (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">',
            default_vb,
            "xMidYMid meet",
        )

    vb = parse_svg_viewbox(root)
    par = root.attrib.get("preserveAspectRatio", "xMidYMid meet")

    clean_attribs = []
    seen = {"xmlns"}
    for k, v in root.attrib.items():
        clean_k = k.split("}")[-1] if "}" in k else k
        if (
            not clean_k.startswith("{")
            and ":" not in clean_k
            and clean_k.lower() not in seen
            and clean_k.lower() not in INHERITABLE_ATTRS  # don't let root style bleed unexpectedly
        ):
            seen.add(clean_k.lower())
            clean_attribs.append(f'{clean_k}="{v}"')

    if "viewbox" not in {a.split("=")[0].lower() for a in clean_attribs}:
        clean_attribs.append(f'viewBox="{vb[0]:g} {vb[1]:g} {vb[2]:g} {vb[3]:g}"')

    attr_str = 'xmlns="http://www.w3.org/2000/svg" ' + " ".join(clean_attribs)
    return f"<svg {attr_str.strip()}>", vb, par


def extract_svg_elements_full(
    svg_string: str,
    stage_prefix: str = "s0",
) -> Dict:
    """
    Losslessly extract drawable elements PLUS any <defs> resources, resolving:
      - CSS class rules from <style> into inline `style="..."`
      - Inherited presentation attributes (fill, stroke, etc.) from <svg> and <g>
      - Accumulated <g transform="..."> transforms
      - Scoped IDs inside <defs> gradients/filters/masks so candidates never clash
    """
    try:
        root = etree.fromstring(svg_string.encode("utf-8"))
    except etree.XMLSyntaxError:
        try:
            parser = etree.XMLParser(recover=True)
            root = etree.fromstring(svg_string.encode("utf-8"), parser=parser)
        except Exception:
            return {"elements": [], "viewbox": (0.0, 0.0, 256.0, 256.0), "par": "xMidYMid meet", "defs": []}

    if root is None:
        return {"elements": [], "viewbox": (0.0, 0.0, 256.0, 256.0), "par": "xMidYMid meet", "defs": []}

    viewbox = parse_svg_viewbox(root)
    par = root.attrib.get("preserveAspectRatio", "xMidYMid meet")
    css_map = _extract_css_classes(root)

    # Collect non-<style> definitions inside <defs> and scope IDs
    defs_xmls: List[str] = []
    id_remap: Dict[str, str] = {}
    for node in root.iter():
        tag = etree.QName(node.tag).localname if "}" in str(node.tag) else str(node.tag)
        if tag == "defs":
            for child in node:
                ctag = etree.QName(child.tag).localname if "}" in str(child.tag) else str(child.tag)
                if ctag in ("style", "title", "desc", "metadata"):
                    continue
                old_id = child.attrib.get("id")
                if old_id:
                    new_id = f"{stage_prefix}_{old_id}"
                    id_remap[old_id] = new_id
                    child_copy = copy.deepcopy(child)
                    child_copy.attrib["id"] = new_id
                    defs_xmls.append(_strip_ns_and_serialize(child_copy))
                else:
                    defs_xmls.append(_strip_ns_and_serialize(child))

    # Extract elements recursively while inheriting <svg>/<g> styles & transforms
    elements: List[str] = []

    def _walk(node: etree._Element, inh_attrs: Dict[str, str], transforms: List[str]):
        tag = etree.QName(node.tag).localname if "}" in str(node.tag) else str(node.tag)
        if tag in ("defs", "style", "metadata", "title", "desc", "clipPath", "mask", "filter", "pattern"):
            return

        # Compute updated inherited attributes & transforms for this node level
        cur_attrs = dict(inh_attrs)
        # 1) Inherit CSS class rules placed directly on <svg> or parent <g class="...">
        node_cls = node.attrib.get("class", "").strip()
        if node_cls:
            for cname in node_cls.split():
                if cname in css_map:
                    for decl in css_map[cname].split(";"):
                        if ":" in decl:
                            sk, sv = decl.split(":", 1)
                            sk_l, sv_s = sk.strip().lower(), sv.strip()
                            if sk_l in INHERITABLE_ATTRS and sv_s:
                                cur_attrs[sk_l] = sv_s
        # 2) Direct presentation attributes on <svg> or <g>
        for ak in INHERITABLE_ATTRS:
            if ak in node.attrib:
                cur_attrs[ak] = node.attrib[ak]
        # 3) Inheritable CSS properties from parent <svg>/<g> style="..."
        node_style = node.attrib.get("style", "").strip()
        if node_style:
            for decl in node_style.split(";"):
                if ":" in decl:
                    sk, sv = decl.split(":", 1)
                    sk_l, sv_s = sk.strip().lower(), sv.strip()
                    if sk_l in INHERITABLE_ATTRS and sv_s:
                        cur_attrs[sk_l] = sv_s

        cur_transforms = list(transforms)
        if tag != "svg" and "transform" in node.attrib and node.attrib["transform"].strip():
            cur_transforms.append(node.attrib["transform"].strip())

        if tag in DRAWABLE_TAGS:
            # Filter out degenerate zero-ink ghost tags (e.g., <path id="..."/> without d=)
            if tag == "path" and not (node.attrib.get("d") or "").strip():
                return
            if tag in ("polygon", "polyline") and not (node.attrib.get("points") or "").strip():
                return
            if tag == "text" and not "".join(node.itertext()).strip():
                return
            if tag in ("circle", "ellipse"):
                rv = _parse_num(node.attrib.get("r") or node.attrib.get("rx"))
                if rv is not None and rv <= 0:
                    return
            if tag == "rect":
                rw = _parse_num(node.attrib.get("width"))
                rh = _parse_num(node.attrib.get("height"))
                if (rw is not None and rw <= 0) or (rh is not None and rh <= 0):
                    return

            el = copy.deepcopy(node)

            # 1) Inline CSS class rules from <style> directly into inline style=""
            cls_attr = el.attrib.pop("class", "").strip()
            existing_style = el.attrib.get("style", "").strip()
            css_parts = []
            if cls_attr:
                for cname in cls_attr.split():
                    if cname in css_map:
                        css_parts.append(css_map[cname])
            combined_style = " ".join(css_parts)
            if existing_style:
                combined_style = (combined_style + " " + existing_style).strip()
            if combined_style:
                el.attrib["style"] = combined_style

            # 2) Apply inherited <svg>/<g> presentation attributes not overridden on element
            style_keys = _style_keys_in_str(combined_style)
            for ak, av in inh_attrs.items():
                if ak not in el.attrib and ak.lower() not in style_keys:
                    el.attrib[ak] = av

            # 3) Apply accumulated parent <g transform="..."> BEFORE element's own transform
            if transforms:
                own_tf = el.attrib.get("transform", "").strip()
                merged_tf = " ".join(transforms + ([own_tf] if own_tf else []))
                el.attrib["transform"] = merged_tf

            xml_str = _strip_ns_and_serialize(el)
            # Remap any url(#old_id) or href="#old_id" references to scoped defs IDs
            for old_id, new_id in id_remap.items():
                xml_str = xml_str.replace(f"url(#{old_id})", f"url(#{new_id})")
                xml_str = xml_str.replace(f'"#{old_id}"', f'"#{new_id}"')
            elements.append(xml_str)
            return

        for child in node:
            _walk(child, cur_attrs, cur_transforms)

    _walk(root, {}, [])
    return {
        "elements": elements,
        "viewbox": viewbox,
        "par": par,
        "defs": defs_xmls,
    }


def extract_drawable_elements(svg_string: str) -> List[str]:
    """Backward-compatible wrapper around lossless style-preserving extractor."""
    return extract_svg_elements_full(svg_string)["elements"]


def _pixel_mapping(
    vb: Tuple[float, float, float, float],
    par: str,
    canvas_size: int = 256,
) -> Tuple[float, float, float, float]:
    """
    Returns (sx, sy, ox, oy) mapping SVG coordinates (u, v) to canvas pixels:
      px = ox + (u - vx) * sx
      py = oy + (v - vy) * sy
    """
    vx, vy, vw, vh = vb
    if "none" in par.lower():
        return canvas_size / vw, canvas_size / vh, 0.0, 0.0
    s = min(canvas_size / vw, canvas_size / vh)
    ox = (canvas_size - vw * s) / 2.0
    oy = (canvas_size - vh * s) / 2.0
    return s, s, ox, oy


def reproject_element_xml(
    elem_xml: str,
    src_vb: Tuple[float, float, float, float],
    src_par: str,
    dst_vb: Tuple[float, float, float, float],
    dst_par: str,
    crop_bbox: Optional[Tuple[int, int, int, int]] = None,
    render_size: int = 256,
) -> str:
    """
    Exact affine coordinate reprojection from candidate SVG `src_vb`
    (optionally generated from a zoomed pixel crop `crop_bbox` = (x1,y1,x2,y2))
    into the target document's `dst_vb`.
    """
    if crop_bbox is None:
        crop_bbox = (0, 0, render_size, render_size)

    # Check exact identity fast path
    if (
        crop_bbox == (0, 0, render_size, render_size)
        and all(abs(a - b) < 1e-3 for a, b in zip(src_vb, dst_vb))
        and ("none" in src_par.lower()) == ("none" in dst_par.lower())
    ):
        return elem_xml

    sx_v, sy_v, _, _ = src_vb
    dx_v, dy_v, _, _ = dst_vb
    csx, csy, cox, coy = _pixel_mapping(src_vb, src_par, render_size)
    dsx, dsy, dox, doy = _pixel_mapping(dst_vb, dst_par, render_size)

    x1, y1, x2, y2 = crop_bbox
    rx = (x2 - x1) / float(render_size)
    ry = (y2 - y1) / float(render_size)

    # Compose u -> crop_px -> target_px -> dst_vb:
    # X = bx + ax * u,  Y = by + ay * v
    ax = rx * (csx / dsx)
    ay = ry * (csy / dsy)
    bx = dx_v + (x1 + (cox - sx_v * csx) * rx - dox) / dsx
    by = dy_v + (y1 + (coy - sy_v * csy) * ry - doy) / dsy

    if abs(ax - 1.0) < 1e-3 and abs(ay - 1.0) < 1e-3 and abs(bx) < 1e-2 and abs(by) < 1e-2:
        return elem_xml

    tf_prefix = f"translate({bx:.3f}, {by:.3f}) scale({ax:.4f}, {ay:.4f})"
    try:
        node = etree.fromstring(elem_xml.encode("utf-8"))
        own_tf = node.attrib.get("transform", "").strip()
        node.attrib["transform"] = f"{tf_prefix} {own_tf}".strip()
        return etree.tostring(node, encoding="unicode").strip()
    except Exception:
        return f'<g transform="{tf_prefix}">{elem_xml}</g>'


def _is_blank_backdrop_rect(elem_xml: str, vb: Tuple[float, float, float, float]) -> bool:
    """
    Filter out pure white/transparent backdrop <rect> elements emitted by
    crop regeneration so zoomed crops don't paint a white box over Layer 1.
    """
    try:
        node = etree.fromstring(elem_xml.encode("utf-8"))
    except Exception:
        return False

    tag = etree.QName(node.tag).localname if "}" in str(node.tag) else str(node.tag)
    if tag != "rect":
        return False

    fill = (node.attrib.get("fill") or "").lower().strip()
    style = (node.attrib.get("style") or "").lower()
    is_white_or_none = (
        fill in ("#fff", "#ffffff", "white", "rgb(255,255,255)", "rgb(255, 255, 255)", "none")
        or any(tok in style for tok in ("fill:#fff", "fill: #fff", "fill:white", "fill: white", "fill:none", "fill: none"))
    )
    if not is_white_or_none:
        return False

    w = _parse_num(node.attrib.get("width"))
    h = _parse_num(node.attrib.get("height"))
    _, _, vw, vh = vb
    if node.attrib.get("width") == "100%" or (w is not None and w >= 0.80 * vw):
        if node.attrib.get("height") == "100%" or (h is not None and h >= 0.80 * vh):
            return True
    return False


def validate_svg_syntax(svg_code: str) -> bool:
    """Checks if SVG code parses cleanly without syntax errors."""
    try:
        etree.fromstring(svg_code.encode("utf-8"))
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Closed-Loop Layered Generator Class
# ---------------------------------------------------------------------------

class ClosedLoopLayeredGenerator:
    """
    Closed-Loop Layered SVG Generator — Full Architecture Diagram Implementation.
    """

    def __init__(
        self,
        model,
        num_layers: int = 3,
        render_size: int = 256,
        metrics_evaluator=None,
        quality_threshold: float = 0.92,
        use_dual_encoding: bool = True,
        use_residual_fallback: bool = True,
    ):
        self.model = model
        self.num_layers = num_layers
        self.render_size = render_size
        self.metrics_evaluator = metrics_evaluator
        self.quality_threshold = quality_threshold
        self.use_dual_encoding = use_dual_encoding
        self.use_residual_fallback = use_residual_fallback
        self.planner = LayerPlanner(min_layers=2, max_layers=max(3, num_layers))

        self.layer_specs = [
            {
                "type": "background",
                "name": "layer_1_background",
                "description": "Background fills, coarse layout, and base shapes",
                "temperature": 0.65,
                "planned_token": '<g id="layer_1_background" data-type="background">',
            },
            {
                "type": "main_objects",
                "name": "layer_2_objects",
                "description": "Missing foreground objects and regional geometry from Δ-crops",
                "temperature": 0.75,
                "planned_token": '<g id="layer_2_objects" data-type="main_objects">',
            },
            {
                "type": "details",
                "name": "layer_3_details",
                "description": "Fine details, edges, strokes, and residual error correction",
                "temperature": 0.85,
                "planned_token": '<g id="layer_3_details" data-type="details">',
            },
        ]

    def _create_error_focused_crop(
        self,
        target_img: Image.Image,
        focus_bbox: Tuple[int, int, int, int],
        pad_ratio: float = 0.15,
    ) -> Tuple[Image.Image, Tuple[int, int, int, int]]:
        """
        Crop a padded square region around `focus_bbox` from target image and
        resize to `render_size × render_size` so ViT sees missed details zoomed in.
        Returns `(crop_pil, actual_square_bbox_in_canvas)`.
        """
        s = self.render_size
        x1, y1, x2, y2 = focus_bbox
        bw, bh = x2 - x1, y2 - y1
        side = min(s, max(bw, bh) + 2 * int(max(bw, bh) * pad_ratio))
        side = max(side, 64)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        half = side // 2

        nx1 = max(0, min(s - side, cx - half))
        ny1 = max(0, min(s - side, cy - half))
        nx2 = min(s, nx1 + side)
        ny2 = min(s, ny1 + side)

        crop = target_img.crop((nx1, ny1, nx2, ny2))
        crop_resized = crop.resize((s, s), Image.LANCZOS)
        return crop_resized, (nx1, ny1, nx2, ny2)

    def _generate_single_or_dual(
        self,
        target_img: Image.Image,
        canvas_img: Image.Image,
        planned_token: str,
        temperature: float,
        max_new_tokens: int,
        num_samples: int,
    ) -> List[str]:
        """Dispatch through Dual Patch [I | P_t] encoder or baseline generator."""
        if self.use_dual_encoding and hasattr(self.model, "generate_svg_dual"):
            return self.model.generate_svg_dual(
                target_image=target_img,
                canvas_image=canvas_img,
                planned_layer_token=planned_token,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                num_samples=num_samples,
            )
        return self.model.generate_svg(
            image=target_img,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            num_samples=num_samples,
        )

    def _render_loss(
        self,
        target_np: np.ndarray,
        target_edges: np.ndarray,
        svg_code: str,
    ) -> Tuple[float, Optional[np.ndarray], Optional[Image.Image]]:
        """Render an SVG and compute combined perceptual-edge-pixel loss."""
        rendered = render_svg_to_image(svg_code, self.render_size, self.render_size)
        if rendered is None:
            return float("inf"), None, None
        rend_np = np.array(rendered.convert("RGB"), dtype=np.float32) / 255.0
        q = compute_foreground_quality(target_np, target_edges, rend_np)
        return q["combined_loss"], rend_np, rendered

    def _passes_guard(
        self,
        target_np: np.ndarray,
        target_edges: np.ndarray,
        cur_loss: float,
        cur_rend_np: np.ndarray,
        cur_edges: np.ndarray,
        new_loss: float,
        new_rend_np: np.ndarray,
        min_gain: float = 1e-5,
        damage_ratio: float = 0.25,
    ) -> Tuple[bool, float, float, float]:
        """Verify candidate improvement lowers combined loss without damaging matched regions."""
        loss_gain = cur_loss - new_loss
        if loss_gain <= min_gain:
            return False, loss_gain, 0.0, 0.0

        prev_sq_err = np.mean((target_np - cur_rend_np) ** 2, axis=-1)
        new_sq_err = np.mean((target_np - new_rend_np) ** 2, axis=-1)
        good_mask = prev_sq_err < 0.01
        bad_mask = ~good_mask

        gain_on_bad = float(np.sum(np.maximum(0.0, prev_sq_err[bad_mask] - new_sq_err[bad_mask])))
        damage_on_good = float(np.sum(np.maximum(0.0, new_sq_err[good_mask] - prev_sq_err[good_mask])))
        if damage_on_good > damage_ratio * max(gain_on_bad, 1e-8):
            return False, loss_gain, damage_on_good, gain_on_bad

        new_edges = _sobel_edge_map(new_rend_np)
        prev_edge_err = np.abs(target_edges - cur_edges)
        new_edge_err = np.abs(target_edges - new_edges)
        matched_edges = (target_edges > 0.12) & (prev_edge_err < 0.12)
        if np.any(matched_edges):
            edge_damage = float(np.sum(np.maximum(0.0, new_edge_err[matched_edges] - prev_edge_err[matched_edges])))
            edge_gain = float(np.sum(np.maximum(0.0, prev_edge_err - new_edge_err)))
            if edge_damage > damage_ratio * max(edge_gain, 1.0):
                return False, loss_gain, damage_on_good, gain_on_bad

        return True, loss_gain, damage_on_good, gain_on_bad

    def _contour_to_smooth_d(
        self,
        pts_xy: np.ndarray,
        small_glyph: bool = False,
    ) -> str:
        """
        Convert a closed sequence of simplified vertices (N >= 3, 2) into an SVG path
        using corner-aware cubic Bezier curves (`C`) on smooth arcs and crisp `L` at
        sharp corners or tiny glyphs.
        """
        def _fmt(v: float) -> str:
            s = f"{v:.1f}"
            return s[:-2] if s.endswith(".0") else s

        n = len(pts_xy)
        if n < 3:
            return ""
        if small_glyph or n <= 4:
            pts = " L".join(f"{_fmt(px)},{_fmt(py)}" for px, py in pts_xy)
            return f"M{pts} Z"

        tension = 0.22
        corner_cos_thresh = 0.55  # < ~56 deg turn -> keep sharp corner
        is_corner = np.zeros(n, dtype=bool)
        for i in range(n):
            p_prev = pts_xy[(i - 1) % n]
            p_curr = pts_xy[i]
            p_next = pts_xy[(i + 1) % n]
            v1 = p_curr - p_prev
            v2 = p_next - p_curr
            n1 = float(np.linalg.norm(v1))
            n2 = float(np.linalg.norm(v2))
            if n1 < 1e-4 or n2 < 1e-4:
                is_corner[i] = True
                continue
            if float(np.dot(v1, v2) / (n1 * n2)) < corner_cos_thresh:
                is_corner[i] = True

        parts = [f"M{_fmt(pts_xy[0, 0])},{_fmt(pts_xy[0, 1])}"]
        for i in range(n):
            p0 = pts_xy[i]
            p3 = pts_xy[(i + 1) % n]
            if is_corner[i] and is_corner[(i + 1) % n]:
                parts.append(f"L{_fmt(p3[0])},{_fmt(p3[1])}")
                continue

            p_m1 = pts_xy[(i - 1) % n]
            p_p2 = pts_xy[(i + 2) % n]
            seg_len = float(np.linalg.norm(p3 - p0))
            if seg_len < 1.5:
                parts.append(f"L{_fmt(p3[0])},{_fmt(p3[1])}")
                continue

            c1 = p0 + (0.25 * (p3 - p0) if is_corner[i] else tension * (p3 - p_m1))
            c2 = p3 - (0.25 * (p3 - p0) if is_corner[(i + 1) % n] else tension * (p_p2 - p0))
            parts.append(
                f"C{_fmt(c1[0])},{_fmt(c1[1])} "
                f"{_fmt(c2[0])},{_fmt(c2[1])} "
                f"{_fmt(p3[0])},{_fmt(p3[1])}"
            )
        return " ".join(parts) + " Z"

    @staticmethod
    def _try_fit_geometric_primitive(
        comp_mask: np.ndarray,
        x0: int,
        y0: int,
        fill_hex: str,
    ) -> Optional[str]:
        """
        Detect when a solid single component cleanly matches a parametric SVG
        <rect>, <circle>, or axis-aligned <ellipse> (IoU >= 0.93).
        """
        h, w = comp_mask.shape
        area = int(np.sum(comp_mask))
        if area < 48 or h < 6 or w < 6:
            return None

        # 1) Axis-aligned <rect> check
        rect_iou = area / float(h * w)
        if rect_iou >= 0.94:
            return f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{w:.1f}" height="{h:.1f}" fill="{fill_hex}"/>'

        ys, xs = np.nonzero(comp_mask)
        cx_local = float(np.mean(xs))
        cy_local = float(np.mean(ys))
        yy, xx = np.ogrid[:h, :w]

        # 2) <circle> check when near-square
        aspect = max(h, w) / float(min(h, w))
        if aspect <= 1.15:
            r = float(np.sqrt(area / np.pi))
            if r >= 4.0:
                disk = ((xx - cx_local) ** 2 + (yy - cy_local) ** 2) <= (r ** 2)
                union = int(np.sum(disk | comp_mask))
                if union > 0 and (int(np.sum(disk & comp_mask)) / float(union)) >= 0.93:
                    return (
                        f'<circle cx="{x0 + cx_local:.1f}" cy="{y0 + cy_local:.1f}" '
                        f'r="{r:.1f}" fill="{fill_hex}"/>'
                    )

        # 3) Axis-aligned <ellipse> check
        rx = w * 0.5
        ry = h * 0.5
        if rx >= 4.0 and ry >= 4.0:
            ell = (((xx - cx_local) / rx) ** 2 + ((yy - cy_local) / ry) ** 2) <= 1.0
            union = int(np.sum(ell | comp_mask))
            if union > 0 and (int(np.sum(ell & comp_mask)) / float(union)) >= 0.93:
                return (
                    f'<ellipse cx="{x0 + cx_local:.1f}" cy="{y0 + cy_local:.1f}" '
                    f'rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill_hex}"/>'
                )
        return None

    def _component_to_svg_xml(
        self,
        comp_mask: np.ndarray,
        x0: int,
        y0: int,
        fill_hex: str,
        poly_tol: float,
        src_vb: Tuple[float, float, float, float],
        base_vb: Tuple[float, float, float, float],
        base_par: str,
        allow_primitives: bool = True,
    ) -> Optional[str]:
        """Convert a binary region mask into a clean geometric primitive or smooth Bezier <path>."""
        from skimage.measure import find_contours, approximate_polygon

        h, w = comp_mask.shape
        pad_sub = np.pad(comp_mask.astype(np.float32), 1, mode="constant", constant_values=0.0)
        contours = find_contours(pad_sub, 0.5)
        if not contours:
            return None

        xml_raw: Optional[str] = None
        if allow_primitives and len(contours) == 1:
            xml_raw = self._try_fit_geometric_primitive(comp_mask, x0, y0, fill_hex)

        if xml_raw is None:
            small_glyph = (max(h, w) <= 14)
            eff_tol = min(poly_tol, 0.55) if small_glyph else poly_tol
            d_parts = []
            for contour in contours:
                c_xy = np.column_stack((contour[:, 1] - 0.5 + x0, contour[:, 0] - 0.5 + y0))
                simp = approximate_polygon(c_xy, tolerance=eff_tol)
                pts_open = simp[:-1] if len(simp) >= 4 else simp
                if len(pts_open) < 3:
                    continue
                sub_d = self._contour_to_smooth_d(pts_open, small_glyph=small_glyph)
                if sub_d:
                    d_parts.append(sub_d)

            if not d_parts:
                return None
            xml_raw = f'<path fill="{fill_hex}" fill-rule="evenodd" d="{" ".join(d_parts)}"/>'

        return reproject_element_xml(
            xml_raw,
            src_vb=src_vb,
            src_par="xMidYMid meet",
            dst_vb=base_vb,
            dst_par=base_par,
            crop_bbox=None,
            render_size=self.render_size,
        )

    def _extract_residual_contour_paths(
        self,
        orig_rgb_img: Image.Image,
        cur_svg: str,
        cur_canvas_pil: Image.Image,
        base_vb: Tuple[float, float, float, float],
        base_par: str,
        mode: str = "objects",
        highres_size: int = 512,
    ) -> List[str]:
        """
        Shape-Aware Residual Vectorizer for Stages 2 & 3:
          - Detects parametric <circle>, <ellipse>, and <rect> primitives where IoU >= 0.93
          - Fits smooth corner-aware cubic Bezier curves (`C`) instead of jagged `L` polygons
          - In `objects` mode: first extracts bridged contiguous object silhouettes so
            thin/3D objects never tear with white cracks, followed by quantized object regions
          - In `details` mode: unblurred high-res extraction for highlights, shadows & crisp text.
        """
        from scipy.ndimage import label as nd_label, find_objects, binary_closing

        target_hr_pil = orig_rgb_img.resize((highres_size, highres_size), Image.LANCZOS)
        canvas_hr_pil = render_svg_to_image(cur_svg, highres_size, highres_size)
        if canvas_hr_pil is None:
            canvas_hr_pil = cur_canvas_pil.resize((highres_size, highres_size), Image.LANCZOS)

        if mode == "objects":
            work_pil = target_hr_pil.filter(ImageFilter.GaussianBlur(radius=0.6))
            err_thresh = 0.075
            n_colors = 12
            min_area = 18
            min_mse_gain = 0.16
            poly_tol = 1.4
            max_paths = 70
        else:
            work_pil = target_hr_pil
            err_thresh = 0.055
            n_colors = 16
            min_area = 3
            min_mse_gain = 0.03
            poly_tol = 0.75
            max_paths = 150

        t_hr = np.asarray(target_hr_pil, dtype=np.float32) / 255.0
        w_hr = np.asarray(work_pil, dtype=np.float32) / 255.0
        c_hr = np.asarray(canvas_hr_pil, dtype=np.float32) / 255.0

        pix_err_hr = np.mean(np.abs(t_hr - c_hr), axis=-1)
        sq_err_hr = np.mean((t_hr - c_hr) ** 2, axis=-1)
        err_mask = pix_err_hr > err_thresh

        err_ys, err_xs = np.where(err_mask)
        n_err = len(err_ys)
        if n_err < max(16, min_area):
            return []

        struct8 = np.ones((3, 3), dtype=np.int8)
        src_vb = (0.0, 0.0, float(highres_size), float(highres_size))
        candidates: List[Tuple[int, float, str]] = []

        # Pass A (objects mode only): Solid contiguous silhouette base shapes to seal 1px cracks
        silhouette_xmls: List[str] = []
        if mode == "objects":
            bridged_mask = binary_closing(err_mask, structure=struct8, iterations=1)
            sil_lbl, _ = nd_label(bridged_mask, structure=struct8)
            sil_slices = find_objects(sil_lbl)
            sil_items: List[Tuple[int, str]] = []
            for sid, sl in enumerate(sil_slices, start=1):
                if sl is None:
                    continue
                s_mask = sil_lbl[sl] == sid
                s_area = int(np.sum(s_mask))
                if s_area < 24:
                    continue
                t_pix = t_hr[sl][s_mask]
                fill_rgb = np.median(t_pix, axis=0)
                err_before_s = float(np.sum(sq_err_hr[sl][s_mask]))
                err_after_s = float(np.sum(np.mean((t_pix - fill_rgb) ** 2, axis=-1)))
                if (err_before_s - err_after_s) < 0.25:
                    continue
                r_i, g_i, b_i = [int(np.clip(round(v * 255.0), 0, 255)) for v in fill_rgb]
                fill_hex = f"#{r_i:02x}{g_i:02x}{b_i:02x}"
                xml = self._component_to_svg_xml(
                    comp_mask=s_mask,
                    x0=sl[1].start,
                    y0=sl[0].start,
                    fill_hex=fill_hex,
                    poly_tol=1.5,
                    src_vb=src_vb,
                    base_vb=base_vb,
                    base_par=base_par,
                    allow_primitives=True,
                )
                if xml:
                    sil_items.append((s_area, xml))
            sil_items.sort(key=lambda item: item[0], reverse=True)
            silhouette_xmls = [item[1] for item in sil_items[:15]]

        # Pass B: Quantized color-region shapes inside high-error residual mask
        step = max(1, n_err // 40000)
        sampled = (w_hr[err_ys[::step], err_xs[::step]] * 255.0).clip(0, 255).astype(np.uint8)
        m = len(sampled)
        side_w = min(200, m)
        side_h = (m + side_w - 1) // side_w
        padded_samples = np.zeros((side_h * side_w, 3), dtype=np.uint8)
        padded_samples[:m] = sampled
        palette_img = Image.fromarray(padded_samples.reshape(side_h, side_w, 3)).quantize(
            colors=n_colors, method=Image.Quantize.MEDIANCUT
        )
        raw_pal = palette_img.getpalette() or []
        used_idx = sorted(set(palette_img.getdata()))
        centers = np.array(
            [[raw_pal[3 * idx], raw_pal[3 * idx + 1], raw_pal[3 * idx + 2]] for idx in used_idx if 3 * idx + 2 < len(raw_pal)],
            dtype=np.float32,
        ) / 255.0
        if len(centers) == 0:
            return silhouette_xmls

        err_vals = w_hr[err_ys, err_xs]
        dists = np.sum((err_vals[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        labels_1d = np.argmin(dists, axis=1)

        assign_map = np.full((highres_size, highres_size), -1, dtype=np.int16)
        assign_map[err_ys, err_xs] = labels_1d

        for k in range(len(centers)):
            cmask = assign_map == k
            if int(np.sum(cmask)) < min_area:
                continue

            labeled, _ = nd_label(cmask, structure=struct8)
            slices = find_objects(labeled)

            for cid, sl in enumerate(slices, start=1):
                if sl is None:
                    continue
                comp_mask = labeled[sl] == cid
                area = int(np.sum(comp_mask))
                if area < min_area:
                    continue

                t_pix = t_hr[sl][comp_mask]
                fill_rgb = np.median(t_pix, axis=0)
                err_before_c = float(np.sum(sq_err_hr[sl][comp_mask]))
                err_after_c = float(np.sum(np.mean((t_pix - fill_rgb) ** 2, axis=-1)))
                gain_c = err_before_c - err_after_c
                if gain_c < min_mse_gain:
                    continue

                r_i, g_i, b_i = [int(np.clip(round(v * 255.0), 0, 255)) for v in fill_rgb]
                fill_hex = f"#{r_i:02x}{g_i:02x}{b_i:02x}"
                xml = self._component_to_svg_xml(
                    comp_mask=comp_mask,
                    x0=sl[1].start,
                    y0=sl[0].start,
                    fill_hex=fill_hex,
                    poly_tol=poly_tol,
                    src_vb=src_vb,
                    base_vb=base_vb,
                    base_par=base_par,
                    allow_primitives=(mode == "objects"),
                )
                if xml:
                    candidates.append((area, gain_c, xml))

        candidates.sort(key=lambda item: item[1], reverse=True)
        selected = candidates[:max_paths]
        selected.sort(key=lambda item: item[0], reverse=True)
        return silhouette_xmls + [item[2] for item in selected]

    def generate(
        self,
        image: Image.Image,
        verbose: bool = True,
    ) -> Dict:
        """
        Closed-loop progressive SVG generation matching Architecture Diagram v2.
        """
        orig_rgb_img = ensure_rgb_on_white(image)
        target_img = orig_rgb_img.resize((self.render_size, self.render_size), Image.LANCZOS)
        target_np = np.array(target_img, dtype=np.float32) / 255.0
        target_edges = _sobel_edge_map(target_np)

        # Layer Planner predicts complexity & initial stage info
        layer_plan = self.planner.plan(target_img)

        # Initial blank canvas P_0
        current_canvas = Image.new("RGB", (self.render_size, self.render_size), "white")
        current_canvas_np = np.array(current_canvas, dtype=np.float32) / 255.0

        accumulated_layers: List[Dict] = []
        accumulated_defs: List[str] = []
        feedback_history: List[Dict] = []
        diff_maps: List[np.ndarray] = []
        canvas_snapshots = [current_canvas.copy()]
        unused_stage1_donors: List[Tuple[str, Tuple, str]] = []  # (elem_xml, src_vb, src_par)

        base_header = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
        base_vb = (0.0, 0.0, 256.0, 256.0)
        base_par = "xMidYMid meet"

        if verbose:
            mode = "DUAL [I|P_t]" if self.use_dual_encoding else "SINGLE IMAGE"
            print("=" * 65)
            print("  CLOSED-LOOP LAYERED SVG GENERATOR (ARCHITECTURE v2)")
            print(f"  Encoding Mode: {mode} | {layer_plan}")
            print(f"  Target Image: {target_img.size} | Threshold τ = {self.quality_threshold:.0%}")
            print("=" * 65)

        for t in range(self.num_layers):
            spec = self.layer_specs[min(t, len(self.layer_specs) - 1)]
            layer_type = spec["type"]
            layer_name = spec["name"]
            planned_token = spec["planned_token"]

            # STEP 1: LAYER PLANNER + Δ ANALYSIS
            analysis = analyze_visual_difference(target_np, current_canvas_np)
            q_before = compute_foreground_quality(target_np, target_edges, current_canvas_np)
            diff_maps.append(analysis["diff_map"])

            if verbose:
                print(f"\n{'─' * 65}")
                print(f"  Stage {t + 1}/{self.num_layers}: {layer_name} ({layer_type})")
                print(
                    f"  Δ Analysis: Loss={q_before['combined_loss']:.4f} | "
                    f"FG-Qual={q_before['quality']:.1%} (EdgeAcc={q_before['edge_acc']:.1%})"
                )
                print(f"  Hotspot BBox: {analysis['focus_bbox']} | Region: {analysis['focus_region']}")

            accepted_elements: List[str] = []
            best_raw_svg = "<svg></svg>"

            if t == 0:
                # =============================================================
                # STAGE 1: Multi-temperature base selection (full target + P_0)
                # =============================================================
                temps = [0.55, 0.75, 0.90]
                stage1_cands: List[str] = []
                for temp in temps:
                    try:
                        cands = self._generate_single_or_dual(
                            target_img=target_img,
                            canvas_img=current_canvas,
                            planned_token=planned_token,
                            temperature=temp,
                            max_new_tokens=2048,
                            num_samples=1,
                        )
                        stage1_cands.extend(cands)
                    except Exception as e:
                        if verbose:
                            print(f"    ⚠ Stage 1 temp={temp} error: {e}")

                if not stage1_cands:
                    stage1_cands = ['<svg xmlns="http://www.w3.org/2000/svg"></svg>']

                best_idx = 0
                best_loss = float("inf")
                fixed_cands = [fix_incomplete_svg(c) for c in stage1_cands]

                for i, cand_fixed in enumerate(fixed_cands):
                    cand_loss, _, _ = self._render_loss(target_np, target_edges, cand_fixed)
                    if verbose:
                        status = f"Loss={cand_loss:.4f}" if cand_loss < float("inf") else "RENDER FAIL"
                        print(f"    Candidate {i + 1} (T={temps[i]}): {status}")
                    if cand_loss < best_loss:
                        best_loss = cand_loss
                        best_idx = i

                best_raw_svg = fixed_cands[best_idx]
                base_header, base_vb, base_par = sanitize_svg_header(best_raw_svg)
                parsed_best = extract_svg_elements_full(best_raw_svg, stage_prefix="s1")
                accumulated_defs.extend(parsed_best["defs"])
                accepted_elements = parsed_best["elements"]
                if not accepted_elements:
                    # Reset header/viewBox if all Stage 1 candidates produced zero geometry
                    base_header = '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'
                    base_vb = (0.0, 0.0, 256.0, 256.0)
                    base_par = "xMidYMid meet"

                # Keep unused elements from Stage 1's other candidates as Stage 2 global donors
                for j, cand_fixed in enumerate(fixed_cands):
                    if j == best_idx:
                        continue
                    parsed_other = extract_svg_elements_full(cand_fixed, stage_prefix=f"s1d{j}")
                    accumulated_defs.extend(parsed_other["defs"])
                    for el in parsed_other["elements"]:
                        unused_stage1_donors.append((el, parsed_other["viewbox"], parsed_other["par"]))

                if verbose:
                    print(f"    ✓ Layer 1: Accepted {len(accepted_elements)} styled elements (Best=Cand {best_idx + 1})")

            else:
                # =============================================================
                # STAGES 2 & 3: Zoomed Δ-Hotspot Crop + Residual-Guarded Assembly
                # =============================================================
                donor_pool_mapped: List[str] = []
                full_retry_donors: List[str] = []

                # --- Stage 2: Zoomed Δ-Hotspot Crop Regeneration (highest priority) ---
                # Also prepare optional Stage 2 full-image retry at high temperature when Stage 1 is poor
                if t == 1 and q_before["quality"] < 0.70:
                    if verbose:
                        print("    → Stage 1 quality low — trying full-image re-generation at T=0.95")
                    try:
                        full_retry_cands = self._generate_single_or_dual(
                            target_img=target_img,
                            canvas_img=current_canvas,
                            planned_token=planned_token,
                            temperature=0.95,
                            max_new_tokens=2048,
                            num_samples=1,
                        )
                        for fr_idx, fr_raw in enumerate(full_retry_cands):
                            fr_fixed = fix_incomplete_svg(fr_raw)
                            fr_parsed = extract_svg_elements_full(
                                fr_fixed, stage_prefix=f"s2full{fr_idx}"
                            )
                            accumulated_defs.extend(fr_parsed["defs"])
                            fr_vb = fr_parsed["viewbox"]
                            fr_par = fr_parsed["par"]
                            for el_xml in fr_parsed["elements"]:
                                if _is_blank_backdrop_rect(el_xml, fr_vb):
                                    continue
                                mapped = reproject_element_xml(
                                    el_xml, fr_vb, fr_par, base_vb, base_par,
                                    None, self.render_size,
                                )
                                full_retry_donors.append(mapped)
                    except Exception as e:
                        if verbose:
                            print(f"    ⚠ Full re-generation error: {e}")

                # Generate zoomed crop candidates centered directly on top Δ-hotspots
                hotspots = analysis.get("hotspots", [analysis["focus_bbox"]])
                bboxes_to_try = hotspots[:2] if t == 1 else hotspots[:1]
                crop_cand_groups: List[List[str]] = []

                for h_idx, h_bbox in enumerate(bboxes_to_try):
                    crop_img, actual_bbox = self._create_error_focused_crop(
                        target_img, h_bbox, pad_ratio=0.15 if t == 1 else 0.10
                    )
                    # Corresponding crop view of current canvas for dual encoder
                    crop_canvas = current_canvas.crop(actual_bbox).resize(
                        (self.render_size, self.render_size), Image.LANCZOS
                    )
                    try:
                        crop_cands = self._generate_single_or_dual(
                            target_img=crop_img,
                            canvas_img=crop_canvas,
                            planned_token=planned_token,
                            temperature=spec["temperature"],
                            max_new_tokens=1536,
                            num_samples=2 if h_idx == 0 else 1,
                        )
                    except Exception as e:
                        if verbose:
                            print(f"    ⚠ Crop {h_idx + 1} generation error: {e}")
                        crop_cands = []

                    for c_idx, raw_c in enumerate(crop_cands):
                        fixed_c = fix_incomplete_svg(raw_c)
                        parsed_c = extract_svg_elements_full(
                            fixed_c, stage_prefix=f"s{t+1}h{h_idx}c{c_idx}"
                        )
                        accumulated_defs.extend(parsed_c["defs"])
                        src_vb = parsed_c["viewbox"]
                        src_par = parsed_c["par"]
                        mapped_group = []
                        for el_xml in parsed_c["elements"]:
                            if _is_blank_backdrop_rect(el_xml, src_vb):
                                continue
                            mapped = reproject_element_xml(
                                el_xml,
                                src_vb,
                                src_par,
                                base_vb,
                                base_par,
                                crop_bbox=actual_bbox,
                                render_size=self.render_size,
                            )
                            donor_pool_mapped.append(mapped)
                            mapped_group.append(mapped)
                        if mapped_group:
                            crop_cand_groups.append(mapped_group)

                # Append secondary global donors AFTER zoomed crop elements so crops aren't crowded out
                if t == 1 and unused_stage1_donors:
                    for el_xml, src_vb, src_par in unused_stage1_donors:
                        mapped = reproject_element_xml(
                            el_xml, src_vb, src_par, base_vb, base_par, None, self.render_size
                        )
                        donor_pool_mapped.append(mapped)
                donor_pool_mapped.extend(full_retry_donors)

                # Deduplicate candidates while preserving order
                seen_hashes = set()
                dedup_donors = []
                for el in donor_pool_mapped:
                    h_val = hash(el)
                    if h_val not in seen_hashes:
                        seen_hashes.add(h_val)
                        dedup_donors.append(el)

                # Strict Non-Destructive Multi-Loss Residual Guard (pixel + edge protection)
                cur_loss = q_before["combined_loss"]
                cur_rend_np = current_canvas_np
                cur_edges = _sobel_edge_map(cur_rend_np)
                accepted_set = set()
                neural_crop_accepted = 0

                # 1) Try whole-crop multi-element objects first (captures complete icons/sub-diagrams)
                for grp in crop_cand_groups:
                    fresh_grp = [el for el in grp if el not in accepted_set]
                    if len(fresh_grp) < 2:
                        continue
                    trial_svg = self._assemble_svg_document(
                        base_header,
                        accumulated_layers
                        + [{"name": layer_name, "type": layer_type, "elements": accepted_elements + fresh_grp}],
                        accumulated_defs,
                    )
                    new_loss, new_rend_np, _ = self._render_loss(target_np, target_edges, trial_svg)
                    if new_rend_np is not None:
                        ok, loss_gain, _, _ = self._passes_guard(
                            target_np, target_edges, cur_loss, cur_rend_np, cur_edges, new_loss, new_rend_np
                        )
                        if ok:
                            accepted_elements.extend(fresh_grp)
                            accepted_set.update(fresh_grp)
                            neural_crop_accepted += len(fresh_grp)
                            cur_loss = new_loss
                            cur_rend_np = new_rend_np
                            cur_edges = _sobel_edge_map(new_rend_np)
                            if verbose:
                                print(f"    + Accepted neural crop object ({len(fresh_grp)} elems, LossΔ=-{loss_gain:.4f})")

                # 2) Individual element residual-guarded scan across neural donors
                crop_flat = {el for grp in crop_cand_groups for el in grp}
                for el in dedup_donors[:32]:
                    if el in accepted_set:
                        continue
                    trial_svg = self._assemble_svg_document(
                        base_header,
                        accumulated_layers
                        + [{"name": layer_name, "type": layer_type, "elements": accepted_elements + [el]}],
                        accumulated_defs,
                    )
                    new_loss, new_rend_np, _ = self._render_loss(target_np, target_edges, trial_svg)
                    if new_rend_np is None:
                        continue

                    ok, loss_gain, damage_on_good, gain_on_bad = self._passes_guard(
                        target_np, target_edges, cur_loss, cur_rend_np, cur_edges, new_loss, new_rend_np
                    )
                    if not ok:
                        continue

                    accepted_elements.append(el)
                    accepted_set.add(el)
                    if el in crop_flat:
                        neural_crop_accepted += 1
                    cur_loss = new_loss
                    cur_rend_np = new_rend_np
                    cur_edges = _sobel_edge_map(new_rend_np)
                    if verbose:
                        print(f"    + Accepted neural element (LossΔ=-{loss_gain:.4f}, Damage={damage_on_good:.2f} vs Gain={gain_on_bad:.2f})")

                # 3) Shape-Aware Residual Fallback (activates unless neural layer already solved most missing error)
                q_mid = compute_foreground_quality(target_np, target_edges, cur_rend_np)
                neural_loss_drop = q_before["combined_loss"] - cur_loss
                neural_fg_gain = q_mid["quality"] - q_before["quality"]
                need_stage_fallback = (
                    (neural_crop_accepted == 0 or neural_loss_drop < 0.005)
                    or (t == 1 and q_mid["quality"] < min(0.88, self.quality_threshold) and neural_fg_gain < 0.12)
                )
                if (
                    self.use_residual_fallback
                    and need_stage_fallback
                    and q_mid["quality"] < self.quality_threshold
                ):
                    cur_svg_mid = self._assemble_svg_document(
                        base_header,
                        accumulated_layers + [{"name": layer_name, "type": layer_type, "elements": accepted_elements}],
                        accumulated_defs,
                    )
                    fb_mode = "objects" if t == 1 else "details"
                    fb_paths = self._extract_residual_contour_paths(
                        orig_rgb_img=orig_rgb_img,
                        cur_svg=cur_svg_mid,
                        cur_canvas_pil=Image.fromarray((np.clip(cur_rend_np, 0, 1) * 255).astype(np.uint8)),
                        base_vb=base_vb,
                        base_par=base_par,
                        mode=fb_mode,
                        highres_size=512,
                    )
                    if verbose:
                        print(f"    → Residual Contour Vectorizer ({fb_mode}): {len(fb_paths)} candidate paths")

                    # Validate in fast chunks of 12, falling back to single-path on partial conflict
                    fb_accepted = 0
                    chunk_size = 12
                    for start in range(0, len(fb_paths), chunk_size):
                        batch = fb_paths[start : start + chunk_size]
                        trial_svg = self._assemble_svg_document(
                            base_header,
                            accumulated_layers
                            + [{"name": layer_name, "type": layer_type, "elements": accepted_elements + batch}],
                            accumulated_defs,
                        )
                        new_loss, new_rend_np, _ = self._render_loss(target_np, target_edges, trial_svg)
                        if new_rend_np is not None:
                            ok, loss_gain, _, _ = self._passes_guard(
                                target_np, target_edges, cur_loss, cur_rend_np, cur_edges,
                                new_loss, new_rend_np, min_gain=1e-6, damage_ratio=0.35,
                            )
                            if ok:
                                accepted_elements.extend(batch)
                                fb_accepted += len(batch)
                                cur_loss = new_loss
                                cur_rend_np = new_rend_np
                                cur_edges = _sobel_edge_map(new_rend_np)
                                continue

                        # Refine individually if batch failed guard
                        for single_el in batch:
                            trial_svg_1 = self._assemble_svg_document(
                                base_header,
                                accumulated_layers
                                + [{"name": layer_name, "type": layer_type, "elements": accepted_elements + [single_el]}],
                                accumulated_defs,
                            )
                            new_loss, new_rend_np, _ = self._render_loss(target_np, target_edges, trial_svg_1)
                            if new_rend_np is None:
                                continue
                            ok, _, _, _ = self._passes_guard(
                                target_np, target_edges, cur_loss, cur_rend_np, cur_edges,
                                new_loss, new_rend_np, min_gain=1e-6, damage_ratio=0.35,
                            )
                            if ok:
                                accepted_elements.append(single_el)
                                fb_accepted += 1
                                cur_loss = new_loss
                                cur_rend_np = new_rend_np
                                cur_edges = _sobel_edge_map(new_rend_np)

                    if verbose:
                        print(f"    + Residual Contour accepted {fb_accepted}/{len(fb_paths)} {fb_mode} paths")

                if verbose:
                    print(f"    ✓ Layer {t + 1}: {len(accepted_elements)} total elements accepted")

            accumulated_layers.append({
                "name": layer_name,
                "type": layer_type,
                "elements": accepted_elements,
                "raw_svg": best_raw_svg,
            })

            # STEP 5: RENDER UPDATED CANVAS P_{t+1}
            trial_layered_svg = self._assemble_svg_document(
                base_header, accumulated_layers, accumulated_defs
            )
            updated_render = render_svg_to_image(trial_layered_svg, self.render_size, self.render_size)

            if updated_render is not None:
                current_canvas = updated_render
                current_canvas_np = np.array(current_canvas.convert("RGB"), dtype=np.float32) / 255.0

            canvas_snapshots.append(current_canvas.copy())

            # STEP 6: RENDERING-AWARE VISUAL FEEDBACK METRICS
            syntax_valid = validate_svg_syntax(trial_layered_svg)
            q_after = compute_foreground_quality(target_np, target_edges, current_canvas_np)

            feedback_entry = {
                "stage": t + 1,
                "layer": layer_name,
                "type": layer_type,
                "elements_accepted": len(accepted_elements),
                "focus_region": analysis["focus_region"],
                "focus_bbox": list(analysis["focus_bbox"]),
                "syntax_valid": syntax_valid,
                "residual_diff": round(q_after["global_l1"], 4),
                "coverage": round(q_after["global_cov"], 4),
                "fg_quality": round(q_after["quality"], 4),
                "edge_acc": round(q_after["edge_acc"], 4),
                "combined_loss": round(q_after["combined_loss"], 5),
                "encoding_mode": "dual" if self.use_dual_encoding else "single",
            }

            if self.metrics_evaluator and current_canvas is not None:
                m = self.metrics_evaluator.compute_all(target_img, current_canvas, trial_layered_svg)
                dino_v = m.get("dino_score")
                ssim_v = m.get("ssim")
                lpips_v = m.get("lpips")
                feedback_entry["DinoScore"] = round(dino_v if dino_v is not None else 0.0, 4)
                feedback_entry["SSIM"] = round(ssim_v if ssim_v is not None else 0.0, 4)
                feedback_entry["LPIPS"] = round(lpips_v if lpips_v is not None else 1.0, 4)

            feedback_history.append(feedback_entry)

            if verbose:
                print(
                    f"    → Canvas P_{t + 1}: FG-Qual={q_after['quality']:.1%} (was {q_before['quality']:.1%}) "
                    f"| EdgeAcc={q_after['edge_acc']:.1%} | Syntax={syntax_valid}"
                )
                if "DinoScore" in feedback_entry:
                    print(
                        f"    → Feedback: DinoScore={feedback_entry['DinoScore']} | "
                        f"SSIM={feedback_entry['SSIM']} | LPIPS={feedback_entry['LPIPS']}"
                    )

            # STEP 7: QUALITY ≥ τ ? — EARLY STOPPING CHECK
            if q_after["quality"] >= self.quality_threshold:
                if verbose:
                    print(
                        f"\n    ★ Quality ≥ τ ({self.quality_threshold:.0%}): "
                        f"FG-Qual={q_after['quality']:.1%} — stopping early!"
                    )
                break

        # FINAL: ASSEMBLE LAYERED SVG
        final_layered_svg = self._assemble_svg_document(
            base_header, accumulated_layers, accumulated_defs
        )
        final_diff = analyze_visual_difference(target_np, current_canvas_np)
        diff_maps.append(final_diff["diff_map"])
        final_q = compute_foreground_quality(target_np, target_edges, current_canvas_np)

        if verbose:
            total_els = sum(len(l["elements"]) for l in accumulated_layers)
            quals = [fb["fg_quality"] for fb in feedback_history]
            print(f"\n{'=' * 65}")
            print("  CLOSED-LOOP GENERATION COMPLETE")
            print(f"  Quality Progression: {' → '.join(f'{q:.1%}' for q in quals)}")
            print(f"  Total Elements: {total_els} across {len(accumulated_layers)} layers")
            print(f"  Final SVG: {len(final_layered_svg)} chars")
            print("=" * 65)

        return {
            "final_svg": final_layered_svg,
            "layered_svg": final_layered_svg,
            "canvas_snapshots": canvas_snapshots,
            "diff_maps": diff_maps,
            "layers": accumulated_layers,
            "feedback_history": feedback_history,
            "final_coverage": final_q["quality"],
            "final_render": current_canvas,
        }

    def _assemble_svg_document(
        self,
        header: str,
        layers: List[Dict],
        defs_list: Optional[List[str]] = None,
    ) -> str:
        """Assemble cleanly formatted layered SVG preserving referenced <defs>."""
        groups = []
        used_xml_parts = []
        for l in layers:
            name = l["name"]
            ltype = l["type"]
            elems = l["elements"]
            if elems:
                body = "\n    ".join(elems)
                used_xml_parts.append(body)
                groups.append(
                    f'  <g id="{name}" data-type="{ltype}">\n'
                    f'    {body}\n'
                    f'  </g>'
                )

        if not groups:
            return f"{header}\n</svg>"

        all_body = "\n".join(used_xml_parts)
        kept_defs = []
        if defs_list:
            seen_d = set()
            for d_xml in defs_list:
                # Keep <defs> item if referenced by url(#id) or clip-path/mask/filter
                m = re.search(r'id="([^"]+)"', d_xml)
                if m and f"#{m.group(1)}" not in all_body:
                    continue
                if d_xml not in seen_d:
                    seen_d.add(d_xml)
                    kept_defs.append(f"    {d_xml}")

        defs_block = ""
        if kept_defs:
            defs_block = "  <defs>\n" + "\n".join(kept_defs) + "\n  </defs>\n"

        return f"{header}\n{defs_block}" + "\n".join(groups) + "\n</svg>"
