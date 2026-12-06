"""
SVG Utilities - Parsing, validation, and manipulation of SVG files.
"""

import re
import os
from pathlib import Path
from typing import Optional
from lxml import etree


def validate_svg(svg_string: str) -> bool:
    """Check if an SVG string is syntactically valid XML."""
    try:
        etree.fromstring(svg_string.encode("utf-8"))
        return True
    except etree.XMLSyntaxError:
        return False


def fix_incomplete_svg(svg_string: str) -> str:
    """
    Attempt to fix incomplete SVG by closing unclosed tags.
    StarVector sometimes generates truncated SVGs due to context limits.
    
    Handles:
    1. Missing </svg> closing tag
    2. Tags truncated mid-attribute (e.g., path d="M10 20 L...)
    3. Unclosed quotes in attributes
    """
    # If already valid, return as-is
    if validate_svg(svg_string):
        return svg_string

    # Step 1: Truncate at last complete, well-formed tag boundary
    # Find the last properly closed tag (self-closing or close tag)
    import re as _re
    
    # Find the last position of a complete tag (either self-closing or closing)
    last_complete = -1
    # Match self-closing tags: <tag ... />
    for m in _re.finditer(r'<\w+[^>]*/\s*>', svg_string):
        last_complete = max(last_complete, m.end())
    # Match closing tags: </tag>
    for m in _re.finditer(r'</\w+\s*>', svg_string):
        last_complete = max(last_complete, m.end())
    
    if last_complete > 0 and not svg_string.strip().endswith("</svg>"):
        # Truncate at last complete tag
        svg_string = svg_string[:last_complete]

    # Step 2: Close any remaining open tags
    open_tags = _re.findall(r"<(\w+)(?:\s[^>]*)?>", svg_string)
    close_tags = _re.findall(r"</(\w+)>", svg_string)
    self_closing = _re.findall(r"<(\w+)[^>]*/\s*>", svg_string)

    # Calculate unclosed tags
    open_count = {}
    for tag in open_tags:
        if tag not in self_closing:
            open_count[tag] = open_count.get(tag, 0) + 1
    for tag in close_tags:
        if tag in open_count:
            open_count[tag] -= 1

    # Append closing tags in reverse order
    closing = ""
    for tag, count in reversed(list(open_count.items())):
        for _ in range(max(0, count)):
            closing += f"</{tag}>"

    result = svg_string + closing
    
    # Step 3: Final validation attempt — if still broken, try XML recovery
    if not validate_svg(result):
        try:
            parser = etree.XMLParser(recover=True)
            tree = etree.fromstring(result.encode("utf-8"), parser=parser)
            if tree is not None:
                result = etree.tostring(tree, encoding="unicode", pretty_print=False)
        except Exception:
            pass  # Return best-effort result
    
    return result


def extract_svg_elements(svg_string: str) -> dict:
    """
    Parse SVG and extract element counts by type.
    Returns dict like {'path': 5, 'rect': 2, 'circle': 1, ...}
    """
    try:
        root = etree.fromstring(svg_string.encode("utf-8"))
    except etree.XMLSyntaxError:
        return {}

    # Remove namespace prefixes for easier counting
    elements = {}
    for elem in root.iter():
        tag = etree.QName(elem.tag).localname if "}" in str(elem.tag) else elem.tag
        elements[tag] = elements.get(tag, 0) + 1

    # Remove the root 'svg' element from count
    elements.pop("svg", None)
    return elements


def count_svg_tokens(svg_string: str, tokenizer=None) -> int:
    """
    Count the number of tokens in an SVG string.
    If no tokenizer provided, uses a rough character-based estimate.
    """
    if tokenizer is not None:
        return len(tokenizer.encode(svg_string))
    # Rough estimate: ~4 characters per token
    return len(svg_string) // 4


def get_svg_viewbox(svg_string: str) -> Optional[tuple]:
    """Extract viewBox dimensions from SVG string."""
    match = re.search(r'viewBox\s*=\s*"([^"]+)"', svg_string)
    if match:
        parts = match.group(1).split()
        if len(parts) == 4:
            return tuple(float(x) for x in parts)
    return None


def normalize_svg_viewbox(svg_string: str, target_size: int = 256) -> str:
    """Normalize SVG to a standard viewBox size."""
    vb = get_svg_viewbox(svg_string)
    if vb is None:
        # Add a default viewBox
        svg_string = svg_string.replace(
            "<svg",
            f'<svg viewBox="0 0 {target_size} {target_size}"',
            1,
        )
    return svg_string


def load_svg_file(filepath: str) -> str:
    """Load SVG content from file."""
    with open(filepath, "r", encoding="utf-8") as f:
        return f.read()


def save_svg_file(svg_string: str, filepath: str) -> None:
    """Save SVG content to file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(svg_string)


def svg_complexity_score(svg_string: str) -> float:
    """
    Compute a rough complexity score for an SVG.
    Higher = more complex. Used for dataset curation.
    """
    elements = extract_svg_elements(svg_string)
    total_elements = sum(elements.values())
    # Weight paths more heavily as they're more complex
    path_count = elements.get("path", 0)
    return total_elements + path_count * 0.5
