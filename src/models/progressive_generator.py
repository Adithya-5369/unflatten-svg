"""
Progressive SVG Generator - Multi-stage SVG generation with rendering-aware feedback.
This is the CORE NOVEL COMPONENT of the project.

Implements a TRUE progressive pipeline (not just rejection sampling):

    Stage 1: Generate N candidate SVGs → pick the best one as the "base layer"
    Stage 2: Parse remaining candidates into individual SVG elements
             → Render the base layer → Compute visual diff with original
             → Greedily add elements that reduce the diff (improve coverage)
    Stage 3: Generate M NEW candidates at higher temperature (diversity)
             → Extract elements → Continue greedy assembly on remaining diff
    
Each stage genuinely:
  1. Renders the current composite SVG
  2. Computes visual diff (what's still missing)
  3. Uses that diff signal to decide which elements to add next

This directly addresses StarVector's limitation of "minimal visual feedback"
without requiring the model to be fine-tuned on diff images.
"""

import copy
import numpy as np
from PIL import Image
from lxml import etree
from typing import List, Optional, Tuple, Dict

from src.utils.rendering import (
    render_svg_to_image,
    compute_visual_diff,
    save_comparison_grid,
)
from src.data.svg_utils import validate_svg, fix_incomplete_svg


# ---------------------------------------------------------------------------
# SVG Element Extraction & Assembly Helpers
# ---------------------------------------------------------------------------

def _parse_svg_elements(svg_string: str) -> List[Dict]:
    """
    Parse an SVG string and return a list of individual drawable elements
    (paths, rects, circles, ellipses, polygons, polylines, lines, text).
    
    Each element is returned as a dict:
        { 'tag': str, 'xml': str, 'attribs': dict }
    """
    try:
        root = etree.fromstring(svg_string.encode("utf-8"))
    except etree.XMLSyntaxError:
        # Try recovery mode
        try:
            parser = etree.XMLParser(recover=True)
            root = etree.fromstring(svg_string.encode("utf-8"), parser=parser)
        except Exception:
            return []

    if root is None:
        return []

    drawable_tags = {
        "path", "rect", "circle", "ellipse",
        "polygon", "polyline", "line", "text", "use",
    }

    elements = []
    ns = root.nsmap.get(None, "http://www.w3.org/2000/svg")

    def _collect(node, depth=0):
        tag = etree.QName(node.tag).localname if "}" in str(node.tag) else node.tag

        if tag in drawable_tags:
            # Serialize element (including children like <text>...</text>)
            xml_str = etree.tostring(node, encoding="unicode")
            elements.append({
                "tag": tag,
                "xml": xml_str,
                "attribs": dict(node.attrib),
            })

        # Recurse into groups <g>
        for child in node:
            _collect(child, depth + 1)

    _collect(root)
    return elements


def _get_svg_header(svg_string: str) -> str:
    """Extract the SVG root tag (with attributes like viewBox, xmlns)."""
    try:
        root = etree.fromstring(svg_string.encode("utf-8"))
    except Exception:
        return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256">'

    # Rebuild opening tag with all attributes
    attribs = " ".join(f'{k}="{v}"' for k, v in root.attrib.items())
    ns = root.nsmap.get(None, "http://www.w3.org/2000/svg")
    return f'<svg xmlns="{ns}" {attribs}>'


def _assemble_svg(header: str, element_xmls: List[str]) -> str:
    """
    Build a complete SVG string from a header + list of element XML fragments.
    """
    body = "\n".join(element_xmls)
    return f"{header}\n{body}\n</svg>"


def _visual_diff_score(original_np: np.ndarray, svg_string: str, 
                        render_size: int) -> Tuple[float, Optional[Image.Image]]:
    """
    Render an SVG and return (mean_diff, rendered_image).
    Lower mean_diff = better match to original.
    Returns (inf, None) on render failure.
    """
    rendered = render_svg_to_image(svg_string, render_size, render_size)
    if rendered is None:
        return float("inf"), None
    rendered_np = np.array(rendered.convert("RGB")).astype(np.float32) / 255.0
    diff = np.mean(compute_visual_diff(original_np, rendered_np))
    return diff, rendered


# ---------------------------------------------------------------------------
# Main Progressive Generator
# ---------------------------------------------------------------------------

class ProgressiveSVGGenerator:
    """
    Generates SVGs in TRUE progressive stages with rendering-aware feedback.
    
    Algorithm:
        1. Generate K candidate SVGs from the original image
        2. STAGE 1 — Select the best full candidate as the base layer
        3. STAGE 2 — Parse OTHER candidates into individual elements.
           For each element, tentatively add it to the current SVG,
           render, and keep it only if it reduces the visual diff.
        4. STAGE 3 — Generate M new candidates at higher temperature
           for diversity. Repeat element-level greedy assembly.
        5. Return the progressively assembled SVG.
    
    This is genuinely progressive because each stage:
      - Renders the current partial SVG
      - Computes what's still missing (visual diff)
      - Uses that feedback to decide what to add next
    """

    def __init__(
        self,
        model,
        num_candidates: int = 3,
        num_refine_candidates: int = 2,
        render_size: int = 256,
    ):
        """
        Args:
            model: StarVectorWrapper instance (loaded)
            num_candidates: Number of initial candidates for Stage 1
            num_refine_candidates: Number of extra candidates at higher temp for Stage 3
            render_size: Size for intermediate rendering
        """
        self.model = model
        self.num_candidates = num_candidates
        self.num_refine_candidates = num_refine_candidates
        self.render_size = render_size

    def generate(
        self,
        image: Image.Image,
        temperature: float = 0.8,
        max_tokens_per_stage: int = 2048,
        verbose: bool = True,
    ) -> dict:
        """
        Generate SVG progressively with rendering-aware feedback.
        
        Returns:
            dict with:
                - 'final_svg': Complete progressively-assembled SVG code
                - 'stage_svgs': List of SVG snapshots at each stage
                - 'stage_renders': List of rendered images at each stage
                - 'stage_diffs': Mean diff value at each stage
                - 'coverage': List of coverage percentages at each stage
                - 'elements_added': Number of elements added at each stage
        """
        original_np = np.array(image.convert("RGB")).astype(np.float32) / 255.0
        
        results = {
            "stage_svgs": [],
            "stage_renders": [],
            "stage_diffs": [],
            "coverage": [],
            "elements_added": [],
        }

        # ==================================================================
        # STAGE 1: Generate candidates & select best full SVG as base layer
        # ==================================================================
        if verbose:
            print(f"\n{'='*50}")
            print(f"  STAGE 1: Generating {self.num_candidates} candidates")
            print(f"{'='*50}")

        candidate_svgs = self.model.generate_svg(
            image=image,
            temperature=temperature,
            max_new_tokens=max_tokens_per_stage,
            num_samples=self.num_candidates,
        )

        # Fix and validate all candidates
        fixed_candidates = []
        for i, svg in enumerate(candidate_svgs):
            fixed = fix_incomplete_svg(svg)
            fixed_candidates.append(fixed)

        # Pick the best one as base layer
        best_idx = -1
        best_diff = float("inf")
        best_render = None

        for i, svg in enumerate(fixed_candidates):
            diff_val, rendered = _visual_diff_score(original_np, svg, self.render_size)
            if verbose:
                cov = max(0, 1.0 - diff_val) if diff_val != float("inf") else 0
                status = f"Diff={diff_val:.3f}, Coverage={cov:.1%}" if rendered else "RENDER FAILED"
                print(f"  Candidate {i+1}: {status}")
            if diff_val < best_diff:
                best_diff = diff_val
                best_idx = i
                best_render = rendered

        if best_idx == -1 or best_render is None:
            # All candidates failed — return best-effort
            if verbose:
                print("  ⚠ All candidates failed to render. Returning raw SVG.")
            results["final_svg"] = fixed_candidates[0] if fixed_candidates else '<svg xmlns="http://www.w3.org/2000/svg"></svg>'
            results["stage_svgs"] = [results["final_svg"]]
            results["stage_renders"] = [None]
            results["stage_diffs"] = [float("inf")]
            results["coverage"] = [0.0]
            results["elements_added"] = [0]
            return results

        # Record Stage 1
        current_svg = fixed_candidates[best_idx]
        current_diff = best_diff
        current_render = best_render
        current_coverage = max(0, 1.0 - current_diff)

        results["stage_svgs"].append(current_svg)
        results["stage_renders"].append(current_render)
        results["stage_diffs"].append(current_diff)
        results["coverage"].append(current_coverage)
        results["elements_added"].append(0)  # Base layer selected whole

        if verbose:
            print(f"\n  ✓ Stage 1 complete: Best=Candidate {best_idx+1}")
            print(f"    Diff={current_diff:.3f}, Coverage={current_coverage:.1%}")

        # ==================================================================
        # STAGE 2: Element-level greedy assembly from remaining candidates
        # ==================================================================
        if verbose:
            print(f"\n{'='*50}")
            print(f"  STAGE 2: Greedy element assembly (feedback loop)")
            print(f"{'='*50}")

        # Collect elements from OTHER candidates (not the one we already selected)
        donor_elements = []
        for i, svg in enumerate(fixed_candidates):
            if i == best_idx:
                continue  # Skip the base — we already have it
            elements = _parse_svg_elements(svg)
            for elem in elements:
                elem["source"] = f"candidate_{i+1}"
            donor_elements.extend(elements)

        if verbose:
            print(f"  Extracted {len(donor_elements)} elements from {self.num_candidates - 1} donor candidates")

        # Get the SVG header and existing elements of the base
        svg_header = _get_svg_header(current_svg)
        base_elements = _parse_svg_elements(current_svg)
        current_element_xmls = [e["xml"] for e in base_elements]

        added_count = 0
        for j, elem in enumerate(donor_elements):
            # Tentatively add this element
            trial_xmls = current_element_xmls + [elem["xml"]]
            trial_svg = _assemble_svg(svg_header, trial_xmls)

            trial_diff, trial_render = _visual_diff_score(
                original_np, trial_svg, self.render_size
            )

            if trial_diff < current_diff:
                # This element IMPROVED the result — keep it!
                current_element_xmls = trial_xmls
                current_svg = trial_svg
                improvement = current_diff - trial_diff
                current_diff = trial_diff
                current_render = trial_render
                current_coverage = max(0, 1.0 - current_diff)
                added_count += 1

                if verbose:
                    print(f"    + Added {elem['tag']} from {elem['source']}: "
                          f"Δ=-{improvement:.4f}, Coverage={current_coverage:.1%}")

        # Record Stage 2
        results["stage_svgs"].append(current_svg)
        results["stage_renders"].append(current_render)
        results["stage_diffs"].append(current_diff)
        results["coverage"].append(current_coverage)
        results["elements_added"].append(added_count)

        if verbose:
            print(f"\n  ✓ Stage 2 complete: Added {added_count} elements")
            print(f"    Diff={current_diff:.3f}, Coverage={current_coverage:.1%}")

        # ==================================================================
        # STAGE 3: Generate NEW candidates at higher temp for diversity
        # ==================================================================
        if self.num_refine_candidates > 0:
            if verbose:
                print(f"\n{'='*50}")
                print(f"  STAGE 3: Diversity refinement (temp={min(temperature + 0.3, 1.0):.1f})")
                print(f"{'='*50}")

            refine_temp = min(temperature + 0.3, 1.0)
            refine_svgs = self.model.generate_svg(
                image=image,
                temperature=refine_temp,
                max_new_tokens=max_tokens_per_stage,
                num_samples=self.num_refine_candidates,
            )

            refine_elements = []
            for i, svg in enumerate(refine_svgs):
                fixed = fix_incomplete_svg(svg)
                elements = _parse_svg_elements(fixed)
                for elem in elements:
                    elem["source"] = f"refine_{i+1}"
                refine_elements.extend(elements)

            if verbose:
                print(f"  Extracted {len(refine_elements)} elements from {self.num_refine_candidates} refinement candidates")

            added_count_3 = 0
            for elem in refine_elements:
                trial_xmls = current_element_xmls + [elem["xml"]]
                trial_svg = _assemble_svg(svg_header, trial_xmls)

                trial_diff, trial_render = _visual_diff_score(
                    original_np, trial_svg, self.render_size
                )

                if trial_diff < current_diff:
                    current_element_xmls = trial_xmls
                    current_svg = trial_svg
                    improvement = current_diff - trial_diff
                    current_diff = trial_diff
                    current_render = trial_render
                    current_coverage = max(0, 1.0 - current_diff)
                    added_count_3 += 1

                    if verbose:
                        print(f"    + Added {elem['tag']} from {elem['source']}: "
                              f"Δ=-{improvement:.4f}, Coverage={current_coverage:.1%}")

            # Record Stage 3
            results["stage_svgs"].append(current_svg)
            results["stage_renders"].append(current_render)
            results["stage_diffs"].append(current_diff)
            results["coverage"].append(current_coverage)
            results["elements_added"].append(added_count_3)

            if verbose:
                print(f"\n  ✓ Stage 3 complete: Added {added_count_3} elements")
                print(f"    Final Diff={current_diff:.3f}, Coverage={current_coverage:.1%}")

        # ==================================================================
        # FINAL SUMMARY
        # ==================================================================
        results["final_svg"] = current_svg

        if verbose:
            total_stages = len(results["stage_svgs"])
            total_added = sum(results["elements_added"])
            print(f"\n{'='*50}")
            print(f"  PROGRESSIVE GENERATION COMPLETE")
            print(f"  Stages: {total_stages}")
            print(f"  Elements added after base: {total_added}")
            print(f"  Coverage: {results['coverage'][0]:.1%} → {results['coverage'][-1]:.1%}")
            print(f"{'='*50}")

        return results

    def generate_with_visualization(
        self,
        image: Image.Image,
        output_dir: str,
        sample_name: str = "sample",
        **kwargs,
    ) -> dict:
        """
        Generate SVG and save visualization of the progressive process.
        """
        from pathlib import Path

        results = self.generate(image, **kwargs)

        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save original
        image.save(output_path / f"{sample_name}_original.png")

        # Save each stage
        for i, (svg, render) in enumerate(zip(
            results["stage_svgs"], results["stage_renders"]
        )):
            stage_label = f"stage{i+1}"
            with open(output_path / f"{sample_name}_{stage_label}.svg", "w") as f:
                f.write(svg)
            if render is not None:
                render.save(output_path / f"{sample_name}_{stage_label}_render.png")

        # Save comparison grid showing progression
        valid_renders = [r for r in results["stage_renders"] if r is not None]
        if valid_renders:
            grid_images = [image] + valid_renders
            grid_labels = ["Original"]
            for i, cov in enumerate(results["coverage"]):
                grid_labels.append(f"Stage {i+1}\nCoverage: {cov:.1%}")

            save_comparison_grid(
                grid_images,
                grid_labels,
                str(output_path / f"{sample_name}_progression.png"),
            )

        return results
