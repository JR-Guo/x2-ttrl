"""
Perception Verifier for PRD-Reward.

Computes R_perception: how faithfully the model's <perception> section
describes the visual content of the image.

For geometry problems (GeoQA, Geometry3K):
  - Ground truth "ocr_values" are extracted offline from problem text
    (since GeoQA always states the given values in the problem)
  - R_perception = fraction of ground-truth values correctly mentioned in <perception>

For chart problems (ChartQA):
  - Ground truth values come from the official chart annotation JSON
  - R_perception = relative numerical error on mentioned values

Returns float in [0, 1].
"""

import re
from typing import Optional


# ---------------------------------------------------------------------------
# Section extraction
# ---------------------------------------------------------------------------

def extract_perception_section(solution_str: str) -> str:
    """Extract text between <perception>...</perception> tags."""
    match = re.search(r'<perception>(.*?)</perception>', solution_str, re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def extract_answer_section(solution_str: str) -> str:
    """Extract text between <answer>...</answer> tags."""
    match = re.search(r'<answer>(.*?)</answer>', solution_str, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    # fallback: \boxed{}
    match = re.search(r'\\boxed\{([^}]+)\}', solution_str)
    return match.group(1).strip() if match else ""


# ---------------------------------------------------------------------------
# Numerical claim parsing
# ---------------------------------------------------------------------------

def parse_numerical_claims(text: str) -> dict[str, float]:
    """
    Extract numeric value claims from free-form text.

    Handles:
      - "angle 1 = 35", "∠A = 35°", "angle A is 35 degrees"
      - "BC = 8", "side AB = 12.5"
      - bare numbers like "35°", "90°" (stored under key 'unlabeled_<i>')

    Returns dict: label -> float value
    """
    claims = {}

    # Pattern: label = value  (e.g. "angle 1 = 35", "BC = 8", "∠A = 35°")
    labeled = re.findall(
        r'(?:angle\s*)?([∠A-Za-z][A-Za-z0-9]*)\s*[=:is]\s*(\d+\.?\d*)\s*°?',
        text
    )
    for label, val in labeled:
        label = label.strip()
        try:
            claims[label.upper()] = float(val)
        except ValueError:
            pass

    # Pattern: "<value> degrees" or "<value>°"
    degree_vals = re.findall(r'(\d+\.?\d*)\s*(?:degrees?|°)', text)
    unlabeled_idx = 0
    for val in degree_vals:
        try:
            fval = float(val)
            if fval not in claims.values():
                claims[f'UNLABELED_{unlabeled_idx}'] = fval
                unlabeled_idx += 1
        except ValueError:
            pass

    return claims


def parse_given_values_from_problem(problem_text: str) -> dict[str, float]:
    """
    Extract "given" values from GeoQA problem text.

    GeoQA problems always state the given numeric values textually, e.g.:
      "if angle 1 has a measure of 35.0 degrees"
      "if BC = 8"
      "the radius is 5.0, OE = 3.0"

    These serve as perception ground truth (the same values are labeled in the diagram).
    Returns dict: normalized_label -> float value
    """
    given = {}

    # "angle N = X" or "angle N has a measure of X"
    for m in re.finditer(
        r'angle\s+(\w+)\s+(?:=|has\s+a\s+measure\s+of|is|equals?)\s+(\d+\.?\d*)',
        problem_text, re.IGNORECASE
    ):
        label = f'ANGLE_{m.group(1).upper()}'
        try:
            given[label] = float(m.group(2))
        except ValueError:
            pass

    # "X = value" or "X is value" for segment labels like BC, OE, radius
    for m in re.finditer(
        r'\b([A-Z]{1,3}|radius|height|width|length)\s*[=:]\s*(\d+\.?\d*)',
        problem_text
    ):
        label = m.group(1).upper()
        try:
            given[label] = float(m.group(2))
        except ValueError:
            pass

    # "the X is Y" for geometry properties
    for m in re.finditer(
        r'the\s+(\w+)\s+is\s+(\d+\.?\d*)',
        problem_text, re.IGNORECASE
    ):
        label = m.group(1).upper()
        try:
            given[label] = float(m.group(2))
        except ValueError:
            pass

    return given


# ---------------------------------------------------------------------------
# Core verifiers
# ---------------------------------------------------------------------------

def _verify_geometry(perception_text: str, ocr_values: dict) -> float:
    """
    Compare model's perception claims against ground-truth values.

    Score = (# values correctly mentioned) / (# verifiable ground-truth values)
    A value is "correctly mentioned" if the perception text contains a number
    within 5% relative error of the ground-truth value.
    """
    if not ocr_values:
        return 0.5  # no ground truth available — give neutral score

    # Collect all numbers mentioned in perception text
    all_nums = re.findall(r'\d+\.?\d*', perception_text)
    mentioned_vals = set()
    for n in all_nums:
        try:
            mentioned_vals.add(float(n))
        except ValueError:
            pass

    if not mentioned_vals:
        return 0.0  # model wrote nothing numerical

    matched = 0
    valid_items = [(k, v) for k, v in ocr_values.items() if v is not None]
    total = len(valid_items)
    for label, gt_val in valid_items:
        for mv in mentioned_vals:
            rel_err = abs(mv - gt_val) / (abs(gt_val) + 1e-6)
            if rel_err < 0.05:  # within 5%
                matched += 1
                break

    return matched / total if total > 0 else 0.5


def _verify_chart(perception_text: str, chart_values: dict) -> float:
    """
    Compare model's perception claims against chart annotation values.

    Same logic as geometry but chart values are (bar_label, value) pairs.
    """
    return _verify_geometry(perception_text, chart_values)


def _verify_general_fallback(perception_text: str) -> float:
    """
    Fallback: reward based on perception section length and structure.

    When no ground-truth OCR values are available and type is unknown,
    use a proxy: longer, more structured perception → higher reward.
    This is a weak signal but better than nothing.
    """
    if not perception_text:
        return 0.0
    # Reward for mentioning numbers (any quantitative observation)
    nums = re.findall(r'\d+\.?\d*', perception_text)
    if not nums:
        return 0.2  # wrote perception but no numbers
    # Normalize: each unique number mentioned adds reward up to cap
    unique_nums = len(set(nums))
    return min(0.3 + 0.1 * unique_nums, 0.8)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_r_perception(
    solution_str: str,
    ocr_values: Optional[dict],
    perception_type: str = "geometry",
) -> float:
    """
    Compute R_perception from model output.

    Args:
        solution_str:    Full model CoT output
        ocr_values:      Pre-extracted ground-truth values (label -> float)
                         None or empty dict → use fallback
        perception_type: "geometry" | "chart" | "general"

    Returns:
        float in [0, 1]
    """
    perception_text = extract_perception_section(solution_str)

    # If model produced no perception section at all → score 0
    if not perception_text:
        return 0.0

    if perception_type == "geometry":
        return _verify_geometry(perception_text, ocr_values or {})
    elif perception_type == "chart":
        return _verify_chart(perception_text, ocr_values or {})
    else:
        return _verify_general_fallback(perception_text)
