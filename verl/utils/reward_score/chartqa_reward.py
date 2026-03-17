"""
ChartQA Reward — Baseline (Phase 1)

Scoring follows the official ChartQA relaxed accuracy metric:
  - Numeric answers: correct if |pred - gt| / max(|gt|, 1) <= 0.05  (5% tolerance)
  - Text answers (Yes/No, labels): exact string match after normalization

Answer extraction: \boxed{...} first, then last numeric/text value in response.

Interface: compute_score(data_source, solution_str, ground_truth, extra_info)
  Conforms to verl's default_compute_score dispatch interface.

Returns:
  dict with keys:
    "score":        float in {0.0, 1.0}
    "match_type":   "numeric_relaxed" | "exact_string" | "no_match"
    "pred":         extracted prediction (for logging)
"""

import re
from typing import Optional, Tuple


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def _extract_boxed(text: str) -> Optional[str]:
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m.group(1).strip()
    return None


def _extract_last_number(text: str) -> Optional[str]:
    """Find the last standalone number (int or float, optionally with % sign) in text."""
    # Match numbers like 14, 0.57, -3.2, 11%
    matches = re.findall(r"-?\d+(?:\.\d+)?%?", text)
    if matches:
        return matches[-1]
    return None


def extract_answer(solution_str: str) -> str:
    """Extract the model's answer from the response string."""
    # 1. \boxed{...} is the preferred format
    boxed = _extract_boxed(solution_str)
    if boxed is not None:
        return boxed

    # 2. <answer>...</answer> tags
    m = re.search(r"<answer>(.*?)</answer>", solution_str, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()

    # 3. Fallback: last number in response
    last_num = _extract_last_number(solution_str)
    if last_num is not None:
        return last_num

    # 4. Return last non-empty line
    lines = [l.strip() for l in solution_str.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


# ---------------------------------------------------------------------------
# Normalization and matching
# ---------------------------------------------------------------------------

def _to_float(s: str) -> Optional[float]:
    """Try to parse a string as float, handling % suffix."""
    s = s.strip().rstrip("%").strip()
    # Remove commas (e.g. "1,234")
    s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _normalize_text(s: str) -> str:
    """Lowercase, strip whitespace and punctuation for text matching."""
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def compute_match(pred: str, ground_truth: str) -> Tuple[float, str]:
    """
    Returns (score, match_type) following ChartQA relaxed accuracy.

    Numeric path:  5% relative tolerance.
    Text path:     normalized exact match.
    """
    pred_f = _to_float(pred)
    gt_f = _to_float(ground_truth)

    # Both numeric → relaxed accuracy
    if pred_f is not None and gt_f is not None:
        denom = max(abs(gt_f), 1.0)
        if abs(pred_f - gt_f) / denom <= 0.05:
            return 1.0, "numeric_relaxed"
        else:
            return 0.0, "no_match"

    # Text match (handles Yes/No, category labels, etc.)
    if _normalize_text(pred) == _normalize_text(ground_truth):
        return 1.0, "exact_string"

    # Mixed: pred is text but GT is numeric or vice-versa → no match
    return 0.0, "no_match"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict] = None,
) -> dict:
    """
    Compute ChartQA reward score.

    Args:
        data_source:   "chartqa" (or any variant)
        solution_str:  Full model response text
        ground_truth:  Expected answer string (from reward_model.ground_truth)
        extra_info:    Dict with optional keys (not used in baseline phase)

    Returns:
        dict with "score", "match_type", "pred"
    """
    pred = extract_answer(solution_str)
    score, match_type = compute_match(pred, ground_truth)

    return {
        "score": score,
        "match_type": match_type,
        "pred": pred,
    }
