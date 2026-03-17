"""
PRD-Reward: Perception-Reasoning Decoupled Reward for Visual RL.

R_PRD(y, I, y*) = R_perception(y_p, I) + λ · 𝟙[R_perception > τ] · R_reasoning(y_a, y*)

The conditional gate 𝟙[R_perception > τ] prevents reward hacking:
if the model hallucinated visual content, reasoning reward is zeroed out
regardless of whether the final answer happens to be correct.

Interface: compute_score(data_source, solution_str, ground_truth, extra_info)
  - Conforms to verl's default_compute_score dispatch interface
  - extra_info must contain:
      "ocr_values":       dict[str, float]  (pre-extracted perception GT)
      "perception_type":  "geometry" | "chart" | "general"
      "tau":              float (optional, default 0.5)
      "lambda_r":         float (optional, default 1.0)
      "current_step":     int   (optional, for curriculum τ scheduling)
      "total_steps":      int   (optional, for curriculum τ scheduling)
"""

import re
from typing import Optional

from verl.utils.reward_score.perception_verifier import compute_r_perception


# ---------------------------------------------------------------------------
# Outcome reward (answer correctness)
# ---------------------------------------------------------------------------

def _extract_answer(solution_str: str) -> str:
    """Extract final answer from <answer> tags or \\boxed{}."""
    m = re.search(r'<answer>(.*?)</answer>', solution_str, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    m = re.search(r'\\boxed\{([^}]+)\}', solution_str)
    if m:
        return m.group(1).strip()
    return solution_str.strip()


def _normalize_answer(s: str) -> str:
    """Normalize answer string for comparison."""
    s = s.strip().lower()
    # Remove degree symbol and units
    s = re.sub(r'[°º]', '', s)
    s = re.sub(r'\s*(degrees?|cm|mm|m)\s*', '', s)
    # Remove trailing zeros after decimal
    try:
        return str(float(s))
    except ValueError:
        return s


def compute_outcome_reward(solution_str: str, ground_truth: str) -> float:
    """
    Binary reward: 1 if answer matches ground truth, 0 otherwise.

    Uses mathruler for math expression equivalence checking when available,
    falls back to normalized string match.
    """
    pred = _extract_answer(solution_str)

    # Try mathruler first (handles "145°" == "145", expression equivalence, etc.)
    try:
        from mathruler.grader import grade_answer
        if grade_answer(pred, ground_truth):
            return 1.0
    except Exception:
        pass

    # Fallback: normalized string comparison
    if _normalize_answer(pred) == _normalize_answer(ground_truth):
        return 1.0

    return 0.0


# ---------------------------------------------------------------------------
# τ curriculum scheduling
# ---------------------------------------------------------------------------

def get_tau(
    tau_base: float,
    current_step: Optional[int],
    total_steps: Optional[int],
    warmup_fraction: float = 0.2,
) -> float:
    """
    Curriculum schedule for τ:
      - First warmup_fraction of training: τ = 0 (always allow reasoning reward)
      - Then linearly increase to tau_base

    This prevents early training collapse when perception is poor.
    """
    if current_step is None or total_steps is None or total_steps <= 0:
        return tau_base

    warmup_steps = int(total_steps * warmup_fraction)
    if current_step < warmup_steps:
        return 0.0
    else:
        progress = (current_step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return tau_base * min(progress, 1.0)


# ---------------------------------------------------------------------------
# Main reward function
# ---------------------------------------------------------------------------

def compute_score(
    data_source: str,
    solution_str: str,
    ground_truth: str,
    extra_info: Optional[dict] = None,
) -> dict:
    """
    Compute PRD-Reward score.

    Returns dict with:
      "score":        total reward (used by verl for policy update)
      "r_perception": R_perception component
      "r_reasoning":  R_reasoning component (before gate)
      "gate":         gate value (0 or 1)
      "tau_used":     actual τ value used
    """
    extra_info = extra_info or {}

    # --- Hyperparameters ---
    tau_base = float(extra_info.get("tau", 0.5))
    lambda_r = float(extra_info.get("lambda_r", 1.0))
    current_step = extra_info.get("current_step", None)
    total_steps = extra_info.get("total_steps", None)
    perception_type = extra_info.get("perception_type", "geometry")
    ocr_values = extra_info.get("ocr_values", {})

    # --- τ with curriculum ---
    tau = get_tau(tau_base, current_step, total_steps)

    # --- R_perception (label-free, image-grounded) ---
    r_perception = compute_r_perception(solution_str, ocr_values, perception_type)

    # --- R_reasoning (answer correctness) ---
    r_reasoning = compute_outcome_reward(solution_str, ground_truth)

    # --- Conditional gate ---
    gate = 1.0 if r_perception > tau else 0.0

    # --- PRD total ---
    score = r_perception + lambda_r * gate * r_reasoning

    return {
        "score": score,
        "r_perception": r_perception,
        "r_reasoning": r_reasoning,
        "gate": gate,
        "tau_used": tau,
    }
