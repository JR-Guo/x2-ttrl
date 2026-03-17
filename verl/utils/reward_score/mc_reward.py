"""
Multiple-choice reward for ScienceQA, AI2D, MathVista, MMMU.

Reward = 1.0 if predicted letter matches ground truth (A/B/C/D), else 0.0.

Answer extraction:
  1. \boxed{A}  or  \boxed{answer}
  2. <answer>A</answer>
  3. Last occurrence of a standalone letter A/B/C/D/E/F in the response
"""

import re
from typing import Optional

CHOICE_LETTERS = set("ABCDEF")


def _extract_boxed(text: str) -> Optional[str]:
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    if m:
        return m.group(1).strip()
    return None


def _extract_answer_tag(text: str) -> Optional[str]:
    m = re.search(r"<answer>\s*([^<]+?)\s*</answer>", text, re.IGNORECASE | re.DOTALL)
    if m:
        return m.group(1).strip()
    return None


def _extract_last_letter(text: str) -> Optional[str]:
    # Find all standalone A/B/C/D/E/F (surrounded by non-word chars or at boundaries)
    matches = re.findall(r"(?<![A-Za-z])([A-F])(?![A-Za-z])", text.upper())
    return matches[-1] if matches else None


def extract_choice(text: str) -> str:
    """Extract the predicted choice letter from model response."""
    # 1. Try \boxed{X}
    boxed = _extract_boxed(text)
    if boxed:
        letter = boxed.strip().upper()
        if letter in CHOICE_LETTERS:
            return letter
        # boxed might contain the full answer text; try first char
        if letter and letter[0] in CHOICE_LETTERS:
            return letter[0]

    # 2. Try <answer>X</answer>
    tagged = _extract_answer_tag(text)
    if tagged:
        letter = tagged.strip().upper()
        if letter in CHOICE_LETTERS:
            return letter
        if letter and letter[0] in CHOICE_LETTERS:
            return letter[0]

    # 3. Last standalone letter in response
    last = _extract_last_letter(text)
    if last:
        return last

    return ""


def compute_score(data_source: str, solution_str: str, ground_truth: str, extra_info: dict = None) -> float:
    """Return 1.0 if predicted answer matches ground truth letter, else 0.0."""
    predicted = extract_choice(solution_str)
    gt = str(ground_truth).strip().upper()
    if not predicted or gt not in CHOICE_LETTERS:
        return 0.0
    return 1.0 if predicted == gt else 0.0
