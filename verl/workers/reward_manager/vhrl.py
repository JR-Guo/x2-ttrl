"""
VHRL Reward Manager — Visual Hindsight Rollout Learning

Extends R_outcome with a within-batch contrastive visual bonus:

  For each image I_k in the batch (N rollouts available):
    success_set = rollouts with R_outcome = 1
    fail_set    = rollouts with R_outcome = 0

  Extract numeric visual evidence E = {numbers mentioned in response}
  Contrastive weight: w(e) = log[(P(e|success) + ε) / (P(e|failure) + ε)]
    where P(e|success) = fraction of success rollouts mentioning e

  Visual bonus for rollout j:
    bonus_j = mean_{e ∈ E_j} w(e)   (0 if no evidence or no contrast)

  Final reward = R_outcome + alpha * clip(bonus, -1, 1)

If an image group has no successes or no failures, bonus = 0 (fall back to R_outcome).
Requires at least min_contrast_n rollouts in each polarity to enable contrastive scoring.

config:
  reward_model.reward_manager=vhrl
  reward_model.reward_kwargs.vhrl_alpha=0.1
  reward_model.reward_kwargs.min_contrast_n=1
"""

import math
import re
from collections import defaultdict
from typing import Optional

import torch

from verl import DataProto
from verl.utils.reward_score import default_compute_score
from verl.workers.reward_manager import register


# ---------------------------------------------------------------------------
# Visual evidence extraction
# ---------------------------------------------------------------------------

def _extract_numbers(text: str) -> list[str]:
    """Extract all standalone numbers from a response (chart values the model reads).

    Includes integers, floats, percentages.  Deduplicates for evidence counting.
    """
    matches = re.findall(r"-?\d+(?:\.\d+)?%?", text)
    # Deduplicate but keep as list so each occurrence counts once per rollout
    return list(dict.fromkeys(matches))


# ---------------------------------------------------------------------------
# Contrastive bonus computation
# ---------------------------------------------------------------------------

def _compute_group_bonus(
    responses: list[str],
    outcome_scores: list[float],
    eps: float = 1e-3,
    min_contrast_n: int = 1,
) -> list[float]:
    """Compute within-group contrastive visual bonus for each rollout.

    Args:
        responses: decoded response strings, one per rollout
        outcome_scores: R_outcome for each rollout (0.0 or 1.0)
        eps: Laplace smoothing constant
        min_contrast_n: minimum number of rollouts in each polarity to enable bonus

    Returns:
        bonus: list of float, one per rollout (0.0 if contrast unavailable)
    """
    n = len(responses)
    successes = [i for i, s in enumerate(outcome_scores) if s > 0.5]
    failures  = [i for i, s in enumerate(outcome_scores) if s <= 0.5]

    if len(successes) < min_contrast_n or len(failures) < min_contrast_n:
        return [0.0] * n

    n_suc = len(successes)
    n_fail = len(failures)

    # Evidence sets per rollout
    evidence = [set(_extract_numbers(r)) for r in responses]

    # Count how many rollouts in each polarity mention each evidence element
    suc_count: dict[str, int] = defaultdict(int)
    fail_count: dict[str, int] = defaultdict(int)

    for i in successes:
        for e in evidence[i]:
            suc_count[e] += 1
    for i in failures:
        for e in evidence[i]:
            fail_count[e] += 1

    # Contrastive weight for each element
    all_elements = set(suc_count.keys()) | set(fail_count.keys())
    weight: dict[str, float] = {}
    for e in all_elements:
        p_suc  = (suc_count[e]  + eps) / (n_suc  + eps)
        p_fail = (fail_count[e] + eps) / (n_fail + eps)
        weight[e] = math.log(p_suc / p_fail)

    # Bonus for each rollout: mean weight of its evidence elements
    bonuses = []
    for i in range(n):
        ev = evidence[i]
        if not ev:
            bonuses.append(0.0)
        else:
            relevant = [weight[e] for e in ev if e in weight]
            bonuses.append(sum(relevant) / len(relevant) if relevant else 0.0)

    return bonuses


# ---------------------------------------------------------------------------
# Reward Manager
# ---------------------------------------------------------------------------

@register("vhrl")
class VHRLRewardManager:
    """VHRL reward manager: R_outcome + alpha * contrastive_visual_bonus."""

    def __init__(
        self,
        tokenizer,
        num_examine: int,
        compute_score=None,
        reward_fn_key: str = "data_source",
        vhrl_alpha: float = 0.1,
        min_contrast_n: int = 1,
    ) -> None:
        self.tokenizer = tokenizer
        self.num_examine = num_examine
        self.compute_score = compute_score or default_compute_score
        self.reward_fn_key = reward_fn_key
        self.vhrl_alpha = vhrl_alpha
        self.min_contrast_n = min_contrast_n

    def __call__(self, data: DataProto, return_dict: bool = False):
        if "rm_scores" in data.batch.keys():
            if return_dict:
                return {"reward_tensor": data.batch["rm_scores"]}
            return data.batch["rm_scores"]

        n_samples = len(data)
        reward_tensor = torch.zeros_like(data.batch["responses"], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        already_print = {}

        # ---- Pass 1: decode + R_outcome for all samples ----
        response_lengths: list[int] = []
        response_strs:    list[str] = []
        outcome_scores:   list[float] = []
        image_ids:        list[Optional[str]] = []

        for i in range(n_samples):
            item = data[i]

            prompt_ids    = item.batch["prompts"]
            prompt_length = prompt_ids.shape[-1]
            valid_prompt_length  = item.batch["attention_mask"][:prompt_length].sum()

            response_ids = item.batch["responses"]
            valid_response_length = item.batch["attention_mask"][prompt_length:].sum()
            valid_response_ids = response_ids[:valid_response_length]

            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)
            response_strs.append(response_str)
            response_lengths.append(int(valid_response_length))

            ground_truth = item.non_tensor_batch["reward_model"]["ground_truth"]
            data_source  = item.non_tensor_batch[self.reward_fn_key]
            extra_info   = item.non_tensor_batch.get("extra_info", {}) or {}
            extra_info["num_turns"] = item.non_tensor_batch.get("__num_turns__", None)

            score = self.compute_score(
                data_source=data_source,
                solution_str=response_str,
                ground_truth=ground_truth,
                extra_info=extra_info,
            )

            if isinstance(score, dict):
                outcome = float(score["score"])
                for key, value in score.items():
                    reward_extra_info[key].append(value)
            else:
                outcome = float(score)

            outcome_scores.append(outcome)
            image_ids.append((extra_info or {}).get("image_id", None))

            # Console logging
            if data_source not in already_print:
                already_print[data_source] = 0
            if already_print[data_source] < self.num_examine:
                already_print[data_source] += 1
                prompt_str = self.tokenizer.decode(
                    prompt_ids[-valid_prompt_length:], skip_special_tokens=True
                )
                print("[prompt]", prompt_str)
                print("[response]", response_str)
                print("[ground_truth]", ground_truth)
                if isinstance(score, dict):
                    for key, value in score.items():
                        print(f"[{key}]", value)
                else:
                    print("[score]", score)

        # ---- Pass 2: group by image_id and compute contrastive bonuses ----
        # Group sample indices by image_id
        groups: dict[str, list[int]] = defaultdict(list)
        no_image_id_indices: list[int] = []

        for i, img_id in enumerate(image_ids):
            if img_id is not None:
                groups[img_id].append(i)
            else:
                no_image_id_indices.append(i)

        # Compute per-sample visual bonus
        visual_bonus = [0.0] * n_samples
        for img_id, indices in groups.items():
            group_responses = [response_strs[i] for i in indices]
            group_outcomes  = [outcome_scores[i] for i in indices]
            bonuses = _compute_group_bonus(
                group_responses, group_outcomes, min_contrast_n=self.min_contrast_n
            )
            for idx, b in zip(indices, bonuses):
                visual_bonus[idx] = b

        # ---- Assemble final rewards ----
        clip_val = 1.0
        for i in range(n_samples):
            vb = max(-clip_val, min(clip_val, visual_bonus[i]))
            final_reward = outcome_scores[i] + self.vhrl_alpha * vb
            vlen = response_lengths[i]
            reward_tensor[i, vlen - 1] = final_reward

        reward_extra_info["visual_bonus"] = visual_bonus
        reward_extra_info["outcome_score"] = outcome_scores

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": reward_extra_info,
            }
        return reward_tensor
