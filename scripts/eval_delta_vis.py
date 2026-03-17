"""
Δ_vis Diagnostic Evaluation for ChartQA

Measures whether a trained checkpoint increases visual dependence:

  Δ_vis = Acc(with_image) − Acc(without_image)

"Without image" is approximated by replacing the chart image with a solid grey
1×1 pixel, so the model receives the same prompt structure but no chart content.

A larger Δ_vis after VHRL training (vs baseline) would demonstrate that the
contrastive visual bonus successfully pushed the model to rely more on the image.

Usage:
  python3 scripts/eval_delta_vis.py \
      --model /data0/Users/jrguo_1/checkpoints/VHRL/VHRL-ChartQA-baseline-7B/global_step180 \
      --data  /data0/Users/jrguo_1/datasets/ChartQA_vhrl/val.parquet \
      --n_samples 8 \
      --max_samples 200 \
      --gpus 0,1

Results are printed to stdout and optionally saved to --output_json.
"""

import argparse
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Optional

import pandas as pd
from PIL import Image
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Blank image (1×1 grey PNG, stable bytes)
# ---------------------------------------------------------------------------

def _blank_image_bytes() -> bytes:
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


BLANK_BYTES = _blank_image_bytes()


# ---------------------------------------------------------------------------
# Answer extraction (same as chartqa_reward.py)
# ---------------------------------------------------------------------------

def _extract_boxed(text: str) -> Optional[str]:
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    return m.group(1).strip() if m else None


def _extract_last_number(text: str) -> Optional[str]:
    matches = re.findall(r"-?\d+(?:\.\d+)?%?", text)
    return matches[-1] if matches else None


def extract_answer(text: str) -> str:
    boxed = _extract_boxed(text)
    if boxed is not None:
        return boxed
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if m:
        return m.group(1).strip()
    num = _extract_last_number(text)
    if num is not None:
        return num
    lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


def _to_float(s: str) -> Optional[float]:
    s = s.strip().rstrip("%").strip().replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def _normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def chartqa_match(pred: str, gt: str) -> float:
    pf = _to_float(pred)
    gf = _to_float(gt)
    if pf is not None and gf is not None:
        return 1.0 if abs(pf - gf) / max(abs(gf), 1.0) <= 0.05 else 0.0
    return 1.0 if _normalize(pred) == _normalize(gt) else 0.0


# ---------------------------------------------------------------------------
# vLLM inference helper
# ---------------------------------------------------------------------------

def run_inference(model_path: str, samples: list[dict], n_samples: int, gpus: str) -> list[list[str]]:
    """
    Run vLLM inference on a list of samples.
    Each sample: {"query": str, "img_bytes": bytes, "gt": str}
    Returns list of lists: for each sample, n_samples response strings.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = gpus

    from vllm import LLM, SamplingParams
    from transformers import AutoProcessor
    from PIL import Image as PILImage

    n_gpus = len(gpus.split(","))

    llm = LLM(
        model=model_path,
        tensor_parallel_size=n_gpus,
        gpu_memory_utilization=0.85,
        max_model_len=5120,
        limit_mm_per_prompt={"image": 1},
        dtype="bfloat16",
    )

    sp = SamplingParams(
        n=n_samples,
        temperature=0.7,
        top_p=0.9,
        max_tokens=512,
    )

    SYSTEM = (
        "You are an expert at reading and analyzing charts and graphs. "
        "When answering questions about charts, carefully examine the visual elements "
        "including bars, lines, labels, axes, and legends. Read exact values carefully. "
        "Think step by step. Provide your final answer in the format: \\boxed{answer}"
    )

    processor = AutoProcessor.from_pretrained(model_path)

    all_responses = []
    batch_size = 8

    for start in tqdm(range(0, len(samples), batch_size), desc="Inference batches"):
        batch = samples[start : start + batch_size]
        prompts = []
        for s in batch:
            # Qwen2.5-VL format: {"type": "image"} in content, image passed via multi_modal_data
            msgs = [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": s["query"]},
                ]},
            ]
            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            img = PILImage.open(io.BytesIO(s["img_bytes"])).convert("RGB")
            prompts.append({"prompt": text, "multi_modal_data": {"image": img}})

        outputs = llm.generate(prompts, sp)
        for out in outputs:
            responses = [o.text for o in out.outputs]
            all_responses.append(responses)

    return all_responses


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_split(responses: list[list[str]], gts: list[str]) -> dict:
    """Compute pass@1 (mean), pass@k (best) metrics."""
    n = len(responses)
    scores_at1 = []
    scores_best = []
    for i in range(n):
        gt = gts[i]
        rollout_scores = [chartqa_match(extract_answer(r), gt) for r in responses[i]]
        scores_at1.append(rollout_scores[0])
        scores_best.append(max(rollout_scores))
    return {
        "acc@1": sum(scores_at1) / n,
        "acc_best@N": sum(scores_best) / n,
        "n_samples": n,
        "n_rollouts": len(responses[0]) if responses else 0,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Δ_vis evaluation for ChartQA")
    parser.add_argument("--model", required=True, help="Path to checkpoint or HF model dir")
    parser.add_argument("--data", required=True, help="Val parquet file")
    parser.add_argument("--n_samples", type=int, default=8, help="Rollouts per question")
    parser.add_argument("--max_samples", type=int, default=200, help="Max questions to eval")
    parser.add_argument("--gpus", default="0,1", help="CUDA_VISIBLE_DEVICES for vLLM")
    parser.add_argument("--output_json", default=None, help="Save results to JSON")
    args = parser.parse_args()

    print(f"Loading val data from {args.data}")
    df = pd.read_parquet(args.data)
    if args.max_samples and len(df) > args.max_samples:
        df = df.head(args.max_samples)
    print(f"Evaluating on {len(df)} samples")

    # Build sample lists
    samples_with = []
    samples_without = []
    gts = []

    for _, row in df.iterrows():
        gt = row["reward_model"]["ground_truth"]
        query = row["extra_info"]["question"]
        img_bytes = row["images"][0]["bytes"]

        gts.append(gt)
        samples_with.append({"query": query, "img_bytes": img_bytes, "gt": gt})
        samples_without.append({"query": query, "img_bytes": BLANK_BYTES, "gt": gt})

    print("\n=== WITH IMAGE ===")
    responses_with = run_inference(args.model, samples_with, args.n_samples, args.gpus)
    metrics_with = evaluate_split(responses_with, gts)
    print(json.dumps(metrics_with, indent=2))

    print("\n=== WITHOUT IMAGE (blank) ===")
    responses_without = run_inference(args.model, samples_without, args.n_samples, args.gpus)
    metrics_without = evaluate_split(responses_without, gts)
    print(json.dumps(metrics_without, indent=2))

    delta_vis = metrics_with["acc@1"] - metrics_without["acc@1"]
    print(f"\nΔ_vis (acc@1) = {delta_vis:.4f}")
    print(f"  with_image:    {metrics_with['acc@1']:.4f}")
    print(f"  without_image: {metrics_without['acc@1']:.4f}")

    result = {
        "model": args.model,
        "n_eval_samples": len(df),
        "n_rollouts": args.n_samples,
        "with_image": metrics_with,
        "without_image": metrics_without,
        "delta_vis_at1": delta_vis,
    }

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nSaved to {args.output_json}")

    return result


if __name__ == "__main__":
    main()
