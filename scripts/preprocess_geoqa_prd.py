"""
Preprocess GeoQA dataset for PRD-Reward training.

Converts the raw HuggingFace GeoQA parquet (image, problem, solution)
into the verl training format with ocr_values extracted from problem text.

Input:  /data0/Users/jrguo_1/datasets/GeoQA_train/data/train-00000-of-00001.parquet
Output: /data0/Users/jrguo_1/datasets/GeoQA_prd/train.parquet
        /data0/Users/jrguo_1/datasets/GeoQA_prd/test.parquet

Usage:
    python3 scripts/preprocess_geoqa_prd.py
"""

import io
import os
import re
import sys

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from verl.utils.reward_score.perception_verifier import parse_given_values_from_problem


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

TRAIN_PARQUET = "/data0/Users/jrguo_1/datasets/GeoQA_train/data/train-00000-of-00001.parquet"
TEST_PARQUET = "/data0/Users/jrguo_1/datasets/GeoQA_test/data/test-00000-of-00001.parquet"
OUT_DIR = "/data0/Users/jrguo_1/datasets/GeoQA_prd"

DATA_SOURCE = "geoqa_prd"

SYSTEM_PROMPT = (
    "You are solving a visual geometry problem. Follow these steps:\n\n"
    "**Step 1 — Observe**: Describe ALL numerical values, angle measures, "
    "side lengths, and labels visible in the diagram. Be precise and list "
    "every value you can read. Enclose this in <perception> tags.\n\n"
    "**Step 2 — Reason**: Use ONLY the values from Step 1 to solve the "
    "problem step by step. Show your work. Enclose this in <reasoning> tags.\n\n"
    "**Step 3 — Answer**: Provide the final answer in <answer> tags.\n\n"
    "Format:\n"
    "<perception>\n[All visible values, labels, and measurements]\n</perception>\n"
    "<reasoning>\n[Step-by-step solution]\n</reasoning>\n"
    "<answer>[Final numerical answer]</answer>"
)


# ---------------------------------------------------------------------------
# Answer extraction
# ---------------------------------------------------------------------------

def extract_answer_from_solution(solution_str: str) -> str:
    """Extract answer from <answer>...</answer> or raw number."""
    m = re.search(r'<answer>(.*?)</answer>', solution_str, re.DOTALL | re.IGNORECASE)
    if m:
        ans = m.group(1).strip()
    else:
        ans = solution_str.strip()

    # Normalize: strip units, keep number
    ans = re.sub(r'[°º]', '', ans).strip()
    ans = re.sub(r'\s*(degrees?|cm|mm|m)\s*$', '', ans).strip()
    return ans


# ---------------------------------------------------------------------------
# Image conversion
# ---------------------------------------------------------------------------

def image_bytes_to_base64_png(img_bytes: bytes) -> bytes:
    """Re-encode image bytes as PNG (normalize format)."""
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Train set processing
# ---------------------------------------------------------------------------

def process_train(df: pd.DataFrame) -> list[dict]:
    rows = []
    for idx, row in df.iterrows():
        problem = row["problem"]
        solution = str(row["solution"])
        img_bytes = row["image"]["bytes"]

        # Extract given values from problem text → perception ground truth
        ocr_values = parse_given_values_from_problem(problem)

        # Extract ground truth answer
        ground_truth = extract_answer_from_solution(solution)

        # Convert image to PNG bytes numpy array (verl format)
        png_bytes = image_bytes_to_base64_png(img_bytes)
        images = np.array([png_bytes], dtype=object)

        prompt = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": f"<image>\n{problem}",
            },
        ]

        data = {
            "data_source": DATA_SOURCE,
            "prompt": prompt,
            "images": images,
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": ground_truth,
            },
            "extra_info": {
                "split": "train",
                "index": int(idx),
                "question": problem,
                "answer": ground_truth,
                "ocr_values": ocr_values,
                "perception_type": "geometry",
                "reward_func": "prd",
            },
        }
        rows.append(data)

    return rows


# ---------------------------------------------------------------------------
# Test set processing (already in verl format, just add PRD fields)
# ---------------------------------------------------------------------------

def process_test(df: pd.DataFrame) -> list[dict]:
    rows = []
    for idx, row in df.iterrows():
        extra = dict(row["extra_info"]) if row["extra_info"] else {}
        problem = extra.get("question", "")

        ocr_values = parse_given_values_from_problem(problem)

        extra["ocr_values"] = ocr_values
        extra["perception_type"] = "geometry"
        extra["reward_func"] = "prd"

        prompt = list(row["prompt"])
        # Insert system prompt as first message if not present
        if prompt and prompt[0].get("role") != "system":
            prompt = [{"role": "system", "content": SYSTEM_PROMPT}] + prompt

        # Rewrite user content to use structured format instruction
        for msg in prompt:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if "<perception>" not in content and "Step 1" not in content:
                    msg["content"] = content  # keep as-is; system prompt handles format

        data = {
            "data_source": DATA_SOURCE,
            "prompt": prompt,
            "images": row["images"],
            "ability": "math",
            "reward_model": {
                "style": "rule",
                "ground_truth": row["reward_model"]["ground_truth"],
            },
            "extra_info": extra,
        }
        rows.append(data)

    return rows


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    print("Loading train parquet...")
    train_df = pd.read_parquet(TRAIN_PARQUET)
    print(f"  {len(train_df)} rows")

    print("Processing train split...")
    train_rows = process_train(train_df)
    train_out = pd.DataFrame(train_rows)
    out_path = os.path.join(OUT_DIR, "train.parquet")
    train_out.to_parquet(out_path, index=False)
    print(f"  Saved {len(train_out)} rows → {out_path}")

    # Show ocr_values stats
    n_with_ocr = sum(1 for r in train_rows if r["extra_info"]["ocr_values"])
    print(f"  Rows with ocr_values: {n_with_ocr}/{len(train_rows)} ({100*n_with_ocr/len(train_rows):.1f}%)")

    print("Loading test parquet...")
    test_df = pd.read_parquet(TEST_PARQUET)
    print(f"  {len(test_df)} rows")

    print("Processing test split...")
    test_rows = process_test(test_df)
    test_out = pd.DataFrame(test_rows)
    out_path = os.path.join(OUT_DIR, "test.parquet")
    test_out.to_parquet(out_path, index=False)
    print(f"  Saved {len(test_out)} rows → {out_path}")

    print("\nDone. Sample row:")
    row = train_rows[0]
    print(f"  problem:     {train_df.iloc[0]['problem'][:80]}...")
    print(f"  ground_truth:{row['reward_model']['ground_truth']}")
    print(f"  ocr_values:  {row['extra_info']['ocr_values']}")
