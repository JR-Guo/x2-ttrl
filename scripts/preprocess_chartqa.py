"""
Preprocess ChartQA dataset into verl-compatible parquet format.

Input:  HuggingFace-style parquet files from /data0/Users/jrguo_1/datasets/ChartQA/data/
Output: train.parquet / val.parquet / test.parquet in /data0/Users/jrguo_1/datasets/ChartQA_vhrl/

Column schema (matches verl rl_dataset expectations):
  data_source:       str   — "chartqa"
  prompt:            list  — [{"role": "system", "content": ...},
                               {"role": "user",   "content": "<image> {query}"}]
  images:            list  — [{"bytes": <PNG bytes>, "path": None}]
  reward_model:      dict  — {"ground_truth": str, "style": "rule"}
  extra_info:        dict  — {"answer": str, "image_id": str,
                               "human_or_machine": int, "chart_ocr": [],
                               "question": str}

image_id is embedded in extra_info for VHRL per-image history tracking.

Usage:
  python3 scripts/preprocess_chartqa.py --split test   # TTRL training data
  python3 scripts/preprocess_chartqa.py --split train
  python3 scripts/preprocess_chartqa.py --split val
  python3 scripts/preprocess_chartqa.py --split all
"""

import argparse
import hashlib
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from tqdm import tqdm

RAW_DIR = Path("/data0/Users/jrguo_1/datasets/ChartQA/data")
OUT_DIR = Path("/data0/Users/jrguo_1/datasets/ChartQA_vhrl")

SYSTEM_PROMPT = (
    "You are an expert at reading and analyzing charts and graphs. "
    "When answering questions about charts, carefully examine the visual elements "
    "including bars, lines, labels, axes, and legends. Read exact values carefully. "
    "Think step by step. Provide your final answer in the format: \\boxed{answer}"
)


def process_split(split: str) -> pd.DataFrame:
    if split == "test":
        files = ["test-00000-of-00001-e2cd0b7a0f9eb20d.parquet"]
    elif split == "val":
        files = ["val-00000-of-00001-0f11003c77497969.parquet"]
    elif split == "train":
        files = [
            "train-00000-of-00003-49492f364babfa44.parquet",
            "train-00001-of-00003-7302bae5e425bbc7.parquet",
            "train-00002-of-00003-194c9400785577a2.parquet",
        ]
    else:
        raise ValueError(f"Unknown split: {split}")

    dfs = [pd.read_parquet(RAW_DIR / f) for f in files]
    raw = pd.concat(dfs, ignore_index=True)
    print(f"[{split}] Loaded {len(raw)} rows from {len(files)} file(s)")

    rows = []
    for _, r in tqdm(raw.iterrows(), total=len(raw), desc=f"Processing {split}"):
        img_bytes: bytes = r["image"]["bytes"]

        # image_id: MD5 hash of image bytes (12 chars) — stable, image-unique
        image_id = hashlib.md5(img_bytes).hexdigest()[:12]

        # Ground truth: label is numpy array of strings, take first element
        label = r["label"]
        if hasattr(label, "__iter__") and not isinstance(label, str):
            gt = str(label[0]).strip()
        else:
            gt = str(label).strip()

        query: str = str(r["query"]).strip()

        # Prompt in verl message format; <image> placeholder is parsed by rl_dataset.py
        prompt = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"<image>\n{query}",
            },
        ]

        # Image in verl format: dict with bytes and path keys
        images = [{"bytes": img_bytes, "path": None}]

        rows.append(
            {
                "data_source": "chartqa",
                "prompt": prompt,
                "images": images,
                "reward_model": {"ground_truth": gt, "style": "rule"},
                "extra_info": {
                    "answer": gt,
                    "image_id": image_id,
                    "human_or_machine": int(r["human_or_machine"]),
                    "chart_ocr": [],   # populated later by chart OCR step
                    "question": query,
                },
            }
        )

    df = pd.DataFrame(rows)
    print(
        f"[{split}] {len(df)} rows, "
        f"{df['extra_info'].apply(lambda x: x['image_id']).nunique()} unique images, "
        f"human={(df['extra_info'].apply(lambda x: x['human_or_machine']) == 0).sum()}, "
        f"augmented={(df['extra_info'].apply(lambda x: x['human_or_machine']) == 1).sum()}"
    )
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="all", choices=["test", "val", "train", "all"])
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = ["test", "val", "train"] if args.split == "all" else [args.split]
    for split in splits:
        df = process_split(split)
        out_path = OUT_DIR / f"{split}.parquet"
        df.to_parquet(out_path, index=False)
        print(f"[{split}] Saved → {out_path}  ({out_path.stat().st_size / 1e6:.1f} MB)\n")


if __name__ == "__main__":
    main()
