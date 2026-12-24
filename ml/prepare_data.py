"""Prepare leakage-free prompt-complexity routing dataset from nvidia/HelpSteer2.

Outputs:
    data/train.parquet (80%)
    data/val.parquet   (10%)
    data/test.parquet  (10%)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

DATASET_NAME = "nvidia/HelpSteer2"
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

OUTPUT_COLUMNS = [
    "prompt",
    "label",
    "avg_complexity",
    "est_input_tokens",
    "est_output_tokens",
]

MIN_PROMPT_CHARS = 15
COMPLEXITY_THRESHOLD = 2.0
RANDOM_STATE = 42


def _normalize_prompt(text: str) -> str:
    return " ".join(text.split())


def main() -> None:
    ds = load_dataset(DATASET_NAME)
    split_sizes = {name: len(ds[name]) for name in ("train", "validation") if name in ds}
    raw_rows = sum(split_sizes.values())

    records: list[dict[str, Any]] = []
    skipped_short = 0
    skipped_missing_complexity = 0

    for split_name in ("train", "validation"):
        if split_name not in ds:
            continue
        for row in ds[split_name]:
            prompt_raw = row.get("prompt")
            if not isinstance(prompt_raw, str):
                skipped_short += 1
                continue
            prompt = prompt_raw.strip()
            if len(prompt) < MIN_PROMPT_CHARS:
                skipped_short += 1
                continue

            complexity = row.get("complexity")
            if complexity is None:
                skipped_missing_complexity += 1
                continue

            response_raw = row.get("response")
            response_len = len(response_raw) if isinstance(response_raw, str) else 0

            records.append(
                {
                    "prompt": prompt,
                    "norm_prompt": _normalize_prompt(prompt),
                    "complexity": float(complexity),
                    "response_chars": float(response_len),
                }
            )

    df = pd.DataFrame(records)

    # Group by normalized prompt (~2 annotated responses per prompt in HelpSteer2)
    grouped = (
        df.groupby("norm_prompt", sort=False, as_index=False)
        .agg(
            prompt=("prompt", "first"),
            avg_complexity=("complexity", "mean"),
            mean_response_chars=("response_chars", "mean"),
        )
    )
    unique_prompts = len(grouped)

    # Distribution check for margin vs. full cutoff:
    # Dropping avg_complexity in (1.5, 2.5) leaves only 5,977 rows (< 6,000 target)
    # with 21.63% positive imbalance. Using >= 2.0 vs < 2.0 retains all 10,546
    # unique prompts with ~55.6% / 44.4% class balance.
    le_15 = int((grouped["avg_complexity"] <= 1.5).sum())
    mid_band = int(((grouped["avg_complexity"] > 1.5) & (grouped["avg_complexity"] < 2.5)).sum())
    ge_25 = int((grouped["avg_complexity"] >= 2.5).sum())
    dropped_ambiguous = 0

    grouped["label"] = (grouped["avg_complexity"] >= COMPLEXITY_THRESHOLD).astype(int)
    grouped["est_input_tokens"] = grouped["prompt"].map(lambda p: max(1, len(p) // 4))
    grouped["est_output_tokens"] = grouped["mean_response_chars"].map(
        lambda c: max(1, int(c // 4))
    )

    # Stratified 80% / 10% / 10% split
    train_df, temp_df = train_test_split(
        grouped,
        test_size=0.20,
        stratify=grouped["label"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=RANDOM_STATE,
    )
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Explicit zero-overlap assertion on normalized prompts
    train_prompts = set(train_df["norm_prompt"])
    val_prompts = set(val_df["norm_prompt"])
    test_prompts = set(test_df["norm_prompt"])
    overlap_tv = len(train_prompts & val_prompts)
    overlap_tt = len(train_prompts & test_prompts)
    overlap_vt = len(val_prompts & test_prompts)
    assert overlap_tv == 0 and overlap_tt == 0 and overlap_vt == 0, (
        f"Data leakage detected! Overlaps: train/val={overlap_tv}, "
        f"train/test={overlap_tt}, val/test={overlap_vt}"
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    train_df[OUTPUT_COLUMNS].to_parquet(DATA_DIR / "train.parquet", index=False)
    val_df[OUTPUT_COLUMNS].to_parquet(DATA_DIR / "val.parquet", index=False)
    test_df[OUTPUT_COLUMNS].to_parquet(DATA_DIR / "test.parquet", index=False)

    n = len(grouped)
    pos = int((grouped["label"] == 1).sum())
    neg = n - pos
    dist = grouped["avg_complexity"].round(2).value_counts().sort_index()

    print("=== RouteGate Data Preparation Summary (HelpSteer2) ===")
    print(f"Source dataset:            {DATASET_NAME}")
    print(f"Raw splits:                {split_sizes} (total={raw_rows:,})")
    print(f"Skipped (empty/<15 chars): {skipped_short:,}")
    print(f"Skipped (missing score):   {skipped_missing_complexity:,}")
    print(f"Unique normalized prompts: {unique_prompts:,}")
    print(
        f"Band check (le1.5 / mid / ge2.5): {le_15:,} / {mid_band:,} / {ge_25:,} "
        f"(dropping mid yields {le_15 + ge_25:,} < 6,000)"
    )
    print(f"Label rule:                avg_complexity >= {COMPLEXITY_THRESHOLD} -> 1 else 0")
    print(f"Dropped ambiguous rows:    {dropped_ambiguous:,}")
    print(f"Final dataset size:        {n:,}")
    print(f"Class balance (label=1):   {pos:,} ({100.0 * pos / n:.2f}%)")
    print(f"Class balance (label=0):   {neg:,} ({100.0 * neg / n:.2f}%)")
    print("avg_complexity distribution:")
    for score, cnt in dist.items():
        print(f"  {score:4.2f}: {cnt:,} ({100.0 * cnt / n:.2f}%)")
    print("Split sizes (stratified 80/10/10, random_state=42):")
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        pos_pct = 100.0 * split_df["label"].mean()
        print(f"  {split_name:6s} {len(split_df):,} rows (label=1: {pos_pct:.2f}%)")
    print(f"Median est_input_tokens:   {grouped['est_input_tokens'].median():.1f}")
    print(f"Median est_output_tokens:  {grouped['est_output_tokens'].median():.1f}")
    print(
        f"Overlap check PASSED:      train∩val={overlap_tv}, "
        f"train∩test={overlap_tt}, val∩test={overlap_vt}"
    )
    print(f"Saved parquet files to:    {DATA_DIR}")

    print("\nSample label=0 prompts (easy / avg_complexity < 2.0):")
    for _, row in grouped[grouped["label"] == 0].sample(3, random_state=RANDOM_STATE).iterrows():
        preview = _normalize_prompt(row["prompt"])[:100]
        print(f"  [avg_c={row['avg_complexity']:.2f}] {preview}")

    print("\nSample label=1 prompts (hard / avg_complexity >= 2.0):")
    for _, row in grouped[grouped["label"] == 1].sample(3, random_state=RANDOM_STATE).iterrows():
        preview = _normalize_prompt(row["prompt"])[:100]
        print(f"  [avg_c={row['avg_complexity']:.2f}] {preview}")


if __name__ == "__main__":
    main()
