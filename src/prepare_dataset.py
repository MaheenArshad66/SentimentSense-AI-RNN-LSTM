"""Download, clean, balance and split the SentimentSense AI dataset.

Source
------
TweetEval ``sentiment`` configuration (CardiffNLP), derived from the
SemEval-2017 Task 4 tweet sentiment corpus. Labels are 0=negative,
1=neutral and 2=positive. The sentiment subset is released under the
Creative Commons Attribution 3.0 Unported licence; see DATASET_CARD.md.

Method
------
1. Download the official TweetEval *train* split as Parquet from Hugging Face.
2. Clean URLs/mentions, drop very short/long rows, remove exact duplicates
   and rows whose identical cleaned text carries conflicting labels.
3. Randomly sample a balanced subset (1,200 rows per class, seed 42).
4. Create one stratified 70/15/15 train/validation/test split. Both models
   use exactly these files, and the tokenizer is later fitted on train only,
   which prevents vocabulary leakage from validation/test text.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd
import requests
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import DATA_DIR, LABEL_NAMES, SAMPLES_PER_CLASS, SEED
from src.text_utils import clean_text

PARQUET_API = "https://huggingface.co/api/datasets/cardiffnlp/tweet_eval/parquet/sentiment/train"
RAW_DIR = DATA_DIR.parent / "raw"


def download_source() -> pd.DataFrame:
    """Download the official TweetEval sentiment train split."""
    response = requests.get(PARQUET_API, timeout=60)
    response.raise_for_status()
    urls = response.json()
    if not urls:
        raise RuntimeError("Hugging Face returned no Parquet files for TweetEval sentiment/train.")

    frames = []
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for index, url in enumerate(urls):
        path = RAW_DIR / f"tweet_eval_sentiment_train_{index}.parquet"
        if not path.exists():
            download = requests.get(url, timeout=120)
            download.raise_for_status()
            path.write_bytes(download.content)
        frames.append(pd.read_parquet(path))
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw = download_source()
    source_rows = len(raw)

    df = raw.rename(columns={"label": "label_id"}).copy()
    df["label"] = df["label_id"].map(dict(enumerate(LABEL_NAMES)))
    df["clean_text"] = df["text"].map(clean_text)
    df["word_count"] = df["clean_text"].str.split().str.len()

    # Keep complete short sentences; remove empty/noise rows.
    df = df[(df["word_count"] >= 3) & (df["word_count"] <= 40)].copy()
    df["normalized"] = df["clean_text"].str.lower()

    # Label-quality check: identical text must not carry conflicting labels.
    labels_per_text = df.groupby("normalized")["label_id"].nunique()
    conflicting = labels_per_text[labels_per_text > 1].index
    conflict_rows = int(df["normalized"].isin(conflicting).sum())
    df = df[~df["normalized"].isin(conflicting)].copy()

    before_dedupe = len(df)
    df = df.drop_duplicates(subset=["normalized"], keep="first").copy()
    duplicates_removed = before_dedupe - len(df)

    # Balanced random sample: exactly the same number of rows per class.
    sampled = pd.concat(
        [
            df[df["label_id"] == label_id].sample(n=SAMPLES_PER_CLASS, random_state=SEED)
            for label_id in range(len(LABEL_NAMES))
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=SEED).reset_index(drop=True)

    # One stratified 70/15/15 split, shared by both models.
    train_df, temp_df = train_test_split(
        sampled, test_size=0.30, random_state=SEED, stratify=sampled["label_id"]
    )
    validation_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["label_id"]
    )

    splits = {"train": train_df, "validation": validation_df, "test": test_df}
    combined = []
    for split_name, split_df in splits.items():
        split_df = split_df.copy()
        split_df["split"] = split_name
        combined.append(split_df)

    dataset = pd.concat(combined, ignore_index=True)
    dataset["id"] = dataset["normalized"].map(
        lambda value: hashlib.sha1(value.encode("utf-8")).hexdigest()[:12]
    )
    dataset["source"] = "TweetEval sentiment (SemEval-2017 Task 4 via CardiffNLP)"
    dataset["source_split"] = "official train"
    dataset["example_type"] = "original public example; curated by cleaning/balanced sampling"
    dataset = dataset[
        ["id", "text", "clean_text", "label", "label_id", "source", "source_split", "example_type", "split"]
    ].sort_values(["split", "label_id", "id"])

    # Final integrity checks fail loudly instead of silently shipping bad data.
    assert dataset["id"].is_unique, "Duplicate sentence IDs remain after cleaning."
    assert dataset["clean_text"].str.lower().is_unique, "Duplicate cleaned sentences remain."
    assert set(dataset["label"]) == set(LABEL_NAMES)
    assert dataset.groupby("label").size().nunique() == 1, "Classes are not balanced."

    dataset.to_csv(DATA_DIR / "sentiment_dataset.csv", index=False)
    for split_name in splits:
        dataset[dataset["split"] == split_name].to_csv(DATA_DIR / f"{split_name}.csv", index=False)

    summary = {
        "source": "cardiffnlp/tweet_eval, sentiment configuration, official train split",
        "source_url": "https://huggingface.co/datasets/cardiffnlp/tweet_eval",
        "licence": "Creative Commons Attribution 3.0 Unported (sentiment subset)",
        "source_rows_downloaded": int(source_rows),
        "conflicting_label_rows_removed": conflict_rows,
        "duplicate_rows_removed": int(duplicates_removed),
        "synthetic_examples": 0,
        "total_examples": int(len(dataset)),
        "examples_per_class": {k: int(v) for k, v in dataset["label"].value_counts().sort_index().items()},
        "split_counts": {k: int(v) for k, v in dataset["split"].value_counts().items()},
        "split_class_counts": {
            split: {k: int(v) for k, v in group["label"].value_counts().sort_index().items()}
            for split, group in dataset.groupby("split")
        },
        "seed": SEED,
        "split_method": "stratified 70/15/15 train/validation/test",
    }
    (DATA_DIR / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
