# Dataset Card — SentimentSense AI

## Source

- **Dataset:** TweetEval, `sentiment` configuration, official train split
- **Publisher:** CardiffNLP (Barbieri, Camacho-Collados, Espinosa-Anke and Neves)
- **Original corpus:** SemEval-2017 Task 4, Sentiment Analysis in Twitter
- **Access:** https://huggingface.co/datasets/cardiffnlp/tweet_eval
- **Labels:** `0 = negative`, `1 = neutral`, `2 = positive`
- **Licence:** Creative Commons Attribution 3.0 Unported for the sentiment subset, with Twitter/X terms also applying to the underlying tweets.

## Collection and curation methodology

1. Downloaded the official TweetEval sentiment train split as Parquet using `src/prepare_dataset.py`.
2. Removed URLs and user mentions; kept hashtag words because they can carry sentiment.
3. Kept cleaned sentences containing 3–40 words.
4. Removed identical cleaned texts with conflicting labels.
5. Removed exact duplicate cleaned texts.
6. Randomly sampled **1,200 examples per class** with seed 42, giving **3,600 unique English sentences**.
7. Created one stratified **70/15/15 train/validation/test** split: 2,520 / 540 / 540 examples, with 840 / 180 / 180 examples per class in each split.
8. Fitted the tokenizer on the training split only to prevent vocabulary leakage.

## Example types

- **Original public examples:** all 3,600 rows.
- **Curated examples:** the same public rows after documented cleaning, deduplication, balanced sampling and splitting.
- **Synthetic examples:** 0. No synthetic sentences were added.

## Files

- `data/processed/sentiment_dataset.csv` — complete dataset with a `split` column.
- `data/processed/train.csv`, `validation.csv`, `test.csv` — fixed splits shared by both models.
- `data/processed/dataset_summary.json` — machine-readable counts and removal statistics.

## Limitations

Tweets are informal and may contain slang, sarcasm, abbreviations and label noise. The dataset is suitable for comparing SimpleRNN and LSTM sequence models, but it does not represent every form of formal English sentiment.
