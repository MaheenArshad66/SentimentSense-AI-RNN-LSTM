# Project Architecture — SentimentSense AI

## Phase 1 design

```text
TweetEval sentiment (official train split)
        |
        v
src/prepare_dataset.py
  clean -> deduplicate -> conflict removal -> balanced sample
  -> stratified 70/15/15 CSV splits
        |
        v
src/train_models.py
  tokenizer fitted on train only
  Embedding -> SimpleRNN -> Dropout -> Dense(Softmax)
  Embedding -> LSTM      -> Dropout -> Dense(Softmax)
  early stopping + checkpointing + saved weights
        |
        v
src/evaluate_models.py
  same untouched test set -> metrics, reports, plots, examples
        |
        +------------------------------+
        v                              v
src/export_web_weights.py       scripts/generate_deliverables.py
  exact Keras weights JSON        report, slides, README, LinkedIn
        |
        v
web/ frontend + Vercel /api/predict
  JavaScript SimpleRNN/LSTM forward pass with trained weights
```

## Why JavaScript inference on Vercel?

TensorFlow is too large for a small Vercel serverless function. The deployed
API therefore loads the exact exported Keras weights and performs the same
embedding, recurrent and dense forward calculations in JavaScript.
`scripts/verify_web_inference.py` compares its probabilities with Keras on
sample sentences. An optional FastAPI service in `src/api.py` uses the saved
Keras models directly for local or conventional server deployment.

## Fair-comparison controls

- Identical train, validation and test CSV files for both models.
- Tokenizer fitted on training text only.
- Same vocabulary, sequence length, embedding size and recurrent width.
- Same dropout, optimiser, batch size and early-stopping rule.
- Only the recurrent layer changes: SimpleRNN versus LSTM.
