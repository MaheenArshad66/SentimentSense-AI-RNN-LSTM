# SentimentSense AI — Comparative Sentiment Analysis Using SimpleRNN and LSTM

SentimentSense AI is a university Deep Learning project that compares a basic
SimpleRNN and an LSTM for three-class English sentiment classification:
**negative, neutral and positive**. Both models were trained from scratch in
TensorFlow/Keras on identical data splits and evaluated on the same held-out
test set. No pretrained language model was used as a substitute.


## Project links

- GitHub repository: https://github.com/MaheenArshad66/SentimentSense-AI-RNN-LSTM
- Live demo: https://sentimentsense-ai-rnn-lstm-web-cnm9.vercel.app

## Measured test results

| Metric | SimpleRNN | LSTM |
|---|---:|---:|
| Accuracy | 48.89% | 55.00% |
| Macro precision | 49.02% | 55.61% |
| Macro recall | 48.89% | 55.00% |
| Macro F1-score | 48.94% | 55.23% |
| Test loss | 1.0701 | 1.2824 |
| Parameters | 196,755 | 210,579 |
| Epochs trained | 11 | 12 |

The LSTM achieved the stronger overall test result, with macro F1 55.23% compared with 48.94% for SimpleRNN, a difference of 6.29 percentage points. Test accuracy was 48.89% for SimpleRNN and 55.00% for LSTM. SimpleRNN has 196,755 parameters and trained for 11 epochs; LSTM has 210,579 parameters and trained for 12 epochs. The LSTM's gates can preserve or forget information over longer sequences, which helps with negation and context, but its extra parameters can overfit a small dataset. SimpleRNN is faster and simpler, but repeated multiplication through time can weaken earlier context. Neutral examples are expected to be difficult for both models because factual statements can contain emotionally charged words without expressing a clear opinion.

## Dataset

- Source: TweetEval `sentiment` configuration (CardiffNLP), derived from SemEval-2017 Task 4.
- Access: https://huggingface.co/datasets/cardiffnlp/tweet_eval
- Licence: Creative Commons Attribution 3.0 Unported for the sentiment subset.
- Final dataset: 3,600 unique English sentences, balanced at 1,200 per class.
- Split: stratified 70/15/15 train/validation/test = 2,520 / 540 / 540.
- Synthetic examples: 0.
- Full methodology: [`data/DATASET_CARD.md`](data/DATASET_CARD.md)

## Architectures

```text
Model A: Embedding -> SimpleRNN -> Dropout -> Dense -> Softmax
Model B: Embedding -> LSTM      -> Dropout -> Dense -> Softmax
```

Shared configuration: vocabulary cap 4,000, actual embedding rows
4,000, sequence length 35, embedding dimension
48, recurrent units 48, dropout 0.4,
Adam optimiser, batch size 32, early stopping on validation accuracy.

## Repository structure

```text
data/                 Dataset card, processed CSV files and summary
notebooks/            Executed project notebook
src/                  Dataset, training, evaluation, prediction and API code
models/               Complete Keras models, weights and tokenizer
results/              Metrics, reports, example predictions and plots
web/                  Responsive frontend and Vercel inference API
docs/                 PDF report, LinkedIn post and submission checklist
presentation/         Slides, narration script and demo walkthrough
scripts/              Deliverable generation and inference verification
```

## Reproduce locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.prepare_dataset
python -m src.train_models
python -m src.evaluate_models
python -m src.export_web_weights
python scripts/verify_web_inference.py
python scripts/generate_deliverables.py
```

Predict from the command line:

```bash
python -m src.predict "I loved this movie, it was fantastic"
```

Optional FastAPI service:

```bash
uvicorn src.api:app --reload --port 8000
```

## Web deployment

The `web/` directory is the Vercel project root. It contains a static
responsive frontend and Node.js serverless functions at `/api/predict` and
`/api/health`. TensorFlow is too large for that function environment, so
`src/export_web_weights.py` exports the exact trained Keras weights and the
API performs the same SimpleRNN/LSTM forward pass in JavaScript.
`scripts/verify_web_inference.py` compares JavaScript and Keras probabilities
on sample sentences.

Deploy with Vercel by importing this repository and setting the root directory
to `web`, or run `vercel --prod` inside `web/` after signing in to Vercel.

## Deliverables

- Report: `docs/SentimentSense_AI_Report.pdf`
- Presentation: `presentation/SentimentSense_AI_Presentation.pptx`
- Narration: `presentation/narration_script.md`
- Demo walkthrough: `presentation/demo_walkthrough.md`
- LinkedIn post: `docs/linkedin_post.md`
- LMS checklist: `docs/lms_submission_checklist.md`

## References

1. Barbieri, F., Camacho-Collados, J., Espinosa-Anke, L. and Neves, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. Findings of EMNLP 2020.
2. Rosenthal, S. et al. (2017). SemEval-2017 Task 4: Sentiment Analysis in Twitter.
3. Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
4. TensorFlow/Keras documentation: https://www.tensorflow.org/guide/keras
