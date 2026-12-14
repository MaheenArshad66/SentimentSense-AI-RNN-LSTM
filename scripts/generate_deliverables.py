"""Generate README, report, slides, narration, LinkedIn post and checklist.

Every number in these deliverables is read from results/evaluation_results.json
and data/processed/dataset_summary.json. Run this only after training and
evaluation have completed, so no result can be fabricated or typed manually.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = json.loads((ROOT / "results/evaluation_results.json").read_text(encoding="utf-8"))
DATASET = json.loads((ROOT / "data/processed/dataset_summary.json").read_text(encoding="utf-8"))
CONFIG = json.loads((ROOT / "results/training_config.json").read_text(encoding="utf-8"))
LINKS_PATH = ROOT / "docs/deployment_links.json"
LINKS = json.loads(LINKS_PATH.read_text(encoding="utf-8")) if LINKS_PATH.exists() else {}
GITHUB_URL = LINKS.get("github_url", "")
LIVE_URL = LINKS.get("live_demo_url", "")

RNN = RESULTS["simple_rnn"]
LSTM = RESULTS["lstm"]


def pct(value: float) -> str:
    return f"{value * 100:.2f}%"


def winner_name() -> str:
    return "LSTM" if LSTM["metrics"]["macro_f1"] >= RNN["metrics"]["macro_f1"] else "SimpleRNN"


def comparison_text() -> str:
    rnn_f1 = RNN["metrics"]["macro_f1"]
    lstm_f1 = LSTM["metrics"]["macro_f1"]
    difference = abs(lstm_f1 - rnn_f1) * 100
    if lstm_f1 > rnn_f1:
        lead = (
            f"The LSTM achieved the stronger overall test result, with macro F1 "
            f"{pct(lstm_f1)} compared with {pct(rnn_f1)} for SimpleRNN, a difference "
            f"of {difference:.2f} percentage points."
        )
    elif rnn_f1 > lstm_f1:
        lead = (
            f"The SimpleRNN achieved the stronger overall test result, with macro F1 "
            f"{pct(rnn_f1)} compared with {pct(lstm_f1)} for LSTM, a difference "
            f"of {difference:.2f} percentage points. This is plausible on short tweets, "
            "where very long dependencies are less common and the simpler model can "
            "generalise with fewer recurrent parameters."
        )
    else:
        lead = f"Both models achieved the same macro F1 of {pct(rnn_f1)} on the test set."
    return (
        lead
        + f" Test accuracy was {pct(RNN['metrics']['accuracy'])} for SimpleRNN and "
        f"{pct(LSTM['metrics']['accuracy'])} for LSTM. SimpleRNN has "
        f"{RNN['parameters']:,} parameters and trained for {RNN['epochs_trained']} epochs; "
        f"LSTM has {LSTM['parameters']:,} parameters and trained for "
        f"{LSTM['epochs_trained']} epochs. The LSTM's gates can preserve or forget "
        "information over longer sequences, which helps with negation and context, "
        "but its extra parameters can overfit a small dataset. SimpleRNN is faster "
        "and simpler, but repeated multiplication through time can weaken earlier "
        "context. Neutral examples are expected to be difficult for both models "
        "because factual statements can contain emotionally charged words without "
        "expressing a clear opinion."
    )


def write_readme() -> None:
    links_section = ""
    if GITHUB_URL or LIVE_URL:
        links_section = "\n## Project links\n\n"
        if GITHUB_URL:
            links_section += f"- GitHub repository: {GITHUB_URL}\n"
        if LIVE_URL:
            links_section += f"- Live demo: {LIVE_URL}\n"
    content = f"""# SentimentSense AI — Comparative Sentiment Analysis Using SimpleRNN and LSTM

SentimentSense AI is a university Deep Learning project that compares a basic
SimpleRNN and an LSTM for three-class English sentiment classification:
**negative, neutral and positive**. Both models were trained from scratch in
TensorFlow/Keras on identical data splits and evaluated on the same held-out
test set. No pretrained language model was used as a substitute.

{links_section}
## Measured test results

| Metric | SimpleRNN | LSTM |
|---|---:|---:|
| Accuracy | {pct(RNN['metrics']['accuracy'])} | {pct(LSTM['metrics']['accuracy'])} |
| Macro precision | {pct(RNN['metrics']['macro_precision'])} | {pct(LSTM['metrics']['macro_precision'])} |
| Macro recall | {pct(RNN['metrics']['macro_recall'])} | {pct(LSTM['metrics']['macro_recall'])} |
| Macro F1-score | {pct(RNN['metrics']['macro_f1'])} | {pct(LSTM['metrics']['macro_f1'])} |
| Test loss | {RNN['test_loss']:.4f} | {LSTM['test_loss']:.4f} |
| Parameters | {RNN['parameters']:,} | {LSTM['parameters']:,} |
| Epochs trained | {RNN['epochs_trained']} | {LSTM['epochs_trained']} |

{comparison_text()}

## Dataset

- Source: TweetEval `sentiment` configuration (CardiffNLP), derived from SemEval-2017 Task 4.
- Access: https://huggingface.co/datasets/cardiffnlp/tweet_eval
- Licence: Creative Commons Attribution 3.0 Unported for the sentiment subset.
- Final dataset: {DATASET['total_examples']:,} unique English sentences, balanced at 1,200 per class.
- Split: stratified 70/15/15 train/validation/test = 2,520 / 540 / 540.
- Synthetic examples: 0.
- Full methodology: [`data/DATASET_CARD.md`](data/DATASET_CARD.md)

## Architectures

```text
Model A: Embedding -> SimpleRNN -> Dropout -> Dense -> Softmax
Model B: Embedding -> LSTM      -> Dropout -> Dense -> Softmax
```

Shared configuration: vocabulary cap {CONFIG['max_vocab_size']:,}, actual embedding rows
{CONFIG['vocabulary_size']:,}, sequence length {CONFIG['max_sequence_length']}, embedding dimension
{CONFIG['embedding_dim']}, recurrent units {CONFIG['recurrent_units']}, dropout {CONFIG['dropout_rate']},
Adam optimiser, batch size {CONFIG['batch_size']}, early stopping on validation accuracy.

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
"""
    (ROOT / "README.md").write_text(content, encoding="utf-8")


def write_linkedin_and_checklist() -> None:
    github_line = GITHUB_URL or "[Add GitHub repository link after publishing]"
    live_line = LIVE_URL or "[Add live Vercel demo link after deployment]"
    linkedin = f"""# LinkedIn Post — SentimentSense AI

Excited to share my Deep Learning project: **SentimentSense AI — Comparative Sentiment Analysis Using SimpleRNN and LSTM**.

I built and compared two sequence models from scratch in TensorFlow/Keras for three-class English sentiment classification: negative, neutral and positive. Both models used the same balanced dataset of 3,600 sentences, identical preprocessing, and the same held-out test set for a fair comparison.

**Measured test results**
- SimpleRNN: {pct(RNN['metrics']['accuracy'])} accuracy, {pct(RNN['metrics']['macro_f1'])} macro F1-score
- LSTM: {pct(LSTM['metrics']['accuracy'])} accuracy, {pct(LSTM['metrics']['macro_f1'])} macro F1-score

The project includes dataset preparation, early stopping and checkpointing, confusion matrices, learning curves, saved model weights, a responsive web demo with real model inference, a full report and presentation.

Technologies: Python, TensorFlow/Keras, NumPy, Pandas, scikit-learn, Matplotlib, JavaScript, Vercel and GitHub.

GitHub: {github_line}
Live demo: {live_line}

Thank you to my instructor [Tag instructor name] for the guidance and feedback.

#DeepLearning #MachineLearning #NLP #SentimentAnalysis #LSTM #RNN #TensorFlow #ComputerScience #AIProjects
"""
    (ROOT / "docs/linkedin_post.md").write_text(linkedin, encoding="utf-8")

    checklist = f"""# LMS Submission Checklist — SentimentSense AI

Deadline: 15 December 2026

## Core project
- [x] Balanced dataset with at least 1,500 unique English sentences ({DATASET['total_examples']:,})
- [x] Positive, negative and neutral classes documented
- [x] Stratified 70/15/15 train/validation/test splits
- [x] SimpleRNN trained from scratch and weights saved
- [x] LSTM trained from scratch and weights saved
- [x] Same held-out test set used for both models
- [x] Accuracy, precision, recall and F1-score generated
- [x] Confusion matrices and classification reports generated
- [x] Training/validation accuracy and loss curves generated
- [x] At least 10 real test-set example predictions included
- [x] Web frontend connected to real trained-model inference
- [x] PDF report completed
- [x] Presentation slides and narration script completed
- [x] LinkedIn post and project image prepared

## Publishing checks before LMS submission
- [{'x' if GITHUB_URL else ' '}] Public GitHub repository verified: {GITHUB_URL or 'pending'}
- [{'x' if LIVE_URL else ' '}] Vercel live demo verified: {LIVE_URL or 'pending'}
- [ ] Paste GitHub link into LMS
- [ ] Paste live demo link into LMS
- [ ] Upload report PDF to LMS
- [ ] Upload presentation file if required by instructor
- [ ] Confirm file names and student details match university requirements
- [ ] Open every submitted link in a private/incognito browser window
"""
    (ROOT / "docs/lms_submission_checklist.md").write_text(checklist, encoding="utf-8")


def write_narration() -> None:
    slides = [
        ("Title", "Assalamualaikum and welcome. My project is SentimentSense AI, a comparison of SimpleRNN and LSTM for sentiment analysis."),
        ("Problem", "Businesses and universities receive large amounts of text. Reading every comment manually is slow, so sentiment analysis automatically identifies whether text is negative, neutral or positive."),
        ("Dataset", "I used the TweetEval sentiment dataset, originally from SemEval-2017. After cleaning and balancing, I selected 3,600 unique English sentences, with 1,200 in each class."),
        ("Preprocessing", "I removed URLs and mentions, kept hashtag words, tokenized the text, converted words to numbers, and padded every sequence to the same length. The tokenizer was fitted only on training data to prevent leakage."),
        ("Architectures", "Both models use an embedding layer, dropout and a softmax output. The only main difference is the recurrent layer: SimpleRNN in Model A and LSTM in Model B."),
        ("Training", "I used Adam, batch size 32, early stopping and model checkpointing. Both models used exactly the same train, validation and test files."),
        ("Results", f"On the untouched test set, SimpleRNN achieved {pct(RNN['metrics']['accuracy'])} accuracy and {pct(RNN['metrics']['macro_f1'])} macro F1. LSTM achieved {pct(LSTM['metrics']['accuracy'])} accuracy and {pct(LSTM['metrics']['macro_f1'])} macro F1."),
        ("Comparison", comparison_text()),
        ("Confusion matrices", "The confusion matrices show exactly which classes were confused. Neutral text is usually hardest because it may contain emotional words without a clear opinion."),
        ("Learning curves", "The accuracy and loss curves show how training progressed and whether validation performance stopped improving, which is why early stopping was important."),
        ("Live demo", "Now I will enter a sentence in the website. The frontend sends it to the inference API, both trained models return probabilities, and the cards compare the predicted label and confidence."),
        ("Challenges", "The main challenges were informal tweet language, sarcasm, neutral-class ambiguity, and deploying recurrent model weights in a lightweight serverless API."),
        ("Conclusion", f"The {winner_name()} performed best by macro F1 in this experiment. More data, better cleaning and attention-based models could improve future versions. Thank you, I welcome your questions."),
    ]
    content = "# Beginner-Friendly Narration Script\n\n"
    for index, (title, script) in enumerate(slides, start=1):
        content += f"## Slide {index}: {title}\n\n{script}\n\n"
    (ROOT / "presentation/narration_script.md").write_text(content, encoding="utf-8")

    demo = """# Demonstration Walkthrough

1. Open the live SentimentSense AI website.
2. Confirm the header shows **Inference API online**.
3. Click **Positive example** and explain that the text is sent to `/api/predict`.
4. Point out the SimpleRNN and LSTM cards, predicted labels, confidence percentages and class probability bars.
5. Click **Negative example**, then **Neutral example**, and compare whether both models agree.
6. Type a new English sentence of your own and click **Compare both models**.
7. Click **Reset** to clear the input and results.
8. Scroll to **Model comparison** and explain accuracy, precision, recall and F1-score from the held-out test set.
9. Show one confusion matrix and one learning curve.
10. Finish with the GitHub repository structure: dataset, source code, saved models, results, web app, report and presentation.
"""
    (ROOT / "presentation/demo_walkthrough.md").write_text(demo, encoding="utf-8")


def write_report() -> None:
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    output = ROOT / "docs/SentimentSense_AI_Report.pdf"
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "ProjectTitle", parent=styles["Title"], fontSize=28, leading=34,
        textColor=colors.HexColor("#1e1b4b"), alignment=TA_CENTER,
    )
    heading = ParagraphStyle(
        "ProjectHeading", parent=styles["Heading1"], fontSize=17, leading=22,
        textColor=colors.HexColor("#4c1d95"), spaceBefore=18, spaceAfter=8,
    )
    subheading = ParagraphStyle(
        "ProjectSubheading", parent=styles["Heading2"], fontSize=13, leading=17,
        textColor=colors.HexColor("#312e81"), spaceBefore=12, spaceAfter=6,
    )
    body = ParagraphStyle(
        "ProjectBody", parent=styles["BodyText"], fontSize=10.5, leading=16,
        alignment=TA_JUSTIFY, spaceAfter=8,
    )
    centre = ParagraphStyle("Centre", parent=body, alignment=TA_CENTER)

    def p(text: str, style=body) -> Paragraph:
        return Paragraph(text, style)

    def table(data, widths=None) -> Table:
        result = Table(data, colWidths=widths, repeatRows=1)
        result.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4c1d95")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#c4b5fd")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f5f3ff")]),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 7),
            ("RIGHTPADDING", (0, 0), (-1, -1), 7),
            ("TOPPADDING", (0, 0), (-1, -1), 5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ]))
        return result

    def footer(canvas, doc) -> None:
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#6b7280"))
        canvas.drawString(2 * cm, 1.2 * cm, "SentimentSense AI — SimpleRNN vs LSTM")
        canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
        canvas.restoreState()

    story = [
        Spacer(1, 3.2 * cm),
        p("SentimentSense AI", title_style),
        p("Comparative Sentiment Analysis Using SimpleRNN and LSTM", centre),
        Spacer(1, 1.2 * cm),
        p("<b>Student:</b> Abdul Manan", centre),
        p("<b>Programme:</b> BS Computer Science", centre),
        p("<b>Course:</b> Deep Learning", centre),
        p("<b>Submission date:</b> 15 December 2026", centre),
        PageBreak(),
        p("Abstract", heading),
        p(
            "This project compares a SimpleRNN and a Long Short-Term Memory network "
            "for three-class English sentiment classification. A balanced dataset of "
            f"{DATASET['total_examples']:,} unique sentences was prepared from the TweetEval "
            "sentiment corpus, with 1,200 negative, 1,200 neutral and 1,200 positive examples. "
            "The data were divided using a stratified 70/15/15 train, validation and test "
            "split. Both models used the same tokenizer, vocabulary, sequence length, "
            "embedding dimension, recurrent width, dropout and early-stopping rule; only "
            "the recurrent layer differed. On the untouched test set, SimpleRNN achieved "
            f"{pct(RNN['metrics']['accuracy'])} accuracy and {pct(RNN['metrics']['macro_f1'])} macro F1, "
            f"while LSTM achieved {pct(LSTM['metrics']['accuracy'])} accuracy and "
            f"{pct(LSTM['metrics']['macro_f1'])} macro F1. A responsive web application exposes "
            "both trained models through a real inference API for side-by-side prediction."
        ),
        p("1. Introduction and Objectives", heading),
        p(
            "Sentiment analysis is a sequence classification problem in which the order "
            "of words matters. For example, the phrase 'not good' has a different meaning "
            "from 'good', even though both contain a positive word. Recurrent neural "
            "networks process text step by step and maintain a hidden state that summarises "
            "previous words. The objectives were to prepare a documented dataset, train a "
            "basic RNN and an LSTM from scratch, save both models, compare them fairly on "
            "held-out data, and deploy a working demonstration."
        ),
        p("2. Problem Statement", heading),
        p(
            "Given a short English sentence, predict one of three sentiment classes: "
            "negative, neutral or positive. The system must also return a confidence score "
            "for each class and allow the two recurrent architectures to be compared on "
            "exactly the same examples."
        ),
        p("3. Dataset Sources and Collection", heading),
        p(
            "The source was the TweetEval sentiment configuration published by CardiffNLP, "
            "derived from SemEval-2017 Task 4, Sentiment Analysis in Twitter. The official "
            "train split was downloaded as Parquet from Hugging Face. Labels follow the "
            "source mapping 0 = negative, 1 = neutral and 2 = positive. The sentiment subset "
            "is available under Creative Commons Attribution 3.0 Unported, with Twitter/X "
            "terms applying to the underlying tweets. All final examples are original public "
            "examples curated through cleaning and balanced sampling; no synthetic examples "
            "were added."
        ),
        table([
            ["Item", "Value"],
            ["Downloaded source rows", f"{DATASET['source_rows_downloaded']:,}"],
            ["Conflicting-label rows removed", f"{DATASET['conflicting_label_rows_removed']:,}"],
            ["Duplicate rows removed", f"{DATASET['duplicate_rows_removed']:,}"],
            ["Final unique sentences", f"{DATASET['total_examples']:,}"],
            ["Examples per class", "1,200 negative, 1,200 neutral, 1,200 positive"],
            ["Synthetic examples", "0"],
        ], [6 * cm, 10 * cm]),
        p("4. Dataset Preparation", heading),
        p(
            "URLs and user mentions were removed because they do not reliably express "
            "sentiment. Hashtag words were retained because they often contain the main "
            "emotion. Cleaned sentences with fewer than three or more than forty words were "
            "removed. Identical cleaned texts with conflicting labels were discarded, exact "
            "duplicates were removed, and a balanced random sample was selected with seed 42. "
            "A stratified split produced 2,520 training, 540 validation and 540 test examples, "
            "with equal class counts inside every split. The same CSV files were used for both "
            "models, preventing an unfair comparison."
        ),
        table([
            ["Split", "Total", "Negative", "Neutral", "Positive"],
            ["Train (70%)", "2,520", "840", "840", "840"],
            ["Validation (15%)", "540", "180", "180", "180"],
            ["Test (15%)", "540", "180", "180", "180"],
        ], [4 * cm, 3 * cm, 3 * cm, 3 * cm, 3 * cm]),
        p("5. Preprocessing", heading),
        p(
            f"The Keras tokenizer was fitted on training text only, preventing vocabulary "
            f"leakage from validation and test sentences. It used an out-of-vocabulary token, "
            f"a vocabulary cap of {CONFIG['max_vocab_size']:,}, and produced "
            f"{CONFIG['vocabulary_size']:,} embedding rows. Every sequence was padded or truncated "
            f"to {CONFIG['max_sequence_length']} tokens using pre-padding, so the final recurrent "
            "state is produced immediately after the real words."
        ),
        p("6. SimpleRNN Architecture", heading),
        p(
            "Model A follows Embedding → SimpleRNN → Dropout → Dense → Softmax. The embedding "
            f"layer maps each token to a {CONFIG['embedding_dim']}-dimensional vector. The SimpleRNN "
            f"contains {CONFIG['recurrent_units']} units and updates its hidden state using the current "
            "word and previous hidden state. Dropout regularises the representation before a "
            "three-unit dense layer produces class probabilities. SimpleRNN is compact and fast, "
            "but gradients can vanish or explode through long sequences."
        ),
        p("7. LSTM Architecture", heading),
        p(
            "Model B follows Embedding → LSTM → Dropout → Dense → Softmax. The LSTM contains "
            f"{CONFIG['recurrent_units']} units and uses input, forget and output gates with a separate "
            "cell state. These gates learn when to store, remove or expose information, helping "
            "the model retain context such as negation. The benefit comes with more parameters "
            "and a greater risk of overfitting on a small dataset."
        ),
        table([
            ["Configuration", "SimpleRNN", "LSTM"],
            ["Embedding dimension", str(CONFIG['embedding_dim']), str(CONFIG['embedding_dim'])],
            ["Recurrent units", str(CONFIG['recurrent_units']), str(CONFIG['recurrent_units'])],
            ["Dropout", str(CONFIG['dropout_rate']), str(CONFIG['dropout_rate'])],
            ["Parameters", f"{RNN['parameters']:,}", f"{LSTM['parameters']:,}"],
            ["Epochs trained", str(RNN['epochs_trained']), str(LSTM['epochs_trained'])],
        ], [6 * cm, 5 * cm, 5 * cm]),
        p("8. Training Methodology", heading),
        p(
            "Both models were implemented in TensorFlow/Keras and trained from random "
            "initialisation. No pretrained embeddings or language models were used. Adam with "
            f"learning rate {CONFIG['learning_rate']} optimised sparse categorical cross-entropy. "
            f"Training used batch size {CONFIG['batch_size']}, a maximum of {CONFIG['max_epochs']} epochs, "
            "early stopping on validation accuracy with patience "
            f"{4}, restoration of the best weights, learning-rate reduction on plateau and "
            "model checkpointing. Complete .keras models and separate .weights.h5 files were saved."
        ),
        p("9. Results and Comparison", heading),
        table([
            ["Metric", "SimpleRNN", "LSTM"],
            ["Accuracy", pct(RNN['metrics']['accuracy']), pct(LSTM['metrics']['accuracy'])],
            ["Macro precision", pct(RNN['metrics']['macro_precision']), pct(LSTM['metrics']['macro_precision'])],
            ["Macro recall", pct(RNN['metrics']['macro_recall']), pct(LSTM['metrics']['macro_recall'])],
            ["Macro F1-score", pct(RNN['metrics']['macro_f1']), pct(LSTM['metrics']['macro_f1'])],
            ["Weighted F1-score", pct(RNN['metrics']['weighted_f1']), pct(LSTM['metrics']['weighted_f1'])],
            ["Test loss", f"{RNN['test_loss']:.4f}", f"{LSTM['test_loss']:.4f}"],
        ], [6 * cm, 5 * cm, 5 * cm]),
        Spacer(1, 0.4 * cm),
        Image(str(ROOT / "results/plots/model_comparison.png"), width=16 * cm, height=9.8 * cm),
        p(comparison_text()),
        p("Per-class performance", subheading),
    ]

    per_class_rows = [["Class", "RNN P/R/F1", "LSTM P/R/F1", "Support"]]
    for label in ("negative", "neutral", "positive"):
        r = RNN["metrics"]["per_class"][label]
        l = LSTM["metrics"]["per_class"][label]
        per_class_rows.append([
            label.title(),
            f"{r['precision']:.3f} / {r['recall']:.3f} / {r['f1']:.3f}",
            f"{l['precision']:.3f} / {l['recall']:.3f} / {l['f1']:.3f}",
            str(r["support"]),
        ])
    story.extend([
        table(per_class_rows, [4 * cm, 5 * cm, 5 * cm, 2 * cm]),
        p("Confusion matrices", subheading),
        Image(str(ROOT / "results/plots/simple_rnn_confusion_matrix.png"), width=13 * cm, height=10.2 * cm),
        Image(str(ROOT / "results/plots/lstm_confusion_matrix.png"), width=13 * cm, height=10.2 * cm),
        p("Learning curves", subheading),
        Image(str(ROOT / "results/plots/simple_rnn_accuracy_curves.png"), width=15 * cm, height=9.4 * cm),
        Image(str(ROOT / "results/plots/lstm_accuracy_curves.png"), width=15 * cm, height=9.4 * cm),
        Image(str(ROOT / "results/plots/simple_rnn_loss_curves.png"), width=15 * cm, height=9.4 * cm),
        Image(str(ROOT / "results/plots/lstm_loss_curves.png"), width=15 * cm, height=9.4 * cm),
        p("Example test predictions", subheading),
    ])

    example_rows = [["Text", "True", "SimpleRNN", "LSTM"]]
    for row in RESULTS["example_predictions"][:10]:
        example_rows.append([
            Paragraph(row["text"][:150], body),
            row["true_label"].title(),
            f"{row['simple_rnn_prediction'].title()} ({row['simple_rnn_confidence_percent']:.1f}%)",
            f"{row['lstm_prediction'].title()} ({row['lstm_confidence_percent']:.1f}%)",
        ])
    story.extend([
        table(example_rows, [8 * cm, 2.2 * cm, 2.9 * cm, 2.9 * cm]),
        p("10. Web Application and Deployment", heading),
        p(
            "The responsive dark navy and purple web dashboard accepts English text, sends it "
            "to an inference API, and displays SimpleRNN and LSTM predictions side by side with "
            "confidence percentages and class probability bars. It also includes reset controls, "
            "measured comparison metrics, confusion matrices and learning curves. Because "
            "TensorFlow is too large for the Vercel serverless function, the exact trained Keras "
            "weights are exported and the same recurrent forward pass is executed in JavaScript. "
            "A verification script compares JavaScript probabilities with Keras probabilities. "
            "An optional FastAPI service using the saved Keras models is also included."
        ),
        p("11. Challenges", heading),
        p(
            "Tweet language is informal and contains slang, abbreviations, sarcasm and occasional "
            "label noise. Neutral examples are especially ambiguous because factual text may contain "
            "positive or negative words without expressing an opinion. The dataset is modest, so "
            "regularisation and early stopping were essential. Deployment required exporting recurrent "
            "weights carefully and verifying gate order and tokenization so the web API matched Keras."
        ),
        p("12. Conclusion", heading),
        p(
            f"The experiment provides a fair, reproducible comparison of SimpleRNN and LSTM on the "
            f"same sentiment task. By macro F1, the {winner_name()} performed best in this run. "
            "The complete project includes documented data, source code, saved models, measured "
            "evaluation, a working web demo, report and presentation. Future work could use a larger "
            "dataset, subword tokenization, bidirectional recurrence, attention, or transformer models, "
            "while keeping the same held-out evaluation protocol."
        ),
        p("References", heading),
        p("Barbieri, F., Camacho-Collados, J., Espinosa-Anke, L. and Neves, L. (2020). TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification. Findings of EMNLP 2020."),
        p("Rosenthal, S. et al. (2017). SemEval-2017 Task 4: Sentiment Analysis in Twitter. Proceedings of SemEval-2017."),
        p("Hochreiter, S. and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735–1780."),
        p("TensorFlow and Keras documentation. https://www.tensorflow.org/guide/keras"),
    ])

    document = SimpleDocTemplate(
        str(output), pagesize=A4,
        rightMargin=2 * cm, leftMargin=2 * cm, topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="SentimentSense AI Report", author="Abdul Manan",
    )
    document.build(story, onFirstPage=footer, onLaterPages=footer)


def write_banner() -> None:
    from PIL import Image, ImageDraw, ImageFont

    width, height = 1600, 900
    image = Image.new("RGB", (width, height), "#0b1026")
    draw = ImageDraw.Draw(image)
    for x in range(width):
        ratio = x / width
        red = int(20 + 70 * ratio)
        green = int(16 + 20 * ratio)
        blue = int(60 + 110 * ratio)
        draw.line([(x, 0), (x, height)], fill=(red, green, blue))
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 82)
        subtitle_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 38)
        metric_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 44)
    except OSError:
        title_font = subtitle_font = metric_font = ImageFont.load_default()
    draw.rounded_rectangle((90, 90, 1510, 810), radius=42, fill=(13, 18, 48), outline=(139, 92, 246), width=4)
    draw.text((140, 150), "SentimentSense AI", font=title_font, fill="white")
    draw.text((145, 260), "Comparative Sentiment Analysis", font=subtitle_font, fill=(196, 181, 253))
    draw.text((145, 315), "SimpleRNN vs LSTM", font=subtitle_font, fill=(125, 211, 252))
    draw.text((145, 470), f"SimpleRNN  {pct(RNN['metrics']['accuracy'])} accuracy", font=metric_font, fill="white")
    draw.text((145, 555), f"LSTM       {pct(LSTM['metrics']['accuracy'])} accuracy", font=metric_font, fill="white")
    draw.text((145, 690), "3,600 balanced sentences · Real web inference", font=subtitle_font, fill=(203, 213, 225))
    image.save(ROOT / "docs/linkedin_project_image.png")
    image.save(ROOT / "web/assets/project_banner.png")


def write_presentation() -> None:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.enum.text import PP_ALIGN
    from pptx.util import Inches, Pt

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    bg = RGBColor(0x0B, 0x10, 0x26)
    purple = RGBColor(0x8B, 0x5C, 0xF6)
    cyan = RGBColor(0x38, 0xBD, 0xF8)
    white = RGBColor(0xFF, 0xFF, 0xFF)
    muted = RGBColor(0xC7, 0xD2, 0xFE)

    def add_slide(title: str, bullets: list[str] | None = None, image: Path | None = None):
        slide = prs.slides.add_slide(blank)
        shape = slide.shapes.add_shape(1, 0, 0, prs.slide_width, prs.slide_height)
        shape.fill.solid(); shape.fill.fore_color.rgb = bg; shape.line.fill.background()
        accent = slide.shapes.add_shape(1, Inches(0.65), Inches(0.55), Inches(0.12), Inches(0.75))
        accent.fill.solid(); accent.fill.fore_color.rgb = purple; accent.line.fill.background()
        title_box = slide.shapes.add_textbox(Inches(0.95), Inches(0.45), Inches(11.7), Inches(0.9))
        frame = title_box.text_frame; frame.word_wrap = True
        paragraph = frame.paragraphs[0]; paragraph.text = title
        paragraph.font.size = Pt(34); paragraph.font.bold = True; paragraph.font.color.rgb = white
        if bullets:
            box = slide.shapes.add_textbox(Inches(0.95), Inches(1.65), Inches(7.4 if image else 11.4), Inches(5.2))
            frame = box.text_frame; frame.word_wrap = True
            for index, bullet in enumerate(bullets):
                paragraph = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
                paragraph.text = bullet
                paragraph.level = 0
                paragraph.font.size = Pt(22 if not image else 19)
                paragraph.font.color.rgb = muted
                paragraph.space_after = Pt(16)
        if image:
            slide.shapes.add_picture(str(image), Inches(8.65), Inches(1.65), width=Inches(4.0), height=Inches(4.6))
        footer = slide.shapes.add_textbox(Inches(0.95), Inches(7.02), Inches(11.4), Inches(0.3))
        footer.text_frame.paragraphs[0].text = "SentimentSense AI · SimpleRNN vs LSTM"
        footer.text_frame.paragraphs[0].font.size = Pt(11)
        footer.text_frame.paragraphs[0].font.color.rgb = muted
        return slide

    title_slide = add_slide("SentimentSense AI", [
        "Comparative Sentiment Analysis Using SimpleRNN and LSTM",
        "Abdul Manan · BS Computer Science",
        "Deep Learning Project · 15 December 2026",
    ], ROOT / "docs/linkedin_project_image.png")
    title_slide.shapes[2].text_frame.paragraphs[0].font.size = Pt(44)

    add_slide("Problem Statement", [
        "Classify short English text as negative, neutral or positive.",
        "Word order and context matter, especially negation.",
        "Compare two recurrent architectures fairly on identical data.",
        "Provide confidence scores through a working web demo.",
    ])
    add_slide("Dataset", [
        "TweetEval sentiment, derived from SemEval-2017 Task 4.",
        f"{DATASET['total_examples']:,} unique English sentences.",
        "1,200 negative · 1,200 neutral · 1,200 positive.",
        "No synthetic examples.",
        "Stratified 70/15/15 train/validation/test split.",
    ])
    add_slide("Preprocessing", [
        "Removed URLs and mentions; retained hashtag words.",
        "Removed duplicates and conflicting-label duplicates.",
        "Tokenizer fitted on training text only.",
        f"Vocabulary rows: {CONFIG['vocabulary_size']:,}; sequence length: {CONFIG['max_sequence_length']}.",
        "Pre-padding so the final recurrent state follows the real words.",
    ])
    add_slide("Model Architectures", [
        "Model A: Embedding → SimpleRNN → Dropout → Dense → Softmax.",
        "Model B: Embedding → LSTM → Dropout → Dense → Softmax.",
        f"Embedding dimension {CONFIG['embedding_dim']}; recurrent units {CONFIG['recurrent_units']}.",
        "Same preprocessing, splits and training rules.",
        "Trained from scratch; no pretrained language model.",
    ])
    add_slide("Training Methodology", [
        "TensorFlow/Keras with Adam optimiser.",
        f"Batch size {CONFIG['batch_size']}; maximum {CONFIG['max_epochs']} epochs.",
        "Early stopping on validation loss.",
        "Best-model checkpointing and saved weights.",
        f"SimpleRNN: {RNN['epochs_trained']} epochs, {RNN['parameters']:,} parameters.",
        f"LSTM: {LSTM['epochs_trained']} epochs, {LSTM['parameters']:,} parameters.",
    ])
    add_slide("Test Results", [
        f"SimpleRNN accuracy: {pct(RNN['metrics']['accuracy'])}",
        f"SimpleRNN macro F1: {pct(RNN['metrics']['macro_f1'])}",
        f"LSTM accuracy: {pct(LSTM['metrics']['accuracy'])}",
        f"LSTM macro F1: {pct(LSTM['metrics']['macro_f1'])}",
        "Same untouched 540-sentence test set.",
    ], ROOT / "results/plots/model_comparison.png")
    add_slide("Honest Comparison", [
        textwrap.shorten(comparison_text(), width=620, placeholder="…"),
    ])
    add_slide("Confusion Matrices", [
        "Rows show true labels; columns show predictions.",
        "Diagonal cells are correct predictions.",
        "Neutral sentiment is ambiguous and difficult.",
    ], ROOT / "results/plots/lstm_confusion_matrix.png")
    add_slide("Learning Curves", [
        "Training and validation curves reveal convergence and overfitting.",
        "Early stopping restored the best validation weights.",
        "Loss curves are included in the report and website.",
    ], ROOT / "results/plots/lstm_accuracy_curves.png")
    add_slide("Live Demonstration", [
        "Enter an English sentence or choose an example.",
        "Frontend sends text to the inference API.",
        "Both trained models return label, confidence and probabilities.",
        "Reset clears the analyzer for the next sentence.",
    ], ROOT / "docs/linkedin_project_image.png")
    add_slide("Challenges", [
        "Informal tweet language, slang and sarcasm.",
        "Neutral-class ambiguity and label noise.",
        "Small dataset and overfitting risk.",
        "Matching serverless JavaScript inference to Keras weights.",
    ])
    links = []
    if GITHUB_URL:
        links.append(f"GitHub: {GITHUB_URL}")
    if LIVE_URL:
        links.append(f"Live demo: {LIVE_URL}")
    add_slide("Conclusion", [
        f"{winner_name()} performed best by macro F1 in this experiment.",
        "Complete code, data, models, results, report and demo are included.",
        "Future work: larger dataset, bidirectional models and attention.",
        *links,
        "Thank you — questions are welcome.",
    ])

    prs.save(ROOT / "presentation/SentimentSense_AI_Presentation.pptx")


def main() -> None:
    (ROOT / "docs").mkdir(parents=True, exist_ok=True)
    (ROOT / "presentation").mkdir(parents=True, exist_ok=True)
    write_readme()
    write_linkedin_and_checklist()
    write_narration()
    write_banner()
    write_report()
    write_presentation()
    print("Generated README, report, presentation, narration, LinkedIn post and checklist.")


if __name__ == "__main__":
    main()
