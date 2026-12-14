"""Create the executed project notebook from the saved artifacts.

The notebook loads the prepared dataset, rebuilds both architectures, loads
the trained weights, evaluates the test set and demonstrates predictions.
Full retraining commands are documented in the notebook and README.
"""

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
nb = nbf.v4.new_notebook()
nb.metadata = {
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.12"},
}
cells = [
    nbf.v4.new_markdown_cell(
        "# SentimentSense AI — SimpleRNN vs LSTM\n\n"
        "Comparative three-class sentiment analysis trained from scratch in TensorFlow/Keras. "
        "This executed notebook inspects the prepared dataset, rebuilds both architectures, "
        "loads saved weights, evaluates the held-out test set and demonstrates predictions."
    ),
    nbf.v4.new_markdown_cell(
        "## 1. Dataset\n\nTweetEval sentiment (SemEval-2017 Task 4), cleaned, deduplicated, "
        "balanced to 1,200 examples per class and split stratified 70/15/15. "
        "See `data/DATASET_CARD.md` for source, licence and methodology."
    ),
    nbf.v4.new_code_cell(
        "import json, sys\n"
        "from pathlib import Path\n"
        "import pandas as pd\n"
        "ROOT = Path.cwd()\n"
        "if ROOT.name == 'notebooks': ROOT = ROOT.parent\n"
        "sys.path.insert(0, str(ROOT))\n"
        "summary = json.loads((ROOT/'data/processed/dataset_summary.json').read_text())\n"
        "summary"
    ),
    nbf.v4.new_code_cell(
        "dataset = pd.read_csv(ROOT/'data/processed/sentiment_dataset.csv')\n"
        "print(dataset.groupby(['split','label']).size())\n"
        "dataset.head(10)"
    ),
    nbf.v4.new_markdown_cell(
        "## 2. Preprocessing and architectures\n\n"
        "The tokenizer was fitted on training text only. Both models use "
        "Embedding → recurrent layer → Dropout → Dense(Softmax); only SimpleRNN vs LSTM changes."
    ),
    nbf.v4.new_code_cell(
        "from src.model_common import load_tokenizer, vocabulary_size, build_model\n"
        "tokenizer = load_tokenizer()\n"
        "vocab = vocabulary_size(tokenizer)\n"
        "print('Vocabulary rows:', vocab)\n"
        "for kind in ('simple_rnn','lstm'):\n"
        "    model = build_model(kind, vocab)\n"
        "    model.load_weights(ROOT/'models'/f'{kind}.weights.h5')\n"
        "    print('\\n', kind, 'parameters:', model.count_params())\n"
        "    model.summary()"
    ),
    nbf.v4.new_markdown_cell(
        "## 3. Training\n\nFull reproducible training is run with:\n\n"
        "```bash\npython -m src.prepare_dataset\npython -m src.train_models\npython -m src.evaluate_models\n```\n\n"
        "Training used Adam, early stopping on validation loss, checkpointing, "
        "learning-rate reduction and restoration of the best weights."
    ),
    nbf.v4.new_code_cell(
        "config = json.loads((ROOT/'results/training_config.json').read_text())\n"
        "config"
    ),
    nbf.v4.new_markdown_cell("## 4. Held-out test evaluation"),
    nbf.v4.new_code_cell(
        "results = json.loads((ROOT/'results/evaluation_results.json').read_text())\n"
        "rows = []\n"
        "for kind in ('simple_rnn','lstm'):\n"
        "    m = results[kind]['metrics']\n"
        "    rows.append({'model': kind, 'accuracy': m['accuracy'], 'macro_precision': m['macro_precision'], 'macro_recall': m['macro_recall'], 'macro_f1': m['macro_f1']})\n"
        "pd.DataFrame(rows)"
    ),
    nbf.v4.new_code_cell(
        "examples = pd.read_csv(ROOT/'results/example_predictions.csv')\n"
        "examples.head(12)"
    ),
    nbf.v4.new_markdown_cell("## 5. Prediction demo"),
    nbf.v4.new_code_cell(
        "from src.predict import predict_text\n"
        "predict_text('I loved this movie, the acting was fantastic and the story kept me interested.')"
    ),
    nbf.v4.new_code_cell(
        "predict_text('The service was slow, the staff were rude, and I will never come back.')"
    ),
    nbf.v4.new_markdown_cell(
        "## 6. Conclusion\n\nThe generated report and website contain the full confusion matrices, "
        "learning curves, per-class metrics and honest model comparison from the same test set."
    ),
]
nb.cells = cells
output = ROOT / "notebooks/SentimentSense_AI.ipynb"
output.parent.mkdir(parents=True, exist_ok=True)
nbf.write(nb, output)
print(output)
