"""Evaluate both saved models once on the same untouched test set.

This script reloads the complete Keras models from disk, verifies that the
separate weights files can also be loaded into freshly built architectures,
and writes every metric, plot and example prediction used by the report,
slides and website. No result is typed by hand.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import LABEL_NAMES, MODELS_DIR, PLOTS_DIR, RESULTS_DIR
from src.model_common import build_model, encode_texts, load_splits, load_tokenizer, vocabulary_size

DISPLAY_NAMES = {"simple_rnn": "SimpleRNN", "lstm": "LSTM"}


def metric_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    macro = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(y_true, y_pred, average="weighted", zero_division=0)
    per_class = precision_recall_fscore_support(y_true, y_pred, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_precision": float(weighted[0]),
        "weighted_recall": float(weighted[1]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            label: {
                "precision": float(per_class[0][idx]),
                "recall": float(per_class[1][idx]),
                "f1": float(per_class[2][idx]),
                "support": int(per_class[3][idx]),
            }
            for idx, label in enumerate(LABEL_NAMES)
        },
    }


def plot_confusion(kind: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Purples",
        xticklabels=[name.title() for name in LABEL_NAMES],
        yticklabels=[name.title() for name in LABEL_NAMES],
    )
    plt.title(f"{DISPLAY_NAMES[kind]} confusion matrix (test set)")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / f"{kind}_confusion_matrix.png", dpi=220)
    plt.close()


def plot_curves(kind: str, history: dict) -> None:
    epochs = range(1, len(history["loss"]) + 1)
    for metric, title, filename in (
        ("accuracy", "Accuracy", f"{kind}_accuracy_curves.png"),
        ("loss", "Loss", f"{kind}_loss_curves.png"),
    ):
        plt.figure(figsize=(8, 5))
        plt.plot(epochs, history[metric], marker="o", label=f"Training {metric}")
        plt.plot(epochs, history[f"val_{metric}"], marker="o", label=f"Validation {metric}")
        plt.title(f"{DISPLAY_NAMES[kind]} training and validation {title.lower()}")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.legend()
        plt.grid(alpha=0.25)
        plt.tight_layout()
        plt.savefig(PLOTS_DIR / filename, dpi=220)
        plt.close()


def plot_comparison(results: dict) -> None:
    metrics = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]
    labels = ["Accuracy", "Precision", "Recall", "F1-score"]
    x = np.arange(len(metrics))
    width = 0.36
    plt.figure(figsize=(9, 5.5))
    for offset, kind in enumerate(("simple_rnn", "lstm")):
        values = [results[kind]["metrics"][metric] for metric in metrics]
        bars = plt.bar(x + (offset - 0.5) * width, values, width, label=DISPLAY_NAMES[kind])
        for bar, value in zip(bars, values):
            plt.text(bar.get_x() + bar.get_width() / 2, value + 0.015, f"{value:.3f}", ha="center", fontsize=9)
    plt.xticks(x, labels)
    plt.ylim(0, 1.08)
    plt.ylabel("Score")
    plt.title("SimpleRNN vs LSTM on the held-out test set")
    plt.legend()
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "model_comparison.png", dpi=220)
    plt.close()


def main() -> None:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    test_df = splits["test"].reset_index(drop=True)
    tokenizer = load_tokenizer()
    x_test = encode_texts(tokenizer, test_df["clean_text"])
    y_test = test_df["label_id"].to_numpy()

    results: dict = {}
    predictions: dict[str, np.ndarray] = {}
    probabilities: dict[str, np.ndarray] = {}

    for kind in ("simple_rnn", "lstm"):
        model = tf.keras.models.load_model(MODELS_DIR / f"{kind}.keras")
        probs = model.predict(x_test, batch_size=64, verbose=0)
        pred = np.argmax(probs, axis=1)
        probabilities[kind] = probs
        predictions[kind] = pred

        # Independently verify the weights-only file loads and predicts.
        fresh_model = build_model(kind, vocabulary_size(tokenizer))
        fresh_model.load_weights(MODELS_DIR / f"{kind}.weights.h5")
        weights_probs = fresh_model.predict(x_test[:5], batch_size=64, verbose=0)
        max_difference = float(np.max(np.abs(weights_probs - probs[:5])))

        history = json.loads((RESULTS_DIR / f"{kind}_history.json").read_text(encoding="utf-8"))
        report = classification_report(
            y_test, pred, target_names=LABEL_NAMES, digits=4, zero_division=0
        )
        (RESULTS_DIR / f"{kind}_classification_report.txt").write_text(report, encoding="utf-8")
        plot_confusion(kind, y_test, pred)
        plot_curves(kind, history)

        results[kind] = {
            "display_name": DISPLAY_NAMES[kind],
            "parameters": int(model.count_params()),
            "epochs_trained": int(len(history["loss"])),
            "best_validation_accuracy": float(max(history["val_accuracy"])),
            "best_validation_loss": float(min(history["val_loss"])),
            "test_loss": float(model.evaluate(x_test, y_test, batch_size=64, verbose=0)[0]),
            "metrics": metric_bundle(y_test, pred),
            "confusion_matrix": confusion_matrix(y_test, pred, labels=[0, 1, 2]).tolist(),
            "weights_reload_max_probability_difference": max_difference,
        }
        tf.keras.backend.clear_session()

    plot_comparison(results)

    # Twelve real held-out examples, balanced across the true classes.
    # Prefer short, readable examples for the report while keeping them untouched
    # test rows; selection does not change any metric.
    example_rows = []
    for label_id, label in enumerate(LABEL_NAMES):
        candidates = [
            int(idx)
            for idx in np.where(y_test == label_id)[0]
            if 35 <= len(str(test_df.loc[idx, "text"])) <= 150
            and "@user" not in str(test_df.loc[idx, "text"]).lower()
            and "http" not in str(test_df.loc[idx, "text"]).lower()
            and not any(
                word in str(test_df.loc[idx, "text"]).lower()
                for word in ("shit", "fuck", "bitch", "damn")
            )
        ]
        candidates.sort(key=lambda idx: abs(len(str(test_df.loc[idx, "text"])) - 85))
        indices = candidates[:4]
        for idx in indices:
            row = {
                "text": test_df.loc[idx, "text"],
                "true_label": label,
            }
            for kind in ("simple_rnn", "lstm"):
                pred_id = int(predictions[kind][idx])
                row[f"{kind}_prediction"] = LABEL_NAMES[pred_id]
                row[f"{kind}_confidence_percent"] = round(float(probabilities[kind][idx][pred_id]) * 100, 2)
                row[f"{kind}_correct"] = bool(pred_id == label_id)
            example_rows.append(row)
    examples = pd.DataFrame(example_rows)
    examples.to_csv(RESULTS_DIR / "example_predictions.csv", index=False)
    results["example_predictions"] = example_rows
    results["test_examples"] = int(len(test_df))
    results["label_names"] = LABEL_NAMES

    (RESULTS_DIR / "evaluation_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v["metrics"] for k, v in results.items() if isinstance(v, dict) and "metrics" in v}, indent=2))


if __name__ == "__main__":
    main()
