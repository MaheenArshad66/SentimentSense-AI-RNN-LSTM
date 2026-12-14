"""Train the SimpleRNN and LSTM from scratch on identical splits.

Both models share the tokenizer, vocabulary, sequence length, embedding size,
recurrent width, dropout, optimiser, batch size and early-stopping rule. The
only architectural difference is SimpleRNN versus LSTM, which makes the
comparison fair for a university assignment.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.callbacks import CSVLogger, EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (
    BATCH_SIZE,
    DROPOUT_RATE,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    LEARNING_RATE,
    MAX_EPOCHS,
    MAX_SEQUENCE_LENGTH,
    MAX_VOCAB_SIZE,
    MODELS_DIR,
    RECURRENT_UNITS,
    RESULTS_DIR,
    SEED,
)
from src.model_common import (
    build_model,
    encode_texts,
    fit_tokenizer,
    load_splits,
    save_tokenizer,
    set_seeds,
    vocabulary_size,
)


def train_one(kind: str, x_train, y_train, x_val, y_val, vocab_size: int) -> dict:
    set_seeds(SEED)
    model = build_model(kind, vocab_size)
    checkpoint_path = MODELS_DIR / f"{kind}_best.keras"
    callbacks = [
        EarlyStopping(
            monitor="val_accuracy",
            mode="max",
            patience=EARLY_STOPPING_PATIENCE,
            restore_best_weights=True,
            verbose=1,
        ),
        ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-5, verbose=1),
        CSVLogger(str(RESULTS_DIR / f"{kind}_training_log.csv")),
    ]

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=MAX_EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        shuffle=True,
        verbose=2,
    )

    # Save the complete restored-best model and a separate weights file.
    model.save(MODELS_DIR / f"{kind}.keras")
    model.save_weights(MODELS_DIR / f"{kind}.weights.h5")

    summary_lines: list[str] = []
    model.summary(print_fn=summary_lines.append)
    (RESULTS_DIR / f"{kind}_model_summary.txt").write_text("\n".join(summary_lines), encoding="utf-8")

    history_payload = {
        key: [float(value) for value in values] for key, values in history.history.items()
    }
    (RESULTS_DIR / f"{kind}_history.json").write_text(
        json.dumps(history_payload, indent=2), encoding="utf-8"
    )
    result = {
        "model": kind,
        "parameters": int(model.count_params()),
        "epochs_trained": int(len(history.history["loss"])),
        "best_validation_loss": float(min(history.history["val_loss"])),
        "best_validation_accuracy": float(max(history.history["val_accuracy"])),
        "checkpoint": str(checkpoint_path.name),
        "complete_model": f"{kind}.keras",
        "weights": f"{kind}.weights.h5",
    }
    tf.keras.backend.clear_session()
    return result


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    set_seeds(SEED)

    splits = load_splits()
    tokenizer = fit_tokenizer(splits["train"]["clean_text"])
    save_tokenizer(tokenizer)
    vocab_size = vocabulary_size(tokenizer)

    x_train = encode_texts(tokenizer, splits["train"]["clean_text"])
    x_val = encode_texts(tokenizer, splits["validation"]["clean_text"])
    y_train = splits["train"]["label_id"].to_numpy()
    y_val = splits["validation"]["label_id"].to_numpy()

    config = {
        "seed": SEED,
        "vocabulary_size": int(vocab_size),
        "max_vocab_size": MAX_VOCAB_SIZE,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "embedding_dim": EMBEDDING_DIM,
        "recurrent_units": RECURRENT_UNITS,
        "dropout_rate": DROPOUT_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "early_stopping": f"val_accuracy, patience={EARLY_STOPPING_PATIENCE}, restore best weights",
        "optimiser": "Adam",
        "loss": "sparse_categorical_crossentropy",
        "tokenizer_fitted_on": "training split only",
        "models": {},
    }

    for kind in ("simple_rnn", "lstm"):
        print(f"\n===== Training {kind} =====")
        config["models"][kind] = train_one(kind, x_train, y_train, x_val, y_val, vocab_size)

    (RESULTS_DIR / "training_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
