"""Shared preprocessing and model builders for the RNN/LSTM comparison."""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import (
    DATA_DIR,
    DROPOUT_RATE,
    EMBEDDING_DIM,
    LABEL_NAMES,
    MAX_SEQUENCE_LENGTH,
    MAX_VOCAB_SIZE,
    MODELS_DIR,
    LEARNING_RATE,
    RECURRENT_UNITS,
    SEED,
)
from src.text_utils import clean_text


def set_seeds(seed: int = SEED) -> None:
    """Make data order and weight initialisation as reproducible as possible."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def load_splits() -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_csv(DATA_DIR / f"{name}.csv")
        for name in ("train", "validation", "test")
    }


def fit_tokenizer(train_texts: pd.Series) -> Tokenizer:
    """Fit the vocabulary on training text only to prevent data leakage."""
    tokenizer = Tokenizer(num_words=MAX_VOCAB_SIZE, oov_token="<OOV>")
    tokenizer.fit_on_texts(train_texts.astype(str))
    return tokenizer


def encode_texts(tokenizer: Tokenizer, texts) -> np.ndarray:
    sequences = tokenizer.texts_to_sequences([clean_text(str(text)) for text in texts])
    # Pre-padding places the real words at the end, so the final recurrent
    # state is produced immediately after the sentence rather than after pads.
    return pad_sequences(
        sequences,
        maxlen=MAX_SEQUENCE_LENGTH,
        padding="pre",
        truncating="pre",
    )


def vocabulary_size(tokenizer: Tokenizer) -> int:
    """Embedding rows needed for the capped tokenizer vocabulary."""
    return min(MAX_VOCAB_SIZE, len(tokenizer.word_index) + 1)


def build_model(kind: str, vocab_size: int) -> tf.keras.Model:
    """Build Embedding -> SimpleRNN/LSTM -> Dropout -> Dense(Softmax)."""
    if kind not in {"simple_rnn", "lstm"}:
        raise ValueError(f"Unknown model kind: {kind}")

    recurrent_kwargs = {
        "units": RECURRENT_UNITS,
        "dropout": 0.10,
        "recurrent_dropout": 0.10,
        "use_bias": False,
        "kernel_regularizer": tf.keras.regularizers.l2(1e-4),
        "recurrent_regularizer": tf.keras.regularizers.l2(1e-4),
    }
    recurrent = (
        layers.SimpleRNN(name="simple_rnn", **recurrent_kwargs)
        if kind == "simple_rnn"
        else layers.LSTM(name="lstm", **recurrent_kwargs)
    )
    model = models.Sequential(
        [
            layers.Input(shape=(MAX_SEQUENCE_LENGTH,), name="token_ids"),
            layers.Embedding(
                input_dim=vocab_size,
                output_dim=EMBEDDING_DIM,
                mask_zero=True,
                name="embedding",
            ),
            recurrent,
            layers.Dropout(DROPOUT_RATE, name="dropout"),
            layers.Dense(len(LABEL_NAMES), activation="softmax", name="sentiment_output"),
        ],
        name=f"sentimentsense_{kind}",
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_tokenizer(tokenizer: Tokenizer) -> Path:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    path = MODELS_DIR / "tokenizer.json"
    payload = {
        "num_words": MAX_VOCAB_SIZE,
        "oov_token": "<OOV>",
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "label_names": LABEL_NAMES,
        "word_index": tokenizer.word_index,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def load_tokenizer() -> Tokenizer:
    payload = json.loads((MODELS_DIR / "tokenizer.json").read_text(encoding="utf-8"))
    tokenizer = Tokenizer(num_words=payload["num_words"], oov_token=payload["oov_token"])
    tokenizer.word_index = {word: int(index) for word, index in payload["word_index"].items()}
    tokenizer.index_word = {index: word for word, index in tokenizer.word_index.items()}
    return tokenizer
