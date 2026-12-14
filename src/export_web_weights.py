"""Export trained Keras weights for the Vercel Node.js inference API.

TensorFlow is too large for a small serverless function, so the deployed API
loads these exact trained weights and performs the same SimpleRNN/LSTM
forward pass in JavaScript. The verification script compares JavaScript and
Keras probabilities on sample sentences; predictions are never hardcoded.
"""

from __future__ import annotations

import base64
import gzip
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import LABEL_NAMES, MAX_SEQUENCE_LENGTH, MODELS_DIR, RESULTS_DIR, WEB_DIR
from src.model_common import load_tokenizer, vocabulary_size


def rounded(array: np.ndarray) -> list:
    return np.round(array.astype(np.float64), 6).tolist()


def export_model(kind: str) -> dict:
    model = tf.keras.models.load_model(MODELS_DIR / f"{kind}.keras")
    embedding = model.get_layer("embedding").get_weights()[0]
    recurrent_layer = model.get_layer("simple_rnn" if kind == "simple_rnn" else "lstm")
    recurrent_weights = recurrent_layer.get_weights()
    kernel, recurrent_kernel = recurrent_weights[:2]
    if len(recurrent_weights) > 2:
        bias = recurrent_weights[2]
    else:
        bias = np.zeros(recurrent_kernel.shape[1], dtype=np.float32)
    # Keras mask_zero=True makes the padding embedding output zero.
    embedding = embedding.copy()
    embedding[0] = 0
    dense_kernel, dense_bias = model.get_layer("sentiment_output").get_weights()
    payload = {
        "embedding": rounded(embedding),
        "kernel": rounded(kernel),
        "recurrent_kernel": rounded(recurrent_kernel),
        "bias": rounded(bias),
        "dense_kernel": rounded(dense_kernel),
        "dense_bias": rounded(dense_bias),
    }
    tf.keras.backend.clear_session()
    return payload


def main() -> None:
    tokenizer = load_tokenizer()
    vocab_size = vocabulary_size(tokenizer)
    word_index = {
        word: int(index)
        for word, index in tokenizer.word_index.items()
        if int(index) < vocab_size
    }
    payload = {
        "label_names": LABEL_NAMES,
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "oov_index": int(tokenizer.word_index["<OOV>"]),
        "word_index": word_index,
        "models": {kind: export_model(kind) for kind in ("simple_rnn", "lstm")},
    }
    # Gzip keeps the exact exported weights compact. The compressed payload is
    # split into small base64 text chunks so it can be published through
    # text-only repository routes; _inference.js decodes and reassembles them
    # before decompression.
    compressed = gzip.compress(json.dumps(payload).encode("utf-8"), compresslevel=9, mtime=0)
    for old_chunk in WEB_DIR.glob("model_weights.part*"):
        old_chunk.unlink()
    chunk_size = 80_000
    for index in range(0, len(compressed), chunk_size):
        chunk = compressed[index : index + chunk_size]
        encoded = base64.b64encode(chunk).decode("ascii")
        (WEB_DIR / f"model_weights.part{index // chunk_size:02d}.b64").write_text(encoded)

    assets = WEB_DIR / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(RESULTS_DIR / "evaluation_results.json", assets / "metrics.json")
    for plot in (RESULTS_DIR / "plots").glob("*.png"):
        shutil.copyfile(plot, assets / plot.name)
        encoded_plot = base64.b64encode(plot.read_bytes()).decode("ascii")
        (assets / f"{plot.name}.b64").write_text(encoded_plot)
    print(f"Exported web weights for vocabulary size {vocab_size}.")


if __name__ == "__main__":
    main()
