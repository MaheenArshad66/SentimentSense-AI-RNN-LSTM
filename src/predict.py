"""Command-line prediction with the saved Keras models.

Example:
    python -m src.predict "I loved this movie, it was fantastic"
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import LABEL_NAMES, MODELS_DIR
from src.model_common import encode_texts, load_tokenizer


def predict_text(text: str) -> dict:
    tokenizer = load_tokenizer()
    encoded = encode_texts(tokenizer, [text])
    output = {}
    for kind in ("simple_rnn", "lstm"):
        model = tf.keras.models.load_model(MODELS_DIR / f"{kind}.keras")
        probabilities = model.predict(encoded, verbose=0)[0]
        best = int(np.argmax(probabilities))
        output[kind] = {
            "label": LABEL_NAMES[best],
            "confidence_percent": round(float(probabilities[best]) * 100, 2),
            "probabilities": {
                label: round(float(probabilities[idx]), 6)
                for idx, label in enumerate(LABEL_NAMES)
            },
        }
        tf.keras.backend.clear_session()
    return output


if __name__ == "__main__":
    sentence = " ".join(sys.argv[1:]).strip()
    if not sentence:
        raise SystemExit('Usage: python -m src.predict "your English sentence"')
    print(predict_text(sentence))
