"""Compare Keras probabilities with the JavaScript serverless inference.

Run after training, evaluation and web-weight export:
    .venv/bin/python scripts/verify_web_inference.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import LABEL_NAMES, MODELS_DIR
from src.model_common import encode_texts, load_tokenizer

SAMPLES = [
    "I loved this movie, the acting was fantastic and the story kept me interested.",
    "The service was slow, the staff were rude, and I will never come back.",
    "The meeting is scheduled for Tuesday at ten in the morning.",
    "This is not good at all, I am really disappointed with the result.",
    "What a wonderful day, I feel happy and grateful.",
]


def javascript_predictions() -> dict:
    script = """
const { predict } = require('./web/api/_inference');
const samples = JSON.parse(process.argv[1]);
const output = {};
for (const model of ['simple_rnn', 'lstm']) {
  output[model] = samples.map((text) => predict(model, text).probabilities);
}
console.log(JSON.stringify(output));
"""
    completed = subprocess.run(
        ["node", "-e", script, json.dumps(SAMPLES)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(completed.stdout)


def main() -> None:
    tokenizer = load_tokenizer()
    encoded = encode_texts(tokenizer, SAMPLES)
    js = javascript_predictions()
    report = {}
    for kind in ("simple_rnn", "lstm"):
        model = tf.keras.models.load_model(MODELS_DIR / f"{kind}.keras")
        keras_probs = model.predict(encoded, verbose=0)
        js_probs = np.array(
            [[row[label] for label in LABEL_NAMES] for row in js[kind]], dtype=float
        )
        max_difference = float(np.max(np.abs(keras_probs - js_probs)))
        report[kind] = {
            "samples": len(SAMPLES),
            "max_probability_difference": max_difference,
            "passed": bool(max_difference < 0.002),
        }
        tf.keras.backend.clear_session()
    output_path = ROOT / "results" / "web_inference_verification.json"
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not all(item["passed"] for item in report.values()):
        raise SystemExit("JavaScript inference does not match Keras closely enough.")


if __name__ == "__main__":
    main()
