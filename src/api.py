"""Optional FastAPI inference service using the saved Keras models.

Run locally from the repository root:
    uvicorn src.api:app --reload --port 8000

The Vercel deployment uses web/api/predict.js with the exported trained
weights because TensorFlow is too large for that serverless environment.
Both services perform real inference with the same trained parameters.
"""

from __future__ import annotations

import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.predict import predict_text

app = FastAPI(title="SentimentSense AI API", version="1.0.0")


class PredictionRequest(BaseModel):
    text: str = Field(min_length=1, max_length=1000)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "models": ["simple_rnn", "lstm"]}


@app.post("/predict")
def predict(request: PredictionRequest) -> dict:
    text = request.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text must not be empty.")
    return {"text": text, "predictions": predict_text(text)}
