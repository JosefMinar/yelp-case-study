"""Model service: answers "is this review positive?" over HTTP.

It knows nothing about web pages. The web service calls it through the
Kubernetes Service named ``model``.
"""

import os
import socket

import joblib
from fastapi import FastAPI
from pydantic import BaseModel

VERSION = os.environ.get("APP_VERSION", "dev")
MODEL_PATH = os.environ.get("MODEL_PATH", "/app/sentiment.joblib")

app = FastAPI(title="sentiment-model")
# Loaded once at start-up. Until this line finishes the readiness probe fails,
# so Kubernetes sends no traffic to a pod that cannot answer yet.
text_model = joblib.load(MODEL_PATH)["models"]["text"]


class Review(BaseModel):
    """Request body: the review text to score."""

    text: str


@app.get("/healthz")
def healthz() -> dict:
    """Liveness and readiness probe target."""
    return {"status": "ok"}


@app.post("/predict")
def predict(review: Review) -> dict:
    """Score one review and say which pod on which node answered."""
    probability = float(text_model.predict_proba([review.text])[0][1])
    return {
        "sentiment": "positive" if probability >= 0.5 else "negative",
        "probability_positive": round(probability, 4),
        "served_by": {
            "service": "model",
            "version": VERSION,
            "pod": socket.gethostname(),
            "node": os.environ.get("NODE_NAME", "unknown"),
        },
    }
