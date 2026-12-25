"""FastAPI service: POST /predict, GET /health, GET /monitor."""
from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import monitor
from .inference import Triager, log_prediction

app = FastAPI(title="Complaint Triage API", version="1.0.0",
              description="Predicts product category and dispute risk for a consumer financial complaint.")


@lru_cache(maxsize=1)
def get_triager() -> Triager:
    return Triager()


class ComplaintIn(BaseModel):
    text: str = Field(..., min_length=20, max_length=20_000, description="The complaint narrative")


class ProductProb(BaseModel):
    product: str
    prob: float


class TriageOut(BaseModel):
    product: str
    confidence: float
    top_products: list[ProductProb]
    key_terms: list[str]
    dispute_score: float
    dispute_percentile: float | None
    dispute_risk: str | None
    n_words: int
    latency_ms: float


@app.get("/health")
def health():
    try:
        get_triager()
    except Exception as exc:  # model files missing or unreadable
        raise HTTPException(status_code=503, detail=f"model not loaded: {exc}")
    return {"status": "ok"}


@app.post("/predict", response_model=TriageOut)
def predict(body: ComplaintIn):
    if len(body.text.split()) < 5:
        raise HTTPException(status_code=422, detail="Complaint must contain at least 5 words.")
    result = get_triager().predict(body.text)
    log_prediction(result, body.text)
    return result


@app.get("/monitor")
def drift():
    return monitor.report()
