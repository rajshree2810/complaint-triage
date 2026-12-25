"""Inference: load the saved TF-IDF + logistic regression models and score a complaint."""
from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np

from . import config as C
from .data import clean_text

BANDS = ((0.80, "high"), (0.50, "medium"), (0.0, "low"))  # by percentile among validation complaints


class Triager:
    def __init__(self, models_dir=C.MODELS_DIR):
        self.vec = joblib.load(models_dir / "tfidf.joblib")
        self.prod = joblib.load(models_dir / "product_lr.joblib")
        self.disp = joblib.load(models_dir / "dispute_lr.joblib")
        ref_path = models_dir / "reference.json"
        self.ref = json.loads(ref_path.read_text()) if ref_path.exists() else {}
        self._val_scores = np.array(self.ref.get("dispute_val_scores", []))
        self.vocab = np.array(self.vec.get_feature_names_out())

    def _band(self, score: float):
        if self._val_scores.size == 0:
            return None, None
        pct = float((self._val_scores <= score).mean())
        return pct, next(name for cut, name in BANDS if pct >= cut)

    def predict(self, text: str, top_terms: int = 5) -> dict:
        t0 = time.perf_counter()
        x = self.vec.transform([clean_text(text)])
        probs = self.prod.predict_proba(x)[0]
        order = np.argsort(probs)[::-1]
        best = int(order[0])
        contrib = x.multiply(self.prod.coef_[best]).toarray()[0]  # per-term contribution to the winning class
        top = np.argsort(contrib)[::-1][:top_terms]
        score = float(self.disp.predict_proba(x)[0, 1])
        pct, band = self._band(score)
        return {
            "product": str(self.prod.classes_[best]),
            "confidence": float(probs[best]),
            "top_products": [{"product": str(self.prod.classes_[i]), "prob": float(probs[i])} for i in order[:3]],
            "key_terms": [str(self.vocab[i]) for i in top if contrib[i] > 0],
            "dispute_score": score,
            "dispute_percentile": pct,
            "dispute_risk": band,
            "n_words": len(str(text).split()),
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }


def log_prediction(result: dict, text: str, path=C.LOG_PATH) -> None:
    """Append one monitoring record. The raw text is NOT stored, only a short hash."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "text_hash": hashlib.sha256(text.encode()).hexdigest()[:12],
        "n_words": result["n_words"],
        "product": result["product"],
        "confidence": round(result["confidence"], 4),
        "dispute_score": round(result["dispute_score"], 4),
        "latency_ms": round(result["latency_ms"], 2),
    }
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
