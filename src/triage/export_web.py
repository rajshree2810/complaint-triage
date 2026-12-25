"""Export the served model to JSON for the in-browser demo (GitHub Pages), plus parity cases for testing.

The browser demo runs the same TF-IDF + logistic regression model in JavaScript, so no server is needed.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .inference import Triager

SCALE = 1000  # coefficients are stored as integers (value * 1000) to keep the file small


def main():
    vec = joblib.load(C.MODELS_DIR / "tfidf.joblib")
    prod = joblib.load(C.MODELS_DIR / "product_lr.joblib")
    disp = joblib.load(C.MODELS_DIR / "dispute_lr.joblib")
    ref = json.loads((C.MODELS_DIR / "reference.json").read_text())

    vocab = [None] * len(vec.vocabulary_)
    for term, i in vec.vocabulary_.items():
        vocab[i] = term
    model = {
        "scale": SCALE,
        "classes": [str(c) for c in prod.classes_],
        "vocab": "\n".join(vocab),
        "idf": [round(float(x), 4) for x in vec.idf_],
        "coef": [np.round(row * SCALE).astype(int).tolist() for row in prod.coef_],
        "intercept": [round(float(x), 5) for x in prod.intercept_],
        "dispute_coef": np.round(disp.coef_[0] * SCALE).astype(int).tolist(),
        "dispute_intercept": round(float(disp.intercept_[0]), 5),
        "dispute_ref": ref["dispute_val_scores"],
    }
    out = C.ROOT / "docs" / "model.json"
    out.write_text(json.dumps(model, separators=(",", ":")))
    print(f"model.json: {out.stat().st_size / 1e6:.1f} MB")

    # parity cases: what the Python model predicts for real held-out complaints
    t = Triager()
    sample = pd.read_csv(C.ROOT / "tests" / "fixtures" / "sample_complaints.csv").head(150)
    cases = []
    for text in sample.raw_text:
        r = t.predict(text)
        cases.append({"text": text, "product": r["product"], "confidence": r["confidence"],
                      "dispute_score": r["dispute_score"], "key_terms": r["key_terms"]})
    (C.ROOT / "tests" / "fixtures" / "web_parity_cases.json").write_text(json.dumps(cases))
    print("parity cases:", len(cases))

    # a few short, varied example complaints for the demo page
    ex = pd.read_csv(C.ROOT / "tests" / "fixtures" / "sample_complaints.csv")
    ex["n"] = ex.raw_text.str.split().str.len()
    ex = ex[(ex.n >= 40) & (ex.n <= 110)]
    picks = ex.groupby("product").head(1).head(8)
    (C.ROOT / "docs" / "examples.json").write_text(json.dumps(
        [{"label": p, "text": " ".join(str(x).split())} for p, x in zip(picks["product"], picks.raw_text)]))
    print("examples:", list(picks["product"]))


if __name__ == "__main__":
    main()
