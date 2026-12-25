"""Baseline: TF-IDF + logistic regression for product category and dispute risk."""
from __future__ import annotations

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from . import config as C
from .evaluate import dispute_metrics, ms_per_doc, per_class_report, product_metrics, save_json


def load_splits():
    return [pd.read_csv(C.PROCESSED_DIR / f"{n}.csv.gz") for n in ("train", "val", "test")]


def main():
    tr, va, te = load_splits()
    mlflow.set_tracking_uri(f"sqlite:///{C.ROOT / 'mlflow.db'}")
    mlflow.set_experiment("complaint-triage")

    vec = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=100_000, sublinear_tf=True, dtype=np.float32)
    Xtr, Xva, Xte = vec.fit_transform(tr.text), vec.transform(va.text), vec.transform(te.text)

    # --- tune C for the product model on the validation set only
    best = None
    for c in (1.0, 5.0, 20.0):
        m = LogisticRegression(C=c, max_iter=300, class_weight="balanced")
        m.fit(Xtr, tr["product"])
        f1 = product_metrics(va["product"], m.predict(Xva))["macro_f1"]
        print(f"product LR C={c}: val macro-F1 {f1:.4f}")
        if best is None or f1 > best[0]:
            best = (f1, c, m)
    _, best_c, prod = best

    # --- dispute-risk model
    best_d = None
    for c in (0.3, 1.0, 3.0):
        d = LogisticRegression(C=c, max_iter=300, class_weight="balanced")
        d.fit(Xtr, tr["disputed"])
        pr = dispute_metrics(va["disputed"], d.predict_proba(Xva)[:, 1])["pr_auc"]
        print(f"dispute LR C={c}: val PR-AUC {pr:.4f}")
        if best_d is None or pr > best_d[0]:
            best_d = (pr, c, d)
    _, best_dc, disp = best_d

    # --- final one-time test evaluation
    pred = prod.predict(Xte)
    res = {
        "model": "tfidf_logreg",
        "product": product_metrics(te["product"], pred),
        "dispute": dispute_metrics(te["disputed"], disp.predict_proba(Xte)[:, 1]),
        "ms_per_doc": ms_per_doc(lambda t: prod.predict(vec.transform(t)), te.text.tolist()[:500]),
        "chosen": {"product_C": best_c, "dispute_C": best_dc},
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "per_class": per_class_report(te["product"], pred),
    }
    print({k: res[k] for k in ("product", "dispute", "ms_per_doc", "chosen")})

    with mlflow.start_run(run_name="tfidf_logreg"):
        mlflow.log_params(res["chosen"])
        mlflow.log_metrics({f"test_{k}": v for k, v in res["product"].items()})
        mlflow.log_metrics({f"test_dispute_{k}": v for k, v in res["dispute"].items()})
        mlflow.log_metric("ms_per_doc", res["ms_per_doc"])

    C.MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(vec, C.MODELS_DIR / "tfidf.joblib", compress=3)
    joblib.dump(prod, C.MODELS_DIR / "product_lr.joblib", compress=3)
    joblib.dump(disp, C.MODELS_DIR / "dispute_lr.joblib", compress=3)
    save_json(res, C.REPORTS_DIR / "metrics_tfidf_logreg.json")


if __name__ == "__main__":
    main()
