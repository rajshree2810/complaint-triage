"""Shared evaluation helpers."""
from __future__ import annotations

import json
import time

import numpy as np
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report, f1_score,
                             roc_auc_score)


def product_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted")),
    }


def dispute_metrics(y_true, p) -> dict:
    return {
        "pr_auc": float(average_precision_score(y_true, p)),
        "roc_auc": float(roc_auc_score(y_true, p)),
        "base_rate": float(np.mean(y_true)),
    }


def per_class_report(y_true, y_pred) -> dict:
    return classification_report(y_true, y_pred, output_dict=True, zero_division=0)


def ms_per_doc(predict_fn, texts, repeats: int = 3) -> float:
    """Median wall-clock milliseconds per document for a batch predict function."""
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        predict_fn(texts)
        times.append((time.perf_counter() - t0) / len(texts) * 1000)
    return float(np.median(times))


def save_json(obj, path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
