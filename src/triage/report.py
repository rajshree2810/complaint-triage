"""Build figures and a results table from the saved metrics and the test set."""
from __future__ import annotations

import json

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix

from . import config as C
from .train_baseline import load_splits


def main():
    _, _, te = load_splits()
    vec, prod = joblib.load(C.MODELS_DIR / "tfidf.joblib"), joblib.load(C.MODELS_DIR / "product_lr.joblib")
    pred = prod.predict(vec.transform(te.text))
    labels = list(prod.classes_)

    cm = confusion_matrix(te["product"], pred, labels=labels, normalize="true")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    for i in range(len(labels)):
        for j in range(len(labels)):
            if cm[i, j] >= 0.05:
                ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if cm[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Product confusion matrix (test set, row-normalised)")
    fig.colorbar(im, fraction=0.04); fig.tight_layout()
    C.REPORTS_DIR.mkdir(exist_ok=True)
    fig.savefig(C.REPORTS_DIR / "confusion_matrix.png", dpi=150); plt.close(fig)

    # per-class F1 for every model that has a per-class report
    rows = {}
    for f in sorted(C.REPORTS_DIR.glob("metrics_*.json")):
        m = json.loads(f.read_text())
        if m.get("per_class"):
            rows[m["model"]] = {c: m["per_class"][c]["f1-score"] for c in labels if c in m["per_class"]}
    pc = pd.DataFrame(rows)
    support = te["product"].value_counts()
    pc.insert(0, "test_support", [int(support.get(c, 0)) for c in pc.index])
    pc.round(3).to_csv(C.REPORTS_DIR / "per_class_f1.csv")
    fig, ax = plt.subplots(figsize=(8.5, 4.5))
    pc.drop(columns="test_support").plot.bar(ax=ax, width=0.8)
    ax.set_ylabel("F1 on test set"); ax.set_title("Per-category F1 by model"); ax.set_ylim(0, 1)
    plt.xticks(rotation=45, ha="right", fontsize=8); fig.tight_layout()
    fig.savefig(C.REPORTS_DIR / "per_class_f1.png", dpi=150); plt.close(fig)
    print(pc.round(3).to_string())


if __name__ == "__main__":
    main()
