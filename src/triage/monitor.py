"""Drift monitoring: compare logged live predictions against training-time reference statistics."""
from __future__ import annotations

import json

import numpy as np

from . import config as C

PSI_WARN, PSI_ALERT = 0.10, 0.25


def psi(expected, actual, eps: float = 1e-4) -> float:
    """Population Stability Index between two distributions (same bins)."""
    e = np.clip(np.asarray(expected, float), eps, None)
    a = np.clip(np.asarray(actual, float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def load_logs(path=C.LOG_PATH):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def status(value: float) -> str:
    return "alert" if value >= PSI_ALERT else "warn" if value >= PSI_WARN else "ok"


def report(logs=None, ref=None, min_records: int = 100) -> dict:
    logs = load_logs() if logs is None else logs
    ref = ref or json.loads((C.MODELS_DIR / "reference.json").read_text())
    out = {"n_records": len(logs)}
    if len(logs) < min_records:
        out["message"] = f"Need at least {min_records} logged predictions for a stable drift estimate."
        return out
    words = np.array([r["n_words"] for r in logs])
    live_w = np.histogram(words, bins=ref["word_bins"])[0] / len(words)
    prods = sorted(ref["product_dist"])
    live_p = [sum(r["product"] == p for r in logs) / len(logs) for p in prods]
    psi_w, psi_p = psi(ref["word_dist"], live_w), psi([ref["product_dist"][p] for p in prods], live_p)
    conf = float(np.mean([r["confidence"] for r in logs]))
    out.update({
        "psi_text_length": psi_w, "text_length_status": status(psi_w),
        "psi_product_mix": psi_p, "product_mix_status": status(psi_p),
        "mean_confidence": conf, "median_latency_ms": float(np.median([r["latency_ms"] for r in logs])),
    })
    out["overall"] = max((out["text_length_status"], out["product_mix_status"]), key=["ok", "warn", "alert"].index)
    return out


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
