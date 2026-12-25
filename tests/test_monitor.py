import json

import numpy as np

from src.triage import config as C
from src.triage import monitor


def test_psi_zero_for_identical_and_large_for_shifted():
    p = [0.25, 0.25, 0.25, 0.25]
    assert monitor.psi(p, p) < 1e-9
    assert monitor.psi(p, [0.85, 0.05, 0.05, 0.05]) > monitor.PSI_ALERT


def test_report_needs_enough_records():
    assert "message" in monitor.report(logs=[], ref=json.loads((C.MODELS_DIR / "reference.json").read_text()))


def test_report_flags_drift_when_text_gets_much_shorter():
    ref = json.loads((C.MODELS_DIR / "reference.json").read_text())
    products = list(ref["product_dist"])
    p_prod = np.array(list(ref["product_dist"].values())); p_prod = p_prod / p_prod.sum()
    p_bin = np.array(ref["word_dist"]); p_bin = p_bin / p_bin.sum()
    edges = ref["word_bins"]
    rng = np.random.default_rng(0)

    def make(n_words_fn):
        return [{"n_words": n_words_fn(), "product": str(rng.choice(products, p=p_prod)),
                 "confidence": 0.8, "latency_ms": 2.0} for _ in range(600)]

    def from_reference():
        b = rng.choice(len(p_bin), p=p_bin)
        return int(rng.integers(edges[b], min(edges[b + 1], 800)))

    same = make(from_reference)                       # same distribution as training -> no alert
    drifted = make(lambda: int(rng.integers(3, 15)))  # suddenly very short complaints -> alert
    assert monitor.report(logs=same, ref=ref)["text_length_status"] == "ok"
    assert monitor.report(logs=drifted, ref=ref)["text_length_status"] == "alert"
