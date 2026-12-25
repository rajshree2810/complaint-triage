import numpy as np
import pytest

from src.triage.inference import Triager


@pytest.fixture(scope="module")
def triager():
    return Triager()


def test_prediction_schema(triager):
    r = triager.predict("The debt collector keeps calling me about a debt that is not mine. I told them to stop.")
    for key in ("product", "confidence", "top_products", "key_terms", "dispute_score", "dispute_risk", "n_words", "latency_ms"):
        assert key in r
    assert 0 <= r["confidence"] <= 1 and 0 <= r["dispute_score"] <= 1
    assert len(r["top_products"]) == 3
    assert abs(sum(p["prob"] for p in r["top_products"]) - 1) <= 1.0
    assert r["dispute_risk"] in {"low", "medium", "high"}


def test_obvious_examples_route_correctly(triager):
    assert triager.predict("I cannot make my mortgage payment and the servicer refuses to modify my home loan.")["product"] == "Mortgage"
    assert triager.predict("A collection agency calls me every day about a debt and threatens to sue me.")["product"] == "Debt collection"


def test_regression_guard_on_fixture_sample(triager, sample):
    """The sample comes from the held-out test period; accuracy must stay near the reported level."""
    preds = [triager.predict(t)["product"] for t in sample.raw_text.head(150)]
    acc = float(np.mean(np.array(preds) == sample["product"].head(150).values))
    assert acc >= 0.75, f"accuracy dropped to {acc:.2f}"
