import pytest
from fastapi.testclient import TestClient

from src.triage import api


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(api, "log_prediction", lambda *a, **k: None)   # keep tests from writing logs
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_predict_ok(client):
    r = client.post("/predict", json={"text": "My credit report shows an account that is not mine and the bureau will not fix it."})
    assert r.status_code == 200
    body = r.json()
    assert body["product"] and 0 <= body["confidence"] <= 1


def test_predict_rejects_too_short(client):
    assert client.post("/predict", json={"text": "bad"}).status_code == 422


def test_predict_rejects_missing_field(client):
    assert client.post("/predict", json={}).status_code == 422


def test_monitor_endpoint_returns_json(client):
    assert client.get("/monitor").status_code == 200
