import numpy as np
from fastapi.testclient import TestClient

from app import app

client = TestClient(app)


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_predict():
    r = client.post("/predict", json={"image": np.zeros((28, 28)).tolist()})
    assert r.status_code == 200
    probs = r.json()["probabilities"]
    assert len(probs) == 10
    assert abs(sum(probs) - 1) < 1e-4


def test_wrong_shape():
    r = client.post("/predict", json={"image": [[0.0] * 28]})
    assert r.status_code == 400
    assert "shape" in r.json()["detail"]


def test_wrong_range():
    r = client.post("/predict", json={"image": np.full((28, 28), 255.0).tolist()})
    assert r.status_code == 400


def test_missing_body():
    r = client.post("/predict", json={})
    assert r.status_code == 400
