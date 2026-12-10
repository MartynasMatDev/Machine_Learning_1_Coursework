"""API testai: python -m pytest backend/tests (iš projekto šaknies)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app.main import app

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_models_ranked(client):
    d = client.get("/api/models").json()
    ids = {m["id"] for m in d["models"]}
    assert {"nn_main", "nn_be_nuotrauku", "v1_ensemble", "v2_ensemble", "v3_ensemble"} <= ids
    assert d["primary"] == "nn_main" and d["most_accurate"] == "v3_ensemble"
    assert client.get("/api/models/nn_main").json()["live"] is True
    assert client.get("/api/models/nope").status_code == 404


def test_live_stats_match_report(client):
    s = client.get("/api/stats").json()
    assert s["n"] == 1799
    assert abs(s["metrics"]["MAPE"] - 24.15) < 0.05           # reports/results.csv
    assert s["blind_metrics"]["MAPE"] > s["metrics"]["MAPE"]   # nuotraukos padeda
    assert sum(v["n"] for v in s["segments"].values()) == 1799


def test_challenge_hides_price(client):
    r = client.get("/api/challenge/round", params={"seed": 1}).json()
    assert "actual" not in r and "prediction" not in r
    full = client.get(f"/api/test-properties/{r['reference']}").json()
    assert full["actual"] > 0 and full["prediction"]["price"] > 0
    assert client.get("/api/challenge/round", params={"segment": "bad"}).status_code == 422


def test_predict_example(client):
    item = json.loads((ROOT / "examples" / "objektas.json").read_text(encoding="utf-8"))
    r = client.post("/api/predict", json=item)
    assert r.status_code == 200
    d = r.json()
    p = d["prediction"]
    assert p["price_low"] < p["price"] < p["price_high"]
    assert 100_000 < p["price"] < 5_000_000
    assert len(d["explain"]["area_curve"]) == 9
    curve = [c["price"] for c in d["explain"]["area_curve"]]
    assert curve[-1] > curve[0]                                # didesnis plotas — brangiau


def test_predict_validation(client):
    assert client.post("/api/predict", json={"location": "x"}).status_code == 422
    assert client.post("/api/predict", json={"location": "Marbella", "title": "Plot", "indoor": -5}).status_code == 422


def test_batch(client):
    items = [{"location": "Estepona, Costa del Sol", "title": f"{b} Bedroom Apartment", "bedrooms": b, "indoor": 60 + 30 * b}
             for b in (1, 2, 3)]
    out = client.post("/api/predict/batch", json=items).json()
    assert len(out) == 3 and out[0]["price"] < out[2]["price"]


def test_predict_model_fallback(client):
    item = {"location": "Estepona, Costa del Sol", "title": "2 Bedroom Apartment", "bedrooms": 2, "indoor": 90}
    d = client.post("/api/predict", params={"model": "v3_ensemble"}, json=item).json()
    assert d["model"] == "nn_main" and d["fallback"] is True           # v3 svorių repozitorijoje nėra
    d = client.post("/api/predict", params={"model": "nn_main"}, json=item).json()
    assert d["fallback"] is False
    assert "nn_main" in client.get("/api/options").json()["available_models"]
