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
    assert ids == {"nn_main", "nn_be_nuotrauku", "baseline_rf"}             # be ansamblių
    assert d["primary"] == "nn_main" and d["most_accurate"] == "nn_main"
    assert client.get("/api/models/nn_main").json()["live"] is True
    assert client.get("/api/models/nope").status_code == 404


def test_live_stats_match_report(client):
    s = client.get("/api/stats").json()
    assert s["n"] == 1799
    main = s["models"]["nn_main"]
    assert abs(main["metrics"]["MAPE"] - 24.15) < 0.05         # reports/results.csv
    assert sum(v["n"] for v in main["segments"].values()) == 1799
    ref = s["models"].get("nn_be_nuotrauku")
    if ref:                                                    # svoriai models/nn_be_nuotrauku/
        assert ref["metrics"]["MAPE"] > main["metrics"]["MAPE"]  # nuotraukos padeda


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
    d = client.post("/api/predict", params={"model": "nezinomas"}, json=item).json()
    assert d["model"] == "nn_main" and d["fallback"] is True           # nežinomas modelis → pagrindinis
    d = client.post("/api/predict", params={"model": "nn_main"}, json=item).json()
    assert d["fallback"] is False
    assert "nn_main" in client.get("/api/options").json()["available_models"]


def test_predict_with_images(client, tmp_path):
    if not client.get("/api/options").json()["images_enabled"]:
        pytest.skip("nėra models/clip/clip_vision.onnx (python models/download_data.py --clip)")
    from PIL import Image
    a, b = tmp_path / "a.jpg", tmp_path / "b.png"
    Image.new("RGB", (320, 240), (30, 120, 200)).save(a)
    Image.new("RGB", (320, 240), (40, 160, 60)).save(b)
    item = {"location": "Marbella, Costa del Sol", "title": "3 Bedroom Apartment", "bedrooms": 3, "indoor": 120}
    files = [("images", ("a.jpg", a.read_bytes(), "image/jpeg")),
             ("images", ("b.png", b.read_bytes(), "application/octet-stream"))]   # tipas pagal plėtinį
    r = client.post("/api/predict/images", data={"data": json.dumps(item)}, files=files)
    assert r.status_code == 200, r.text
    assert r.json()["used_images"] == 2 and r.json()["image_highlights"]
