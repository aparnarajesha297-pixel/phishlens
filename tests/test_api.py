"""API tests. They run against the bundle in MODEL_DIR (default: ./model); skipped if no bundle yet."""
import os
from pathlib import Path

import pytest

BUNDLE = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parents[1] / "model"))
pytestmark = pytest.mark.skipif(not (BUNDLE / "model.json").exists(), reason="no model bundle built yet")


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    os.environ["PREDICTION_LOG"] = str(tmp_path_factory.mktemp("logs") / "pred.csv")
    from fastapi.testclient import TestClient
    from phishlens.serve import app as app_module
    app_module.LOG_PATH = os.environ["PREDICTION_LOG"]
    return TestClient(app_module.app)


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_model_info(client):
    body = client.get("/model-info").json()
    assert 0 < body["threshold"] < 1


def test_predict_shape(client):
    r = client.post("/predict", json={"url": "http://example.com/", "embedded_urls": ["http://example.com/a.js"]})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] in {"phishing", "benign"}
    assert 0.0 <= body["probability"] <= 1.0
    # main URL "http://example.com/" + the embedded URL (the original URL dedupes onto the main one)
    assert body["n_urls_used"] == 2 and len(body["top_urls"]) <= 3


def test_full_url_is_mapped_to_training_form(client):
    body = client.post("/predict", json={"url": "https://Login.Example.com/verify/account?id=1"}).json()
    urls = [t["url"] for t in body["top_urls"]]
    assert "http://login.example.com/" in urls
    assert "https://login.example.com/verify/account?id=1" in urls


def test_predict_is_deterministic(client):
    req = {"url": "http://login-verify.example.click/", "embedded_urls": []}
    assert client.post("/predict", json=req).json() == client.post("/predict", json=req).json()


def test_main_url_only_and_caps(client):
    r = client.post("/predict", json={"url": "https://a.com/", "embedded_urls": [f"https://b.com/{i}" for i in range(500)]})
    assert r.status_code == 200
    assert r.json()["n_urls_used"] <= 128


@pytest.mark.parametrize("bad", [{}, {"url": "not a url"}, {"url": "http://a.com/", "embedded_urls": "x"}])
def test_bad_input(client, bad):
    assert client.post("/predict", json=bad).status_code == 422


def test_prediction_log_written(client):
    client.post("/predict", json={"url": "http://example.org/"})
    log = Path(os.environ["PREDICTION_LOG"])
    assert log.exists() and "probability" in log.read_text().splitlines()[0]
