"""PhishLens API.

POST /predict      score one page from its main URL and embedded URLs
GET  /health       liveness + model version
GET  /model-info   threshold, training data, release-gate metrics
GET  /docs         interactive docs (FastAPI)
"""
from __future__ import annotations

import csv
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .predictor import Predictor

BUNDLE = os.environ.get("MODEL_DIR", str(Path(__file__).resolve().parents[3] / "model"))
LOG_PATH = os.environ.get("PREDICTION_LOG", "logs/predictions.csv")
MAX_URLS, MAX_URL_CHARS = 2000, 2048

app = FastAPI(title="PhishLens", version="0.1.0",
              description="Page-level phishing detection from a page's main URL and embedded URLs.")
_predictor: Predictor | None = None


def predictor() -> Predictor:
    global _predictor
    if _predictor is None:
        _predictor = Predictor(BUNDLE)
    return _predictor


class PageIn(BaseModel):
    url: str = Field(..., max_length=MAX_URL_CHARS, examples=["http://secure-login.example-bank.co/verify"])
    embedded_urls: list[str] = Field(default_factory=list, max_length=MAX_URLS,
                                     examples=[["http://cdn.example.com/a.js", "http://203.0.113.9/form.php"]])


def _log(req: PageIn, res: dict, ms: float):
    """Log features for monitoring, not full URLs (query strings can hold personal data)."""
    path = Path(LOG_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    host = urlsplit(req.url).hostname or ""
    row = {
        "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model_version": res["model_version"], "probability": res["probability"], "label": res["label"],
        "n_urls": res["n_urls_used"], "main_url_len": len(req.url), "host": host,
        "is_https": req.url.lower().startswith("https://"),
        "host_is_ip": host.replace(".", "").isdigit(),
        "digit_share": round(sum(ch.isdigit() for ch in req.url) / max(1, len(req.url)), 4),
        "latency_ms": round(ms, 1),
    }
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


DEMO_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>PhishLens demo</title>
<style>body{font-family:system-ui,sans-serif;max-width:720px;margin:40px auto;padding:0 16px;color:#222}
textarea,input{width:100%;font-family:monospace;padding:6px;box-sizing:border-box}button{padding:8px 16px;margin-top:8px}
pre{background:#f4f4f4;padding:12px;white-space:pre-wrap}</style></head><body>
<h2>PhishLens</h2><p>Page-level phishing check from a page's URLs. API docs at <a href="/docs">/docs</a>.</p>
<label>Main URL</label><input id="u" value="http://verify-id.example-bank.click/confirm">
<label>Embedded URLs (one per line)</label><textarea id="e" rows="6">http://verify-id.example-bank.click/otp
http://verify-id.example-bank.click/card/update</textarea>
<button onclick="go()">Check page</button><pre id="out"></pre>
<script>async function go(){const r=await fetch('/predict',{method:'POST',headers:{'content-type':'application/json'},
body:JSON.stringify({url:document.getElementById('u').value,embedded_urls:document.getElementById('e').value.split('\\n').filter(x=>x.trim())})});
document.getElementById('out').textContent=JSON.stringify(await r.json(),null,2)}</script></body></html>"""


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def demo():
    return DEMO_HTML


@app.get("/health")
def health():
    return {"status": "ok", "model_version": predictor().card.get("version", "unknown")}


@app.get("/model-info")
def model_info():
    card = predictor().card
    keys = ("version", "status", "threshold", "operating_point", "trained_on", "test_metrics_at_threshold",
            "release_gate", "paper")
    return {k: card[k] for k in keys if k in card}


@app.post("/predict")
def predict(page: PageIn):
    if "://" not in page.url:
        raise HTTPException(422, "url must be absolute, e.g. https://example.com/")
    t0 = time.perf_counter()
    res = predictor().predict(page.url, [u[:MAX_URL_CHARS] for u in page.embedded_urls])
    ms = (time.perf_counter() - t0) * 1000
    try:
        _log(page, res, ms)
    except OSError:
        pass  # logging must never break a prediction
    return res
