"""Build the drift reference: the same features the API logs, computed on the training pages.

    python monitoring/build_reference.py --pages artifacts/proto/train.json --model model \
        --out artifacts/proto/reference_features.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from urllib.parse import urlsplit

from phishlens.serve.predictor import Predictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pages", required=True)
    ap.add_argument("--model", default="model")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pred = Predictor(a.model)
    rows = []
    for r in json.loads(Path(a.pages).read_text()):
        res = pred.predict(r["main_url"], r["embedded_urls"])
        u = r["main_url"]
        host = urlsplit(u).hostname or ""
        rows.append({"probability": res["probability"], "n_urls": res["n_urls_used"], "main_url_len": len(u),
                     "is_https": u.lower().startswith("https://"), "host_is_ip": host.replace(".", "").isdigit(),
                     "digit_share": round(sum(c.isdigit() for c in u) / max(1, len(u)), 4)})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"{len(rows)} reference rows -> {a.out}")


if __name__ == "__main__":
    main()
