"""Compare recent predictions with the training reference.

Usage:
    python monitoring/drift_report.py --reference artifacts/proto/reference_features.csv \
        --current logs/predictions.csv --out monitoring/drift_report.html

Uses Evidently if installed (pip install evidently); otherwise falls back to a
two-sample Kolmogorov-Smirnov test per feature and writes a small HTML table.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

FEATURES = ["n_urls", "main_url_len", "digit_share", "is_https", "host_is_ip", "probability"]


def ks_report(ref: pd.DataFrame, cur: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    from scipy.stats import ks_2samp
    rows = []
    for f in FEATURES:
        if f in ref and f in cur and len(cur) > 0:
            stat, p = ks_2samp(ref[f].astype(float), cur[f].astype(float))
            rows.append({"feature": f, "ref_mean": ref[f].astype(float).mean(), "cur_mean": cur[f].astype(float).mean(),
                         "ks_stat": stat, "p_value": p, "drift": p < alpha})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--current", required=True)
    ap.add_argument("--out", default="monitoring/drift_report.html")
    a = ap.parse_args()
    ref, cur = pd.read_csv(a.reference), pd.read_csv(a.current)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    try:
        from evidently import Report
        from evidently.presets import DataDriftPreset
        cols = [f for f in FEATURES if f in ref and f in cur]
        Report([DataDriftPreset()]).run(reference_data=ref[cols], current_data=cur[cols]).save_html(a.out)
        print(f"Evidently report written to {a.out}")
    except ImportError:
        table = ks_report(ref, cur)
        table.to_html(a.out, index=False, float_format="%.4f")
        print(table.to_string(index=False))
        print(f"KS drift table written to {a.out} (install evidently for the full report)")


if __name__ == "__main__":
    main()
