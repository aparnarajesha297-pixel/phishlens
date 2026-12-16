"""python -m phishlens.cli {prepare|train-generator|train-evaluate} [--params params_proto.yaml]"""
from __future__ import annotations

import argparse
import json
import statistics as st
from datetime import date
from pathlib import Path

from scipy.stats import ttest_rel

from . import pipeline as pl

OUT = Path("artifacts/proto")


def run_experiments(params, out=OUT, modes=("none", "add_pages", "random_suffix"), log=print):
    """Train each augmentation mode for each seed; return per-run test metrics and the best Aug v2 model."""
    runs, best = [], None
    for mode in modes:
        for seed in params["seeds"]:
            train, stats = pl.augment(params, out, mode=mode, seed=seed)
            log(f"[{mode}] seed {seed}: {len(train)} training pages {stats}")
            model, info = pl.train_classifier(params, out, train, seed, log=log)
            m = pl.evaluate(params, out, model, info["threshold"])
            runs.append({"mode": mode, "seed": seed, "threshold": info["threshold"], "val_auc": info["val_auc"], **m})
            if mode == "add_pages" and (best is None or info["val_auc"] > best[1]["val_auc"]):
                best = (model, info)
    return runs, best


def summarise(runs):
    out = {}
    for mode in sorted({r["mode"] for r in runs}):
        rs = [r for r in runs if r["mode"] == mode]
        out[mode] = {k: (st.mean(r[k] for r in rs), st.stdev(r[k] for r in rs) if len(rs) > 1 else 0.0)
                     for k in ("auc", "ap", "precision", "recall", "f1", "fpr")}
    return out


def release_gate(summary, runs, min_recall=0.80, max_fpr=0.20):
    base, full = summary["none"], summary["add_pages"]
    a = [r["auc"] for r in runs if r["mode"] == "add_pages"]
    b = [r["auc"] for r in runs if r["mode"] == "none"]
    t = ttest_rel(a, b) if len(a) > 1 else None
    checks = {
        "auc_not_worse_than_baseline": full["auc"][0] >= base["auc"][0] - 0.005,
        f"recall_at_least_{min_recall}": full["recall"][0] >= min_recall,
        f"fpr_at_most_{max_fpr}": full["fpr"][0] <= max_fpr,
    }
    return {"checks": checks, "passed": all(checks.values()),
            "paired_t": None if t is None else {"t": float(t.statistic), "p": float(t.pvalue)}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prepare", "train-generator", "train-evaluate"])
    ap.add_argument("--params", default="params_proto.yaml")
    ap.add_argument("--promote-anyway", action="store_true",
                    help="write model/ even if the release gate fails (card marks it demo-only)")
    ap.add_argument("--out", default=str(OUT), help="artifacts folder (use artifacts/full with params.yaml)")
    a = ap.parse_args()
    params = pl.load_params(a.params)
    out = Path(a.out)
    if a.stage == "prepare":
        print(pl.prepare(params, out))
    elif a.stage == "train-generator":
        res = pl.train_generator(params, out)
        (out / "generator_metrics.json").write_text(json.dumps(res, indent=1))
    else:
        runs, (model, info) = run_experiments(params, out)
        summary = summarise(runs)
        gate = release_gate(summary, runs)
        (out / "results.json").write_text(json.dumps({"runs": runs, "summary": summary, "gate": gate}, indent=1))
        print(json.dumps(gate, indent=1))
        if gate["passed"] or a.promote_anyway:
            pl.save_bundle(Path("model"), model, out / "vocab.json", info["threshold"], params, {
                "version": f"phishlens-proto-{date.today():%Y%m%d}",
                "status": "release gate passed" if gate["passed"] else "prototype - release gate NOT passed; demo use only",
                "trained_on": "stratified subset of the Asiri & Alasmari 2026 dataset",
                "release_gate": gate, "paper": "doi:10.1038/s41598-026-63981-3"})
            print("model bundle written to model/")
        else:
            print("release gate failed: model not promoted")


if __name__ == "__main__":
    main()
