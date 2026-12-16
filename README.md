# PhishLens

Page-level phishing detection from a page's main URL and its embedded URLs, with prefix-conditioned URL completion as training-time augmentation.

This repository takes one research paper to a deployable service, following a Forward Deployment Engineering (FDE) pipeline:

> Asiri, S. and Alasmari, N. *Phishing webpage detection using structured URL generation.* Scientific Reports 16, 31327 (2026). doi:10.1038/s41598-026-63981-3

It is a **prototype**: the full pipeline runs end to end on a 3,000-page stratified subset of the authors' 31,462-page dataset, on a CPU, in under an hour. The same code trains on the full dataset with `params.yaml` (see "Full dataset" below).

## FDE stages and where they live

| Stage | What happens | Where |
| --- | --- | --- |
| 1. Customer problem | Security team needs an "is this page phishing?" check before users click | this README |
| 2. Research paper | URL completion generator + char-CNN page classifier with attention pooling | `docs/` guide, `params.yaml` comments |
| 3. Reimplement and reproduce | Preprocessing, generator, classifier, page-level split | `src/phishlens/preprocess.py`, `data.py`, `models/` |
| 4. Adapt and evaluate | Baseline vs Aug v2 vs random-suffix control, release gate | `src/phishlens/pipeline.py`, `cli.py`, `artifacts/proto/results.json` |
| 5. Build service | FastAPI: `/predict`, `/health`, `/model-info`, `/docs`, demo page at `/` | `src/phishlens/serve/` |
| 6. CI/CD and deploy | pytest, Docker image to ghcr.io, Render deploy hook | `.github/workflows/ci.yml`, `Dockerfile` |
| 7. Operate | Prediction log (features only, no full URLs), drift report, retrain via `dvc repro` | `monitoring/`, `dvc.yaml` |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .

# put the authors' dataset (Zenodo doi:10.5281/zenodo.18601356) at data/raw/labeled_pages.json
python -m phishlens.cli prepare            # 3,000-page subset -> artifacts/proto/
python -m phishlens.cli train-generator    # URL completion model
python -m phishlens.cli train-evaluate     # baseline / Aug v2 / random suffix, release gate; writes model/ only if the gate passes
                                           # (add --promote-anyway for a demo model marked as such)
pytest -q                                  # unit + API tests

uvicorn phishlens.serve.app:app --app-dir src --port 8000
# open http://localhost:8000 (demo) or http://localhost:8000/docs
```

Or with DVC: `dvc init && dvc repro` runs the three stages and re-runs only what changed.

## API

```bash
curl -X POST http://localhost:8000/predict -H "content-type: application/json" -d '{
  "url": "http://verify-id.example-bank.click/confirm",
  "embedded_urls": ["http://verify-id.example-bank.click/otp", "http://203.0.113.9/form.php"]
}'
```

```json
{"label": "phishing", "probability": 0.93, "threshold": 0.41,
 "top_urls": [{"url": "http://203.0.113.9/form.php", "weight": 0.52}, "..."],
 "n_urls_used": 3, "model_version": "phishlens-proto-20261216"}
```

`top_urls` comes from the classifier's attention weights: the URLs the model leaned on most.

Design choices:

- The client sends the URLs it already sees (browser extension, mail gateway). The service never fetches suspicious pages itself.
- No generator at inference. URL completion only augments training data, so it adds nothing to request latency.
- The log keeps features (URL count, lengths, host, score), not full URLs, because query strings can carry personal data.

## Deploy (Render, free tier)

1. Push this repo to GitHub. CI runs tests and pushes `ghcr.io/<you>/phishlens:latest`.
2. On Render: New > Web Service > "Deploy an existing image" > `ghcr.io/<you>/phishlens:latest` (or "Build from repo" with the Dockerfile).
3. Health check path: `/health`. Render sets `PORT` itself.
4. Optional: copy the service's Deploy Hook into the repo secret `RENDER_DEPLOY_HOOK`; every push to `main` then redeploys.

Free instances sleep when idle, so the first request after a pause can take 30 s or more.

## Monitoring and retraining

```bash
python monitoring/build_reference.py --pages artifacts/proto/train.json --model model --out artifacts/proto/reference_features.csv
python monitoring/drift_report.py --reference artifacts/proto/reference_features.csv --current logs/predictions.csv
```

Watch above all `n_urls` (URLs per page): the model is much weaker when pages arrive with few embedded links.
To retrain: add fresh labelled pages (PhishTank for phishing, the Tranco list for benign; Alexa's list no longer exists) to `data/raw/`, run `dvc repro`. The release gate in `cli.py` promotes the new model only if it is not worse than the baseline.

## Full dataset (GPU, e.g. Colab)

```bash
python -m phishlens.cli prepare         --params params.yaml --out artifacts/full
python -m phishlens.cli train-generator --params params.yaml --out artifacts/full
python -m phishlens.cli train-evaluate  --params params.yaml --out artifacts/full
```

`params.yaml` follows the authors' released code; where the paper says something else, the paper's value is in a comment.

## Prototype results

Run on 2,100 training / 300 validation / 600 test pages, 2 seeds (42, 43), CPU only, 26 minutes for all six classifier runs. Threshold = best F1 on validation. Mean ± sample standard deviation over the 2 seeds, on the test set.

| Model | AUC | Precision | Recall | F1 | False-positive rate |
| --- | --- | --- | --- | --- | --- |
| Baseline (no generation) | 0.8656 ± 0.0121 | 0.7753 ± 0.0921 | 0.7872 ± 0.0812 | 0.7764 ± 0.0068 | 0.2352 ± 0.1419 |
| Random-suffix control | 0.8669 ± 0.0098 | 0.7561 ± 0.0006 | 0.7905 ± 0.0048 | 0.7729 ± 0.0020 | 0.2484 ± 0.0023 |
| Full model, Aug v2 | 0.8687 ± 0.0067 | 0.7639 ± 0.0781 | 0.8024 ± 0.0741 | 0.7790 ± 0.0058 | 0.2516 ± 0.1279 |

- The generator reached validation perplexity 16.31 after 8 epochs on 20,000 (prefix, path) pairs (paper: 6.68 on the full data).
- Aug v2 moves AUC and recall up a little, the same direction as the paper, but with 2 seeds the difference is not significant (paired t = 0.82, p = 0.56). The paper needed 5 seeds on 10x the data to show it.
- A rule that only counts URLs per page ("fewer links = phishing") scores AUC 0.7939 on the same test pages. The model beats it, so it learns more than the link count.
- **Release gate: failed** on the false-positive check (mean FPR above 0.20 at the F1 threshold). The prototype model in `model/` is therefore marked "demo use only" in its card and in `/model-info`.

Shipped prototype model (Aug v2, seed 42, threshold set on validation for FPR <= 0.20), test set: AUC 0.8734, precision 0.8042, recall 0.7770, F1 0.7904, FPR 0.1842. With 50% of embedded URLs removed: F1 0.8013. Main URL only: F1 0.7412, FPR 0.4342.

Dataset quirk found while building the service: all 31,462 main URLs are bare `http://domain` (no `https`, no path). The API therefore reduces an incoming main URL to `http://host` and passes the full original URL along as an embedded URL (`Predictor.to_training_form`).

## Known limits

- Phishing pages in this dataset carry far fewer embedded URLs than benign ones (mean 8.62 vs 55.17), and 9,301 pages have none. Part of what the classifier learns is "few links, likely phishing". See the URL-count check in the results.
- Phishing pages with clean, short URLs that mimic real domains slip through; benign pages with long encoded query strings get flagged.
- Main-URL-only requests are much weaker than requests with embedded URLs (prototype F1 0.74, FPR 0.43).
- The prototype generator is small (perplexity in the results); its completions look like URLs but are not real words. The full config uses the authors' larger model.

## Licences

Code builds on the authors' released code (MIT / CC BY 4.0, Zenodo record 21462258). The paper is CC BY-NC-ND 4.0: cite it, do not copy its figures or text.
