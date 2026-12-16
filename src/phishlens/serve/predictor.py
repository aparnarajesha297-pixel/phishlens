"""Loads a model bundle once and scores pages. No generator at inference:
URL completion is a training-time augmentation only."""
from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import urlsplit

import torch

from ..data import Page, collate_pages, page_to_tensor
from ..models.classifier import PageClassifier
from ..preprocess import CharVocab


class Predictor:
    def __init__(self, bundle_dir: str | Path):
        bundle_dir = Path(bundle_dir)
        self.card = json.loads((bundle_dir / "model.json").read_text())
        self.vocab = CharVocab.load(bundle_dir / "vocab.json")
        c = self.card["classifier"]
        self.max_urls = self.card["data"]["max_urls_per_page"]
        self.max_len = self.card["data"]["max_url_len"]
        self.threshold = float(self.card["threshold"])
        self.model = PageClassifier(len(self.vocab), c["emb_dim"], c["cnn_channels"], c["cnn_kernels"],
                                    c["url_emb_dim"], c["attn_dim"], c["attn_heads"], c["use_attention"],
                                    c["use_mask"], c["dropout"])
        self.model.load_state_dict(torch.load(bundle_dir / "classifier.pt", map_location="cpu", weights_only=True))
        self.model.eval()

    @staticmethod
    def to_training_form(url: str, embedded_urls: list[str]) -> tuple[str, list[str]]:
        """Every main URL in the training data is a bare "http://host" (no https, no path).
        Map the request's main URL to that form, and keep the full original URL as an
        embedded URL so its path and scheme are still scored."""
        host = (urlsplit(url).hostname or "").lower()
        if not host:
            return url, embedded_urls
        return f"http://{host}", [url, *embedded_urls]

    @torch.no_grad()
    def predict(self, url: str, embedded_urls: list[str] | None = None, top_k: int = 3) -> dict:
        main, emb = self.to_training_form(url, list(embedded_urls or []))
        page = Page("request", main, emb, None)
        urls = page.urls()[: self.max_urls]
        ids, ln = page_to_tensor(page, self.vocab, self.max_urls, self.max_len)
        x, lengths, mask, _ = collate_pages([(ids, ln, None)], self.vocab.pad_id)
        logits, attn = self.model(x, lengths, mask)
        prob = float(torch.softmax(logits, -1)[0, 1])
        weight = attn[0].mean(-1)[: len(urls)].tolist()            # average over attention heads
        top = sorted(zip(urls, weight), key=lambda t: -t[1])[:top_k]
        return {
            "label": "phishing" if prob >= self.threshold else "benign",
            "probability": round(prob, 4),
            "threshold": round(self.threshold, 4),
            "top_urls": [{"url": u, "weight": round(w, 4)} for u, w in top],
            "n_urls_used": len(urls),
            "model_version": self.card.get("version", "unknown"),
        }
