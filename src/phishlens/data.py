"""Page records, page-level stratified split, and page -> tensor conversion."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .preprocess import CharVocab, standardize

_LABELS = {"1": 1, "phish": 1, "phishing": 1, "malicious": 1, "true": 1,
           "0": 0, "benign": 0, "clean": 0, "false": 0}


@dataclass
class Page:
    page_id: str
    main_url: str
    embedded_urls: list[str] = field(default_factory=list)
    label: int | None = None

    def urls(self) -> list[str]:
        """Main URL first, then embedded URLs; standardized and de-duplicated in order."""
        seen, out = set(), []
        for u in [self.main_url, *self.embedded_urls]:
            s = standardize(u)
            if s and s not in seen:
                seen.add(s)
                out.append(s)
        return out


def load_pages(path: str | Path) -> list[Page]:
    records = json.loads(Path(path).read_text(encoding="utf-8"))
    pages = []
    for i, r in enumerate(records):
        lab = r.get("label")
        lab = None if lab is None else _LABELS.get(str(lab).lower())
        pages.append(Page(str(r.get("page_id", i)), r["main_url"], list(r.get("embedded_urls") or []), lab))
    return pages


def stratified_split(pages: list[Page], fractions=(0.7, 0.1, 0.2), seed: int = 42):
    """Split at page level, keeping class balance. All URLs of a page stay together."""
    rng = random.Random(seed)
    buckets: dict[int, list[Page]] = {}
    for p in pages:
        buckets.setdefault(p.label, []).append(p)
    train, val, test = [], [], []
    for group in buckets.values():
        group = group[:]
        rng.shuffle(group)
        n = len(group)
        n_tr = round(n * fractions[0])
        n_va = round(n * fractions[1])
        train += group[:n_tr]
        val += group[n_tr:n_tr + n_va]
        test += group[n_tr + n_va:]
    for s in (train, val, test):
        rng.shuffle(s)
    return train, val, test


def page_to_tensor(page: Page, vocab: CharVocab, max_urls: int, max_len: int,
                   drop_frac: float = 0.0, rng: random.Random | None = None):
    """Return (ids [K, L], lengths [K]) for one page. Optionally drop embedded URLs (robustness tests)."""
    urls = page.urls()[:max_urls]
    if drop_frac > 0 and len(urls) > 1:
        rng = rng or random.Random(0)
        emb = urls[1:]
        keep = max(0, round(len(emb) * (1 - drop_frac)))
        urls = [urls[0]] + rng.sample(emb, keep)
    encoded = [vocab.encode(u, max_len=max_len) or [vocab.unk_id] for u in urls]
    K = len(encoded)
    ids = torch.full((K, max_len), vocab.pad_id, dtype=torch.long)
    lengths = torch.zeros(K, dtype=torch.long)
    for k, e in enumerate(encoded):
        ids[k, : len(e)] = torch.tensor(e)
        lengths[k] = len(e)
    return ids, lengths


def collate_pages(batch, pad_id: int = 0):
    """batch: list of (ids [K,L], lengths [K], label). Pads K across the batch and builds the URL mask."""
    K = max(b[0].shape[0] for b in batch)
    L = batch[0][0].shape[1]
    B = len(batch)
    ids = torch.full((B, K, L), pad_id, dtype=torch.long)
    lengths = torch.zeros(B, K, dtype=torch.long)
    mask = torch.zeros(B, K, dtype=torch.bool)
    labels = torch.zeros(B, dtype=torch.long)
    for i, (x, ln, y) in enumerate(batch):
        k = x.shape[0]
        ids[i, :k] = x
        lengths[i, :k] = ln
        mask[i, :k] = True
        labels[i] = -1 if y is None else y
    return ids, lengths, mask, labels


class PageDataset(torch.utils.data.Dataset):
    def __init__(self, pages: list[Page], vocab: CharVocab, max_urls: int = 128, max_len: int = 160,
                 drop_frac: float = 0.0, seed: int = 0):
        self.pages, self.vocab = pages, vocab
        self.max_urls, self.max_len = max_urls, max_len
        self.drop_frac, self.rng = drop_frac, random.Random(seed)

    def __len__(self):
        return len(self.pages)

    def __getitem__(self, i):
        p = self.pages[i]
        ids, ln = page_to_tensor(p, self.vocab, self.max_urls, self.max_len, self.drop_frac, self.rng)
        return ids, ln, p.label
