"""Training pipeline: prepare -> train_generator -> augment -> train_classifier -> evaluate.

Each stage reads and writes files under an output folder, so DVC can run them
as separate stages and a stage can be re-run alone.
"""
from __future__ import annotations

import json
import math
import random
import re
import string
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .data import Page, PageDataset, collate_pages, load_pages, stratified_split
from .models.classifier import PageClassifier
from .models.generator import URLCompletionTransformer
from .preprocess import CharVocab, split_prefix_target


def load_params(path="params_proto.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def save_pages(pages, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps([asdict(p) for p in pages]))


def read_pages(path):
    return [Page(**r) for r in json.loads(Path(path).read_text())]


# ---------------------------------------------------------------- 1. prepare
def prepare(params: dict, out: Path):
    pages = load_pages(params["data"]["path"])
    n = params["data"].get("subset_pages")
    if n and n < len(pages):  # stratified subset, then the page-level split
        sub, _, _ = stratified_split(pages, (n / len(pages), 0, 1 - n / len(pages)), seed=params["seed"])
        pages = sub
    tr, va, te = stratified_split(pages, tuple(params["data"]["split"]), seed=params["seed"])
    for name, s in (("train", tr), ("val", va), ("test", te)):
        save_pages(s, out / f"{name}.json")
    vocab = CharVocab()
    vocab.save(out / "vocab.json")
    return {k: len(v) for k, v in (("train", tr), ("val", va), ("test", te))}


# ---------------------------------------------------------------- 2. generator
def _pairs(pages, max_pairs, seed):
    pairs = []
    for p in pages:
        for u in p.urls():
            pre, tgt = split_prefix_target(u)
            if tgt and "://" in pre:
                pairs.append((pre, tgt))
    random.Random(seed).shuffle(pairs)
    return pairs[:max_pairs]


def _encode_pairs(pairs, vocab, Lp, Lt):
    P = torch.full((len(pairs), Lp), vocab.pad_id, dtype=torch.long)
    T = torch.full((len(pairs), Lt + 2), vocab.pad_id, dtype=torch.long)
    for i, (pre, tgt) in enumerate(pairs):
        a = vocab.encode(pre[-Lp:])            # keep the host end of very long prefixes
        b = vocab.encode(tgt[:Lt], bos=True, eos=True)
        P[i, : len(a)] = torch.tensor(a); T[i, : len(b)] = torch.tensor(b)
    return P, T


def train_generator(params: dict, out: Path, log=print):
    g = params["generator"]; set_seed(params["seed"])
    vocab = CharVocab.load(out / "vocab.json")
    tr = _pairs(read_pages(out / "train.json"), g["max_pairs"], params["seed"])
    va = _pairs(read_pages(out / "val.json"), max(1000, g["max_pairs"] // 10), params["seed"])
    Ptr, Ttr = _encode_pairs(tr, vocab, g["max_prefix_len"], g["max_completion_len"])
    Pva, Tva = _encode_pairs(va, vocab, g["max_prefix_len"], g["max_completion_len"])
    model = URLCompletionTransformer(len(vocab), vocab.pad_id, vocab.bos_id, vocab.eos_id, g["d_model"], g["n_heads"],
                                     g["num_layers"], g["prefix_encoder_layers"], g["ff"], g["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=g["lr"], weight_decay=g["weight_decay"])
    best, bad, hist = math.inf, 0, []
    for ep in range(g["epochs"]):
        model.train(); t0 = time.time()
        perm = torch.randperm(len(Ptr))
        for i in range(0, len(perm), g["batch_size"]):
            idx = perm[i: i + g["batch_size"]]
            loss = model.loss(Ptr[idx], Ttr[idx], g["label_smoothing"])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        ppl = _perplexity(model, Pva, Tva)
        hist.append({"epoch": ep + 1, "val_ppl": ppl, "sec": round(time.time() - t0, 1)})
        log(f"generator epoch {ep+1}: val perplexity {ppl:.2f} ({hist[-1]['sec']} s)")
        if ppl < best - 1e-3:
            best, bad = ppl, 0
            torch.save({"state": model.state_dict(), "config": g}, out / "generator.pt")
        else:
            bad += 1
            if bad >= g["patience"]:
                break
    return {"best_val_ppl": best, "n_train_pairs": len(tr), "history": hist}


@torch.no_grad()
def _perplexity(model, P, T, bs=256):
    model.eval(); tot, n = 0.0, 0
    for i in range(0, len(P), bs):
        logits = model(P[i:i+bs], T[i:i+bs, :-1])
        tgt = T[i:i+bs, 1:]
        l = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=model.pad_id, reduction="sum")
        tot += l.item(); n += (tgt != model.pad_id).sum().item()
    return math.exp(tot / n)


def load_generator(out: Path):
    vocab = CharVocab.load(out / "vocab.json")
    ck = torch.load(out / "generator.pt", weights_only=False)
    g = ck["config"]
    m = URLCompletionTransformer(len(vocab), vocab.pad_id, vocab.bos_id, vocab.eos_id, g["d_model"], g["n_heads"],
                                 g["num_layers"], g["prefix_encoder_layers"], g["ff"], g["dropout"])
    m.load_state_dict(ck["state"]); m.eval()
    return m, vocab, g


# ---------------------------------------------------------------- 3. augment
def is_valid_suffix(s: str) -> bool:
    """Authors' validity filter (sampling_filters.py)."""
    if "//" in s or s.count("?") > 1 or s.count("#") > 1 or ".." in s or " " in s:
        return False
    segs = s.split("?")[0].split("#")[0].split("/")
    return len(segs) <= 12 and all(len(x) <= 128 for x in segs)


def best_candidate(cands: list[str]) -> str | None:
    """Authors' heuristic: prefer about 3 path segments, a file extension, a query."""
    valid = [c for c in cands if c and is_valid_suffix(c)]
    if not valid:
        return None
    def score(s):
        path = s.split("?")[0].split("#")[0]
        segs = [x for x in path.split("/") if x]
        return -abs(len(segs) - 3) + bool(re.search(r"\.[a-zA-Z0-9]{2,5}$", path)) + ("?" in s)
    return max(valid, key=score)


def complete_prefixes(prefixes, model, vocab, gcfg, scfg, seed=0):
    gen = torch.Generator().manual_seed(seed)
    Lp = gcfg["max_prefix_len"]
    out = {}
    uniq = sorted(set(prefixes))
    for i in range(0, len(uniq), 256):
        chunk = uniq[i:i+256]
        P = torch.full((len(chunk) * scfg["candidates"], Lp), vocab.pad_id, dtype=torch.long)
        for j, pre in enumerate(chunk):
            ids = vocab.encode(pre[-Lp:])
            for c in range(scfg["candidates"]):
                P[j * scfg["candidates"] + c, : len(ids)] = torch.tensor(ids)
        res = model.generate(P, gcfg["max_completion_len"], scfg["top_p"], scfg["temperature"],
                             scfg["repetition_penalty"], generator=gen)
        for j, pre in enumerate(chunk):
            cands = [vocab.decode(r) for r in res[j * scfg["candidates"]:(j + 1) * scfg["candidates"]]]
            out[pre] = best_candidate(cands)
    return out


def augment(params: dict, out: Path, mode: str | None = None, seed: int = 0):
    """Return augmented training pages. Modes: none | replace | add_pages | random_suffix."""
    mode = mode or params["augmentation"]["mode"]
    train = read_pages(out / "train.json")
    if mode == "none":
        return train, {}
    thr = params["sampling"]["short_url_threshold"]
    short = [split_prefix_target(u)[0] for p in train for u in p.urls() if len(u) < thr and "://" in u]
    if mode == "random_suffix":
        rng = random.Random(seed)
        alphabet = string.ascii_lowercase + string.digits + "/-_."
        L = params["augmentation"]["random_suffix_len"]
        comp = {pre: "".join(rng.choice(alphabet) for _ in range(L)).replace("//", "/x") for pre in set(short)}
    else:
        model, vocab, g = load_generator(out)
        comp = complete_prefixes(short, model, vocab, g, params["sampling"], seed)

    def completed(p: Page) -> Page:
        new = []
        for u in p.urls():
            pre = split_prefix_target(u)[0]
            s = comp.get(pre) if (len(u) < thr and "://" in u) else None
            new.append(pre + s if s else u)
        return replace(p, page_id=p.page_id + "#aug", main_url=new[0], embedded_urls=new[1:])

    gen_pages = [completed(p) for p in train]
    n_changed = sum(1 for a, b in zip(train, gen_pages) if a.urls() != b.urls())
    stats = {"short_urls": len(short), "unique_prefixes": len(set(short)),
             "completed": sum(1 for v in comp.values() if v), "pages_changed": n_changed}
    if mode == "replace":                      # Aug v1
        return gen_pages, stats
    return train + gen_pages, stats            # Aug v2 (authors' code) and random_suffix


# ---------------------------------------------------------------- 4. classifier
def _loader(pages, vocab, d, bs, shuffle, drop_frac=0.0, seed=0):
    ds = PageDataset(pages, vocab, d["max_urls_per_page"], d["max_url_len"], drop_frac, seed)
    return torch.utils.data.DataLoader(ds, batch_size=bs, shuffle=shuffle, collate_fn=collate_pages)


@torch.no_grad()
def predict_proba(model, loader):
    model.eval(); ps, ys = [], []
    for ids, ln, mask, y in loader:
        logits, _ = model(ids, ln, mask)
        ps.append(torch.softmax(logits, -1)[:, 1]); ys.append(y)
    return torch.cat(ps).numpy(), torch.cat(ys).numpy()


def build_classifier(vocab_size, c):
    return PageClassifier(vocab_size, c["emb_dim"], c["cnn_channels"], c["cnn_kernels"], c["url_emb_dim"],
                          c["attn_dim"], c["attn_heads"], c["use_attention"], c["use_mask"], c["dropout"])


def train_classifier(params, out, train_pages, seed, log=print, overrides=None):
    c = {**params["classifier"], **(overrides or {})}; d = params["data"]; set_seed(seed)
    vocab = CharVocab.load(out / "vocab.json")
    tr = _loader(train_pages, vocab, d, c["batch_size"], True, seed=seed)
    va = _loader(read_pages(out / "val.json"), vocab, d, 64, False)
    model = build_classifier(len(vocab), c)
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    best, bad, best_state = -1, 0, None
    for ep in range(c["epochs"]):
        model.train()
        for ids, ln, mask, y in tr:
            logits, _ = model(ids, ln, mask)
            loss = F.cross_entropy(logits, y, label_smoothing=c["label_smoothing"])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        p, y = predict_proba(model, va)
        auc = roc_auc_score(y, p)
        log(f"  seed {seed} epoch {ep+1}: val AUC {auc:.4f}")
        if auc > best + 1e-4:
            best, bad = auc, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= c["patience"]:
                break
    model.load_state_dict(best_state)
    p, y = predict_proba(model, va)
    thr = best_f1_threshold(y, p)
    return model, {"val_auc": best, "threshold": thr, "config": c}


def best_f1_threshold(y, p):
    cand = np.unique(np.round(p, 4))
    f1s = [f1_score(y, p >= t, zero_division=0) for t in cand]
    return float(cand[int(np.argmax(f1s))])


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    fp = int(((yhat == 1) & (y == 0)).sum()); tn = int(((yhat == 0) & (y == 0)).sum())
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p),
            "precision": precision_score(y, yhat, zero_division=0), "recall": recall_score(y, yhat),
            "f1": f1_score(y, yhat), "fpr": fp / max(1, fp + tn)}


def evaluate(params, out, model, thr, pages=None, drop_frac=0.0):
    vocab = CharVocab.load(out / "vocab.json")
    pages = pages if pages is not None else read_pages(out / "test.json")
    p, y = predict_proba(model, _loader(pages, vocab, params["data"], 64, False, drop_frac, seed=1))
    return metrics(y, p, thr)


def save_bundle(path: Path, model, vocab_path: Path, thr: float, params: dict, card: dict):
    """Everything the API needs in one folder: weights, vocab, threshold, config, model card."""
    path.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path / "classifier.pt")
    (path / "vocab.json").write_text(Path(vocab_path).read_text())
    (path / "model.json").write_text(json.dumps({"threshold": thr, "classifier": params["classifier"],
                                                 "data": params["data"], **card}, indent=2))
