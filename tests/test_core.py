import random

import pytest
import torch

from phishlens.data import Page, PageDataset, collate_pages, stratified_split
from phishlens.models.classifier import PageClassifier
from phishlens.models.generator import URLCompletionTransformer
from phishlens.preprocess import CharVocab, split_prefix_target, standardize


@pytest.mark.parametrize("raw,expected", [
    ("HTTPS://Example.COM", "https://example.com/"),
    ("http://Example.com/Login?User=ABC", "http://example.com/Login?User=ABC"),
    ("http://A.com?x=1", "http://a.com/?x=1"),
    ("http://A.com#frag", "http://a.com/#frag"),
    ("http://User@EVIL.com/x", "http://User@evil.com/x"),
    ("http://10.0.0.1:8080/a", "http://10.0.0.1:8080/a"),
    ("  /relative/Path  ", "/relative/Path"),
])
def test_standardize(raw, expected):
    assert standardize(raw) == expected


def test_standardize_idempotent():
    for u in ["HTTP://X.ORG", "https://a.b/c?d=E#F", "http://h.com"]:
        assert standardize(standardize(u)) == standardize(u)


@pytest.mark.parametrize("url,prefix,target", [
    ("https://example.com/login?user=123", "https://example.com/", "login?user=123"),
    ("https://example.com/", "https://example.com/", ""),
    ("https://example.com", "https://example.com/", ""),
])
def test_split(url, prefix, target):
    assert split_prefix_target(url) == (prefix, target)
    if url.endswith("/") or target:
        assert prefix + target == url


def test_vocab_roundtrip(tmp_path):
    v = CharVocab()
    s = "https://a.com/x?y=1#z"
    assert v.decode(v.encode(s)) == s
    assert v.encode("é")[0] == v.unk_id          # non-ASCII maps to "?"
    v.save(tmp_path / "vocab.json")
    assert CharVocab.load(tmp_path / "vocab.json").stoi == v.stoi


def _pages(n=20):
    rng = random.Random(0)
    return [Page(str(i), f"http://site{i}.com/", [f"http://cdn{i}.com/a.js"] * rng.randint(0, 4), i % 2)
            for i in range(n)]


def test_split_is_stratified_and_disjoint():
    tr, va, te = stratified_split(_pages(100), (0.7, 0.1, 0.2), seed=1)
    ids = [p.page_id for p in tr + va + te]
    assert len(ids) == len(set(ids)) == 100
    assert abs(sum(p.label for p in tr) - len(tr) / 2) <= 1


def test_page_dedupe_and_main_first():
    p = Page("x", "HTTP://A.com", ["http://a.com/", "http://b.com/x", "http://b.com/x"], 1)
    assert p.urls() == ["http://a.com/", "http://b.com/x"]


def test_classifier_forward_backward_and_padding_safety():
    v = CharVocab()
    ds = PageDataset(_pages(6), v, max_urls=8, max_len=40)
    ids, ln, mask, y = collate_pages([ds[i] for i in range(6)])
    model = PageClassifier(len(v), url_emb_dim=64, attn_dim=16)
    logits, attn = model(ids, ln, mask)
    assert logits.shape == (6, 2) and torch.isfinite(logits).all()
    # attention ignores padded URL rows
    assert torch.allclose(attn.sum(1), torch.ones(6, 2), atol=1e-5)
    assert (attn[~mask] < 1e-6).all()
    torch.nn.functional.cross_entropy(logits, y).backward()


def test_classifier_main_url_only():
    v = CharVocab()
    p = Page("m", "http://login-verify.example.click/", [], 1)
    ids, ln, mask, _ = collate_pages([PageDataset([p], v)[0]])
    logits, _ = PageClassifier(len(v)).eval()(ids, ln, mask)
    assert torch.isfinite(logits).all()


def test_generator_loss_and_sampling():
    torch.manual_seed(0)
    v = CharVocab()
    g = URLCompletionTransformer(len(v), v.pad_id, v.bos_id, v.eos_id, d_model=32, n_heads=4, num_layers=1, ff=64)
    pre = torch.tensor([v.encode("http://a.com/", 32) + [v.pad_id] * 19])
    tgt = torch.tensor([v.encode("login", bos=True, eos=True) + [v.pad_id] * 3])
    loss = g.loss(pre, tgt)
    assert torch.isfinite(loss)
    loss.backward()
    out = g.generate(pre.repeat(3, 1), max_new_tokens=10)
    assert len(out) == 3 and all(len(o) <= 10 for o in out)
    assert all(v.bos_id not in o and v.pad_id not in o for o in out)
