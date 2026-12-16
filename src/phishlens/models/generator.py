"""Prefix-conditioned character-level URL completion model.

Encoder-decoder Transformer as in the authors' url_completion_model.py:
a small prefix encoder turns "scheme://host/" into memory, and a causal decoder
writes the target (path, query, fragment) one character at a time.
Input and output embeddings are shared (paper, Methods).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 1024):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.drop(x + self.pe[:, : x.size(1)])


class URLCompletionTransformer(nn.Module):
    def __init__(self, vocab_size, pad_id=0, bos_id=1, eos_id=2, d_model=512, n_heads=8, num_layers=3,
                 prefix_encoder_layers=1, ff=512, dropout=0.2):
        super().__init__()
        self.pad_id, self.bos_id, self.eos_id = pad_id, bos_id, eos_id
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = PositionalEncoding(d_model, dropout)
        self.prefix_encoder = None
        if prefix_encoder_layers > 0:
            enc = nn.TransformerEncoderLayer(d_model, n_heads, ff, dropout, activation="gelu", batch_first=True)
            self.prefix_encoder = nn.TransformerEncoder(enc, prefix_encoder_layers, enable_nested_tensor=False)
        dec = nn.TransformerDecoderLayer(d_model, n_heads, ff, dropout, activation="gelu", batch_first=True)
        self.decoder = nn.TransformerDecoder(dec, num_layers)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.emb.weight  # shared embedding matrix

    def _embed(self, ids):
        return self.pos(self.emb(ids) * math.sqrt(self.d_model))

    def encode_prefix(self, prefix_ids):
        pad = prefix_ids.eq(self.pad_id)
        mem = self._embed(prefix_ids)
        if self.prefix_encoder is not None:
            mem = self.prefix_encoder(mem, src_key_padding_mask=pad)
        return mem, pad

    def forward(self, prefix_ids, tgt_in):
        """Teacher forcing. prefix_ids [B, Lp], tgt_in [B, Lt] starting with <bos>. Returns logits [B, Lt, V]."""
        mem, mem_pad = self.encode_prefix(prefix_ids)
        Lt = tgt_in.size(1)
        causal = torch.triu(torch.ones(Lt, Lt, dtype=torch.bool, device=tgt_in.device), diagonal=1)
        h = self.decoder(self._embed(tgt_in), mem, tgt_mask=causal,
                         tgt_key_padding_mask=tgt_in.eq(self.pad_id), memory_key_padding_mask=mem_pad)
        return self.out(h)

    def loss(self, prefix_ids, tgt, label_smoothing=0.1):
        """tgt = [<bos>, y1..ym, <eos>, <pad>...]. Token-level CE with label smoothing (paper eq. 1)."""
        logits = self(prefix_ids, tgt[:, :-1])
        return F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                               ignore_index=self.pad_id, label_smoothing=label_smoothing)

    @torch.no_grad()
    def generate(self, prefix_ids, max_new_tokens=64, top_p=0.8, temperature=0.8, repetition_penalty=1.1,
                 generator: torch.Generator | None = None):
        """Batched top-p sampling. Returns a list of id lists (without <bos>/<eos>)."""
        self.eval()
        B = prefix_ids.size(0)
        mem, mem_pad = self.encode_prefix(prefix_ids)
        seq = torch.full((B, 1), self.bos_id, dtype=torch.long, device=prefix_ids.device)
        done = torch.zeros(B, dtype=torch.bool, device=prefix_ids.device)
        for _ in range(max_new_tokens):
            L = seq.size(1)
            causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=seq.device), diagonal=1)
            h = self.decoder(self._embed(seq), mem, tgt_mask=causal, memory_key_padding_mask=mem_pad)
            logits = self.out(h[:, -1]).float()
            logits[:, [self.pad_id, self.bos_id]] = float("-inf")
            if repetition_penalty != 1.0:
                prev = torch.gather(logits, 1, seq)
                prev = torch.where(prev > 0, prev / repetition_penalty, prev * repetition_penalty)
                logits.scatter_(1, seq, prev)
            probs = F.softmax(logits / max(temperature, 1e-5), dim=-1)
            sp, si = probs.sort(dim=-1, descending=True)
            cum = sp.cumsum(-1)
            sp[(cum - sp) > top_p] = 0.0
            sp = sp / sp.sum(-1, keepdim=True)
            nxt = si.gather(1, torch.multinomial(sp, 1, generator=generator))
            nxt[done] = self.pad_id
            seq = torch.cat([seq, nxt], dim=1)
            done |= nxt.squeeze(1).eq(self.eos_id)
            if done.all():
                break
        out = []
        for row in seq[:, 1:].tolist():
            ids = []
            for t in row:
                if t in (self.eos_id, self.pad_id):
                    break
                ids.append(t)
            out.append(ids)
        return out
