"""Page-level phishing classifier: char-CNN URL encoder + masked attention pooling.

Matches the authors' released classifier.py, with two changes:
  * padded URL rows can no longer produce -inf/NaN in max pooling;
  * forward() also returns the attention weights, which the API uses to show
    which URLs on a page drove the score.
"""
from __future__ import annotations

import torch
import torch.nn as nn

NEG = -1e4  # finite "minus infinity", safe under AMP


class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb=96, channels=(128, 128, 256, 256), kernels=(5, 7, 9, 11),
                 out_dim=512, use_mask=True):
        super().__init__()
        if len(channels) != len(kernels):
            raise ValueError("channels and kernels must have the same length")
        self.use_mask = use_mask
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        layers, in_ch = [], emb
        for c, k in zip(channels, kernels):
            layers += [nn.Conv1d(in_ch, c, k, padding=k // 2), nn.GELU()]
            in_ch = c
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(in_ch * 2, out_dim)

    def forward(self, x, lengths):
        # x: [N, T] char ids, lengths: [N]
        h = self.conv(self.emb(x).transpose(1, 2))           # [N, C, T]
        T = h.size(2)
        if self.use_mask:
            valid = (torch.arange(T, device=x.device)[None, :] < lengths[:, None]).unsqueeze(1)
        else:  # "No mask" ablation: padding positions count as content
            valid = torch.ones(h.size(0), 1, T, dtype=torch.bool, device=x.device)
        h_max = h.masked_fill(~valid, NEG).max(dim=2).values
        denom = valid.sum(dim=2).clamp(min=1)
        h_mean = h.masked_fill(~valid, 0.0).sum(dim=2) / denom
        return self.proj(torch.cat([h_max, h_mean], dim=1))


class AttnPool(nn.Module):
    """H learned queries; alpha_{k,h} = masked softmax_k(<q_h, W z_k>)  (paper eq. 4-6)."""

    def __init__(self, url_dim=512, d=128, heads=2):
        super().__init__()
        self.query = nn.Parameter(torch.randn(heads, d) / d ** 0.5)
        self.linear = nn.Linear(url_dim, d)

    def forward(self, z, mask):
        # z: [B, K, D], mask: [B, K]
        scores = torch.einsum("bkd,hd->bkh", self.linear(z), self.query)
        scores = scores.masked_fill(~mask[:, :, None], NEG)
        w = torch.softmax(scores, dim=1)                       # [B, K, H]
        pooled = torch.einsum("bkh,bkd->bhd", w, z)            # [B, H, D]
        return pooled.reshape(z.size(0), -1), w


class MeanPool(nn.Module):
    """'No attention' ablation."""

    def forward(self, z, mask):
        m = mask.to(z.dtype).unsqueeze(-1)
        w = m / m.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (z * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0), w


class PageClassifier(nn.Module):
    def __init__(self, vocab_size, emb_dim=96, cnn_channels=(128, 128, 256, 256), cnn_kernels=(5, 7, 9, 11),
                 url_emb_dim=512, attn_dim=128, attn_heads=2, use_attention=True, use_mask=True, dropout=0.1):
        super().__init__()
        self.encoder = CharCNN(vocab_size, emb_dim, tuple(cnn_channels), tuple(cnn_kernels), url_emb_dim, use_mask)
        if use_attention:
            self.pool = AttnPool(url_emb_dim, attn_dim, attn_heads)
            pooled = url_emb_dim * attn_heads
        else:
            self.pool = MeanPool()
            pooled = url_emb_dim
        self.head = nn.Sequential(
            nn.Linear(pooled, 256), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(256, 64), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(64, 2),
        )

    def forward(self, urls, lengths, mask):
        # urls: [B, K, T], lengths: [B, K], mask: [B, K]
        B, K, T = urls.shape
        z = self.encoder(urls.view(B * K, T), lengths.view(B * K).clamp(min=1)).view(B, K, -1)
        pooled, attn = self.pool(z, mask)
        return self.head(pooled), attn
