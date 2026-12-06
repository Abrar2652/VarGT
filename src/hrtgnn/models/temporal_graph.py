"""Nodes-as-timestamps formulation (PLAN Phase 4, architecture ablation 7).

The alternative graph formulation of the earlier manuscript: an LSTM encodes the multivariate vector of each hour, then
graph attention aggregates over a temporal neighborhood. Nodes are hours of one stay; hour t receives edges from hours
t - window + 1 .. t (itself included), so the model is causal. Attention is GATv2-style with a learned embedding of the
lag. There is no graph over variables.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Head, flat_dim, flat_input


class _TemporalGAT(nn.Module):
    def __init__(self, d: int, heads: int, window: int, dropout: float):
        super().__init__()
        assert d % heads == 0
        self.h, self.c, self.w = heads, d // heads, window
        self.src = nn.Linear(d, d, bias=False); self.tgt = nn.Linear(d, d, bias=False)
        self.lag = nn.Embedding(window, d)
        self.att = nn.Parameter(torch.empty(heads, d // heads)); nn.init.xavier_uniform_(self.att)
        self.bias = nn.Parameter(torch.zeros(d))
        self.drop = nn.Dropout(dropout)

    def forward(self, z):                                    # [B, T, d]
        B, T, d = z.shape
        s = F.pad(self.src(z), (0, 0, self.w - 1, 0))        # [B, T + w - 1, d]; slot j of hour t holds hour t - (w - 1) + j
        s = s.unfold(1, self.w, 1).permute(0, 1, 3, 2)       # [B, T, w, d]
        lag = torch.arange(self.w - 1, -1, -1, device=z.device)          # slot j has lag w - 1 - j
        exists = (torch.arange(T, device=z.device)[:, None] - lag[None, :]) >= 0      # [T, w]
        e = F.leaky_relu(s + self.tgt(z)[:, :, None, :] + self.lag(lag), 0.2).view(B, T, self.w, self.h, self.c)
        e = (e * self.att).sum(-1).masked_fill(~exists[None, :, :, None], float("-inf"))   # [B, T, w, H]
        a = self.drop(torch.softmax(e, 2))
        m = (a[..., None] * s.view(B, T, self.w, self.h, self.c)).sum(2).reshape(B, T, d)
        return m + self.bias


class TemporalGraph(nn.Module):
    def __init__(self, n_vars: int, n_static: int, hidden: int = 64, layers: int = 2, heads: int = 2, window: int = 12,
                 dropout: float = 0.1, **_):
        super().__init__()
        self.inp = nn.Linear(flat_dim(n_vars, n_static), hidden)
        self.rnn = nn.LSTM(hidden, hidden, 1, batch_first=True)
        self.gat = nn.ModuleList([_TemporalGAT(hidden, heads, window, dropout) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = Head(hidden, n_static, dropout)

    def forward(self, x, time, static):
        h, _ = self.rnn(torch.relu(self.inp(flat_input(x, time, static))))
        for gat, norm in zip(self.gat, self.norm):
            h = norm(h + self.drop(torch.relu(gat(h))))
        return self.head(h, time, static)
