"""Sequence baselines. Every model maps (x [B,T,V,3], time [B,T], static [B,S]) to logits [B,T] and is strictly causal."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import Head, causal_mask, flat_dim, flat_input, sinusoid


class LSTMModel(nn.Module):
    def __init__(self, n_vars: int, n_static: int, hidden: int = 64, layers: int = 1, dropout: float = 0.1, **_):
        super().__init__()
        self.inp = nn.Linear(flat_dim(n_vars, n_static), hidden)
        self.rnn = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.drop = nn.Dropout(dropout)
        self.head = Head(hidden, n_static, dropout)

    def forward(self, x, time, static):
        h, _ = self.rnn(torch.relu(self.inp(flat_input(x, time, static))))
        return self.head(self.drop(h), time, static)


class GRUD(nn.Module):
    """GRU-D (Che et al., Sci Rep 2018): trainable input decay towards the empirical mean and hidden-state decay.

    Inputs are z-scored, so the empirical mean is 0. `value` is already the last observation carried forward.
    The decay input is this project's hours-since-last-observation channel (clipped and log-scaled).
    """

    def __init__(self, n_vars: int, n_static: int, hidden: int = 64, dropout: float = 0.1, **_):
        super().__init__()
        self.wx = nn.Parameter(torch.zeros(n_vars)); self.bx = nn.Parameter(torch.zeros(n_vars))
        self.gamma_h = nn.Linear(n_vars, hidden)
        self.cell = nn.GRUCell(2 * n_vars + 1 + n_static, hidden)
        self.hidden = hidden
        self.drop = nn.Dropout(dropout)
        self.head = Head(hidden, n_static, dropout)

    def forward(self, x, time, static):
        value, mask, delta = x[..., 0], x[..., 1], x[..., 2]
        B, T, V = value.shape
        gx = torch.exp(-torch.relu(delta * self.wx + self.bx))
        xhat = mask * value + (1 - mask) * gx * value          # (1 - gx) * mean, with mean = 0
        gh = torch.exp(-torch.relu(self.gamma_h(delta)))
        inp = torch.cat([xhat, mask, time[..., None], static[:, None, :].expand(B, T, -1)], -1)
        h = value.new_zeros(B, self.hidden)
        out = []
        for t in range(T):
            h = self.cell(inp[:, t], gh[:, t] * h)
            out.append(h)
        return self.head(self.drop(torch.stack(out, 1)), time, static)


class _TCNBlock(nn.Module):
    def __init__(self, d: int, k: int, dilation: int, dropout: float):
        super().__init__()
        self.pad = (k - 1) * dilation
        self.c1 = nn.utils.parametrizations.weight_norm(nn.Conv1d(d, d, k, dilation=dilation))
        self.c2 = nn.utils.parametrizations.weight_norm(nn.Conv1d(d, d, k, dilation=dilation))
        self.drop = nn.Dropout(dropout)

    def forward(self, h):   # [B, d, T]
        y = self.drop(torch.relu(self.c1(F.pad(h, (self.pad, 0)))))
        y = self.drop(torch.relu(self.c2(F.pad(y, (self.pad, 0)))))
        return torch.relu(h + y)


class TCN(nn.Module):
    """Causal temporal convolutional network (Bai et al. 2018): dilated convolutions with left padding only."""

    def __init__(self, n_vars: int, n_static: int, hidden: int = 64, layers: int = 4, kernel: int = 3, dropout: float = 0.1, **_):
        super().__init__()
        self.inp = nn.Linear(flat_dim(n_vars, n_static), hidden)
        self.blocks = nn.Sequential(*[_TCNBlock(hidden, kernel, 2 ** i, dropout) for i in range(layers)])
        self.head = Head(hidden, n_static, dropout)

    def forward(self, x, time, static):
        h = self.inp(flat_input(x, time, static)).transpose(1, 2)
        return self.head(self.blocks(h).transpose(1, 2), time, static)


class CausalTransformer(nn.Module):
    """Transformer encoder with a causal attention mask (pre-norm)."""

    def __init__(self, n_vars: int, n_static: int, hidden: int = 64, layers: int = 2, heads: int = 4, dropout: float = 0.1, **_):
        super().__init__()
        self.inp = nn.Linear(flat_dim(n_vars, n_static), hidden)
        layer = nn.TransformerEncoderLayer(hidden, heads, 2 * hidden, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(hidden)
        self.head = Head(hidden, n_static, dropout)

    def forward(self, x, time, static):
        h = self.inp(flat_input(x, time, static))
        T = h.shape[1]
        h = self.enc(h + sinusoid(T, h.shape[-1], h.device), mask=causal_mask(T, h.device))
        return self.head(self.norm(h), time, static)
