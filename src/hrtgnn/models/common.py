from __future__ import annotations

import math

import torch
import torch.nn as nn

N_CH = 3  # value, mask, delta


def flat_input(x: torch.Tensor, time: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
    """[B, T, V, C], [B, T], [B, S] -> [B, T, V*C + 1 + S]"""
    B, T = x.shape[:2]
    return torch.cat([x.reshape(B, T, -1), time[..., None], static[:, None, :].expand(B, T, -1)], -1)


def flat_dim(n_vars: int, n_static: int) -> int:
    return n_vars * N_CH + 1 + n_static


class Head(nn.Module):
    """[B, T, d] (+ static, time) -> logits [B, T]"""

    def __init__(self, d: int, n_static: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d + n_static + 1, d), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, h: torch.Tensor, time: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        B, T = h.shape[:2]
        return self.net(torch.cat([h, static[:, None, :].expand(B, T, -1), time[..., None]], -1)).squeeze(-1)


def sinusoid(T: int, d: int, device) -> torch.Tensor:
    pos = torch.arange(T, device=device)[:, None]
    div = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000.0) / d))
    pe = torch.zeros(T, d, device=device)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)[:, : d // 2]
    return pe


def causal_mask(T: int, device) -> torch.Tensor:
    return torch.triu(torch.ones(T, T, dtype=torch.bool, device=device), 1)
