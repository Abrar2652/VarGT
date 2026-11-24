"""GATv2 (Brody et al., ICLR 2022) on a neighbour-index layout, for a small variable graph evaluated at many hours.

Each target node i has K source slots nbr[i, :]. Attention for edge j -> i ("information flows from source j to
target i") is  e_ij = a^T LeakyReLU(W_s h_j + W_t h_i) + log_prior_ij ,  alpha_ij = softmax_j(e_ij).
With log_prior = 0 this equals torch_geometric.nn.GATv2Conv (checked by a unit test).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseGATv2(nn.Module):
    def __init__(self, d_in: int, d_out: int, heads: int = 1, dropout: float = 0.0, static_attention: bool = False):
        super().__init__()
        assert d_out % heads == 0
        self.h, self.dh = heads, d_out // heads
        self.lin_s = nn.Linear(d_in, d_out)
        self.lin_t = nn.Linear(d_in, d_out)
        self.att = nn.Parameter(torch.empty(heads, self.dh))
        self.bias = nn.Parameter(torch.zeros(d_out))
        self.drop = nn.Dropout(dropout)
        self.static_attention = static_attention
        nn.init.xavier_uniform_(self.att)

    def forward(self, h: torch.Tensor, nbr: torch.Tensor, log_prior: torch.Tensor | None = None):
        """h [..., V, d_in]; nbr [V, K] long; log_prior [V, K] (-inf disables a slot). Returns out [..., V, d_out], alpha [..., V, K, H]."""
        V, K = nbr.shape
        lead = h.shape[:-2]
        hs = self.lin_s(h).reshape(*lead, V, self.h, self.dh)
        ht = self.lin_t(h).reshape(*lead, V, 1, self.h, self.dh)
        src = hs[..., nbr, :, :]                                   # [..., V, K, H, dh]
        if self.static_attention:
            e = torch.zeros(*lead, V, K, self.h, device=h.device, dtype=h.dtype)
        else:
            e = (F.leaky_relu(src + ht, 0.2) * self.att).sum(-1)   # [..., V, K, H]
        if log_prior is not None:
            e = e + log_prior[:, :, None]
        alpha = torch.softmax(e, dim=-2)
        out = (self.drop(alpha)[..., None] * src).sum(-3).reshape(*lead, V, self.h * self.dh)
        return out + self.bias, alpha
