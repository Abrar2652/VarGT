"""Graph baselines, each strictly causal with one logit per hour. Modifications to reference code: docs/decisions.md."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..vendor.mtgnn_layer import dilated_inception, graph_constructor, mixprop
from .common import Head, causal_mask, sinusoid


class STGCN(nn.Module):
    """ST-GCN-style: causal temporal convolution per node, then a GCN step on a fixed correlation graph, per block."""

    def __init__(self, n_vars: int, n_static: int, adj: torch.Tensor, hidden: int = 32, layers: int = 3, kernel: int = 3,
                 dropout: float = 0.1, **_):
        super().__init__()
        a = adj.clone().float().abs()
        a.fill_diagonal_(1.0)
        dinv = a.sum(1).pow(-0.5)
        self.register_buffer("a_hat", dinv[:, None] * a * dinv[None, :])
        self.inp = nn.Linear(4, hidden)
        self.var_emb = nn.Embedding(n_vars, hidden)
        self.tconv = nn.ModuleList([nn.Conv1d(hidden, hidden, kernel, dilation=2 ** i) for i in range(layers)])
        self.pads = [(kernel - 1) * 2 ** i for i in range(layers)]
        self.gcn = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.head = Head(hidden, n_static, dropout)

    def forward(self, x, time, static):
        B, T, V, _ = x.shape
        h = self.inp(torch.cat([x, time[:, :, None, None].expand(B, T, V, 1)], -1)) + self.var_emb.weight
        for conv, pad, gcn, norm in zip(self.tconv, self.pads, self.gcn, self.norm):
            y = h.permute(0, 2, 3, 1).reshape(B * V, -1, T)
            y = torch.relu(conv(F.pad(y, (pad, 0)))).reshape(B, V, -1, T).permute(0, 3, 1, 2)
            y = torch.relu(gcn(torch.einsum("wv,btvd->btwd", self.a_hat, y)))
            h = norm(h + self.drop(y))
        return self.head(h.mean(2), time, static)


class MTGNNCausal(nn.Module):
    """MTGNN (Wu et al., KDD 2020) adapted to causal hourly classification.

    Uses the reference graph-learning layer, mix-hop propagation and dilated inception. Changes: left padding so that the
    output at hour t depends on hours <= t and has full length; normalization over (channels, nodes) at each hour instead
    of over the whole window; deterministic top-k at inference; node pooling and a classification head instead of the
    forecasting output convolution.
    """

    def __init__(self, n_vars: int, n_static: int, hidden: int = 32, layers: int = 3, k: int = 8, gdep: int = 2,
                 node_dim: int = 16, propalpha: float = 0.05, tanhalpha: float = 3.0, dropout: float = 0.1, **_):
        super().__init__()
        hidden = 4 * max(1, hidden // 4)
        self.V, self.k = n_vars, min(k, n_vars)
        self.gc = graph_constructor(n_vars, self.k, node_dim, device=None, alpha=tanhalpha)
        self.register_buffer("idx", torch.arange(n_vars))
        self.start = nn.Conv2d(4, hidden, (1, 1))
        self.dil = [2 ** i for i in range(layers)]
        self.filt = nn.ModuleList([dilated_inception(hidden, hidden, d) for d in self.dil])
        self.gate = nn.ModuleList([dilated_inception(hidden, hidden, d) for d in self.dil])
        self.skip = nn.ModuleList([nn.Conv2d(hidden, hidden, (1, 1)) for _ in self.dil])
        self.skip_end = nn.Conv2d(hidden, hidden, (1, 1))     # the reference's skipE: output of the last graph layer
        self.g1 = nn.ModuleList([mixprop(hidden, hidden, gdep, dropout, propalpha) for _ in self.dil])
        self.g2 = nn.ModuleList([mixprop(hidden, hidden, gdep, dropout, propalpha) for _ in self.dil])
        self.norm = nn.ModuleList([nn.LayerNorm([n_vars, hidden]) for _ in self.dil])
        self.dropout = dropout
        self.head = Head(hidden, n_static, dropout)

    def _adj(self):
        if self.training:
            self.gc.device = self.idx.device
            return self.gc(self.idx)
        a = self.gc.fullA(self.idx)
        s, t = a.topk(self.k, 1)
        return a * torch.zeros_like(a).scatter_(1, t, 1.0)

    def forward(self, x, time, static):
        B, T, V, _ = x.shape
        h = torch.cat([x, time[:, :, None, None].expand(B, T, V, 1)], -1).permute(0, 3, 2, 1)     # [B, C, V, T]
        adp = self._adj()
        h = self.start(h)
        skip = 0
        for i, d in enumerate(self.dil):
            res = h
            hp = F.pad(h, (6 * d, 0))                                   # largest kernel is 7: causal, length preserved
            h = torch.tanh(self.filt[i](hp)) * torch.sigmoid(self.gate[i](hp))
            h = F.dropout(h, self.dropout, self.training)
            skip = skip + self.skip[i](h)
            h = self.g1[i](h, adp) + self.g2[i](h, adp.transpose(1, 0))
            h = h + res
            h = self.norm[i](h.permute(0, 3, 2, 1)).permute(0, 3, 2, 1)
        skip = skip + self.skip_end(h)
        out = torch.relu(skip).mean(2).transpose(1, 2)                  # [B, T, hidden]
        return self.head(out, time, static)


class RaindropCausal(nn.Module):
    """Raindrop (Zhang et al., ICLR 2022) adapted to causal hourly prediction.

    Kept from the reference: sensor-specific observation embedding (h = ReLU(x * R_u)), two rounds of inter-sensor
    attention message passing with a learned sensor-to-sensor weight and pruning of the weakest half of the edges after
    the first round, a Transformer over time on the concatenated sensor embeddings, static embedding, MLP head.
    Changed: message passing runs at each hour on that hour's sensor embeddings (the reference uses each sensor's whole
    sequence as its node feature), and the temporal Transformer is causal with one output per hour.
    """

    def __init__(self, n_vars: int, n_static: int, d_ob: int = 4, layers: int = 2, heads: int = 4, dropout: float = 0.1,
                 prune: float = 0.5, **_):
        super().__init__()
        self.V, self.d_ob, self.prune = n_vars, d_ob, prune
        d_model = n_vars * d_ob
        d_model += (-d_model) % heads
        self.pad = d_model - n_vars * d_ob
        self.R_u = nn.Parameter(torch.empty(n_vars, 3, d_ob))
        nn.init.xavier_uniform_(self.R_u)
        self.q = nn.ModuleList([nn.Linear(d_ob, d_ob) for _ in range(2)])
        self.kk = nn.ModuleList([nn.Linear(d_ob, d_ob) for _ in range(2)])
        self.v = nn.ModuleList([nn.Linear(d_ob, d_ob) for _ in range(2)])
        self.edge = nn.Parameter(torch.zeros(n_vars, n_vars))          # learned sensor-to-sensor weight, shared by samples
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.head = Head(d_model, n_static, dropout)

    def _propagate(self, h, i, keep=None):
        att = torch.einsum("btvd,btwd->btvw", self.q[i](h), self.kk[i](h)) / self.d_ob ** 0.5 + self.edge   # target v, source w
        if keep is not None:
            att = att.masked_fill(~keep, float("-inf"))
        alpha = torch.softmax(att, -1)
        return h + torch.relu(torch.einsum("btvw,btwd->btvd", alpha, self.v[i](h))), alpha

    def forward(self, x, time, static):
        B, T, V, _ = x.shape
        h = self.drop(torch.relu(torch.einsum("btvc,vcd->btvd", x, self.R_u)))
        h, alpha = self._propagate(h, 0)
        n_keep = max(1, int(round(V * (1 - self.prune))))
        thr = alpha.topk(n_keep, -1).values[..., -1:]
        h, _ = self._propagate(h, 1, keep=alpha >= thr)
        h = F.pad(h.reshape(B, T, -1), (0, self.pad))
        h = self.enc(h + sinusoid(T, h.shape[-1], h.device), mask=causal_mask(T, h.device))
        return self.head(self.norm(h), time, static)
