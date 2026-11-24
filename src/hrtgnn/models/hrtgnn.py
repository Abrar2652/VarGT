"""HR-TGNN v1 (PLAN 3.1). Nodes are physiological variables; time is handled per node; edges connect variables.

Shapes: B stays, T hours, V variables, d hidden size, K neighbour slots per target node (k sources + self).
Full specification: docs/model_spec.md.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .derive import derive
from .gat import DenseGATv2

EPS = 1e-6


class VariableGraph(nn.Module):
    """Directed graph over variables. A[i, j] >= 0 is the weight of edge j -> i (source j, target i).

    learned : A = ReLU(tanh(alpha (M1 M2^T - M2 M1^T))) from node embeddings, top-k sources per target (as in MTGNN)
    prior   : A = fixed prior matrix (absolute training-set partial correlations), top-k sources per target
    full    : every variable is a source of every target, no prior weight
    identity: self loops only (no graph)
    A self loop with weight 1 is always present.
    """

    def __init__(self, n_vars: int, mode: str = "learned", k: int = 8, emb: int = 16, alpha: float = 3.0,
                 prior: torch.Tensor | None = None):
        super().__init__()
        assert mode in ("learned", "prior", "full", "identity")
        self.V, self.mode, self.k, self.alpha = n_vars, mode, min(k, n_vars - 1), alpha
        if mode == "learned":
            self.e1 = nn.Embedding(n_vars, emb); self.e2 = nn.Embedding(n_vars, emb)
            self.l1 = nn.Linear(emb, emb); self.l2 = nn.Linear(emb, emb)
        p = torch.zeros(n_vars, n_vars) if prior is None else prior.clone().float()
        p.fill_diagonal_(0)
        self.register_buffer("prior", p / p.max().clamp_min(EPS))
        self.register_buffer("idx", torch.arange(n_vars))

    def adjacency(self) -> torch.Tensor:
        """[V, V] weights in [0, 1], zero diagonal."""
        if self.mode == "learned":
            m1 = torch.tanh(self.alpha * self.l1(self.e1(self.idx)))
            m2 = torch.tanh(self.alpha * self.l2(self.e2(self.idx)))
            a = torch.relu(torch.tanh(self.alpha * (m1 @ m2.T - m2 @ m1.T)))
            return a * (1 - torch.eye(self.V, device=a.device))
        if self.mode == "prior":
            return self.prior
        if self.mode == "full":
            return 1 - torch.eye(self.V, device=self.prior.device)
        return torch.zeros_like(self.prior)

    def forward(self):
        """Returns nbr [V, K] (slot 0 = self), log_prior [V, K], A [V, V]."""
        A = self.adjacency()
        self_idx = self.idx[:, None]
        if self.mode == "identity":
            return self_idx, torch.zeros(self.V, 1, device=A.device), A
        if self.mode == "full":
            others = self.idx[None, :].expand(self.V, -1)[~torch.eye(self.V, dtype=torch.bool, device=A.device)].view(self.V, -1)
            return torch.cat([self_idx, others], 1), torch.zeros(self.V, self.V, device=A.device), A
        w, src = A.topk(self.k, dim=1)                       # deterministic; sources of each target
        lp = torch.log(w + EPS)
        return torch.cat([self_idx, src], 1), torch.cat([torch.zeros(self.V, 1, device=A.device), lp], 1), A

    def prior_penalty(self, A: torch.Tensor) -> torch.Tensor:
        return ((A - self.prior) ** 2).mean()


class NodePool(nn.Module):
    """Attention pooling over nodes: [..., V, d] -> [..., d]"""

    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, h):
        w = torch.softmax(self.score(h), dim=-2)
        return (w * h).sum(-2), w.squeeze(-1)


class HRTGNN(nn.Module):
    def __init__(self, n_vars: int, n_static: int, hidden: int = 64, layers: int = 2, heads: int = 2, dropout: float = 0.1,
                 graph: str = "learned", k: int = 8, prior: torch.Tensor | None = None, fast_path: bool = True,
                 temporal: str = "gru", order: str = "time_first", static_attention: bool = False, **_):
        super().__init__()
        assert temporal in ("gru", "none") and order in ("time_first", "graph_first")
        d = hidden
        self.V, self.d, self.temporal, self.order, self.use_fast = n_vars, d, temporal, order, fast_path
        self.var_emb = nn.Embedding(n_vars, d)
        self.node_in = nn.Sequential(nn.Linear(5, d), nn.ReLU(), nn.Linear(d, d))
        self.node_mlp = nn.Sequential(nn.ReLU(), nn.Linear(d, d))
        if temporal == "gru":
            self.gru = nn.GRU(d, d, batch_first=True)
        self.graph = VariableGraph(n_vars, graph, k, prior=prior)
        self.gat = nn.ModuleList([DenseGATv2(d, d, heads, dropout, static_attention) for _ in range(layers)])
        self.norm = nn.ModuleList([nn.LayerNorm(d) for _ in range(layers)])
        self.drop = nn.Dropout(dropout)
        self.pool = NodePool(d)
        if fast_path:
            self.fast_in = nn.Sequential(nn.Linear(3, d), nn.ReLU(), nn.Linear(d, d))
            self.fast_emb = nn.Embedding(n_vars, d)
            self.fast_gat = DenseGATv2(d, d, heads, dropout, static_attention)
            self.fast_norm = nn.LayerNorm(d)
            self.fast_pool = NodePool(d)
            self.gate = nn.Linear(2 * d, d)
        self.readout = nn.Sequential(nn.Linear((2 if fast_path else 1) * d + n_static + 1, d), nn.ReLU(), nn.Dropout(dropout),
                                     nn.Linear(d, 1))

    def _time(self, h):        # [B, T, V, d] -> same, weight-shared causal GRU along time for each node
        if self.temporal == "none":
            return h
        B, T, V, d = h.shape
        z, _ = self.gru(h.transpose(1, 2).reshape(B * V, T, d))
        return z.reshape(B, V, T, d).transpose(1, 2)

    def _gat(self, gat, h, nbr, lp):
        """Gradient checkpointing during training: the [rows, V, K, d] edge tensors of one layer at a time are kept."""
        if self.training and h.requires_grad:
            return checkpoint(gat, h, nbr, lp, use_reentrant=False)
        return gat(h, nbr, lp)

    def _space(self, h, nbr, lp):
        for gat, norm in zip(self.gat, self.norm):
            m, alpha = self._gat(gat, h, nbr, lp)
            h = norm(h + self.drop(torch.relu(m)))
        return h, alpha

    def forward(self, x, time, static, return_aux: bool = False):
        value, mask, delta = x[..., 0], x[..., 1], x[..., 2]
        B, T, V = value.shape
        diff, dev = derive(value, mask)
        nbr, lp, A = self.graph()
        h = self.node_mlp(self.node_in(torch.stack([value, mask, delta, diff, dev], -1)) + self.var_emb.weight)   # [B,T,V,d]
        if self.order == "time_first":
            h, alpha = self._space(self._time(h), nbr, lp)
        else:
            h, alpha = self._space(h, nbr, lp)
            h = self._time(h)
        r, node_w = self.pool(h)                                                                                    # [B,T,d]
        feats = [r]
        gate = None
        if self.use_fast:
            f = self.fast_in(torch.stack([diff, dev, mask], -1)) + self.fast_emb.weight
            m, _ = self._gat(self.fast_gat, f, nbr, lp)
            f, _ = self.fast_pool(self.fast_norm(f + torch.relu(m)))
            gate = torch.sigmoid(self.gate(torch.cat([r, f], -1)))
            feats.append(gate * f)
        logit = self.readout(torch.cat(feats + [static[:, None, :].expand(B, T, -1), time[..., None]], -1)).squeeze(-1)
        if return_aux:
            return logit, dict(A=A, nbr=nbr, alpha=alpha, node_w=node_w, gate=gate)
        return logit

    def regularizer(self, weight: float) -> torch.Tensor:
        if weight <= 0 or self.graph.mode != "learned":
            return torch.zeros((), device=self.var_emb.weight.device)
        return weight * self.graph.prior_penalty(self.graph.adjacency())
