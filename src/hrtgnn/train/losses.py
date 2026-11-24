from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from ..data.preprocess import Stats

IMBALANCE = ("none", "pos_weight", "focal")
FOCAL_GAMMA = 2.0


def classification_loss(logits: torch.Tensor, y: torch.Tensor, kind: str, pos_weight: float) -> torch.Tensor:
    """logits, y: same shape; positions with y < 0 are ignored."""
    keep = y >= 0
    z, t = logits[keep], y[keep].float()
    if kind == "none":
        return F.binary_cross_entropy_with_logits(z, t)
    if kind == "pos_weight":
        return F.binary_cross_entropy_with_logits(z, t, pos_weight=torch.as_tensor(pos_weight, device=z.device))
    if kind == "focal":
        bce = F.binary_cross_entropy_with_logits(z, t, reduction="none")
        p_t = torch.exp(-bce)
        return ((1 - p_t) ** FOCAL_GAMMA * bce).mean()
    raise ValueError(kind)


class Directions:
    """Per-variable adverse direction in z-units: sign [V] (-1 down, +1 up, 0 none/two-sided), lo/hi [V] for two-sided."""

    def __init__(self, st: Stats, path: Path):
        cfg = yaml.safe_load(Path(path).read_text())
        V = len(st.var_names)
        self.sign = np.zeros(V, np.float32)
        self.lo = np.full(V, -np.inf, np.float32)
        self.hi = np.full(V, np.inf, np.float32)
        self.two = np.zeros(V, bool)
        for j, v in enumerate(st.var_names):
            if not st.available[j]:
                continue
            if v in cfg["down"]:
                self.sign[j] = -1
            elif v in cfg["up"]:
                self.sign[j] = 1
            elif v in cfg["two_sided"]:
                lo, hi = cfg["two_sided"][v]
                self.lo[j], self.hi[j], self.two[j] = (lo - st.mean[j]) / st.sd[j], (hi - st.mean[j]) / st.sd[j], True
        self.constrained = np.flatnonzero((self.sign != 0) | self.two)

    def to(self, device):
        self.t = {k: torch.as_tensor(getattr(self, k), device=device) for k in ("sign", "lo", "hi", "two")}
        self.cons_t = torch.as_tensor(self.constrained, device=device)
        return self


def perturb_adverse(x: torch.Tensor, lengths: torch.Tensor, d: Directions, gen: torch.Generator,
                    shift: tuple[float, float] = (0.5, 2.0)):
    """One copy per stay: one constrained variable is pushed further in its adverse direction by a random number of SDs
    from a random hour onward. Returns x_pert and push [B, T] (True where a non-zero push was applied)."""
    B, T, V, _ = x.shape
    dev = x.device
    v = d.cons_t[torch.randint(len(d.cons_t), (B,), generator=gen, device=dev)]
    t0 = (torch.rand(B, generator=gen, device=dev) * lengths).long()
    mag = shift[0] + (shift[1] - shift[0]) * torch.rand(B, generator=gen, device=dev)
    val = x[torch.arange(B, device=dev), :, v, 0]                                    # [B, T]
    two = d.t["two"][v][:, None]
    direction = torch.where(two, (val > d.t["hi"][v][:, None]).float() - (val < d.t["lo"][v][:, None]).float(),
                            d.t["sign"][v][:, None].expand(B, T))
    after = torch.arange(T, device=dev)[None, :] >= t0[:, None]
    delta = direction * mag[:, None] * after
    xp = x.clone()
    xp[torch.arange(B, device=dev), :, v, 0] = val + delta
    return xp, delta != 0


def responsiveness_loss(logit: torch.Tensor, logit_pert: torch.Tensor, push: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Hinge on any decrease in predicted risk after an adverse push (L_resp)."""
    m = push & valid
    if not m.any():
        return logit.new_zeros(())
    return torch.relu(logit - logit_pert)[m].mean()
