"""Causal derived node features, computed in torch from (value, mask) so that input perturbations propagate."""
from __future__ import annotations

import torch

EMA_ALPHA = 0.1   # must equal data.preprocess.EMA_ALPHA (checked by a test)


def derive(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """value, mask: [B, T, V]. Returns diff and dev, each [B, T, V], identical to data.preprocess.sequence_channels.

    diff: change between the two most recent observations at or before t (0 with fewer than two observations)
    dev : value minus the exponential moving average of the values before t (0 at hour 0)
    """
    B, T, V = value.shape
    m = mask > 0.5
    prev_value = torch.cat([value[:, :1], value[:, :-1]], 1)
    seen_before = torch.cat([torch.zeros_like(m[:, :1]), (torch.cumsum(m, 1) > 0)[:, :-1]], 1)
    d_at_obs = torch.where(m & seen_before, value - prev_value, torch.zeros_like(value))
    t = torch.arange(T, device=value.device)[None, :, None].expand(B, T, V)
    last = torch.cummax(torch.where(m, t, torch.zeros_like(t)), 1).values     # index of the latest observation (0 if none)
    diff = torch.gather(d_at_obs, 1, last)
    dev = torch.zeros_like(value)
    ema = value[:, 0]
    out = [dev[:, 0]]
    for k in range(1, T):
        out.append(value[:, k] - ema)
        ema = (1 - EMA_ALPHA) * ema + EMA_ALPHA * value[:, k]
    return diff, torch.stack(out, 1)
