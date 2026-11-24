"""Causal preprocessing shared by every track and every model (PLAN 1.4).

All statistics come from the training split. Every output at hour t depends only on rows <= t of the same stay.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .container import Stays

Z_CLIP = 10.0      # z-scored values are clipped to [-Z_CLIP, Z_CLIP]
DELTA_CAP = 72.0   # hours since last observation is clipped here, then log-scaled to [0, 1]
EMA_ALPHA = 0.1    # patient's own causal running baseline (used by the HR-TGNN node input)
WINDOWS = (6, 12, 24)
STAT_NAMES = ("mean", "min", "max", "sd", "slope", "count")


@dataclass
class Stats:
    mean: np.ndarray
    sd: np.ndarray
    median: np.ndarray
    static_mean: np.ndarray
    static_sd: np.ndarray
    var_names: list[str]
    available: np.ndarray | None = None   # False = never observed in the training split; treated as always missing

    def __post_init__(self) -> None:
        if self.available is None:
            self.available = np.ones(len(self.var_names), bool)
        self.available = np.asarray(self.available, dtype=bool)

    def to_json(self) -> dict:
        return {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in asdict(self).items()}

    @staticmethod
    def from_json(d: dict) -> "Stats":
        return Stats(**{k: (v if k == "var_names" else np.asarray(v, dtype=bool if k == "available" else np.float32))
                        for k, v in d.items()})


def fit_stats(train: Stays) -> Stats:
    """Mean, SD and median of observed values per variable, training split only.

    A variable never observed in the training split is marked unavailable: it gets mean 0, SD 1, median 0 and is
    treated as always missing by every transform, on every dataset the statistics are applied to. A model cannot
    use, at test time, an input it never saw in training.
    """
    X = train.X.astype(np.float64)
    avail = np.isfinite(X).any(0)
    if not avail.any():
        raise ValueError("no variable is observed in the training split")
    X = np.where(avail[None, :], X, 0.0)
    sd = np.nanstd(X, 0)
    s = train.static.astype(np.float64)
    ssd = np.nanstd(s, 0)
    return Stats(np.nanmean(X, 0).astype(np.float32), np.where(sd > 0, sd, 1.0).astype(np.float32),
                 np.nanmedian(X, 0).astype(np.float32), np.nanmean(s, 0).astype(np.float32),
                 np.where(ssd > 0, ssd, 1.0).astype(np.float32), list(train.var_names), avail)


def _ffill_index(mask: np.ndarray) -> np.ndarray:
    """For each (t, v): row index of the latest observation at or before t, or -1."""
    T = mask.shape[0]
    idx = np.where(mask, np.arange(T)[:, None], -1)
    return np.maximum.accumulate(idx, axis=0)


def sequence_channels(x: np.ndarray, st: Stats) -> dict[str, np.ndarray]:
    """One stay, raw [T, V] with NaN -> causal channels, each [T, V] float32.

    value : z-scored; forward-filled; training median before the first observation
    mask  : 1 if observed in this hour
    delta : hours since last observation (hours since stay start + 1 if never observed), clipped and log-scaled
    diff  : z-scored change between the two most recent observations at or before t, 0 if fewer than two
    dev   : z-scored value minus the patient's exponential moving average of earlier filled values, 0 at hour 0
    """
    T, V = x.shape
    x = np.where(st.available[None, :], x, np.nan)
    mask = np.isfinite(x)
    last = _ffill_index(mask)
    cols = np.arange(V)[None, :]
    z = np.clip((np.where(mask, x, 0.0) - st.mean) / st.sd, -Z_CLIP, Z_CLIP)
    zmed = (st.median - st.mean) / st.sd
    value = np.where(last >= 0, z[np.maximum(last, 0), cols], zmed[None, :]).astype(np.float32)
    t = np.arange(T)[:, None]
    delta = np.where(last >= 0, t - last, t + 1).astype(np.float32)
    delta = np.log1p(np.minimum(delta, DELTA_CAP)) / np.log1p(DELTA_CAP)
    # previous observation strictly before the latest one
    prev_of_row = np.vstack([np.full((1, V), -1), last[:-1]])                 # latest obs strictly before row t
    prev = np.where(last >= 0, prev_of_row[np.maximum(last, 0), cols], -1)   # obs before the latest obs
    diff = np.where(prev >= 0, value - z[np.maximum(prev, 0), cols], 0.0).astype(np.float32)
    ema = np.empty_like(value)
    dev = np.zeros_like(value)
    ema[0] = value[0]
    for k in range(1, T):
        dev[k] = value[k] - ema[k - 1]
        ema[k] = (1 - EMA_ALPHA) * ema[k - 1] + EMA_ALPHA * value[k]
    return dict(value=value, mask=mask.astype(np.float32), delta=delta.astype(np.float32), diff=diff, dev=dev)


def static_features(static: np.ndarray, st: Stats) -> np.ndarray:
    """[n, S] -> [n, 2S]: z-scored (missing -> 0, the training mean) and a missing flag."""
    miss = ~np.isfinite(static)
    z = (np.where(miss, st.static_mean, static) - st.static_mean) / st.static_sd
    return np.concatenate([z, miss], 1).astype(np.float32)


def time_feature(T: int, start_hour: float = 0.0) -> np.ndarray:
    """Hours since ICU admission, log-scaled; given to every model."""
    return (np.log1p(np.arange(T, dtype=np.float32) + np.float32(start_hour)) / np.log1p(336.0)).astype(np.float32)


def window_features(x: np.ndarray, st: Stats) -> np.ndarray:
    """Tabular features for one stay, [T, F], each row from rows <= t only (PLAN 1.4 item 4).

    Per variable: last value (z, filled), mask, delta, and for each window of 6/12/24 h the mean, min, max, SD,
    slope (per hour) and count of the observed values. Windows without observations fall back to the filled value
    for mean/min/max and to 0 for SD and slope; slope needs two observations.
    """
    T, V = x.shape
    ch = sequence_channels(x, st)
    x = np.where(st.available[None, :], x, np.nan)
    z = np.clip((x - st.mean) / st.sd, -Z_CLIP, Z_CLIP).astype(np.float32)
    out = [ch["value"], ch["mask"], ch["delta"]]
    for W in WINDOWS:
        pad = np.concatenate([np.full((W - 1, V), np.nan, np.float32), z], 0)
        win = sliding_window_view(pad, W, axis=0)                 # [T, V, W], window ends at row t
        m = np.isfinite(win)
        cnt = m.sum(-1).astype(np.float32)
        w0 = np.where(m, win, 0.0)
        has = cnt > 0
        mean = np.where(has, w0.sum(-1) / np.maximum(cnt, 1), ch["value"])
        mn = np.where(has, np.where(m, win, np.inf).min(-1), ch["value"])
        mx = np.where(has, np.where(m, win, -np.inf).max(-1), ch["value"])
        var = np.where(has, (w0 ** 2).sum(-1) / np.maximum(cnt, 1) - (w0.sum(-1) / np.maximum(cnt, 1)) ** 2, 0.0)
        sd = np.sqrt(np.maximum(var, 0.0))
        tt = np.arange(W, dtype=np.float32)
        tm = np.where(m, tt, 0.0)
        tbar = tm.sum(-1) / np.maximum(cnt, 1)
        stt = (np.where(m, (tt - tbar[..., None]) ** 2, 0.0)).sum(-1)
        sxt = (np.where(m, (tt - tbar[..., None]) * (win - mean[..., None]), 0.0)).sum(-1)
        slope = np.where((cnt >= 2) & (stt > 0), sxt / np.where(stt > 0, stt, 1.0), 0.0)
        out += [mean, mn, mx, sd, slope, cnt / W]
    return np.concatenate([np.asarray(o, dtype=np.float32) for o in out], 1)


def window_feature_names(var_names: list[str]) -> list[str]:
    names = [f"{v}__{c}" for c in ("last", "mask", "delta") for v in var_names]
    for W in WINDOWS:
        names += [f"{v}__{s}{W}h" for s in STAT_NAMES for v in var_names]
    return names


def tabular_matrix(stays: Stays, st: Stats) -> tuple[np.ndarray, list[str]]:
    """All stays -> [n_rows, F] with the static and time features appended."""
    sf = static_features(stays.static, st)
    blocks = []
    for i in range(len(stays)):
        x = stays.X[stays.rows(i)]
        T = len(x)
        blocks.append(np.concatenate([window_features(x, st), np.repeat(sf[i][None], T, 0), time_feature(T, stays.start_hour[i])[:, None]], 1))
    names = window_feature_names(stays.var_names) + [f"static__{s}" for s in stays.static_names] + \
        [f"static__{s}_missing" for s in stays.static_names] + ["time__log_hours"]
    return np.concatenate(blocks, 0), names
