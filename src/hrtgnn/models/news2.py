"""NEWS2 (Royal College of Physicians, 2017) computed hourly from causally carried-forward vital signs.

Each component is scored from the latest value observed at or before the hour; a component never observed so far scores 0.
SpO2 scale 1 is used for everyone. Supplemental oxygen is inferred from FiO2 > 0.21 (latest value); no FiO2 so far counts
as room air. Level of consciousness scores 0 when the dataset has no consciousness variable; with GCS, a total below 15
scores 3 (new confusion or worse).
"""
from __future__ import annotations

import numpy as np

ALIASES = {"resp": ("Resp", "respiratory_rate"), "spo2": ("O2Sat", "spo2"), "fio2": ("FiO2", "fio2"), "sbp": ("SBP", "sbp"),
           "hr": ("HR", "heart_rate"), "temp": ("Temp", "temperature"), "gcs": ("GCS", "gcs")}


def _ffill(x: np.ndarray) -> np.ndarray:
    T = len(x)
    idx = np.maximum.accumulate(np.where(np.isfinite(x), np.arange(T), -1))
    return np.where(idx >= 0, x[np.maximum(idx, 0)], np.nan)


def _bands(v: np.ndarray, edges: list[float], scores: list[int]) -> np.ndarray:
    """scores[i] applies to edges[i-1] < v <= edges[i]; NaN scores 0."""
    out = np.asarray(scores)[np.searchsorted(np.asarray(edges), np.nan_to_num(v, nan=0.0), side="left")]
    return np.where(np.isfinite(v), out, 0)


def news2(x: np.ndarray, var_names: list[str]) -> np.ndarray:
    """x: raw values [T, V] in clinical units with NaN. Returns the hourly NEWS2 total [T]."""
    col = {}
    for key, names in ALIASES.items():
        j = next((var_names.index(n) for n in names if n in var_names), None)
        col[key] = _ffill(x[:, j].astype(np.float64)) if j is not None else np.full(len(x), np.nan)
    s = _bands(col["resp"], [8, 11, 20, 24], [3, 1, 0, 2, 3])
    s = s + _bands(col["spo2"], [91, 93, 95], [3, 2, 1, 0])
    s = s + np.where(np.isfinite(col["fio2"]) & (col["fio2"] > 0.21), 2, 0)
    s = s + _bands(col["sbp"], [90, 100, 110, 219], [3, 2, 1, 0, 3])
    s = s + _bands(col["hr"], [40, 50, 90, 110, 130], [3, 1, 0, 1, 2, 3])
    s = s + _bands(col["temp"], [35.0, 36.0, 38.0, 39.0], [3, 1, 0, 1, 2])
    s = s + np.where(np.isfinite(col["gcs"]) & (col["gcs"] < 15), 3, 0)
    return s.astype(np.float32)
