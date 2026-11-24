"""Common in-memory layout for every task and dataset.

One `Stays` object holds all stays of one dataset on an hourly grid:
  X          float32 [n_rows, V]   raw values in harmonized units, NaN = not observed in that hour
  y          int8    [n_rows]      hourly label; -1 = hour is not a prediction time (not scored, not trained on)
  offsets    int64   [n_stays+1]   rows of stay i are offsets[i]:offsets[i+1]; row k of a stay is hour k (0-based)
  static     float32 [n_stays, S]  static covariates, NaN = missing
  event_hour float32 [n_stays]     hour index of the event on the stay's grid (may exceed the stay length); NaN = no event
  start_hour float32 [n_stays]     hours since ICU admission at row 0
  stay_id, patient_id              arrays of str
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Stays:
    X: np.ndarray
    y: np.ndarray
    offsets: np.ndarray
    static: np.ndarray
    event_hour: np.ndarray
    stay_id: np.ndarray
    patient_id: np.ndarray
    var_names: list[str]
    static_names: list[str]
    name: str = ""
    version: str = ""
    start_hour: np.ndarray | None = None   # hours since ICU admission at row 0 of each stay (0 unless the record starts late)

    def __post_init__(self) -> None:
        n = len(self.stay_id)
        if self.start_hour is None:
            self.start_hour = np.zeros(n, np.float32)
        assert len(self.start_hour) == n
        assert self.offsets.shape == (n + 1,) and self.offsets[0] == 0 and self.offsets[-1] == len(self.X) == len(self.y)
        assert np.all(np.diff(self.offsets) > 0), "empty stay"
        assert self.X.shape[1] == len(self.var_names) and self.static.shape == (n, len(self.static_names))
        assert len(self.patient_id) == n == len(self.event_hour) and len(set(self.stay_id.tolist())) == n

    def __len__(self) -> int:
        return len(self.stay_id)

    @property
    def lengths(self) -> np.ndarray:
        return np.diff(self.offsets)

    def rows(self, i: int) -> slice:
        return slice(int(self.offsets[i]), int(self.offsets[i + 1]))

    def subset(self, idx: np.ndarray) -> "Stays":
        idx = np.asarray(idx)
        lens = self.lengths[idx]
        rows = np.concatenate([np.arange(self.offsets[i], self.offsets[i + 1]) for i in idx]) if len(idx) else np.zeros(0, int)
        return Stays(self.X[rows], self.y[rows], np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), self.static[idx],
                     self.event_hour[idx], self.stay_id[idx], self.patient_id[idx], self.var_names, self.static_names,
                     self.name, self.version, self.start_hour[idx])

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, X=self.X, y=self.y, offsets=self.offsets, static=self.static, event_hour=self.event_hour,
                            stay_id=self.stay_id.astype(str), patient_id=self.patient_id.astype(str),
                            var_names=np.array(self.var_names), static_names=np.array(self.static_names),
                            name=self.name, version=self.version, start_hour=self.start_hour)

    @staticmethod
    def load(path: Path) -> "Stays":
        z = np.load(path, allow_pickle=False)
        return Stays(z["X"], z["y"], z["offsets"], z["static"], z["event_hour"], z["stay_id"], z["patient_id"],
                     z["var_names"].tolist(), z["static_names"].tolist(), str(z["name"]), str(z["version"]), z["start_hour"])
