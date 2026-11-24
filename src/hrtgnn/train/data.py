"""Tensors for sequence models. Storage is concatenated rows; a batch is gathered and padded on the device."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..data import preprocess as pp
from ..data import splits as splits_mod
from ..data.container import Stays
from ..paths import processed

CH = ("value", "mask", "delta")   # stored channels; diff and dev are derived in torch (models/derive.py)


@dataclass
class SeqData:
    x: torch.Tensor          # [N_rows + 1, V, 3]; the last row is zeros and is used for padding
    y: torch.Tensor          # [N_rows + 1] int8, -1 = not a prediction time / padding
    time: torch.Tensor       # [N_rows + 1]
    static: torch.Tensor     # [n, S2]
    offsets: np.ndarray
    lengths: np.ndarray
    stay_id: np.ndarray
    patient_id: np.ndarray
    event_hour: np.ndarray

    def __len__(self) -> int:
        return len(self.lengths)

    def to(self, device) -> "SeqData":
        return SeqData(self.x.to(device), self.y.to(device), self.time.to(device), self.static.to(device), self.offsets,
                       self.lengths, self.stay_id, self.patient_id, self.event_hour)

    def batch(self, idx: np.ndarray) -> dict[str, torch.Tensor]:
        """idx: stay indices -> x [B, T, V, 3], time [B, T], static [B, S2], y [B, T] (-1 = pad), valid [B, T] bool."""
        dev = self.x.device
        L = torch.as_tensor(self.lengths[idx], device=dev)
        T = int(L.max())
        ar = torch.arange(T, device=dev)[None, :]
        valid = ar < L[:, None]
        rows = torch.as_tensor(self.offsets[idx], device=dev)[:, None] + ar
        rows = torch.where(valid, rows, torch.full_like(rows, self.x.shape[0] - 1))
        return dict(x=self.x[rows], time=self.time[rows], static=self.static[torch.as_tensor(idx, device=dev)],
                    y=self.y[rows].long(), valid=valid, lengths=L)


def build_seq(stays: Stays, st: pp.Stats) -> SeqData:
    N, V = stays.X.shape
    x = np.zeros((N + 1, V, 3), np.float32)
    time = np.zeros(N + 1, np.float32)
    for i in range(len(stays)):
        r = stays.rows(i)
        ch = pp.sequence_channels(stays.X[r], st)
        for k, name in enumerate(CH):
            x[r, :, k] = ch[name]
        time[r] = pp.time_feature(r.stop - r.start, stays.start_hour[i])
    y = np.concatenate([stays.y, [-1]]).astype(np.int8)
    return SeqData(torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(time),
                   torch.from_numpy(pp.static_features(stays.static, st)), stays.offsets[:-1].copy(), stays.lengths.copy(),
                   stays.stay_id, stays.patient_id, stays.event_hour)


def length_bucketed_batches(lengths: np.ndarray, rows_per_batch: int, rng: np.random.Generator | None) -> list[np.ndarray]:
    """Batches of stays with similar length; each batch has at most rows_per_batch padded rows (B * T_max).
    With rng the stays are shuffled within length ties and the batch order is shuffled; without it the order is fixed."""
    key = lengths + (rng.random(len(lengths)) if rng is not None else 0)
    order = np.argsort(-key, kind="stable")
    batches, cur, tmax = [], [], 0
    for i in order:
        t = max(tmax, int(lengths[i]))
        if cur and t * (len(cur) + 1) > rows_per_batch:
            batches.append(np.array(cur)); cur, t = [], int(lengths[i])
        cur.append(i); tmax = t
    if cur:
        batches.append(np.array(cur))
    if rng is not None:
        batches = [batches[j] for j in rng.permutation(len(batches))]
    return batches


TASKS = {  # task -> (dataset folder, development file, split file, stats file, external files)
    "S_AtoB": ("challenge2019", "setA.npz", "split_devA.json", "stats_devA.json", {"B": "setB.npz"}),
    "S_BtoA": ("challenge2019", "setB.npz", "split_devB.json", "stats_devB.json", {"A": "setA.npz"}),
}
HORIZON = {"S_AtoB": 12, "S_BtoA": 12}   # alarm horizon in hours (docs/analysis_plan.md)
LAB_VARS = {"challenge2019": ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
                              "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
                              "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]}
DEV_SPLITS = ("train", "val")   # the only splits a tuning or training job may load


def load_stats(task: str) -> pp.Stats:
    ds, _, _, stats, _ = TASKS[task]
    return pp.Stats.from_json(json.loads((processed(ds) / stats).read_text()))


def load_split(task: str, split: str) -> Stays:
    """split in train / val / test / external:<name>. Test and external data are loaded only by the final evaluation."""
    ds, dev, split_file, _, ext = TASKS[task]
    root: Path = processed(ds)
    if split.startswith("external:"):
        return Stays.load(root / ext[split.split(":", 1)[1]])
    stays = Stays.load(root / dev)
    ids = splits_mod.read(root / split_file)[split]
    return stays.subset(np.flatnonzero(np.isin(stays.patient_id, ids)))


def apply_condition(stays: Stays, condition: str, dataset: str) -> Stays:
    """Missingness-robustness conditions (PLAN Phase 7 item 5), applied to raw values before preprocessing.
    clean | vitals_only (laboratory values withheld) | dropout<pct>_r<rep> (that share of observed values removed at random)."""
    if condition == "clean":
        return stays
    X = stays.X.copy()
    if condition == "vitals_only":
        X[:, [stays.var_names.index(v) for v in LAB_VARS[dataset]]] = np.nan
    elif condition.startswith("dropout"):
        pct, rep = condition[len("dropout"):].split("_r")
        rng = np.random.default_rng([int(pct), int(rep), len(stays)])
        X[np.isfinite(X) & (rng.random(X.shape) < int(pct) / 100)] = np.nan
    else:
        raise ValueError(condition)
    return Stays(X, stays.y, stays.offsets, stays.static, stays.event_hour, stays.stay_id, stays.patient_id, stays.var_names,
                 stays.static_names, stays.name, stays.version, stays.start_hour)
