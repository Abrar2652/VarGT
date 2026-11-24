"""Patient-level splits. A split file is written once and never regenerated (PLAN 1.2 item 6)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def stratified_three_way(patient_ids: np.ndarray, patient_positive: np.ndarray, test_frac: float, val_frac_of_rest: float,
                         seed: int) -> dict[str, list[str]]:
    """Carve the test set first, then split the rest into train/validation; both steps stratified by the outcome.

    `patient_ids` must be unique: one entry per patient, with that patient's outcome.
    """
    patient_ids = np.asarray(patient_ids)
    pos = np.asarray(patient_positive).astype(bool)
    assert len(set(patient_ids.tolist())) == len(patient_ids), "patient ids must be unique"
    rng = np.random.default_rng(seed)
    out: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    for stratum in (True, False):
        ids = np.sort(patient_ids[pos == stratum])
        ids = ids[rng.permutation(len(ids))]
        n_test = int(round(test_frac * len(ids)))
        n_val = int(round(val_frac_of_rest * (len(ids) - n_test)))
        out["test"] += ids[:n_test].tolist()
        out["val"] += ids[n_test:n_test + n_val].tolist()
        out["train"] += ids[n_test + n_val:].tolist()
    return {k: sorted(v) for k, v in out.items()}


def write_once(path: Path, split: dict[str, list[str]], meta: dict) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; split files are never regenerated")
    assert_disjoint(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"meta": meta, "split": split}))


def read(path: Path) -> dict[str, list[str]]:
    split = json.loads(path.read_text())["split"]
    assert_disjoint(split)
    return split


def assert_disjoint(split: dict[str, list[str]]) -> None:
    seen: set[str] = set()
    for name, ids in split.items():
        s = set(ids)
        if len(s) != len(ids):
            raise AssertionError(f"duplicate ids inside split '{name}'")
        if seen & s:
            raise AssertionError(f"patient appears in more than one split (found at '{name}')")
        seen |= s
