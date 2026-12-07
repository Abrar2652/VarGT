"""PhysioNet/CinC Challenge 2019 (open access): raw .psv files -> Stays (Task S)."""
from __future__ import annotations

import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

from .container import Stays

RANGES = yaml.safe_load((Path(__file__).resolve().parents[3] / "configs" / "challenge2019_ranges.yaml").read_text())

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
        "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
        "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime", "ICULOS"]
HEADER = VITALS + LABS + DEMOGRAPHICS + ["SepsisLabel"]
VARS = VITALS + LABS                      # the 34 time-varying clinical variables = graph nodes
STATIC = ["Age", "Gender", "HospAdmTime"]  # Unit1/Unit2 are site-specific administrative codes and are not model inputs
LABEL_SHIFT = 6                            # official: SepsisLabel = 1 for t >= t_sepsis - 6


def parse_file(path: Path) -> dict:
    with open(path) as fh:
        header = fh.readline().strip().split("|")
        if header != HEADER:
            raise ValueError(f"{path.name}: unexpected header")
        a = np.genfromtxt(fh, delimiter="|", dtype=np.float64, ndmin=2)
    col = {h: i for i, h in enumerate(HEADER)}
    lab = a[:, col["SepsisLabel"]]
    if np.isnan(lab).any() or not np.isin(lab, (0, 1)).all():
        raise ValueError(f"{path.name}: bad label")
    if np.any(np.diff(lab) < 0):
        raise ValueError(f"{path.name}: label is not monotone")
    iculos = a[:, col["ICULOS"]]
    first = int(np.argmax(lab)) if lab.any() else -1
    X = a[:, [col[v] for v in VARS]].astype(np.float32)
    n_out = {}
    for v, (lo, hi) in RANGES.items():
        j = VARS.index(v)
        bad = (X[:, j] < lo) | (X[:, j] > hi)
        n_out[v] = (int(bad.sum()), int(np.isfinite(X[:, j]).sum()))
        X[bad, j] = np.nan
    return dict(
        id=path.stem, X=X, y=lab.astype(np.int8), n_out=n_out,
        static=np.array([a[0, col[s]] for s in STATIC], dtype=np.float32),
        # row index of t_sepsis, exactly as the official scorer derives it: argmax(labels) - dt_optimal
        event_hour=np.float32(first + LABEL_SHIFT) if first >= 0 else np.float32(np.nan),
        iculos_start=float(iculos[0]), iculos_contiguous=bool(np.all(np.diff(iculos) == 1)),
        static_constant=bool(all(np.all((a[:, col[s]] == a[0, col[s]]) | np.isnan(a[:, col[s]])) for s in STATIC)),
        label_at_row0=bool(lab[0] == 1), unit=(a[0, col["Unit1"]], a[0, col["Unit2"]]),
    )


def build(raw_dir: Path, set_name: str, version: str, workers: int = 16) -> tuple[Stays, dict]:
    files = sorted((raw_dir / set_name).glob("p*.psv"))
    with Pool(workers) as pool:
        recs = pool.map(parse_file, files, chunksize=200)
    lens = np.array([len(r["y"]) for r in recs])
    ids = np.array([f"{set_name[-1]}_{r['id']}" for r in recs])
    stays = Stays(
        X=np.concatenate([r["X"] for r in recs]), y=np.concatenate([r["y"] for r in recs]),
        offsets=np.concatenate([[0], np.cumsum(lens)]).astype(np.int64), static=np.stack([r["static"] for r in recs]),
        event_hour=np.array([r["event_hour"] for r in recs], dtype=np.float32), stay_id=ids, patient_id=ids.copy(),
        var_names=list(VARS), static_names=list(STATIC), name=f"challenge2019_{set_name[-1]}", version=version,
        start_hour=np.array([r["iculos_start"] - 1 for r in recs], dtype=np.float32))
    audit = dict(
        n_files=len(files), n_rows=int(lens.sum()), n_septic=int(np.isfinite(stays.event_hour).sum()),
        len_min=int(lens.min()), len_median=float(np.median(lens)), len_max=int(lens.max()),
        n_iculos_start_gt1=int(sum(r["iculos_start"] > 1 for r in recs)),
        n_iculos_not_contiguous=int(sum(not r["iculos_contiguous"] for r in recs)),
        n_static_not_constant=int(sum(not r["static_constant"] for r in recs)),
        n_label_at_row0=int(sum(r["label_at_row0"] for r in recs)),
        n_event_after_record_end=int(np.nansum(stays.event_hour >= lens)),
        out_of_range_set_missing={v: dict(n=sum(r["n_out"][v][0] for r in recs), of_observed=sum(r["n_out"][v][1] for r in recs))
                                  for v in RANGES},
        start_hour_median_when_late=float(np.median([r["iculos_start"] - 1 for r in recs if r["iculos_start"] > 1] or [0])),
        n_unit_missing=int(sum(np.isnan(r["unit"][0]) for r in recs)),
    )
    return stays, audit


def dataset_version(raw_dir: Path) -> str:
    m = json.loads((raw_dir / "MANIFEST.json").read_text())
    return "1.0.0+" + "".join(m[s]["sha256_of_files"][:8] for s in ("training_setA", "training_setB"))
