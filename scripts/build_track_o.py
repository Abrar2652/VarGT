#!/usr/bin/env python
"""Track O, PLAN 1.1: parse Challenge 2019 sets A and B, write processed arrays, fixed splits, training statistics
and the aggregate summary that docs/data_card.md is generated from. Open-access data."""
from __future__ import annotations

import json

import numpy as np

from hrtgnn.data import challenge2019 as c19
from hrtgnn.data import preprocess as pp
from hrtgnn.data import splits
from hrtgnn.data.container import Stays
from hrtgnn.paths import REPO, SPLIT_SEED, processed, DATA_ROOT


def describe(stays: Stays) -> dict:
    X = stays.X
    q = np.nanpercentile(X, [25, 50, 75], axis=0)
    by_stay = np.array([np.isfinite(X[stays.rows(i)]).any(0) for i in range(len(stays))])
    return {v: dict(missing_rate_hours=float(np.isnan(X[:, j]).mean()), stays_never_observed=float(1 - by_stay[:, j].mean()),
                    q25=float(q[0, j]), median=float(q[1, j]), q75=float(q[2, j]),
                    min=float(np.nanmin(X[:, j])), max=float(np.nanmax(X[:, j]))) for j, v in enumerate(stays.var_names)}


def split_summary(stays: Stays, ids: list[str]) -> dict:
    idx = np.flatnonzero(np.isin(stays.stay_id, ids))
    sub = stays.subset(idx)
    return dict(n_patients=len(sub), n_septic=int(np.isfinite(sub.event_hour).sum()),
                septic_patient_rate=float(np.isfinite(sub.event_hour).mean()), n_hours=int(len(sub.y)),
                hourly_prevalence=float((sub.y == 1).mean()), patient_days=float(len(sub.y) / 24))


def main() -> None:
    raw = DATA_ROOT / "challenge2019" / "raw"
    out = processed("challenge2019")
    version = c19.dataset_version(raw)
    summary: dict = {"dataset_version": version, "split_seed": SPLIT_SEED, "sets": {}, "directions": {}}
    data = {}
    for s in ("A", "B"):
        stays, audit = c19.build(raw, f"training_set{s}", version)
        stays.save(out / f"set{s}.npz")
        data[s] = stays
        st = stays.static
        summary["sets"][s] = dict(audit=audit, variables=describe(stays),
                                  age_median=float(np.nanmedian(st[:, 0])), male_rate=float(np.nanmean(st[:, 1])),
                                  static_missing={n: float(np.isnan(st[:, j]).mean()) for j, n in enumerate(stays.static_names)})
    for dev, ext in (("A", "B"), ("B", "A")):
        stays = data[dev]
        path = out / f"split_dev{dev}.json"
        if not path.exists():
            sp = splits.stratified_three_way(stays.stay_id, np.isfinite(stays.event_hour), 0.2, 0.2, SPLIT_SEED)
            splits.write_once(path, sp, dict(seed=SPLIT_SEED, dataset_version=version, rule="20% test first, then 80/20 train/val, stratified by septic status"))
        sp = splits.read(path)
        train = stays.subset(np.flatnonzero(np.isin(stays.stay_id, sp["train"])))
        stats = pp.fit_stats(train)
        (out / f"stats_dev{dev}.json").write_text(json.dumps(stats.to_json()))
        d = {k: split_summary(stays, v) for k, v in sp.items()}
        d["external"] = split_summary(data[ext], data[ext].stay_id.tolist())
        summary["directions"][f"{dev}to{ext}"] = d
    (REPO / "results" / "tables").mkdir(parents=True, exist_ok=True)
    (REPO / "results" / "tables" / "track_o_data_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v["audit"] for k, v in summary["sets"].items()}, indent=1))
    print(json.dumps(summary["directions"], indent=1))


if __name__ == "__main__":
    main()
