#!/usr/bin/env python
"""Search spaces and best configurations of every tuned model -> results/tables/hparams.csv (PLAN 2.2), and the gate
status of PLAN 2.3 on validation data -> results/tables/gates_<task>.json. Reads the Optuna studies only.
Usage: make_hparams.py TASK"""
import json
import sys

import pandas as pd
import yaml

from hrtgnn.paths import REPO
from hrtgnn.train import tuning, variants

task = sys.argv[1]
spaces = yaml.safe_load((REPO / "configs/search_spaces.yaml").read_text())
bases = sorted({v["base"] for v in variants.VARIANTS.values() if "base" in v})
rows, gates = [], {}
for base in bases:
    st, _ = tuning.study(task, base)
    target = tuning.PROTOCOL["n_trials"] if base != "lr" else 14
    trials = tuning.budget_trials(st, target)
    best = max(trials, key=lambda t: t.value)
    aurocs = [t.user_attrs["val_auroc"] for t in trials if "val_auroc" in t.user_attrs]
    rows.append(dict(task=task, model=base, n_trials=len(trials), best_trial=best.number, best_val_auprc=best.value,
                     best_val_auroc=best.user_attrs.get("val_auroc"), n_params=best.user_attrs.get("n_params"),
                     best_params=json.dumps(best.params, sort_keys=True),
                     search_space=json.dumps({**(spaces["common"] if base in spaces["models"] else {}), **{**spaces["models"], **spaces["tabular"]}[base]}, sort_keys=True)))
    gates[base] = dict(min_val_auroc=min(aurocs), max_val_auroc=max(aurocs), n_trials=len(trials),
                       below_chance=min(aurocs) < 0.5, suspected_leakage=max(aurocs) > 0.97)
out = REPO / "results/tables/hparams.csv"
old = pd.read_csv(out) if out.exists() else pd.DataFrame()
if len(old):
    old = old[old.task != task]
pd.concat([old, pd.DataFrame(rows)]).to_csv(out, index=False)
status = dict(task=task, models=gates, any_below_chance=any(g["below_chance"] for g in gates.values()),
              any_suspected_leakage=any(g["suspected_leakage"] for g in gates.values()),
              lr_best_val_auroc=next(r["best_val_auroc"] for r in rows if r["model"] == "lr"))
(REPO / f"results/tables/gates_{task}.json").write_text(json.dumps(status, indent=1))
print(pd.DataFrame(rows)[["model", "n_trials", "best_val_auprc", "best_val_auroc", "n_params"]].round(4).to_string(index=False))
print({k: v for k, v in status.items() if k != "models"})
