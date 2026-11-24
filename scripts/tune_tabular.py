#!/usr/bin/env python
"""Tune one tabular baseline (PLAN 2.2). lr: full grid; rf, xgb, mlp: 30 Optuna trials. Resumable.
Usage: tune_tabular.py TASK MODEL"""
import itertools
import sys

import optuna

from hrtgnn.eval.basic import auroc_auprc
from hrtgnn.train import tabular, tuning

task, model = sys.argv[1], sys.argv[2]
P = tuning.PROTOCOL
st, d = tuning.study(task, model)
_, yva = tabular.features(task, "val")
keep = yva >= 0
if model == "mlp":
    space = tuning.neural_space("mlp")
else:
    space = tuning.SPACES["tabular"][model]
grid = all(s["type"] == "grid" for s in space.values())
if grid:
    combos = [dict(zip(space, c)) for c in itertools.product(*[s["choices"] for s in space.values()])]
    seen = [t.params for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
    for c in combos:
        if c not in seen:
            st.enqueue_trial(c, skip_if_exists=True)
    n_target = len(combos)
    space = {k: {"type": "cat", "choices": s["choices"]} for k, s in space.items()}
else:
    n_target = P["n_trials"]


def objective(trial):
    hp = tuning.suggest(trial, space)
    scores, info = tabular.fit_predict(task, model, hp, P["train_seed"], wall_cap_s=60 * P["wall_cap_minutes"])
    m = auroc_auprc(yva[keep], scores["val"][keep])
    trial.set_user_attr("val_auroc", m["auroc"])
    for k, v in info.items():
        trial.set_user_attr(k, v)
    print(f"trial {trial.number} auprc {m['auprc']:.4f} auroc {m['auroc']:.4f} {info} {hp}", flush=True)
    return m["auprc"]


while tuning.n_complete(st) < n_target:
    st.optimize(objective, n_trials=1)
    tuning.export(st, task, model)
tuning.export(st, task, model)
print("best", st.best_value, st.best_params, flush=True)
