#!/usr/bin/env python
"""Tune one sequence or graph model on one task (PLAN 2.2). Resumable: reruns continue the same Optuna study.
Usage: tune.py TASK MODEL [WORKER]"""
from __future__ import annotations

import sys

import optuna
import torch

from hrtgnn.train import loop, tuning

task, model = sys.argv[1], sys.argv[2]
P = tuning.PROTOCOL
worker = int(sys.argv[3]) if len(sys.argv) > 3 else 0
st, d = tuning.study(task, model, worker=worker)
space = tuning.neural_space(model)
fails = 0


def objective(trial: optuna.Trial) -> float:
    hp = tuning.suggest(trial, space)
    r = loop.train(task, model, hp, P["train_seed"], d / f"trial_{trial.number:03d}", max_epochs=P["max_epochs"],
                   patience=P["patience"], wall_cap_s=60 * P["wall_cap_minutes"], save_val_pred=False, verbose=False)
    for k in ("val_auroc", "best_epoch", "epochs", "train_seconds", "capped", "n_params"):
        trial.set_user_attr(k, r[k])
    print(f"trial {trial.number} auprc {r['val_auprc']:.4f} auroc {r['val_auroc']:.4f} epochs {r['epochs']} {r['train_seconds']:.0f}s {hp}", flush=True)
    return r["val_auprc"]


N = tuning.trial_budget(model)
while tuning.n_complete(st) < N:
    before = tuning.n_complete(st)
    st.optimize(objective, n_trials=1, catch=(RuntimeError, FloatingPointError))
    if tuning.n_complete(st) == before:
        fails += 1
        print("trial failed:", st.trials[-1].state, flush=True)
        torch.cuda.empty_cache()
        if fails > 10:
            sys.exit("more than 10 failed trials")
    tuning.export(st, task, model)
tuning.export(st, task, model)
best = max(tuning.budget_trials(st, N), key=lambda t: t.value)
print("best", best.value, best.params, flush=True)
