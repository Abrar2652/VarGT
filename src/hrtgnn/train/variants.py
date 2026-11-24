"""Every model that appears in the result tables, and how its final configuration is derived from tuning.

base      : Optuna study whose best trial gives the hyperparameters
lresp     : True = add the responsiveness loss with the lambda chosen for `base` by scripts/select_lambda.py
override  : constructor arguments changed relative to the tuned configuration (ablation rule: same hyperparameters)
kind      : seq (sequence/graph model), tab (tabular), score (no training)
"""
from __future__ import annotations

import json

import optuna

from ..paths import REPO
from . import tuning

VARIANTS: dict[str, dict] = {
    "news2": dict(kind="score"),
    "lr": dict(kind="tab", base="lr"), "rf": dict(kind="tab", base="rf"), "xgb": dict(kind="tab", base="xgb"),
    "mlp": dict(kind="tab", base="mlp"),
    "lstm": dict(kind="seq", base="lstm"), "grud": dict(kind="seq", base="grud"), "tcn": dict(kind="seq", base="tcn"),
    "transformer": dict(kind="seq", base="transformer"), "stgcn": dict(kind="seq", base="stgcn"),
    "mtgnn": dict(kind="seq", base="mtgnn"), "raindrop": dict(kind="seq", base="raindrop"),
    # headline model and the mechanism controls of PLAN 3.2
    "hrtgnn": dict(kind="seq", base="hrtgnn", lresp=True),
    "hrtgnn_no_lresp": dict(kind="seq", base="hrtgnn"),
    "hrtgnn_no_fast": dict(kind="seq", base="hrtgnn", lresp=True, override=dict(fast_path=False)),
    "hrtgnn_no_fast_no_lresp": dict(kind="seq", base="hrtgnn", override=dict(fast_path=False)),
    "lstm_lresp": dict(kind="seq", base="lstm", lresp=True),
    "transformer_lresp": dict(kind="seq", base="transformer", lresp=True),
}
FINAL_SEEDS = (0, 1, 2, 3, 4)
LAMBDA_GRID = (0.01, 0.03, 0.1, 0.3, 1.0)
TOL_AUPRC, TOL_ECE = 0.005, 0.01


def best_params(task: str, base: str) -> dict:
    st, _ = tuning.study(task, base)
    n = tuning.n_complete(st)
    target = tuning.PROTOCOL["n_trials"] if base != "lr" else 14
    if n < target:
        raise RuntimeError(f"tuning of {base} on {task} is not complete ({n}/{target} trials)")
    return dict(max(tuning.budget_trials(st, target), key=lambda t: t.value).params)


def lambda_file(task: str, base: str):
    return REPO / "results" / "tables" / f"lambda_{task}_{base}.json"


def config(task: str, variant: str) -> tuple[str, str, dict]:
    """-> (kind, model class name, hyperparameters)"""
    v = VARIANTS[variant]
    if v["kind"] == "score":
        return "score", variant, {}
    hp = best_params(task, v["base"])
    hp.update(v.get("override", {}))
    if v.get("lresp"):
        hp["lresp"] = json.loads(lambda_file(task, v["base"]).read_text())["chosen_lambda"]
    return v["kind"], v["base"], hp
