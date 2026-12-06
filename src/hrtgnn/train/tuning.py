from __future__ import annotations

from pathlib import Path

import optuna
import yaml

from ..paths import REPO

SPACES = yaml.safe_load((REPO / "configs" / "search_spaces.yaml").read_text())
PROTOCOL = SPACES["protocol"]
REDUCED_TRIALS = SPACES["reduced"]["n_trials"]


def trial_budget(model: str) -> int:
    return REDUCED_TRIALS if model in SPACES["reduced"]["models"] else PROTOCOL["n_trials"]


def suggest(trial: optuna.Trial, space: dict) -> dict:
    out = {}
    for name, s in space.items():
        if s["type"] == "cat":
            out[name] = trial.suggest_categorical(name, s["choices"])
        elif s["type"] == "log":
            out[name] = trial.suggest_float(name, s["low"], s["high"], log=True)
        elif s["type"] == "float":
            out[name] = trial.suggest_float(name, s["low"], s["high"])
        elif s["type"] == "int":
            out[name] = trial.suggest_int(name, s["low"], s["high"])
        elif s["type"] == "logint":
            out[name] = trial.suggest_int(name, s["low"], s["high"], log=True)
        else:
            raise ValueError(s["type"])
    return out


def neural_space(model: str) -> dict:
    return {**SPACES["common"], **SPACES["models"][model]}


def study(task: str, model: str, root: Path | None = None, worker: int = 0) -> tuple[optuna.Study, Path]:
    """worker > 0: an extra process on the same study; its sampler seed is sampler_seed + worker so that workers do not
    propose identical trials. The trial budget is shared: budget_trials() returns the first n_trials completed trials."""
    d = (root or REPO / "runs" / "tune") / task / model
    d.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    st = optuna.create_study(study_name=f"{task}_{model}", storage=f"sqlite:///{d / 'study.db'}", direction="maximize",
                             sampler=optuna.samplers.TPESampler(seed=PROTOCOL["sampler_seed"] + worker), load_if_exists=True)
    return st, d


def n_complete(st: optuna.Study) -> int:
    return sum(t.state == optuna.trial.TrialState.COMPLETE for t in st.trials)


def budget_trials(st: optuna.Study, n: int | None = None) -> list:
    """The first n completed trials in order of completion: the tuning budget. Later trials, if any, are ignored."""
    done = sorted((t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE), key=lambda t: t.datetime_complete)
    return done[: (n or PROTOCOL["n_trials"])]


def export(st: optuna.Study, task: str, model: str) -> None:
    """Every trial (including failed ones) to results/tables/tuning_<task>_<model>.csv."""
    df = st.trials_dataframe(attrs=("number", "value", "state", "duration", "params", "user_attrs"))
    out = REPO / "results" / "tables" / f"tuning_{task}_{model}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
