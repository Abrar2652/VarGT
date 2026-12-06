"""Phase 4 ablations of the headline model (PLAN Phase 4). Each ablation is the headline configuration (`hrtgnn` in
variants.py: tuned hyperparameters plus the chosen lambda) with one change, trained with ABLATION_SEEDS. The row "full"
is the headline model itself (seeds 0 to 2 of runs/final), so the ablation baseline and the headline number agree.

override  : hyperparameters or constructor arguments changed
drop      : variables withheld at training and at evaluation (feature-group ablations)
model     : a different model class (re-tuned with the reduced budget of configs/search_spaces.yaml, stated in the tables)
same_as   : this row is an existing final-training variant, not a new run
"""
from __future__ import annotations

from . import tuning, variants
from .data import LAB_VARS

ABLATION_SEEDS = (0, 1, 2)
# Challenge 2019 names for the groups of PLAN Phase 4. Not recorded in this dataset: GCS (no neurological group), sodium.
GROUPS = {
    "challenge2019": {
        "hemodynamic": ["HR", "SBP", "DBP", "MAP"], "respiratory": ["Resp", "O2Sat", "FiO2"], "temperature": ["Temp"],
        "metabolic": ["Glucose", "Lactate", "pH", "HCO3"], "renal": ["Creatinine", "BUN"], "hematology": ["WBC", "Hgb", "Platelets"],
        "electrolytes_liver": ["Potassium", "Bilirubin_total"],
    }
}
VITALS = {"challenge2019": ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]}


def table(task: str, dataset: str) -> dict[str, dict]:
    hp = variants.best_params(task, "hrtgnn")
    tuned_mu = float(hp.get("prior_reg", 0.0))
    a: dict[str, dict] = {"full": dict(same_as="hrtgnn")}
    a["graph_identity"] = dict(override=dict(graph="identity"))
    a["graph_full"] = dict(override=dict(graph="full"))
    a["graph_prior_only"] = dict(override=dict(graph="prior"))
    if tuned_mu > 0:
        a["graph_learned_with_prior"] = dict(same_as="hrtgnn")
        a["graph_learned_only"] = dict(override=dict(prior_reg=0.0))
    else:
        a["graph_learned_only"] = dict(same_as="hrtgnn")
        a["graph_learned_with_prior"] = dict(override=dict(prior_reg=0.01))
    a["static_attention"] = dict(override=dict(static_attention=True))
    a["no_temporal_encoder"] = dict(override=dict(temporal="none"))
    a["graph_before_time"] = dict(override=dict(order="graph_first"))
    a["nodes_as_timestamps"] = dict(model="tsgraph")
    a["no_fast_path"] = dict(same_as="hrtgnn_no_fast")
    a["no_lresp"] = dict(same_as="hrtgnn_no_lresp")
    a["no_fast_path_no_lresp"] = dict(same_as="hrtgnn_no_fast_no_lresp")
    for L in (1, 2, 3):
        a[f"layers_{L}"] = dict(same_as="hrtgnn") if hp["layers"] == L else dict(override=dict(layers=L))
    for d in (32, 64, 128):
        a[f"hidden_{d}"] = dict(same_as="hrtgnn") if hp["hidden"] == d else dict(override=dict(hidden=d))
    for g, vs in GROUPS[dataset].items():
        a[f"without_{g}"] = dict(drop=vs)
    a["vitals_only"] = dict(drop=LAB_VARS[dataset])
    a["labs_only"] = dict(drop=VITALS[dataset])
    return a


def config(task: str, dataset: str, name: str) -> tuple[str, dict, list[str]]:
    """-> (model class name, hyperparameters, withheld variables) of an ablation that needs its own runs."""
    a = table(task, dataset)[name]
    assert "same_as" not in a, f"{name} is the final-training variant {a.get('same_as')}"
    if "model" in a:
        st, _ = tuning.study(task, a["model"])
        n = tuning.REDUCED_TRIALS
        if tuning.n_complete(st) < n:
            raise RuntimeError(f"reduced-budget tuning of {a['model']} is not complete")
        hp = dict(max(tuning.budget_trials(st, n), key=lambda t: t.value).params)
        return a["model"], hp, []
    _, model, hp = variants.config(task, "hrtgnn")
    hp.update(a.get("override", {}))
    return model, hp, list(a.get("drop", []))


def runs_needed(task: str, dataset: str) -> list[str]:
    return [n for n, a in table(task, dataset).items() if "same_as" not in a]
