#!/usr/bin/env python
"""Same-patient comparison of the two development hospitals (exploratory, post hoc; docs/decisions.md item 26).

For each hospital H, the patients of H's internal test split are scored by the models developed on H (their saved internal
test predictions) and by the models developed on the other hospital (the rows of their saved external predictions on H that
belong to those patients). No model is run. The transfer gap is "developed elsewhere minus developed here" on the same
patients, with the same patient-level bootstrap as scripts/evaluate.py, so the "developed here" values and intervals
reproduce the internal test results exactly (checked below).
Writes results/eval/crossed_hospital.json, results/tables/crossed_hospital_<H>.csv/.tex and registry rows.
Usage: crossed_hospital.py [--no-registry] [--n-boot N]"""
import argparse
import json

import numpy as np
import pandas as pd
import torch

from vargt import figstyle as fs
from vargt import registry
from vargt.eval import metrics, pipeline as pl
from vargt.paths import REPO
from vargt.stats import bootstrap as bs
from vargt.train import variants
from vargt.train.data import TASKS, load_split

ap = argparse.ArgumentParser()
ap.add_argument("--no-registry", action="store_true"); ap.add_argument("--n-boot", type=int, default=bs.N_BOOT)
a = ap.parse_args()
HOSP = {"A": ("S_AtoB", "S_BtoA"), "B": ("S_BtoA", "S_AtoB")}     # hospital -> (task developed there, task developed elsewhere)
KEYS = ("instance_auroc", "instance_auprc", "stay_auroc", "stay_auprc")
HEAD = "hrtgnn"
TRAINED = [m for m in fs.MODEL_STYLE if m in variants.VARIANTS and variants.VARIANTS[m]["kind"] != "score"]   # NEWS2 is the same score in both directions
dev = "cuda" if torch.cuda.is_available() else "cpu"
EXP = "crossed_hospital_exploratory"


def seed_avg_logit(task, model, fname):
    sc = [np.load(REPO / "runs" / "final" / task / model / f"seed{k}" / fname).astype(np.float64) for k in variants.FINAL_SEEDS]
    p = np.clip(np.mean([metrics.sigmoid(s) for s in sc], 0), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def f3(x):
    return f"{x:.3f}"


def pv(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


res = dict(note="exploratory, post hoc (docs/decisions.md item 26)", n_boot=a.n_boot, boot_seed=bs.BOOT_SEED, hospitals={})
for H, (here, other) in HOSP.items():
    te, ext = load_split(here, "test"), load_split(other, f"external:{H}")
    pos = {s: i for i, s in enumerate(ext.stay_id)}
    idx = np.array([pos[s] for s in te.stay_id])
    rows = np.concatenate([np.arange(ext.offsets[i], ext.offsets[i + 1]) for i in idx])
    assert np.array_equal(ext.y[rows], te.y) and np.array_equal(ext.patient_id[idx], te.patient_id), "row alignment failed"
    co = dict(y=te.y, offsets=te.offsets, event_hour=te.event_hour, patient_id=te.patient_id)
    _, n_pat = bs.patient_index(te.patient_id)
    mult = bs.multiplicities(n_pat, a.n_boot)
    s_here = {m: seed_avg_logit(here, m, "test__clean_logit.npy") for m in TRAINED}
    s_else = {m: seed_avg_logit(other, m, f"external-{H}__clean_logit.npy")[rows] for m in TRAINED}
    b_here, b_else = pl.discrimination_bootstrap(co, s_here, mult, dev), pl.discrimination_bootstrap(co, s_else, mult, dev)
    # consistency with the pre-specified internal evaluation (same patients, same resamples)
    ref = json.loads((REPO / "results" / "eval" / here / "test.json").read_text())["models"]
    for m in TRAINED:
        for k in KEYS:
            assert abs(pl.discrimination(co, s_here[m])[k] - ref[m]["seed_average"]["discrimination"][k]) < 1e-9, (H, m, k)
            if a.n_boot == bs.N_BOOT:
                assert np.allclose(bs.percentile_ci(b_here[m][k]), ref[m]["seed_average"]["discrimination_ci95"][k], atol=1e-9), (H, m, k)
    out = dict(developed_here=here, developed_elsewhere=other, n_patients=n_pat, n_stays=len(te), n_event_stays=int(np.isfinite(te.event_hour).sum()),
               prevalence_hours=float((te.y[te.y >= 0] == 1).mean()), models={})
    for m in TRAINED:
        ph, pe = pl.discrimination(co, s_here[m]), pl.discrimination(co, s_else[m])
        out["models"][m] = {k: dict(here=ph[k], elsewhere=pe[k], here_ci95=bs.percentile_ci(b_here[m][k]), elsewhere_ci95=bs.percentile_ci(b_else[m][k]),
                                    gap=pe[k] - ph[k], gap_ci95=bs.percentile_ci(b_else[m][k] - b_here[m][k]),
                                    gap_p=bs.paired_p_value(b_else[m][k] - b_here[m][k])) for k in KEYS}
    for k in KEYS:
        for m, p in bs.holm({m: out["models"][m][k]["gap_p"] for m in TRAINED}).items():
            out["models"][m][k]["gap_p_holm"] = p
        # difference in transfer gap, VarGT minus each other model (positive = VarGT loses less when moved)
        dd = {}
        for m in TRAINED:
            if m == HEAD:
                continue
            d = (b_else[HEAD][k] - b_here[HEAD][k]) - (b_else[m][k] - b_here[m][k])
            dd[m] = dict(difference=out["models"][HEAD][k]["gap"] - out["models"][m][k]["gap"], ci95=bs.percentile_ci(d), p=bs.paired_p_value(d))
        for m, p in bs.holm({m: v["p"] for m, v in dd.items()}).items():
            dd[m]["p_holm"] = p
        out.setdefault("gap_difference_hrtgnn_minus_other", {})[k] = dd
    res["hospitals"][H] = out
    print(H, n_pat, {m: (round(out["models"][m]["instance_auprc"]["here"], 3), round(out["models"][m]["instance_auprc"]["elsewhere"], 3)) for m in (HEAD, "xgb", "mtgnn")}, flush=True)

    tab = []
    for m in TRAINED:
        r = out["models"][m]
        row = dict(model=m)
        for k in KEYS:
            row[f"{k}_developed_here"], row[f"{k}_developed_elsewhere"] = f3(r[k]["here"]), f3(r[k]["elsewhere"])
            row[f"{k}_gap"] = f"{f3(r[k]['gap'])} ({f3(r[k]['gap_ci95'][0])}, {f3(r[k]['gap_ci95'][1])})"
            row[f"{k}_gap_p_holm"] = pv(r[k]["gap_p_holm"])
            if m != HEAD:
                g = out["gap_difference_hrtgnn_minus_other"][k][m]
                row[f"{k}_vargt_gap_minus_this"] = f"{f3(g['difference'])} ({f3(g['ci95'][0])}, {f3(g['ci95'][1])})"
                row[f"{k}_vargt_gap_minus_this_p_holm"] = pv(g["p_holm"])
        tab.append(row)
    df = pd.DataFrame(tab)
    TB = REPO / "results" / "tables"
    df.to_csv(TB / f"crossed_hospital_{H}.csv", index=False)
    TEX = {k: v[0].replace("$L_{resp}$", r"$L_{\mathrm{resp}}$") for k, v in fs.MODEL_STYLE.items()}
    t = df[["model"] + [c for c in df.columns if c.startswith("instance_")]].copy()
    t["model"] = t["model"].map(TEX)
    t.columns = [c.replace("instance_", "").replace("_", " ") for c in t.columns]
    (TB / f"crossed_hospital_{H}.tex").write_text(t.to_latex(index=False, escape=False, na_rep="--"))

(REPO / "results" / "eval" / "crossed_hospital.json").write_text(json.dumps(res, indent=1, default=float))
if not a.no_registry:
    version = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["dataset_version"]
    cfg = dict(script="scripts/crossed_hospital.py", n_boot=a.n_boot, boot_seed=bs.BOOT_SEED, decision=26)
    for H, out in res["hospitals"].items():
        for m, r in out["models"].items():
            for k in KEYS:
                for which in ("here", "elsewhere"):
                    task = out["developed_here"] if which == "here" else out["developed_elsewhere"]
                    lo, hi = r[k][f"{which}_ci95"]
                    registry.append(dict(experiment=EXP, task=task, dataset=f"challenge2019:hospital{H}_internal_test_patients", dataset_version=version,
                                         split="test_internal" if which == "here" else "test_external", model=m, seed=-1, metric=k, value=r[k][which],
                                         ci95_low=lo, ci95_high=hi, aggregation="seed_average"), cfg)
                lo, hi = r[k]["gap_ci95"]
                registry.append(dict(experiment=EXP, task=f"S_{H}_same_patients", dataset=f"challenge2019:hospital{H}_internal_test_patients", dataset_version=version,
                                     split="test_external", model=m, seed=-1, metric=f"{k}.transfer_gap", value=r[k]["gap"], ci95_low=lo, ci95_high=hi,
                                     p_holm=r[k]["gap_p_holm"], aggregation="seed_average"), cfg)
print("written results/eval/crossed_hospital.json and results/tables/crossed_hospital_{A,B}.csv", flush=True)
