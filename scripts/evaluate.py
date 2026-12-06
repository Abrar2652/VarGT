#!/usr/bin/env python
"""Final evaluation, metric stage (PLAN Phases 5 to 7): everything is computed from saved predictions.
Writes results/eval/<task>/<split>.json (aggregates only) and scalar records to results/registry.jsonl.
Usage: evaluate.py TASK SPLIT [--models a,b,c] [--no-registry]     SPLIT: test | external:<name> | val (dry run of the code)"""
import argparse
import json

import numpy as np
import torch

from hrtgnn import registry
from hrtgnn.eval import metrics, pipeline as pl, utility
from hrtgnn.paths import REPO
from hrtgnn.stats import bootstrap as bs
from hrtgnn.train import variants
from hrtgnn.train.data import HORIZON, TASKS, load_split

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("split"); ap.add_argument("--models", default=""); ap.add_argument("--no-registry", action="store_true")
ap.add_argument("--n-boot", type=int, default=bs.N_BOOT)
a = ap.parse_args()
task, split = a.task, a.split
names = a.models.split(",") if a.models else list(variants.VARIANTS)
HEAD = "hrtgnn"
horizon = HORIZON[task]
dev = "cuda" if torch.cuda.is_available() else "cpu"
tag = split.replace(":", "-")


def cohort_of(s):
    st = load_split(task, s)
    return dict(y=st.y, offsets=st.offsets, event_hour=st.event_hour, patient_id=st.patient_id, static=st.static, static_names=st.static_names)


def load(variant, s, cond="clean", seeds=None):
    v = variants.VARIANTS[variant]
    seeds = (0,) if v["kind"] == "score" else (seeds or variants.FINAL_SEEDS)
    name = "val_logit.npy" if s == "val" else f"{s.replace(':', '-')}__{cond}_logit.npy"
    return [np.load(REPO / "runs" / "final" / task / variant / f"seed{k}" / name).astype(np.float64) for k in seeds]


def seed_average(scores, is_prob):
    if not is_prob or len(scores) == 1:
        return scores[0]
    p = np.clip(np.mean([metrics.sigmoid(s) for s in scores], 0), 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p))


def msd(vals):
    v = np.array(vals, dtype=float)
    return dict(mean=float(np.nanmean(v)), sd=float(np.nanstd(v, ddof=1)) if len(v) > 1 else 0.0, n_seeds=len(v))


val, co = cohort_of("val"), cohort_of(split)
_, n_pat = bs.patient_index(co["patient_id"])
mult = bs.multiplicities(n_pat, a.n_boot)
res = dict(task=task, split=split, horizon_hours=horizon, n_boot=a.n_boot, n_patients=n_pat, models={})
avg, avg_val, tabs = {}, {}, {}
for m in names:
    is_prob = variants.VARIANTS[m]["kind"] != "score"
    sv, sc = load(m, "val"), load(m, split)
    r = dict(is_probability=is_prob, per_seed={}, seed_average={})
    # per seed: mean and SD across seeds
    disc = [pl.discrimination(co, s) for s in sc]
    r["per_seed"]["discrimination"] = {k: msd([d[k] for d in disc]) for k in disc[0] if k.endswith(("auroc", "auprc"))}
    tcs = [pl.threshold_and_calibration(val, v_, co, s, is_prob) for v_, s in zip(sv, sc)]
    r["per_seed"]["thresholds"] = {t: {k: msd([x[t][k] for x in tcs]) for k in ("sensitivity", "specificity", "ppv", "npv", "f1", "accuracy")} for t in ("max_f1", "sens80")}
    if is_prob:
        r["per_seed"]["calibration"] = {t: {k: msd([x[t][k] for x in tcs]) for k in ("brier", "ece", "slope", "intercept")} for t in ("calibration_raw", "calibration_platt")}
    ops_seed = [pl.operating_points(val, v_, horizon) for v_ in sv]
    al = {}
    for key in ops_seed[0]:
        runs = [pl.alarm_evaluation(co, s, o[key]["tau"], horizon)[0] for s, o in zip(sc, ops_seed)]
        al[key] = {k: msd([x[k] for x in runs]) for k in ("sensitivity", "ppv", "false_alarms_per_patient_day", "miss_rate", "mean_lead_misses_zero", "mean_lead_detected")}
        al[key]["median_lead_detected"] = msd([x["detected_q25_median_q75"][1] for x in runs])
    r["per_seed"]["alarms"] = al
    # seed-averaged predictions: point estimates with patient-level bootstrap intervals
    s_avg, v_avg = seed_average(sc, is_prob), seed_average(sv, is_prob)
    avg[m], avg_val[m] = s_avg, v_avg
    r["seed_average"]["discrimination"] = pl.discrimination(co, s_avg)
    r["seed_average"]["thresholds_calibration"] = pl.threshold_and_calibration(val, v_avg, co, s_avg, is_prob)
    ops = pl.operating_points(val, v_avg, horizon)
    r["seed_average"]["alarms"], tabs[m] = {}, {}
    for key, o in ops.items():
        ev, tabs[m][key] = pl.alarm_evaluation(co, s_avg, o["tau"], horizon, mult=mult)
        r["seed_average"]["alarms"][key] = {**o, **ev}
    r["seed_average"]["suppression_sensitivity"] = {}
    for sup in pl.SUPPRESS_SENSITIVITY:
        tau = pl.operating_points(val, v_avg, horizon, suppress=sup)["sensitivity=0.8"]["tau"]
        r["seed_average"]["suppression_sensitivity"][f"{sup}h"] = {k: v for k, v in pl.alarm_evaluation(co, s_avg, tau, horizon, suppress=sup)[0].items() if not isinstance(v, (list, dict))}
    if is_prob:  # Platt-scaled (validation fit) so that curves of models trained with different class weights share one scale
        pa, pb = pl.platt_fit(val["y"][val["y"] >= 0], v_avg[val["y"] >= 0])
        r["seed_average"]["event_aligned"] = pl.event_aligned(co, metrics.sigmoid(pa * s_avg + pb))
    else:
        r["seed_average"]["event_aligned"] = pl.event_aligned(co, s_avg)
    if task.startswith("S_"):
        kv = val["y"] >= 0
        cand = np.unique(v_avg[kv])
        cand = cand if len(cand) < 2000 else np.quantile(v_avg[kv], np.linspace(0, 1, 2000))
        tau_u = float(cand[int(np.argmax(utility.utility_curve(val["y"], v_avg, val["offsets"], cand)))])
        r["seed_average"]["challenge_utility"] = dict(threshold=tau_u, normalized_utility=utility.normalized_utility_official(co["y"], s_avg >= tau_u, co["offsets"]))
    res["models"][m] = r
    print(m, {k: round(v, 4) for k, v in r["seed_average"]["discrimination"].items() if "au" in k}, flush=True)

boot = pl.discrimination_bootstrap(co, avg, mult, dev)
for m in names:
    res["models"][m]["seed_average"]["discrimination_ci95"] = {k: bs.percentile_ci(v) for k, v in boot[m].items()}
if HEAD in names:
    cmp = {k: {} for k in ("instance_auroc", "instance_auprc", "stay_auroc", "stay_auprc")}
    for m in names:
        if m == HEAD:
            continue
        for k in cmp:
            d = boot[HEAD][k] - boot[m][k]
            cmp[k][m] = dict(difference=res["models"][HEAD]["seed_average"]["discrimination"][k] - res["models"][m]["seed_average"]["discrimination"][k],
                             ci95=bs.percentile_ci(d), p=bs.paired_p_value(d))
    for k in cmp:
        for m, p in bs.holm({m: v["p"] for m, v in cmp[k].items()}).items():
            cmp[k][m]["p_holm"] = p
    lead = {}
    for key in tabs[HEAD]:
        lead[key] = {m: pl.paired_lead(co, tabs[HEAD][key], tabs[m][key], mult) for m in names if m != HEAD}
        for m, p in bs.holm({m: v["bootstrap_p"] for m, v in lead[key].items()}).items():
            lead[key][m]["bootstrap_p_holm"] = p
        for m, v in lead[key].items():
            v["earlier_detection_claim_supported"] = bool(v["ci95"][0] > 0)
    res["comparisons_hrtgnn_minus_other"] = dict(discrimination=cmp, lead_time_hours=lead)

# subgroups (seed-averaged predictions), cells with fewer than 10 positive patients are suppressed
sub = {}
age, sex = co["static"][:, co["static_names"].index(next(n for n in co["static_names"] if n.lower().startswith("age")))], co["static"][:, 1]
groups = {"age_18_44": (age >= 18) & (age < 45), "age_45_64": (age >= 45) & (age < 65), "age_65_79": (age >= 65) & (age < 80), "age_80_plus": age >= 80,
          "sex_0_female": sex == 0, "sex_1_male": sex == 1}
lens = np.diff(co["offsets"])
for g, mask in groups.items():
    rows = np.repeat(mask, lens) & (co["y"] >= 0)
    n_pos = int((np.isfinite(co["event_hour"]) & mask).sum())
    if n_pos < 10 or int(mask.sum()) - n_pos < 10:
        sub[g] = dict(suppressed=True)
        continue
    sub[g] = dict(n_patients=int(mask.sum()), n_event_patients=n_pos, models={})
    row_pat, _ = pl.rows_to_patient(co)
    for m in names:
        au, apc = bs.WeightedRanker(co["y"][rows], avg[m][rows], row_pat[rows], dev)(mult[:500])
        point = pl.auroc_auprc(co["y"][rows], avg[m][rows])
        sub[g]["models"][m] = dict(instance_auroc=point["auroc"], instance_auprc=point["auprc"], prevalence=point["prevalence"],
                                   auroc_ci95=bs.percentile_ci(au), auprc_ci95=bs.percentile_ci(apc))
res["subgroups"] = sub

if split != "val":
    rob = {}
    for cond in ("vitals_only", "dropout25", "dropout50"):
        rob[cond] = {}
        for m in names:
            if variants.VARIANTS[m]["kind"] == "score":
                sc = load(m, split, cond if cond == "vitals_only" else f"{cond}_r0")
            elif cond == "vitals_only":
                sc = load(m, split, cond)
            else:
                sc = [load(m, split, f"{cond}_r{k}", seeds=(k,))[0] for k in variants.FINAL_SEEDS]
            d = [pl.discrimination(co, s) for s in sc]
            rob[cond][m] = {k: msd([x[k] for x in d]) for k in ("instance_auroc", "instance_auprc")}
    res["missingness_robustness"] = rob
if split.startswith("external"):
    # logistic recalibration on a random 10% of external patients, evaluated on the other 90% (reported separately)
    rng = np.random.default_rng(bs.BOOT_SEED)
    stay_pat, _ = bs.patient_index(co["patient_id"])
    fit_pat = rng.random(n_pat) < 0.10
    fit_rows = np.repeat(fit_pat[stay_pat], lens) & (co["y"] >= 0)
    ev_rows = np.repeat(~fit_pat[stay_pat], lens) & (co["y"] >= 0)
    rec = {}
    for m in names:
        if variants.VARIANTS[m]["kind"] == "score":
            continue
        a_, b_ = pl.platt_fit(co["y"][fit_rows], avg[m][fit_rows])
        out = {}
        for t, (sl, ic) in (("before", (1.0, 0.0)), ("after", (a_, b_))):
            p = metrics.sigmoid(sl * avg[m][ev_rows] + ic)
            s_, i_ = metrics.calibration_slope_intercept(co["y"][ev_rows], p)
            out[t] = dict(brier=metrics.brier(co["y"][ev_rows], p), ece=metrics.ece(co["y"][ev_rows], p), slope=s_, intercept=i_)
        rec[m] = dict(fitted_slope=a_, fitted_intercept=b_, n_fit_patients=int(fit_pat.sum()), **out)
    res["recalibration_10_90"] = rec

out = REPO / "results" / "eval" / task
out.mkdir(parents=True, exist_ok=True)
(out / f"{tag}.json").write_text(json.dumps(res, indent=1, default=float))
if not a.no_registry and split != "val":
    version = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["dataset_version"]
    reg_split = "test_internal" if split == "test" else "test_external"
    ds = TASKS[task][0] + ":" + (TASKS[task][1] if split == "test" else TASKS[task][4][split.split(":", 1)[1]])
    cfg = dict(task=task, split=split, n_boot=a.n_boot, boot_seed=bs.BOOT_SEED, horizon=horizon)
    for m in names:
        r = res["models"][m]
        for k, v in r["seed_average"]["discrimination"].items():
            if "au" in k:
                lo, hi = r["seed_average"]["discrimination_ci95"][k]
                sd = r["per_seed"]["discrimination"][k]
                registry.append(dict(experiment="final_evaluation", task=task, dataset=ds, dataset_version=version, split=reg_split, model=m, seed=-1,
                                     metric=k, value=v, ci95_low=lo, ci95_high=hi, seed_mean=sd["mean"], seed_sd=sd["sd"], aggregation="seed_average"), cfg)
        for key, o in r["seed_average"]["alarms"].items():
            for k in ("sensitivity", "ppv", "false_alarms_per_patient_day", "mean_lead_misses_zero", "miss_rate"):
                registry.append(dict(experiment="final_evaluation", task=task, dataset=ds, dataset_version=version, split=reg_split, model=m, seed=-1,
                                     metric=f"alarm[{key}].{k}", value=o[k], aggregation="seed_average"), cfg)
print("written", out / f"{tag}.json", flush=True)
