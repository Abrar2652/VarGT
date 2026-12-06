#!/usr/bin/env python
"""Responsiveness stress tests (PLAN Phase 8, docs/analysis_plan.md section 5) for every final model and seed.
Base cases are stays of the internal test split, so this script is gated like predict_condition.py: it needs the
analysis plan committed and logs the access. These tests measure input sensitivity; they are not early detection.
Writes results/eval/<task>/stress.json (aggregates only) and scalar records to the registry.
Usage: stress_test.py TASK [--n-base 100] [--models a,b] [--no-registry]"""
import argparse
import datetime
import json
import subprocess
import sys

import joblib
import numpy as np
import pandas as pd
import torch

from hrtgnn import registry
from hrtgnn.data import preprocess as pp
from hrtgnn.eval import metrics, pipeline as pl
from hrtgnn.models import build
from hrtgnn.models.news2 import news2
from hrtgnn.paths import REPO, processed
from hrtgnn.responsiveness import stress
from hrtgnn.stats import bootstrap as bs
from hrtgnn.train import loop, variants
from hrtgnn.train.data import HORIZON, TASKS, build_seq, load_split, load_stats

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("--n-base", type=int, default=100); ap.add_argument("--models", default="")
ap.add_argument("--no-registry", action="store_true"); ap.add_argument("--split", default="test")
a = ap.parse_args()
task = a.task
names = a.models.split(",") if a.models else list(variants.VARIANTS)
if a.split != "val":
    if subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "docs/analysis_plan.md"], capture_output=True, text=True).stdout.strip():
        sys.exit("docs/analysis_plan.md has uncommitted changes: commit the plan before any test-set evaluation")
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    with open(REPO / "results" / "test_access_log.jsonl", "a") as fh:
        fh.write(json.dumps(dict(task=task, split=a.split, condition="stress_base_cases", git_commit=commit,
                                 time=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))) + "\n")
st = load_stats(task)
src = load_split(task, a.split)
zones = stress.load_zones(REPO / "configs" / "critical_zones.yaml", src.var_names, st.available)
base = stress.choose_base(src, a.n_base, bs.BOOT_SEED)
cases, meta = stress.build(src, base, zones)
M = pd.DataFrame(meta)
off = cases.offsets
print(f"{len(base)} base stays, {len(M)} cases, {off[-1]} rows", flush=True)
val_stays = load_split(task, "val")
val = dict(y=val_stays.y, offsets=val_stays.offsets, event_hour=val_stays.event_hour, patient_id=val_stays.patient_id)
dev = "cuda" if torch.cuda.is_available() else "cpu"
seq = build_seq(cases, st).to(dev)
graphs = {k: torch.from_numpy(v) for k, v in np.load(processed(TASKS[task][0]) / f"graphs_{task}.npz").items() if k in ("corr_topk", "pcorr")}
X = None

# case groups. L_resp trains on single-variable step changes only; everything else was never seen in training.
single_var = M["side"].isin(["low", "high"]) if "side" in M else pd.Series(False, index=M.index)
is_trend, is_crit = (M.kind == "trend").values, (M.kind == "critical").values
GROUPS = {
    "critical_single_variable": is_crit,
    "trend_step_single_variable": is_trend & (M["shape"] == "step").values & single_var.values,
    "trend_linear_single_variable": is_trend & (M["shape"] == "linear").values & single_var.values,
    "trend_step_combined": is_trend & (M["shape"] == "step").values & (M["side"] == "combined").values,
    "trend_linear_combined": is_trend & (M["shape"] == "linear").values & (M["side"] == "combined").values,
}
SEEN = {"critical_single_variable": True, "trend_step_single_variable": True, "trend_linear_single_variable": False,
        "trend_step_combined": False, "trend_linear_combined": False}
base_of = pd.factorize(M.base)[0]
nb = base_of.max() + 1
mult = bs.multiplicities(nb, bs.N_BOOT)


def per_base(flag: np.ndarray, sel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """sum of `flag` and count over the selected cases of each base stay"""
    return np.bincount(base_of[sel], flag[sel].astype(float), nb), np.bincount(base_of[sel], minlength=nb).astype(float)


def ratio_ci(num: np.ndarray, den: np.ndarray) -> dict:
    """ratio of sums over base stays with a base-stay bootstrap interval; num, den: [n_seeds, n_base] averaged over seeds first"""
    n, d = num.mean(0), den.mean(0)
    r = (mult @ n) / np.maximum(mult @ d, 1e-12)
    return dict(value=float(n.sum() / max(d.sum(), 1e-12)), ci95=bs.percentile_ci(r),
                seed_sd=float(np.std(num.sum(1) / np.maximum(den.sum(1), 1e-12), ddof=1)) if len(num) > 1 else 0.0)


def score_of(variant: str, seed: int) -> np.ndarray:
    global X
    v = variants.VARIANTS[variant]
    d = REPO / "runs" / "final" / task / variant / f"seed{seed}"
    if v["kind"] == "score":
        return np.concatenate([news2(cases.X[cases.rows(i)], cases.var_names) for i in range(len(cases))]).astype(np.float64)
    if v["kind"] == "tab":
        if X is None:
            X, _ = pp.tabular_matrix(cases, st)
        return joblib.load(d / "model.joblib").score(X).astype(np.float64)
    cfg = json.loads((d / "final_config.json").read_text())
    hp = {k: val for k, val in cfg["hp"].items() if k not in ("lr", "weight_decay", "imbalance", "lresp", "prior_reg")}
    model = build(cfg["model"], seq.x.shape[1], seq.static.shape[1], graphs, **hp).to(dev)
    model.load_state_dict(torch.load(d / "best.pt", map_location=dev, weights_only=True))
    return loop.predict(model, seq).astype(np.float64)


# index helpers for the single-attribute curves: [base, variable] -> rows of M ordered by value
single = M[M.kind == "single"].sort_values(["base", "var", "value"])
normal_idx = M[M.kind == "normal"].set_index(["base", "var"]).index
normal_row = pd.Series(M.index[M.kind == "normal"], index=normal_idx)
base_row = pd.Series(M.index[M.kind == "base"], index=M.base[M.kind == "base"].values)
crit_rows = np.flatnonzero(is_crit)
crit_normal = normal_row.loc[list(zip(M.base[crit_rows], M["var"][crit_rows]))].values
res = dict(task=task, split=a.split, n_base=int(nb), n_cases={k: int(v) for k, v in M.kind.value_counts().items()},
           groups_seen_by_lresp=SEEN, threshold="validation threshold for 80% stay-level sensitivity, per seed",
           note="recognized = above the threshold at the last hour; newly recognized = the same among cases below the threshold before the change; hours to crossing and crossed-during-trend are computed among trend cases below the threshold at the hour before onset", models={})
for m in names:
    v = variants.VARIANTS[m]
    is_prob = v["kind"] != "score"
    seeds = (0,) if not is_prob else variants.FINAL_SEEDS
    acc = {g: ([], []) for g in GROUPS}
    new = {g: ([], []) for g in GROUPS}       # among cases that were below the threshold before the change
    base_above = ([], [])
    cross = {g: ([], []) for g in GROUPS if g.startswith("trend")}
    hours_all = {g: [] for g in cross}
    inc, mono, curves, detail = ([], []), ([], []), [], []
    for seed in seeds:
        s = score_of(m, seed)
        tau = pl.operating_points(val, np.load(REPO / "runs" / "final" / task / m / f"seed{seed}" / "val_logit.npy").astype(np.float64), HORIZON[task])["sensitivity=0.8"]["tau"]
        risk = metrics.sigmoid(s) if is_prob else s
        last, last_s = risk[off[1:] - 1], s[off[1:] - 1]
        rec = last_s >= tau
        # score before the change: the base stay's last hour (critical cases), the hour before trend onset (trend cases)
        before = np.full(len(M), np.nan)
        before[crit_rows] = last_s[base_row[M.base[crit_rows]].values]
        tr_rows = np.flatnonzero(is_trend)
        before[tr_rows] = s[off[tr_rows + 1] - M.hours[tr_rows].astype(int).values - 1]
        below = before < tau
        n_, d_ = per_base(rec, (M.kind == "base").values); base_above[0].append(n_); base_above[1].append(d_)
        for g, sel in GROUPS.items():
            n_, d_ = per_base(rec, sel); acc[g][0].append(n_); acc[g][1].append(d_)
            n_, d_ = per_base(rec, sel & below); new[g][0].append(n_); new[g][1].append(d_)
        d_inc = np.zeros(len(M)); d_inc[crit_rows] = last[crit_rows] - last[crit_normal]
        n_, d_ = per_base(d_inc, is_crit); inc[0].append(n_); inc[1].append(d_)
        # hours from trend onset to the first threshold crossing
        hrs = np.full(len(M), np.nan)
        for i in np.flatnonzero(is_trend):
            seg = s[off[i + 1] - int(M.hours[i]): off[i + 1]] >= tau
            if seg.any():
                hrs[i] = np.argmax(seg) + 1
        for g in cross:
            sel = GROUPS[g] & below
            n_, d_ = per_base(np.isfinite(hrs), sel); cross[g][0].append(n_); cross[g][1].append(d_)
            hours_all[g].append(float(np.nanmedian(hrs[sel])) if np.isfinite(hrs[sel]).any() else float("nan"))
        # monotonicity along the single-attribute sweeps
        viol, tot = np.zeros(len(M)), np.zeros(len(M))
        cv = {}
        for (b, var), grp in single.groupby(["base", "var"], sort=False):
            vals, r = grp.value.values, last[grp.index.values]
            cv.setdefault(var, []).append(r)
            z = zones["variables"][var]
            lo, hi = z["normal"]
            k = grp.index.values[0]
            if "critical_high" in z:
                dd = np.diff(r[vals >= hi]); viol[k] += (dd < -1e-6).sum(); tot[k] += len(dd)
            if "critical_low" in z:
                dd = np.diff(r[vals <= lo][::-1]); viol[k] += (dd < -1e-6).sum(); tot[k] += len(dd)
        sel = tot > 0
        mono[0].append(np.bincount(base_of[sel], viol[sel], nb)); mono[1].append(np.bincount(base_of[sel], tot[sel], nb))
        curves.append({var: np.mean(rs, 0) for var, rs in cv.items()})
        if seed == seeds[0]:
            full = stress.summarize(meta, off, risk, float(metrics.sigmoid(tau)) if is_prob else tau, zones)
            detail = dict(pair_surfaces=full["pair_surfaces"], critical_recognised_rate_by_variable=full["critical_recognised_rate_by_variable"],
                          sd_across_base_stays={var: c["sd"] for var, c in full["single_attribute_curves"].items()})
    r = dict(is_probability=is_prob, n_seeds=len(seeds),
             recognized_rate={g: {**ratio_ci(np.array(acc[g][0]), np.array(acc[g][1])), "seen_by_lresp": SEEN[g]} for g in GROUPS},
             base_stays_already_above_threshold=ratio_ci(np.array(base_above[0]), np.array(base_above[1])),
             newly_recognized_rate={g: {**ratio_ci(np.array(new[g][0]), np.array(new[g][1])), "seen_by_lresp": SEEN[g]} for g in GROUPS},
             threshold_crossed_during_trend={g: ratio_ci(np.array(cross[g][0]), np.array(cross[g][1])) for g in cross},
             median_hours_onset_to_crossing={g: dict(mean=float(np.nanmean(hours_all[g])) if np.isfinite(hours_all[g]).any() else None) for g in cross},
             mean_risk_increase_normal_to_critical=ratio_ci(np.array(inc[0]), np.array(inc[1])),
             monotonicity_violation_rate=ratio_ci(np.array(mono[0]), np.array(mono[1])),
             single_attribute_curves={var: dict(values=np.linspace(*zones["variables"][var]["sweep"], stress.GRID_SINGLE).tolist(),
                                                mean=np.mean([c[var] for c in curves], 0).tolist(),
                                                sd_across_seeds=np.std([c[var] for c in curves], 0).tolist()) for var in curves[0]},
             seed0_detail=detail)
    seen = [g for g in GROUPS if SEEN[g]]; unseen = [g for g in GROUPS if not SEEN[g]]
    for label, gs in (("seen", seen), ("unseen", unseen)):
        r["recognized_rate"][f"all_{label}"] = ratio_ci(sum(np.array(acc[g][0]) for g in gs), sum(np.array(acc[g][1]) for g in gs))
        r["newly_recognized_rate"][f"all_{label}"] = ratio_ci(sum(np.array(new[g][0]) for g in gs), sum(np.array(new[g][1]) for g in gs))
    res["models"][m] = r
    print(m, "base above", round(r["base_stays_already_above_threshold"]["value"], 3), {k: round(r["newly_recognized_rate"][k]["value"], 3) for k in ("all_seen", "all_unseen")},
          "mono", round(r["monotonicity_violation_rate"]["value"], 3), flush=True)

out = REPO / "results" / "eval" / task
out.mkdir(parents=True, exist_ok=True)
(out / ("stress.json" if a.split == "test" else f"stress_{a.split}.json")).write_text(json.dumps(res, indent=1, default=float))
if not a.no_registry and a.split == "test":
    version = json.loads((REPO / "results/tables/track_o_data_summary.json").read_text())["dataset_version"]
    cfg = dict(task=task, n_base=int(nb), boot_seed=bs.BOOT_SEED, grid=[stress.GRID_SINGLE, stress.GRID_PAIR], trend_hours=list(stress.TREND_HOURS))
    for m, r in res["models"].items():
        flat = {f"stress.recognized_rate[{g}]": x for g, x in r["recognized_rate"].items()}
        flat.update({f"stress.newly_recognized_rate[{g}]": x for g, x in r["newly_recognized_rate"].items()})
        flat["stress.base_stays_already_above_threshold"] = r["base_stays_already_above_threshold"]
        flat["stress.mean_risk_increase_normal_to_critical"] = r["mean_risk_increase_normal_to_critical"]
        flat["stress.monotonicity_violation_rate"] = r["monotonicity_violation_rate"]
        for k, x in flat.items():
            registry.append(dict(experiment="stress_test", task=task, dataset=TASKS[task][0] + ":" + TASKS[task][1] + ":stress", dataset_version=version,
                                 split="test_internal", model=m, seed=-1, metric=k, value=x["value"], ci95_low=x["ci95"][0], ci95_high=x["ci95"][1],
                                 aggregation="mean over seeds, bootstrap over base stays"), cfg)
print("written", flush=True)
