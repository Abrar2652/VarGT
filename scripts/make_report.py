#!/usr/bin/env python
"""Reporting package (PLAN Phase 10): tables (CSV and LaTeX) and figures (PNG and PDF) for one task.
Reads the aggregate files written by scripts/evaluate.py, evaluate_ablations.py and stress_test.py and checks the headline
numbers against results/registry.jsonl; nothing is typed by hand. Figures follow src/hrtgnn/figstyle.py.
Usage: make_report.py TASK [--splits test,external:B] [--no-registry-check]"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from hrtgnn import figstyle as fs
from hrtgnn import registry
from hrtgnn.paths import REPO
from hrtgnn.train.data import TASKS

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("--splits", default=""); ap.add_argument("--no-registry-check", action="store_true")
a = ap.parse_args()
task = a.task
splits = a.splits.split(",") if a.splits else ["test"] + [f"external:{k}" for k in TASKS[task][4]]
EV, TB, FG = REPO / "results" / "eval" / task, REPO / "results" / "tables", REPO / "results" / "figures"
HEAD = "hrtgnn"
fs.apply_publication_style()
NAME = {k: v[0] for k, v in fs.MODEL_STYLE.items()}
TEX = {k: v.replace("$L_{resp}$", r"$L_{\mathrm{resp}}$") for k, v in NAME.items()}
written = []


def save(df: pd.DataFrame, stem: str) -> None:
    df.to_csv(TB / f"{stem}.csv", index=False)
    tex = df.copy()
    if "model" in tex:
        tex["model"] = tex["model"].map(lambda m: TEX.get(m, str(m).replace("_", r"\_")))
    tex.columns = [str(c).replace("_", " ") for c in tex.columns]
    (TB / f"{stem}.tex").write_text(tex.to_latex(index=False, escape=False, na_rep="--").replace("±", r"$\pm$").replace("%", r"\%"))
    written.append(f"results/tables/{stem}.csv")


def f3(x, nd=3):
    return "--" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def ms(d, nd=3):
    return f"{f3(d['mean'], nd)} ± {f3(d['sd'], nd)}"


def ci(v, c, nd=3):
    return f"{f3(v, nd)} ({f3(c[0], nd)}, {f3(c[1], nd)})"


def pv(p):
    return "--" if p is None else ("<0.001" if p < 0.001 else f"{p:.3f}")


def style(m):
    return fs.MODEL_STYLE.get(m, (m, fs.PALETTE["gray_dark"], "-"))


def tagof(split):
    return split.replace(":", "-")


R = {}
for s in splits:
    f = EV / f"{tagof(s)}.json"
    if f.exists():
        R[s] = json.loads(f.read_text())
    else:
        print("no evaluation file for", s)
reg = registry.load() if not a.no_registry_check else []

for split, r in R.items():
    tag, M = f"{task}_{tagof(split)}", r["models"]
    order = [m for m in fs.MODEL_STYLE if m in M]
    cmpd = r.get("comparisons_hrtgnn_minus_other", {})
    # registry check: the seed-averaged discrimination numbers in the tables are the registered ones
    if reg and split != "val":
        rs = "test_internal" if split == "test" else "test_external"
        latest = {(x["model"], x["metric"]): x["value"] for x in reg if x["experiment"] == "final_evaluation" and x["task"] == task and x["split"] == rs}
        for m in order:
            for k in ("instance_auroc", "instance_auprc", "stay_auroc", "stay_auprc"):
                assert abs(latest[(m, k)] - M[m]["seed_average"]["discrimination"][k]) < 1e-9, (m, k, "differs from the registry")
    # T1 discrimination
    rows = []
    for m in order:
        sa, ps = M[m]["seed_average"], M[m]["per_seed"]["discrimination"]
        row = dict(model=m)
        for k in ("instance_auroc", "instance_auprc", "stay_auroc", "stay_auprc"):
            row[f"{k}_seeds_mean_sd"] = ms(ps[k])
            row[f"{k}_ensemble_ci95"] = ci(sa["discrimination"][k], sa["discrimination_ci95"][k])
            c = cmpd.get("discrimination", {}).get(k, {}).get(m)
            row[f"{k}_hrtgnn_minus_model"] = ci(c["difference"], c["ci95"]) if c else "--"
            row[f"{k}_p_holm"] = pv(c["p_holm"]) if c else "--"
        row["instance_prevalence"] = f3(sa["discrimination"]["instance_prevalence"], 4)
        row["stay_prevalence"] = f3(sa["discrimination"]["stay_prevalence"], 4)
        rows.append(row)
    save(pd.DataFrame(rows), f"discrimination_{tag}")
    # T2 thresholds and calibration
    rows = []
    for m in order:
        tc, pt = M[m]["seed_average"]["thresholds_calibration"], M[m]["per_seed"]["thresholds"]
        for t in ("max_f1", "sens80"):
            row = dict(model=m, threshold_rule=t)
            for k in ("sensitivity", "specificity", "ppv", "npv", "f1", "accuracy"):
                row[k] = f"{f3(tc[t][k])} [{ms(pt[t][k])}]"
            row.update({k: tc[t][k] for k in ("tp", "fp", "fn", "tn")})
            rows.append(row)
    save(pd.DataFrame(rows), f"thresholds_{tag}")
    rows = []
    for m in order:
        if not M[m]["is_probability"]:
            continue
        tc, pc = M[m]["seed_average"]["thresholds_calibration"], M[m]["per_seed"]["calibration"]
        row = dict(model=m)
        for t, lab in (("calibration_raw", "raw"), ("calibration_platt", "platt")):
            for k in ("brier", "ece", "slope", "intercept"):
                row[f"{k}_{lab}"] = f"{f3(tc[t][k], 4 if k in ('brier', 'ece') else 3)} [{ms(pc[t][k], 4 if k in ('brier', 'ece') else 3)}]"
        rows.append(row)
    save(pd.DataFrame(rows), f"calibration_{tag}")
    # T3 alarms at matched operating points
    rows = []
    for m in order:
        for key, o in M[m]["seed_average"]["alarms"].items():
            q = o["detected_q25_median_q75"]
            c = cmpd.get("lead_time_hours", {}).get(key, {}).get(m)
            rows.append(dict(model=m, operating_point=key, reached_on_validation=o["reached_on_validation"],
                             sensitivity=ci(o["sensitivity"], o["ci95"]["sensitivity"]), ppv=ci(o["ppv"], o["ci95"]["ppv"]),
                             false_alarms_per_patient_day=ci(o["false_alarms_per_patient_day"], o["ci95"]["false_alarms_per_patient_day"], 2),
                             median_lead_h_iqr=f"{f3(q[1], 1)} ({f3(q[0], 1)}, {f3(q[2], 1)})", miss_rate=f3(o["miss_rate"]),
                             mean_lead_h_misses_zero=ci(o["mean_lead_misses_zero"], o["ci95"]["mean_lead_misses_zero"], 2),
                             lead_h_hrtgnn_minus_model=ci(c["mean_difference_hours"], c["ci95"], 2) if c else "--",
                             p_bootstrap_holm=pv(c["bootstrap_p_holm"]) if c else "--", p_wilcoxon=pv(c["wilcoxon_p"]) if c else "--",
                             earlier_detection_supported=c["earlier_detection_claim_supported"] if c else "--",
                             sensitivity_lookback48=f3(o["sensitivity_lookback48"]), mean_lead_h_lookback48=f3(o["mean_lead_lookback48_misses_zero"], 2),
                             false_alarms_per_patient_day_lookback48=f3(o["false_alarms_per_patient_day_lookback48"], 2)))
    save(pd.DataFrame(rows), f"alarms_{tag}")
    rows = [dict(model=m, suppression=k, **{x: f3(v[x], 3) for x in ("sensitivity", "ppv", "false_alarms_per_patient_day", "mean_lead_misses_zero")})
            for m in order for k, v in M[m]["seed_average"]["suppression_sensitivity"].items()]
    save(pd.DataFrame(rows), f"alarm_suppression_{tag}")
    if all("challenge_utility" in M[m]["seed_average"] for m in order):
        save(pd.DataFrame([dict(model=m, normalized_utility=f3(M[m]["seed_average"]["challenge_utility"]["normalized_utility"])) for m in order]), f"utility_{tag}")
    # subgroups, robustness, recalibration
    rows = []
    for g, d in r.get("subgroups", {}).items():
        if d.get("suppressed"):
            rows.append(dict(subgroup=g, model="(suppressed: fewer than 10 patients in a cell)")); continue
        for m in order:
            x = d["models"][m]
            rows.append(dict(subgroup=g, n_patients=d["n_patients"], n_event_patients=d["n_event_patients"], model=m,
                             instance_auroc=ci(x["instance_auroc"], x["auroc_ci95"]), instance_auprc=ci(x["instance_auprc"], x["auprc_ci95"]), prevalence=f3(x["prevalence"], 4)))
    save(pd.DataFrame(rows), f"subgroups_{tag}")
    if "missingness_robustness" in r:
        rows = []
        for m in order:
            row = dict(model=m, clean_auroc=ms(M[m]["per_seed"]["discrimination"]["instance_auroc"]), clean_auprc=ms(M[m]["per_seed"]["discrimination"]["instance_auprc"]))
            for c_, d in r["missingness_robustness"].items():
                row[f"{c_}_auroc"], row[f"{c_}_auprc"] = ms(d[m]["instance_auroc"]), ms(d[m]["instance_auprc"])
            rows.append(row)
        save(pd.DataFrame(rows), f"missingness_{tag}")
    if "recalibration_10_90" in r:
        rows = [dict(model=m, n_fit_patients=x["n_fit_patients"], **{f"{k}_{t}": f3(x[t][k], 4) for t in ("before", "after") for k in ("brier", "ece", "slope", "intercept")})
                for m, x in r["recalibration_10_90"].items()]
        save(pd.DataFrame(rows), f"recalibration_{tag}")

    # ---------- figures (one per split; legends in their own panel) ----------
    def handles(models):
        return [plt.Line2D([], [], color=style(m)[1], ls=style(m)[2], lw=2.5) for m in models], [style(m)[0] for m in models]

    # F1 discrimination with bootstrap intervals
    fig, ax = fs.create_subplots(1, 2, figsize=(13, 0.42 * len(order) + 2.2), sharey=True)
    for j, (k, lab) in enumerate((("instance_auroc", "AUROC (hourly predictions)"), ("instance_auprc", "AUPRC (hourly predictions)"))):
        for i, m in enumerate(order[::-1]):
            sa = M[m]["seed_average"]
            v, c = sa["discrimination"][k], sa["discrimination_ci95"][k]
            ax[j].errorbar(v, i, xerr=[[v - c[0]], [c[1] - v]], fmt="o", color=style(m)[1], ecolor=style(m)[1], ms=9, mec="black", capsize=4, lw=2)
        if k.endswith("auprc"):
            ax[j].axvline(M[order[0]]["seed_average"]["discrimination"]["instance_prevalence"], color=fs.PALETTE["gray_mid"], ls=":", lw=2)
        ax[j].set_xlabel(lab)
        ax[j].set_yticks(range(len(order))); ax[j].set_yticklabels([style(m)[0] for m in order[::-1]])
    fs.finalize_figure(fig, FG / f"discrimination_{tag}")
    # F2 event-aligned trajectories, F3 detected at least k hours ahead (sensitivity 0.8)
    probs = [m for m in order if M[m]["is_probability"]]
    for stem, xlab, ylab in (("event_aligned", "Hours relative to sepsis onset", "Mean predicted risk"), ("detected_k_hours", "Hours before sepsis onset (k)", "Events with a true alarm at least k h ahead")):
        fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[2.2, 1]))
        shown = probs if stem == "event_aligned" else order
        for m in shown:
            sa = M[m]["seed_average"]
            if stem == "event_aligned":
                e = sa["event_aligned"]
                h, mu, se = np.array(e["hours_before_event"]), np.array(e["event_mean"]), np.array(e["event_se"])
                ax[0].plot(-h, mu, color=style(m)[1], ls=style(m)[2])
                if m == HEAD:
                    ax[0].fill_between(-h, mu - 1.96 * se, mu + 1.96 * se, color=style(m)[1], alpha=0.18, lw=0)
                    ax[0].plot(-h, e["matched_non_event_mean"], color=fs.PALETTE["gray_dark"], ls=":", lw=2)
            else:
                d = sa["alarms"]["sensitivity=0.8"]["detected_at_least_k_hours"][: r["horizon_hours"] + 1]
                ax[0].plot(range(len(d)), d, color=style(m)[1], ls=style(m)[2])
        ax[0].set_xlabel(xlab); ax[0].set_ylabel(ylab)
        hh, ll = handles(shown)
        if stem == "event_aligned" and HEAD in shown:
            hh.append(plt.Line2D([], [], color=fs.PALETTE["gray_dark"], ls=":", lw=2)); ll.append("HR-TGNN, time-matched\nstays without sepsis")
        fs.legend_panel(ax[1], hh, ll, fontsize=12)
        fs.finalize_figure(fig, FG / f"{stem}_{tag}")
    # F4 lead time against false-alarm burden at the matched points
    fig, ax = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    for m in order:
        al = M[m]["seed_average"]["alarms"]
        pts = [(al[k]["false_alarms_per_patient_day"], al[k]["mean_lead_misses_zero"]) for k in ("sensitivity=0.7", "sensitivity=0.8", "sensitivity=0.9")]
        ax[0].plot(*zip(*pts), color=style(m)[1], ls=style(m)[2], marker="o", ms=8, mec="black")
    ax[0].set_xlabel("False alarms per patient-day"); ax[0].set_ylabel("Mean lead time, misses as 0 (h)")
    fs.legend_panel(ax[1], *handles(order), fontsize=12)
    fs.finalize_figure(fig, FG / f"lead_vs_false_alarms_{tag}")
    # F5 reliability after Platt scaling (bins with at least 50 predictions)
    fig, ax = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw=dict(width_ratios=[1.6, 1]))
    top = 0.05
    for m in probs:
        rel = M[m]["seed_average"]["thresholds_calibration"]["calibration_platt"]["reliability"]
        ok = np.array(rel["n"]) >= 50
        x, y = np.array(rel["mean_predicted"], float)[ok], np.array(rel["observed"], float)[ok]
        top = max(top, float(np.nanmax(np.r_[x, y])))
        ax[0].plot(x, y, color=style(m)[1], ls=style(m)[2], marker="o", ms=6)
    ax[0].plot([0, top * 1.05], [0, top * 1.05], color=fs.PALETTE["gray_mid"], ls=":", lw=2)
    ax[0].set_xlabel("Predicted risk (Platt-scaled)"); ax[0].set_ylabel("Observed frequency")
    fs.legend_panel(ax[1], *handles(probs), fontsize=12)
    fs.finalize_figure(fig, FG / f"reliability_{tag}")
    written += [f"results/figures/{s}_{tag}.pdf" for s in ("discrimination", "event_aligned", "detected_k_hours", "lead_vs_false_alarms", "reliability")]

# internal against external
if "test" in R:
    for s in [x for x in R if x.startswith("external")]:
        rows = []
        for m in [m for m in fs.MODEL_STYLE if m in R["test"]["models"] and m in R[s]["models"]]:
            di, de = R["test"]["models"][m]["seed_average"], R[s]["models"][m]["seed_average"]
            row = dict(model=m)
            for k in ("instance_auroc", "instance_auprc", "stay_auroc", "stay_auprc"):
                row[f"{k}_internal"], row[f"{k}_external"] = f3(di["discrimination"][k]), f3(de["discrimination"][k])
                row[f"{k}_change"] = f3(de["discrimination"][k] - di["discrimination"][k])
            for k in ("sensitivity", "false_alarms_per_patient_day", "mean_lead_misses_zero"):
                row[f"sens80_{k}_internal"], row[f"sens80_{k}_external"] = f3(di["alarms"]["sensitivity=0.8"][k], 2), f3(de["alarms"]["sensitivity=0.8"][k], 2)
            rows.append(row)
        save(pd.DataFrame(rows), f"internal_vs_external_{task}_{tagof(s)}")

# ablations
f = EV / "ablations.json"
if f.exists():
    ab = json.loads(f.read_text())
    rows = []
    for n, x in ab["rows"].items():
        row = dict(ablation=n, same_run_as=x["same_run_as"] or "", change=json.dumps(x["change"]), retuned=x["retuned_reduced_budget"], n_params=x["n_params"])
        for sp in ("val", "test"):
            for k in ("instance_auroc", "instance_auprc", "sens80_false_alarms_per_patient_day", "sens80_mean_lead_misses_zero"):
                row[f"{sp}_{k}"] = ms(x[sp][k], 2 if "alarm" in k or "lead" in k else 3)
        rows.append(row)
    save(pd.DataFrame(rows), f"ablations_{task}")
    names = list(ab["rows"])
    fig, ax = fs.create_subplots(1, 2, figsize=(14, 0.38 * len(names) + 2.2), sharey=True)
    for j, (k, lab) in enumerate((("instance_auroc", "AUROC, internal test (mean ± SD, 3 seeds)"), ("instance_auprc", "AUPRC, internal test (mean ± SD, 3 seeds)"))):
        for i, n in enumerate(names[::-1]):
            x = ab["rows"][n]["test"][k]
            col = fs.PALETTE["blue_main"] if n == "full" else fs.PALETTE["green_3"] if n.startswith(("without_", "vitals", "labs")) else fs.PALETTE["red_strong"]
            ax[j].errorbar(x["mean"], i, xerr=x["sd"], fmt="o", color=col, ecolor=col, ms=9, mec="black", capsize=4, lw=2)
        ax[j].axvline(ab["rows"]["full"]["test"][k]["mean"], color=fs.PALETTE["blue_main"], ls=":", lw=2)
        ax[j].set_xlabel(lab); ax[j].set_yticks(range(len(names))); ax[j].set_yticklabels([n.replace("_", " ") for n in names[::-1]])
    fs.finalize_figure(fig, FG / f"ablations_{task}")
    written.append(f"results/figures/ablations_{task}.pdf")

# stress tests
f = EV / "stress.json"
if f.exists():
    stx = json.loads(f.read_text())
    SM = stx["models"]
    order = [m for m in fs.MODEL_STYLE if m in SM]
    fa = {m: R["test"]["models"][m]["seed_average"]["alarms"]["sensitivity=0.8"]["false_alarms_per_patient_day"] for m in order} if "test" in R else {}
    rows = []
    for m in order:
        x = SM[m]
        row = dict(model=m, false_alarms_per_patient_day_sens80=f3(fa.get(m), 2), base_stays_above_threshold=ci(x["base_stays_already_above_threshold"]["value"], x["base_stays_already_above_threshold"]["ci95"]))
        for g in ("all_seen", "all_unseen"):
            row[f"recognized_{g}"] = ci(x["recognized_rate"][g]["value"], x["recognized_rate"][g]["ci95"])
            row[f"newly_recognized_{g}"] = ci(x["newly_recognized_rate"][g]["value"], x["newly_recognized_rate"][g]["ci95"])
        row["risk_increase_normal_to_critical"] = ci(x["mean_risk_increase_normal_to_critical"]["value"], x["mean_risk_increase_normal_to_critical"]["ci95"]) + ("" if x["is_probability"] else " (score points)")
        row["monotonicity_violation_rate"] = ci(x["monotonicity_violation_rate"]["value"], x["monotonicity_violation_rate"]["ci95"])
        rows.append(row)
    save(pd.DataFrame(rows), f"stress_summary_{task}")
    rows = []
    for m in order:
        for g, v in SM[m]["recognized_rate"].items():
            if g.startswith("all_"):
                continue
            nv, cr = SM[m]["newly_recognized_rate"][g], SM[m]["threshold_crossed_during_trend"].get(g)
            rows.append(dict(model=m, case_type=g, used_by_lresp_in_training=v["seen_by_lresp"], recognized=ci(v["value"], v["ci95"]), newly_recognized=ci(nv["value"], nv["ci95"]),
                             crossed_during_trend=ci(cr["value"], cr["ci95"]) if cr else "--",
                             median_hours_onset_to_crossing=f3(SM[m]["median_hours_onset_to_crossing"].get(g, {}).get("mean"), 1) if g.startswith("trend") else "--"))
    save(pd.DataFrame(rows), f"stress_by_case_type_{task}")
    probs = [m for m in order if SM[m]["is_probability"]]
    vars_ = list(SM[probs[0]]["single_attribute_curves"])
    ncol = 4
    nrow = int(np.ceil((len(vars_) + 1) / ncol))
    fig, ax = fs.create_subplots(nrow, ncol, figsize=(5.2 * ncol, 4.4 * nrow))
    zones = __import__("yaml").safe_load((REPO / "configs/critical_zones.yaml").read_text())["variables"]
    for i, v in enumerate(vars_):
        for m in probs:
            c = SM[m]["single_attribute_curves"][v]
            ax[i].plot(c["values"], c["mean"], color=style(m)[1], ls=style(m)[2], lw=2.5 if m == HEAD else 1.6)
        ax[i].axvspan(*zones[v]["normal"], color=fs.PALETTE["neutral"], alpha=0.35, lw=0)
        ax[i].set_xlabel(f"{v} ({zones[v]['unit']})"); ax[i].set_ylabel("Mean predicted risk")
    for k in range(len(vars_) + 1, len(ax)):
        ax[k].set_axis_off()
    hh, ll = [plt.Line2D([], [], color=style(m)[1], ls=style(m)[2], lw=2.5) for m in probs], [style(m)[0] for m in probs]
    hh.append(plt.Rectangle((0, 0), 1, 1, color=fs.PALETTE["neutral"], alpha=0.35)); ll.append("normal range")
    fs.legend_panel(ax[len(vars_)], hh, ll, fontsize=11)
    fs.finalize_figure(fig, FG / f"stress_single_attribute_{task}")
    fig, ax = plt.subplots(1, 2, figsize=(14, 0.42 * len(order) + 2.5), gridspec_kw=dict(width_ratios=[2.6, 1]))
    for i, m in enumerate(order[::-1]):
        for g, mk, off_ in (("all_seen", "o", 0.14), ("all_unseen", "s", -0.14)):
            x = SM[m]["newly_recognized_rate"][g]
            ax[0].errorbar(x["value"], i + off_, xerr=[[x["value"] - x["ci95"][0]], [x["ci95"][1] - x["value"]]], fmt=mk, color=style(m)[1], ecolor=style(m)[1], ms=9, mec="black",
                           mfc=style(m)[1] if g == "all_seen" else "white", capsize=3, lw=2)
    ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([style(m)[0] for m in order[::-1]])
    ax[0].set_xlabel("Newly recognized stress cases (share above the alarm threshold)")
    fs.legend_panel(ax[1], [plt.Line2D([], [], marker="o", color="black", ls="", ms=9), plt.Line2D([], [], marker="s", color="black", mfc="white", ls="", ms=9)],
                    ["case types used by $L_{resp}$", "case types never used"], fontsize=12)
    fs.finalize_figure(fig, FG / f"stress_recognized_{task}")
    written += [f"results/figures/stress_single_attribute_{task}.pdf", f"results/figures/stress_recognized_{task}.pdf"]
print("\n".join(written))
