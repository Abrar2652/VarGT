#!/usr/bin/env python
"""Every paper figure for one task, built with the scientific-figure-making skill (figures4papers) API in
src/vargt/figstyle.py: grouped bars with black edges and hatches, hidden categorical x ticks, tightened y limits,
trends with shaded intervals and at most a handful of curves per panel, heatmaps, and legends in dedicated panels.
Reads only the aggregate files written by evaluate.py, evaluate_ablations.py and stress_test.py. One figure per split.
Usage: make_figures.py TASK [--splits test,external:B] [--out results/figures]; make_figures.py overview draws the method schematic (Fig 1)."""
import argparse
import sys
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

from vargt import figstyle as fs
from vargt.paths import REPO
from vargt.train.data import TASKS

ap = argparse.ArgumentParser()
ap.add_argument("task"); ap.add_argument("--splits", default=""); ap.add_argument("--out", default="results/figures")
a = ap.parse_args()
task = a.task
if task == "overview":     # method and study-design schematic (paper Fig 1); no data, so no task
    from vargt.schematic import draw_overview
    for f in draw_overview(REPO / a.out / "overview_vargt"):
        print("written", f)
    sys.exit(0)
if task == "crossed":      # same-patient comparison of the two development hospitals (docs/decisions.md item 26, exploratory)
    R = json.loads((REPO / "results/eval/crossed_hospital.json").read_text())["hospitals"]
    for H, o in R.items():
        models = [m for m in fs.MODEL_STYLE if m in o["models"]]
        fs.apply_publication_style(fs.FigureStyle(font_size=18, axes_linewidth=2.5))
        fig, ax = fs.create_subplots(1, 3, figsize=(30, 0.62 * len(models) + 3), gridspec_kw=dict(width_ratios=[1, 1, 0.5]))
        y = np.arange(len(models))[::-1]
        other = "B" if H == "A" else "A"
        for j, (k, lab) in enumerate((("instance_auroc", f"Hourly AUROC, internal test patients of hospital {H}"), ("instance_auprc", f"Hourly AUPRC, internal test patients of hospital {H}"))):
            here = np.array([o["models"][m][k]["here"] for m in models]); else_ = np.array([o["models"][m][k]["elsewhere"] for m in models])
            for i, m in enumerate(models):
                c = fs.MODEL_STYLE[m][1]
                ax[j].plot([here[i], else_[i]], [y[i], y[i]], color="black", lw=2, zorder=1)
                ax[j].errorbar(else_[i], y[i], xerr=[[else_[i] - o["models"][m][k]["elsewhere_ci95"][0]], [o["models"][m][k]["elsewhere_ci95"][1] - else_[i]]],
                               fmt="s", ms=13, mfc="white", mec=c, mew=3, ecolor=c, elinewidth=1.6, capsize=3, zorder=2)
                ax[j].errorbar(here[i], y[i], xerr=[[here[i] - o["models"][m][k]["here_ci95"][0]], [o["models"][m][k]["here_ci95"][1] - here[i]]],
                               fmt="o", ms=14, mfc=c, mec="black", mew=2, ecolor=c, elinewidth=1.6, capsize=3, zorder=3)
            lo_ = min(min(o["models"][m][k]["here_ci95"][0], o["models"][m][k]["elsewhere_ci95"][0]) for m in models)
            hi_ = max(max(o["models"][m][k]["here_ci95"][1], o["models"][m][k]["elsewhere_ci95"][1]) for m in models)
            ax[j].set_xlim(lo_ - 0.05 * (hi_ - lo_), hi_ + 0.05 * (hi_ - lo_))
            ax[j].set_xlabel(lab); ax[j].set_yticks(y)
            ax[j].set_yticklabels([fs.MODEL_STYLE[m][0] for m in models] if j == 0 else [])
        hs = [plt.Line2D([], [], marker="o", ls="none", ms=14, mfc="0.45", mec="black", mew=2),
              plt.Line2D([], [], marker="s", ls="none", ms=13, mfc="white", mec="0.45", mew=3)]
        fs.legend_panel(ax[2], hs, [f"Developed on hospital {H}\n(internal test)", f"Developed on hospital {other}\n(same patients)"], fontsize=17, labelspacing=1.2)
        fs.finalize_figure(fig, REPO / a.out / f"crossed_hospital_{H}", formats=["png", "pdf"], dpi=300, pad=2.0)
        print("written", f"{a.out}/crossed_hospital_{H}.pdf")
    sys.exit(0)
splits =a.splits.split(",") if a.splits else ["test"] + [f"external:{k}" for k in TASKS[task][4]]
EV, FG = REPO / "results" / "eval" / task, REPO / a.out
HEAD = "hrtgnn"
P = fs.PALETTE
BIG, MID = fs.FigureStyle(font_size=24, axes_linewidth=3), fs.FigureStyle(font_size=16, axes_linewidth=2.5)
SPLIT_NAME = {"test": "internal test", "val": "validation"}
made = []


def tagof(s):
    return s.replace(":", "-")


def done(fig, stem, pad=2.0):
    fs.finalize_figure(fig, FG / stem, formats=["png", "pdf"], dpi=300, pad=pad)
    made.append(f"{a.out}/{stem}.pdf")


def enc(m):
    return fs.MODEL_STYLE[m]


def model_bars(ax, models, values, lo=None, hi=None, ylabel="", fmt="{:.3f}", floor=None, ceil=None):
    """One bar per model in the fixed model encoding (categorical x ticks hidden; the legend panel names the bars)."""
    v = np.array(values, float)
    err = None if lo is None else [np.array([[max(v[i] - lo[i], 0)], [max(hi[i] - v[i], 0)]]) for i in range(len(v))]
    fs.make_grouped_bar(ax, [""], [[x] for x in v], [enc(m)[0] for m in models], ylabel=ylabel, colors=[enc(m)[1] for m in models],
                        hatches=[enc(m)[2] for m in models], yerr=err, annotate=True, fmt=fmt, annotate_fontsize=20, annotate_rotation=90,
                        show_category_ticks=False, edge_linewidth=2.5)
    allv = np.r_[v, [] if lo is None else lo, [] if hi is None else hi]
    fs.tighten_ylim(ax, allv, lower=floor, upper=ceil, margin=0.35)


def family_grid(models_present, draw, xlabel, ylabel, stem, extra_handles=None):
    """One data panel per model family (proposed model against one family) with a legend panel under each."""
    fams = {k: [m for m in v if m in models_present] for k, v in fs.MODEL_FAMILIES.items()}
    fams = {k: v for k, v in fams.items() if len(v) > (1 if HEAD in models_present else 0)}
    fs.apply_publication_style(MID)
    fig, ax = plt.subplots(2, len(fams), figsize=(6.2 * len(fams), 8.6), squeeze=False, gridspec_kw=dict(height_ratios=[3.2, 1]), sharey="row")
    for j, (fam, ms) in enumerate(fams.items()):
        for m in ms:
            draw(ax[0, j], m)
        ax[0, j].set_xlabel(xlabel)
        if j == 0:
            ax[0, j].set_ylabel(ylabel)
        h, lab = fs.model_handles(ms)
        if extra_handles and HEAD in ms:
            h, lab = h + extra_handles[0], lab + extra_handles[1]
        fs.legend_panel(ax[1, j], h, lab, loc="upper center", fontsize=14)
    done(fig, stem)


R = {s: json.loads((EV / f"{tagof(s)}.json").read_text()) for s in splits if (EV / f"{tagof(s)}.json").exists()}

for split, r in R.items():
    tag, M = f"{task}_{tagof(split)}", r["models"]
    order = [m for m in fs.MODEL_STYLE if m in M]
    probs = [m for m in order if M[m]["is_probability"]]
    SA = {m: M[m]["seed_average"] for m in order}

    # 1. discrimination: four metrics, bootstrap intervals, ultra-wide with a legend panel
    fs.apply_publication_style(BIG)
    fig, ax = fs.create_subplots(1, 5, figsize=(46, 11), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.62]))
    for j, (k, lab) in enumerate((("instance_auroc", "AUROC, hourly predictions"), ("instance_auprc", "AUPRC, hourly predictions"),
                                  ("stay_auroc", "AUROC, per stay (maximum risk)"), ("stay_auprc", "AUPRC, per stay (maximum risk)"))):
        ci = [SA[m]["discrimination_ci95"][k] for m in order]
        model_bars(ax[j], order, [SA[m]["discrimination"][k] for m in order], [c[0] for c in ci], [c[1] for c in ci], ylabel=lab, floor=0, ceil=1)
        if k.endswith("auprc"):
            prev = SA[order[0]]["discrimination"][k.split("_")[0] + "_prevalence"]
            if ax[j].get_ylim()[0] < prev:
                ax[j].axhline(prev, color=P["gray_dark"], ls=":", lw=3)
    h, lab = fs.model_handles(order, "bar")
    fs.legend_panel(ax[4], h, lab, fontsize=21, handlelength=1.6, handleheight=1.3, labelspacing=0.55)
    done(fig, f"discrimination_{tag}")

    # 2. alarm burden and lead time at the matched operating points
    fs.apply_publication_style(BIG)
    panels = (("sensitivity=0.8", "false_alarms_per_patient_day", "False alarms per patient-day\nat 80% sensitivity", "{:.2f}"),
              ("sensitivity=0.8", "mean_lead_misses_zero", "Mean lead time (h), misses as 0\nat 80% sensitivity", "{:.2f}"),
              ("false_alarms_per_patient_day=1", "sensitivity", "Sensitivity (stays)\nat 1 false alarm per patient-day", "{:.3f}"),
              ("false_alarms_per_patient_day=1", "mean_lead_misses_zero", "Mean lead time (h), misses as 0\nat 1 false alarm per patient-day", "{:.2f}"))
    fig, ax = fs.create_subplots(1, 5, figsize=(46, 11), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.62]))
    for j, (key, k, lab, fmt) in enumerate(panels):
        o = [SA[m]["alarms"][key] for m in order]
        model_bars(ax[j], order, [x[k] for x in o], [x["ci95"][k][0] for x in o], [x["ci95"][k][1] for x in o], ylabel=lab, fmt=fmt, floor=0)
    fs.legend_panel(ax[4], *fs.model_handles(order, "bar"), fontsize=21, handlelength=1.6, handleheight=1.3, labelspacing=0.55)
    done(fig, f"alarms_{tag}")

    # 3. lead time against false-alarm burden (80% sensitivity), intervals on both axes
    fs.apply_publication_style(MID)
    fig, ax = fs.create_subplots(1, 2, figsize=(15, 7.5), gridspec_kw=dict(width_ratios=[2.1, 1]))
    for m in order:
        o = SA[m]["alarms"]["sensitivity=0.8"]
        x, y, cx, cy = o["false_alarms_per_patient_day"], o["mean_lead_misses_zero"], o["ci95"]["false_alarms_per_patient_day"], o["ci95"]["mean_lead_misses_zero"]
        fs.make_scatter(ax[0], [x], [y], color=enc(m)[1], size=260 if m == HEAD else 170, alpha=0.95, marker=enc(m)[4],
                        xerr=[[max(x - cx[0], 0)], [max(cx[1] - x, 0)]], yerr=[[max(y - cy[0], 0)], [max(cy[1] - y, 0)]])
    ax[0].set_xlabel("False alarms per patient-day at 80% sensitivity"); ax[0].set_ylabel("Mean lead time (h), misses as 0")
    fs.legend_panel(ax[1], *fs.model_handles(order, "marker"), fontsize=14, labelspacing=0.7)
    done(fig, f"lead_vs_false_alarms_{tag}")

    # 4. event-aligned risk, 5. detection at least k hours ahead, 6. reliability: proposed model against one family per panel
    def draw_aligned(axis, m):
        e = SA[m]["event_aligned"]
        h, mu, se = -np.array(e["hours_before_event"], float), np.array(e["event_mean"], float), np.array(e["event_se"], float)
        fs.make_trend(axis, h, [mu], [enc(m)[0]], colors=[enc(m)[1]], linestyles=[enc(m)[3]], bands=[(mu - 1.96 * se, mu + 1.96 * se) if m == HEAD else None],
                      linewidth=3.2 if m == HEAD else 2.2)
        if m == HEAD:
            axis.plot(h, e["matched_non_event_mean"], color=P["gray_dark"], ls=(0, (1, 1)), lw=2.2)

    extra = ([plt.Line2D([], [], color=P["gray_dark"], ls=(0, (1, 1)), lw=2.2)], ["VarGT, time-matched stays\nwithout sepsis"])
    family_grid(probs, draw_aligned, "Hours relative to sepsis onset", "Mean predicted risk (Platt-scaled)", f"event_aligned_{tag}", extra)

    def draw_k(axis, m):
        d = np.array(SA[m]["alarms"]["sensitivity=0.8"]["detected_at_least_k_hours"][: r["horizon_hours"] + 1], float)
        fs.make_trend(axis, np.arange(len(d)), [d], [enc(m)[0]], colors=[enc(m)[1]], linestyles=[enc(m)[3]], show_shadow=False, linewidth=3.2 if m == HEAD else 2.2)

    family_grid(order, draw_k, "Hours before sepsis onset (k)", "Events with a true alarm\nat least k h ahead", f"detected_k_hours_{tag}")

    top = [0.0]

    def draw_rel(axis, m):
        rel = SA[m]["thresholds_calibration"]["calibration_platt"]["reliability_quantile"]
        ok = np.array(rel["n"]) >= 50
        x, y = np.array(rel["mean_predicted"], float)[ok], np.array(rel["observed"], float)[ok]
        top[0] = max(top[0], float(np.nanmax(np.r_[x, y, 0.0])))
        axis.plot(x, y, color=enc(m)[1], ls=enc(m)[3], lw=3.2 if m == HEAD else 2.2, marker=enc(m)[4], ms=9, mec="black", mew=1.2)
        if m == HEAD:
            axis.plot([0, 1], [0, 1], color=P["gray_dark"], ls=(0, (1, 1)), lw=2, zorder=0)
            axis.set_xlim(0, None)

    extra = ([plt.Line2D([], [], color=P["gray_dark"], ls=(0, (1, 1)), lw=2)], ["perfect calibration"])
    fams_before = len(made)
    family_grid(probs, draw_rel, "Predicted risk (Platt-scaled)", "Observed frequency", f"reliability_{tag}", extra)

    # 7. robustness to missing inputs
    if "missingness_robustness" in r:
        rob = r["missingness_robustness"]
        cats = ["Complete", "Vitals only", "25% dropped", "50% dropped"]
        fs.apply_publication_style(BIG)
        fig, ax = fs.create_subplots(1, 3, figsize=(46, 11), gridspec_kw=dict(width_ratios=[1.5, 1.5, 0.5]))
        for j, (k, lab) in enumerate((("instance_auroc", "AUROC, hourly predictions"), ("instance_auprc", "AUPRC, hourly predictions"))):
            ser = [[M[m]["per_seed"]["discrimination"][k]["mean"]] + [rob[c][m][k]["mean"] for c in ("vitals_only", "dropout25", "dropout50")] for m in order]
            err = [[M[m]["per_seed"]["discrimination"][k]["sd"]] + [rob[c][m][k]["sd"] for c in ("vitals_only", "dropout25", "dropout50")] for m in order]
            fs.make_grouped_bar(ax[j], cats, ser, [enc(m)[0] for m in order], ylabel=lab, colors=[enc(m)[1] for m in order], hatches=[enc(m)[2] for m in order],
                                yerr=err, edge_linewidth=1.8)
            fs.tighten_ylim(ax[j], np.r_[np.array(ser).ravel() - np.array(err).ravel(), np.array(ser).ravel() + np.array(err).ravel()], lower=0, upper=1)
        fs.legend_panel(ax[2], *fs.model_handles(order, "bar"), fontsize=21, handlelength=1.6, handleheight=1.3, labelspacing=0.55)
        done(fig, f"missingness_{tag}")

# 8. internal against external, per external split
if "test" in R:
    for s in [x for x in R if x.startswith("external")]:
        order = [m for m in fs.MODEL_STYLE if m in R["test"]["models"] and m in R[s]["models"]]
        cats = ["Internal test", f"External (hospital {s.split(':')[1]})"]
        fs.apply_publication_style(BIG)
        fig, ax = fs.create_subplots(1, 5, figsize=(50, 11), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.55]))
        for j, (k, lab, src) in enumerate((("instance_auroc", "AUROC, hourly predictions", "disc"), ("instance_auprc", "AUPRC, hourly predictions", "disc"),
                                           ("false_alarms_per_patient_day", "False alarms per patient-day\n(validation threshold for 80% sensitivity)", "alarm"),
                                           ("mean_lead_misses_zero", "Mean lead time (h), misses as 0\n(same threshold)", "alarm"))):
            ser, err = [], []
            for m in order:
                v, lo, hi = [], [], []
                for sp in ("test", s):
                    sa = R[sp]["models"][m]["seed_average"]
                    x, c = (sa["discrimination"][k], sa["discrimination_ci95"][k]) if src == "disc" else (sa["alarms"]["sensitivity=0.8"][k], sa["alarms"]["sensitivity=0.8"]["ci95"][k])
                    v.append(x); lo.append(max(x - c[0], 0)); hi.append(max(c[1] - x, 0))
                ser.append(v); err.append(np.array([lo, hi]))
            fs.make_grouped_bar(ax[j], cats, ser, [enc(m)[0] for m in order], ylabel=lab, colors=[enc(m)[1] for m in order], hatches=[enc(m)[2] for m in order],
                                yerr=err, edge_linewidth=1.8)
            flat = np.r_[[np.array(v) - e[0] for v, e in zip(ser, err)], [np.array(v) + e[1] for v, e in zip(ser, err)]].ravel()
            fs.tighten_ylim(ax[j], flat, lower=0, upper=1 if src == "disc" else None)
        fs.legend_panel(ax[4], *fs.model_handles(order, "bar"), fontsize=21, handlelength=1.6, handleheight=1.3, labelspacing=0.55)
        done(fig, f"internal_vs_external_{task}_{tagof(s)}")

# 9. ablations: change from the full model, alpha encodes the ablation family
f = EV / "ablations.json"
if f.exists():
    ab = json.loads(f.read_text())["rows"]
    groups = [("Graph", [n for n in ab if n.startswith(("graph_", "static_att", "nodes_as"))], P["red_strong"], None),
              ("Temporal encoder", [n for n in ab if n in ("no_temporal_encoder",)], P["red_2"], None),
              ("Responsiveness mechanism", [n for n in ab if n.startswith("no_") and n != "no_temporal_encoder"], P["blue_secondary"], "//"),
              ("Capacity", [n for n in ab if n.startswith(("layers_", "hidden_"))], P["neutral"], None),
              ("Input groups withheld", [n for n in ab if n.startswith(("without_", "vitals_only", "labs_only"))], P["green_3"], None)]
    names = ["full"] + [n for _, ns, _, _ in groups for n in ns if ab[n]["same_run_as"] != "hrtgnn"]
    col = {"full": (P["blue_main"], None)}
    for _, ns, c, h in groups:
        col.update({n: (c, h) for n in ns})
    fs.apply_publication_style(fs.FigureStyle(font_size=18, axes_linewidth=2.5))
    fig, ax = fs.create_subplots(1, 3, figsize=(30, 0.62 * len(names) + 3), gridspec_kw=dict(width_ratios=[1.25, 1, 0.55]))
    y = np.arange(len(names))[::-1]
    for j, (k, lab) in enumerate((("instance_auroc", "AUROC, internal test (mean and SD over 3 seeds)"), ("instance_auprc", "AUPRC, internal test (mean and SD over 3 seeds)"))):
        v, sd = np.array([ab[n]["test"][k]["mean"] for n in names]), np.array([ab[n]["test"][k]["sd"] for n in names])
        for i, n in enumerate(names):
            ax[j].barh(y[i], v[i], xerr=sd[i], color=col[n][0], hatch=col[n][1], edgecolor="black", linewidth=2, height=0.72,
                       error_kw=dict(ecolor="black", elinewidth=1.6, capsize=3, capthick=1.6))
            ax[j].annotate(f"{v[i]:.3f}", (v[i] + sd[i], y[i]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=13)
        ax[j].axvline(v[0], color=P["blue_main"], ls=(0, (1, 1)), lw=2.5, zorder=0)
        span = max((v + sd).max() - (v - sd).min(), 1e-6)
        ax[j].set_xlim(max((v - sd).min() - 0.25 * span, 0), (v + sd).max() + 0.3 * span)
        ax[j].set_xlabel(lab)
        ax[j].set_yticks(y)
        ax[j].set_yticklabels([n.replace("_", " ") for n in names] if j == 0 else [])
    hs = [plt.Rectangle((0, 0), 1, 1, facecolor=P["blue_main"], edgecolor="black", linewidth=2)] + [plt.Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor="black", linewidth=2) for _, ns, c, h in groups if ns]
    fs.legend_panel(ax[2], hs, ["Full model"] + [g for g, ns, _, _ in groups if ns], fontsize=17, handlelength=1.6, handleheight=1.3, labelspacing=0.6)
    done(fig, f"ablations_{task}")

# 10 to 12. stress tests (input sensitivity; not early detection)
f = EV / "stress.json"
if f.exists():
    SM = json.loads(f.read_text())["models"]
    order = [m for m in fs.MODEL_STYLE if m in SM]
    zones = yaml.safe_load((REPO / "configs/critical_zones.yaml").read_text())["variables"]
    # 10. recognition of stress cases that started below the alarm threshold
    fs.apply_publication_style(BIG)
    fig, ax = fs.create_subplots(1, 4, figsize=(46, 11), gridspec_kw=dict(width_ratios=[1.5, 0.8, 0.8, 0.55]))
    cats = ["Case types used by $L_{resp}$\nin training", "Case types never used\nin training"]
    ser = [[SM[m]["newly_recognized_rate"][g]["value"] for g in ("all_seen", "all_unseen")] for m in order]
    err = [np.array([[max(SM[m]["newly_recognized_rate"][g]["value"] - SM[m]["newly_recognized_rate"][g]["ci95"][0], 0) for g in ("all_seen", "all_unseen")],
                     [max(SM[m]["newly_recognized_rate"][g]["ci95"][1] - SM[m]["newly_recognized_rate"][g]["value"], 0) for g in ("all_seen", "all_unseen")]]) for m in order]
    fs.make_grouped_bar(ax[0], cats, ser, [enc(m)[0] for m in order], ylabel="Newly recognized stress cases\n(share crossing the alarm threshold)", colors=[enc(m)[1] for m in order],
                        hatches=[enc(m)[2] for m in order], yerr=err, edge_linewidth=1.8)
    ax[0].set_ylim(0, None)
    for j, (k, lab) in ((1, ("base_stays_already_above_threshold", "Unmodified stays without sepsis\nalready above the threshold")), (2, ("monotonicity_violation_rate", "Monotonicity violation rate\n(single-variable sweeps)"))):
        x = [SM[m][k] for m in order]
        model_bars(ax[j], order, [v["value"] for v in x], [v["ci95"][0] for v in x], [v["ci95"][1] for v in x], ylabel=lab, fmt="{:.2f}", floor=0)
        ax[j].set_ylim(0, None)
    fs.legend_panel(ax[3], *fs.model_handles(order, "bar"), fontsize=21, handlelength=1.6, handleheight=1.3, labelspacing=0.55)
    done(fig, f"stress_recognition_{task}")
    # 11. single-attribute response curves: the proposed model, its control without L_resp, and the two LSTM rows
    shown = [m for m in ("hrtgnn", "hrtgnn_no_lresp", "lstm", "lstm_lresp", "xgb") if m in SM and SM[m]["is_probability"]]
    vars_ = list(SM[shown[0]]["single_attribute_curves"])
    ncol = 4
    nrow = int(np.ceil((len(vars_) + 1) / ncol))
    fs.apply_publication_style(MID)
    fig, ax = fs.create_subplots(nrow, ncol, figsize=(6.4 * ncol, 5.0 * nrow))
    for i, v in enumerate(vars_):
        for m in shown:
            c = SM[m]["single_attribute_curves"][v]
            mu, sd = np.array(c["mean"], float), np.array(c["sd_across_seeds"], float)
            fs.make_trend(ax[i], c["values"], [mu], [enc(m)[0]], colors=[enc(m)[1]], linestyles=[enc(m)[3]], bands=[(mu - sd, mu + sd)], linewidth=3.2 if m == HEAD else 2.2)
        ax[i].axvspan(*zones[v]["normal"], color=P["neutral"], alpha=0.35, lw=0, zorder=0)
        ax[i].set_xlabel(f"{v.replace('_', ' ')} ({zones[v]['unit']})"); ax[i].set_ylabel("Mean predicted risk")
    for k in range(len(vars_), len(ax)):
        ax[k].set_axis_off()
    h, lab = fs.model_handles(shown)
    h.append(plt.Rectangle((0, 0), 1, 1, facecolor=P["neutral"], alpha=0.35, edgecolor="none")); lab.append("normal range")
    fs.legend_panel(ax[len(vars_)], h, lab, fontsize=15)
    done(fig, f"stress_single_attribute_{task}")
    # 12. pair surfaces of the proposed model (seed 0)
    if HEAD in SM and SM[HEAD]["seed0_detail"].get("pair_surfaces"):
        surf = SM[HEAD]["seed0_detail"]["pair_surfaces"]
        fs.apply_publication_style(fs.FigureStyle(font_size=14, axes_linewidth=2))
        fig, ax = fs.create_subplots(1, len(surf), figsize=(6.6 * len(surf), 5.8))
        for i, (pair, d) in enumerate(surf.items()):
            v1, v2 = pair.split("|")
            fs.make_heatmap(ax[i], np.array(d["mean"]), x_labels=[f"{x:.3g}" for x in d["v2"]], y_labels=[f"{x:.3g}" for x in d["v1"]], cmap="magma", cbar_label="Mean predicted risk")
            ax[i].set_xlabel(f"{v2.replace('_', ' ')} ({zones[v2]['unit']})"); ax[i].set_ylabel(f"{v1.replace('_', ' ')} ({zones[v1]['unit']})")
            ax[i].tick_params(axis="x", rotation=60)
        done(fig, f"stress_pair_surfaces_{task}")
print("\n".join(made))
