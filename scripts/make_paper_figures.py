#!/usr/bin/env python
"""Main manuscript figures at their printed size for PLOS Digital Health (Fig 2 to Fig 7; Fig 1 is the schematic).

The figures of scripts/make_figures.py are drawn large (15 to 50 inches wide) and shrink below the journal's 8 pt minimum
when printed 19 cm wide, so they become supporting figures. This script redraws the main-text figures from the same aggregate
files at 19.05 cm width with 8 to 9 pt Arial-metric text, in the house style of src/vargt/figstyle.py (scientific-figure-making
skill: semantic palette, fixed model encoding, black edges, no in-figure titles, legends outside the data). Each figure is saved
as PDF, PNG and TIFF (RGB, LZW, 600 dpi); tests/test_paper_figures.py checks the journal limits.
Usage: make_paper_figures.py [--out results/figures/main]"""
import argparse
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from vargt import figstyle as fs
from vargt.paths import REPO
from vargt.schematic import _fonts

W = 7.5                       # inches = 19.05 cm, the PLOS maximum width
FONT = 8
HEAD = "hrtgnn"
P = fs.PALETTE
LABEL = {k: v[0] for k, v in fs.MODEL_STYLE.items()}


def style() -> None:
    fs.apply_publication_style(fs.FigureStyle(font_size=FONT, axes_linewidth=0.8))
    fam = _fonts()
    plt.rcParams.update({"font.sans-serif": fam, "mathtext.fontset": "custom", "mathtext.rm": fam[0], "mathtext.it": f"{fam[0]}:italic",
                         "mathtext.bf": f"{fam[0]}:bold", "mathtext.sf": fam[0], "axes.labelsize": FONT, "xtick.labelsize": FONT, "ytick.labelsize": FONT,
                         "legend.fontsize": FONT, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "lines.linewidth": 1.0, "axes.labelpad": 2.5})


def save(fig, out: Path, stem: str) -> list[Path]:
    files = fs.finalize_figure(fig, out / stem, formats=["pdf", "png"], dpi=300, close=False, pad=0.4)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600)
    plt.close(fig)
    buf.seek(0)
    t = out / f"{stem}.tif"
    Image.open(buf).convert("RGB").save(t, compression="tiff_lzw", dpi=(600, 600))
    return files + [t]


def ev(task, split):
    return json.loads((REPO / "results" / "eval" / task / f"{split}.json").read_text())["models"]


def dot_column(ax, models, vals, cis, xlabel, show_labels):
    """One row per model: point estimate with 95% interval; VarGT marked and a dotted reference line at its value."""
    y = np.arange(len(models))[::-1]
    for i, m in enumerate(models):
        c, mk = fs.MODEL_STYLE[m][1], fs.MODEL_STYLE[m][4]
        ax.errorbar(vals[i], y[i], xerr=[[vals[i] - cis[i][0]], [cis[i][1] - vals[i]]], fmt=mk, ms=4.2 if m == HEAD else 3.6, mfc=c, mec="black", mew=0.6,
                    ecolor="black", elinewidth=0.7, capsize=1.6, capthick=0.7, zorder=3)
    ax.axvline(vals[models.index(HEAD)], color=P["blue_main"], ls=(0, (1, 1.2)), lw=0.9, zorder=1)
    lo, hi = min(c[0] for c in cis), max(c[1] for c in cis)
    ax.set_xlim(lo - 0.06 * (hi - lo), hi + 0.06 * (hi - lo))
    ax.set_ylim(-0.7, len(models) - 0.3)
    ax.set_yticks(y)
    if show_labels:
        ax.set_yticklabels([LABEL[m] for m in models])
    else:
        ax.tick_params(axis="y", labelleft=False)
    if show_labels:
        for t in ax.get_yticklabels():
            if t.get_text() == LABEL[HEAD]:
                t.set_fontweight("bold")
    ax.set_xlabel(xlabel)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=P["neutral"], lw=0.4, zorder=0)


def fig_discrimination(out):
    """Fig 3: hourly AUROC and AUPRC on the development hospital (internal test) and the unseen hospital, both directions."""
    rows = [("S_AtoB", "test", "external-B", "A", "B"), ("S_BtoA", "test", "external-A", "B", "A")]
    fig, ax = plt.subplots(2, 4, figsize=(W, 6.6))
    for r, (task, it, ex, dev_h, ext_h) in enumerate(rows):
        I, E = ev(task, it), ev(task, ex)
        models = [m for m in fs.MODEL_STYLE if m in I]
        for c, (src, k, lab) in enumerate(((I, "instance_auroc", f"AUROC\nhospital {dev_h}, internal test"), (I, "instance_auprc", f"AUPRC\nhospital {dev_h}, internal test"),
                                           (E, "instance_auroc", f"AUROC\nhospital {ext_h}, external"), (E, "instance_auprc", f"AUPRC\nhospital {ext_h}, external"))):
            dot_column(ax[r, c], models, [src[m]["seed_average"]["discrimination"][k] for m in models],
                       [src[m]["seed_average"]["discrimination_ci95"][k] for m in models], lab, c == 0)
        ax[r, 0].annotate(f"Developed on hospital {dev_h}", xy=(0, 1.02), xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="left", va="bottom")
    for a, letter in zip(ax.ravel(), "ABCDEFGH"):
        a.annotate(letter, xy=(-0.04 if letter not in "AE" else -0.62, 1.02), xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="right", va="bottom")
    return save(fig, out, "fig3_discrimination")


def fig_flow(out):
    """Fig 2: participant flow. Every stay of both hospitals is used; counts are read from the data summary written in Phase 1."""
    S = json.loads((REPO / "results" / "tables" / "track_o_data_summary.json").read_text())
    fig, axes = plt.subplots(1, 2, figsize=(W, 3.5))
    for ax, H, O, d in ((axes[0], "A", "B", "AtoB"), (axes[1], "B", "A", "BtoA")):
        a, D = S["sets"][H]["audit"], S["directions"][d]
        ext = S["directions"]["BtoA" if H == "A" else "AtoB"]["external"]
        n, sep = a["n_files"], a["n_septic"]
        assert n == sum(D[k]["n_patients"] for k in ("train", "val", "test")) == ext["n_patients"], "flow counts do not add up"
        assert sep == sum(D[k]["n_septic"] for k in ("train", "val", "test")) == ext["n_septic"]
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")

        def box(x, y, w, h, text, fc):
            ax.add_patch(matplotlib.patches.FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006,rounding_size=0.015",
                                                           fc=fc, ec="black", lw=0.7))
            lines = text.split("\n")
            step = 0.062
            top = y + step * (len(lines) - 1) / 2
            for i, line in enumerate(lines):
                ax.text(x, top - step * i, line, ha="center", va="center", fontsize=FONT, fontweight="bold" if i == 0 else "normal")

        def arrow(x0, y0, x1, y1):
            ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", shrinkA=0, shrinkB=0, mutation_scale=7))

        box(0.52, 0.86, 0.92, 0.22, f"Hospital {H}: {n:,} ICU stays\n{sep:,} with sepsis ({sep / n:.1%}); no stays excluded\n"
                                    f"{a['n_label_at_row0']:,} labeled positive from the first hour, kept", "white")
        xs, w = (0.215, 0.52, 0.825), 0.29
        for x, k, lab in zip(xs, ("train", "val", "test"), ("Training", "Validation", "Internal test")):
            box(x, 0.48, w, 0.28, f"{lab} ({D[k]['n_patients'] / n:.0%})\n{D[k]['n_patients']:,} stays\n{D[k]['n_septic']:,} with sepsis\n{D[k]['n_hours']:,} hours",
                P["blue_secondary"] if k != "test" else P["neutral"])
        ax.plot([0.52, 0.52], [0.75, 0.685], color="black", lw=0.8)
        ax.plot([xs[0], xs[2]], [0.685, 0.685], color="black", lw=0.8)
        for x in xs:
            arrow(x, 0.685, x, 0.62)
        box(0.52, 0.12, 0.92, 0.17, f"External test of the models developed at hospital {O}\nall {n:,} stays, {sep:,} with sepsis, {ext['n_hours']:,} hours", "white")
        ax.plot([0.06, 0.015, 0.015], [0.86, 0.86, 0.12], color="black", lw=0.8, ls=(0, (3, 2)))
        arrow(0.015, 0.12, 0.06, 0.12)
        ax.annotate("AB"[H == "B"], xy=(0.0, 1.0), xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="left", va="bottom")
    fig.text(0.5, 0.005, "Splits are by patient and stratified by sepsis status; each hospital is the development site in one direction and the external site in the other.",
             ha="center", va="bottom", fontsize=FONT)
    fig.tight_layout(pad=0.3, rect=(0, 0.05, 1, 1))
    return save_no_layout(fig, out, "fig2_participant_flow")


def fig_calibration(out):
    """Fig 4: calibration after Platt scaling fitted on validation data, internal test against the unseen hospital, both directions.
    Points are the seed-averaged model; bars are the SD over seeds of the per-seed values. NEWS2 is a score, not a probability, and is not shown."""
    rows = [("S_AtoB", "test", "external-B", "A", "B"), ("S_BtoA", "test", "external-A", "B", "A")]
    cols = (("ece", "Expected calibration error", None), ("slope", "Calibration slope", 1.0), ("intercept", "Calibration intercept", 0.0))
    fig, ax = plt.subplots(2, 3, figsize=(W, 6.8))
    for r, (task, it, ex, dev_h, ext_h) in enumerate(rows):
        I, E = ev(task, it), ev(task, ex)
        models = [m for m in fs.MODEL_STYLE if m in I and "calibration_platt" in I[m]["seed_average"]["thresholds_calibration"]]
        y = np.arange(len(models))[::-1]
        for c, (k, lab, ref) in enumerate(cols):
            a = ax[r, c]
            vals = []
            for i, m in enumerate(models):
                for src, dy, mk, filled in ((I, 0.17, "s", False), (E, -0.17, "o", True)):
                    v = src[m]["seed_average"]["thresholds_calibration"]["calibration_platt"][k]
                    sd = src[m]["per_seed"]["calibration"]["calibration_platt"][k]["sd"]
                    a.errorbar(v, y[i] + dy, xerr=sd, fmt=mk, ms=3.6 if filled else 3.2, mfc=fs.MODEL_STYLE[m][1] if filled else "white", mec="black",
                               mew=0.6 if filled else 0.8, ecolor=P["gray_mid"], elinewidth=0.6, capsize=1.0, zorder=3)
                    vals += [v - sd, v + sd]
            if ref is not None:
                a.axvline(ref, color=P["gray_dark"], ls=(0, (1, 1.2)), lw=0.9, zorder=1)
                vals.append(ref)
            lo, hi = min(vals), max(vals)
            pad = 0.06 * (hi - lo)
            a.set_xlim(0 if k == "ece" else lo - pad, hi + pad)
            a.set_ylim(-0.7, len(models) - 0.3); a.set_yticks(y); a.tick_params(axis="y", length=0)
            a.grid(axis="x", color=P["neutral"], lw=0.4, zorder=0)
            a.set_xlabel(lab)
            if c:
                a.tick_params(axis="y", labelleft=False)
            else:
                a.set_yticklabels([LABEL[m] for m in models])
                for t in a.get_yticklabels():
                    if t.get_text() == LABEL[HEAD]:
                        t.set_fontweight("bold")
            a.annotate("ABCDEF"[3 * r + c], xy=(-0.04 if c else -0.62, 1.02), xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="right", va="bottom")
        ax[r, 0].annotate(f"Developed on hospital {dev_h}: internal test on hospital {dev_h}, external test on hospital {ext_h}", xy=(-0.62, 1.10),
                          xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="left", va="bottom")
    hs = [plt.Line2D([], [], marker="s", ls="none", ms=3.2, mfc="white", mec="black", mew=0.8),
          plt.Line2D([], [], marker="o", ls="none", ms=3.6, mfc=P["gray_mid"], mec="black", mew=0.6),
          plt.Line2D([], [], color=P["gray_dark"], ls=(0, (1, 1.2)), lw=0.9)]
    fig.legend(hs, ["Internal test (development hospital)", "External test (other hospital)", "Perfect calibration"], loc="lower center", ncol=3,
               frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.6)
    fig.subplots_adjust(left=0.175, right=0.985, top=0.925, bottom=0.115, hspace=0.52, wspace=0.09)
    return save_no_layout(fig, out, "fig4_calibration")


def fig_crossed(out):
    """Fig 5: the same patients scored by the model developed at their hospital and by the model developed at the other one."""
    R = json.loads((REPO / "results" / "eval" / "crossed_hospital.json").read_text())["hospitals"]
    fig, ax = plt.subplots(1, 4, figsize=(W, 3.7))
    models = [m for m in fs.MODEL_STYLE if m in R["A"]["models"]]
    y = np.arange(len(models))[::-1]
    for c, (H, k, lab) in enumerate((("A", "instance_auroc", "AUROC\nhospital A patients"), ("A", "instance_auprc", "AUPRC\nhospital A patients"),
                                    ("B", "instance_auroc", "AUROC\nhospital B patients"), ("B", "instance_auprc", "AUPRC\nhospital B patients"))):
        o, a = R[H]["models"], ax[c]
        for i, m in enumerate(models):
            col = fs.MODEL_STYLE[m][1]
            h_, e_ = o[m][k]["here"], o[m][k]["elsewhere"]
            a.plot([h_, e_], [y[i], y[i]], color=P["gray_mid"], lw=0.9, zorder=1)
            a.plot(e_, y[i], "s", ms=3.6, mfc="white", mec="black", mew=0.9, zorder=2)
            a.plot(h_, y[i], "o", ms=4.0, mfc=col, mec="black", mew=0.6, zorder=3)
        vals = [v for m in models for v in (o[m][k]["here"], o[m][k]["elsewhere"])]
        lo, hi = min(vals), max(vals)
        a.set_xlim(lo - 0.08 * (hi - lo), hi + 0.08 * (hi - lo))
        a.set_ylim(-0.7, len(models) - 0.3)
        a.set_yticks(y)
        a.set_xlabel(lab)
        a.tick_params(axis="y", length=0)
        a.grid(axis="x", color=P["neutral"], lw=0.4, zorder=0)
        if c:
            a.tick_params(axis="y", labelleft=False)
        a.annotate("ABCD"[c], xy=(-0.04 if c else -0.62, 1.01), xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="right", va="bottom")
    ax[0].set_yticklabels([LABEL[m] for m in models])
    for t in ax[0].get_yticklabels():
        if t.get_text() == LABEL[HEAD]:
            t.set_fontweight("bold")
    hs = [plt.Line2D([], [], marker="o", ls="none", ms=4.0, mfc=P["gray_mid"], mec="black", mew=0.6),
          plt.Line2D([], [], marker="s", ls="none", ms=3.6, mfc="white", mec="black", mew=1.0)]
    fig.legend(hs, ["Model developed at the patients' hospital (internal test)", "Model developed at the other hospital (same patients)"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.4, columnspacing=1.6)
    fig.tight_layout(pad=0.4, rect=(0, 0.06, 1, 1))
    return save_no_layout(fig, out, "fig5_same_patient_transfer")


def save_no_layout(fig, out, stem):
    files = []
    for f in ("pdf", "png"):
        p = out / f"{stem}.{f}"
        fig.savefig(p, dpi=300)
        files.append(p)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600)
    plt.close(fig)
    buf.seek(0)
    t = out / f"{stem}.tif"
    Image.open(buf).convert("RGB").save(t, compression="tiff_lzw", dpi=(600, 600))
    return files + [t]


def fig_lead(out):
    """Fig 6: on the unseen hospital, mean lead time against the false-alarm burden each model actually reached at its nominal 80% sensitivity threshold."""
    fig, ax = plt.subplots(1, 2, figsize=(W, 4.1))
    for c, (task, ex, dev_h, ext_h) in enumerate((("S_AtoB", "external-B", "A", "B"), ("S_BtoA", "external-A", "B", "A"))):
        E = ev(task, ex)
        models = [m for m in fs.MODEL_STYLE if m in E]
        for m in models:
            o = E[m]["seed_average"]["alarms"]["sensitivity=0.8"]
            x, y = o["false_alarms_per_patient_day"], o["mean_lead_misses_zero"]
            cx, cy = o["ci95"]["false_alarms_per_patient_day"], o["ci95"]["mean_lead_misses_zero"]
            ax[c].errorbar(x, y, xerr=[[max(x - cx[0], 0)], [max(cx[1] - x, 0)]], yerr=[[max(y - cy[0], 0)], [max(cy[1] - y, 0)]], fmt=fs.MODEL_STYLE[m][4],
                           ms=5.2 if m == HEAD else 4.2, mfc=fs.MODEL_STYLE[m][1], mec="black", mew=0.6, ecolor=P["gray_mid"], elinewidth=0.6, capsize=1.2, zorder=3 if m == HEAD else 2)
        ax[c].set_xlabel(f"False alarms per patient-day, hospital {ext_h}")
        ax[c].set_ylabel("Mean lead time (h), misses counted as 0")
        ax[c].grid(color=P["neutral"], lw=0.4, zorder=0)
        ax[c].annotate(f"{'AB'[c]}   Developed on hospital {dev_h}, tested on hospital {ext_h}", xy=(-0.12, 1.02), xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="left", va="bottom")
    h, lab = fs.model_handles([m for m in fs.MODEL_STYLE if m in E], "marker")
    for hh in h:
        hh.set_markersize(4.2); hh.set_markeredgewidth(0.6)
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.0), handletextpad=0.3, columnspacing=1.0, labelspacing=0.35)
    fig.tight_layout(pad=0.4, rect=(0, 0.22, 1, 1))
    return save_no_layout(fig, out, "fig6_lead_time_vs_alarm_burden")


ABL = {"full": "Full model", "graph_identity": "No graph (self loops only)", "graph_full": "Fully connected graph", "graph_prior_only": "Fixed prior graph only",
       "graph_learned_only": "Learned graph without prior", "static_attention": "Static attention", "no_temporal_encoder": "No temporal encoder",
       "graph_before_time": "Graph before temporal encoder", "nodes_as_timestamps": "Nodes as timestamps", "no_fast_path": "Without fast path",
       "no_lresp": "Without $L_{resp}$", "no_fast_path_no_lresp": "Without fast path and $L_{resp}$", "layers_1": "1 layer", "layers_3": "3 layers",
       "hidden_32": "Hidden size 32", "hidden_64": "Hidden size 64", "without_hemodynamic": "Without hemodynamic variables",
       "without_respiratory": "Without respiratory variables", "without_temperature": "Without temperature", "without_metabolic": "Without metabolic variables",
       "without_renal": "Without renal variables", "without_hematology": "Without hematology variables", "without_electrolytes_liver": "Without potassium and bilirubin",
       "vitals_only": "Vital signs only", "labs_only": "Laboratory values only"}


def fig_ablations(out):
    """Fig 7: ablations of VarGT developed on hospital A, internal test split, mean and SD over 3 seeds."""
    ab = json.loads((REPO / "results" / "eval" / "S_AtoB" / "ablations.json").read_text())["rows"]
    groups = [("Graph", lambda n: n.startswith(("graph_", "static_att", "nodes_as")), P["red_strong"], None),
              ("Temporal encoder", lambda n: n == "no_temporal_encoder", P["red_2"], None),
              ("Responsiveness mechanism", lambda n: n.startswith("no_") and n != "no_temporal_encoder", P["blue_secondary"], "////"),
              ("Capacity", lambda n: n.startswith(("layers_", "hidden_")), P["neutral"], None),
              ("Input groups withheld", lambda n: n.startswith(("without_", "vitals_only", "labs_only")), P["green_3"], None)]
    names = ["full"] + [n for _, f, _, _ in groups for n in ab if f(n) and ab[n]["same_run_as"] != "hrtgnn"]
    col = {"full": (P["blue_main"], None)}
    for _, f, c, h in groups:
        col.update({n: (c, h) for n in ab if f(n)})
    plt.rcParams["hatch.linewidth"] = 0.5
    fig, ax = plt.subplots(1, 2, figsize=(W, 4.9))
    y = np.arange(len(names))[::-1]
    for j, (k, lab) in enumerate((("instance_auroc", "Hourly AUROC, hospital A internal test"), ("instance_auprc", "Hourly AUPRC, hospital A internal test"))):
        v, sd = np.array([ab[n]["test"][k]["mean"] for n in names]), np.array([ab[n]["test"][k]["sd"] for n in names])
        for i, n in enumerate(names):
            ax[j].barh(y[i], v[i], xerr=sd[i], color=col[n][0], hatch=col[n][1], edgecolor="black", linewidth=0.5, height=0.7,
                       error_kw=dict(ecolor="black", elinewidth=0.6, capsize=1.2, capthick=0.6))
        ax[j].axvline(v[0], color=P["blue_main"], ls=(0, (1, 1.2)), lw=0.9, zorder=0)
        span = (v + sd).max() - (v - sd).min()
        ax[j].set_xlim(max((v - sd).min() - 0.15 * span, 0), (v + sd).max() + 0.08 * span)
        ax[j].set_xlabel(lab)
        ax[j].tick_params(axis="y", length=0)
        ax[j].annotate("AB"[j], xy=(-0.03 if j else -0.72, 1.01), xycoords="axes fraction", fontsize=FONT + 1, fontweight="bold", ha="right", va="bottom")
    for j in (0, 1):
        ax[j].set_yticks(y); ax[j].set_ylim(-0.7, len(names) - 0.3)
    ax[0].set_yticklabels([ABL.get(n, n) for n in names])
    ax[1].tick_params(axis="y", labelleft=False)
    hs = [plt.Rectangle((0, 0), 1, 1, facecolor=P["blue_main"], edgecolor="black", linewidth=0.5)] + \
         [plt.Rectangle((0, 0), 1, 1, facecolor=c, hatch=h, edgecolor="black", linewidth=0.5) for _, _, c, h in groups]
    fig.legend(hs, ["Full model"] + [g for g, _, _, _ in groups], loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(0.5, 0.0),
               handlelength=1.2, handletextpad=0.4, columnspacing=1.0)
    fig.tight_layout(pad=0.4, rect=(0, 0.05, 1, 1))
    return save_no_layout(fig, out, "fig7_ablations")


def main(out: Path) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    style()
    files = []
    for f in (fig_flow, fig_discrimination, fig_calibration, fig_crossed, fig_lead, fig_ablations):
        files += f(out)
    return files


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/figures/main")
    for f in main(REPO / ap.parse_args().out):
        print("written", f)
