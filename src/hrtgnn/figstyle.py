"""Figure API of the scientific-figure-making skill (https://github.com/ChenLiu-1996/figures4papers, commit daa2833),
implemented as specified in the skill's references/api.md, design-theory.md and common-patterns.md. The skill ships no
importable module, so the constants, style and plot helpers are implemented here once and used for every paper figure.

Conventions taken from the skill: semantic palette (blue = proposed method, greens = improvements and variants, reds =
baselines and contrasts, neutral = reference), sans-serif type, top and right spines off, frameless legends in a
dedicated legend panel, black bar edges with hatches for print-safe separation, x tick labels hidden for categorical
bars, y limits tightened to the data, shaded uncertainty bands, tight_layout(pad=2), 300 dpi. No in-figure titles.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E",
    # neutral support grays listed in design-theory.md, section 3
    "gray_mid": "#767676", "gray_dark": "#4D4D4D",
}
DEFAULT_COLORS = [PALETTE[k] for k in ("blue_main", "green_3", "red_strong", "teal", "violet", "neutral")]
FORMATS = ("pdf", "svg", "eps", "png", "jpg", "jpeg", "tif", "tiff")


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.5
    use_tex: bool = False
    font_family: tuple[str, ...] = ("DejaVu Sans", "Helvetica", "Arial", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    s = style or FigureStyle()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": list(s.font_family), "font.size": s.font_size,
        "axes.linewidth": s.axes_linewidth, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": s.axes_linewidth, "ytick.major.width": s.axes_linewidth,
        "legend.frameon": False, "text.usetex": s.use_tex, "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def create_subplots(nrows: int = 1, ncols: int = 1, figsize=None, **kwargs):
    """(fig, axes) with axes flattened to 1D."""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kwargs)
    return fig, axes.ravel()


def finalize_figure(fig, out_path, formats=None, dpi: int = 300, close: bool = True, pad: float = 2.0, **kwargs) -> list[Path]:
    """tight_layout, then save to every format. Formats default to the extension of out_path, else pdf/svg/eps."""
    out_path = Path(out_path)
    if formats is None:
        formats = [out_path.suffix[1:]] if out_path.suffix else ["pdf", "svg", "eps"]
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        raise ValueError(f"unsupported formats: {bad}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=pad)
    saved = []
    for f in formats:
        p = out_path.with_suffix("." + f)
        fig.savefig(p, dpi=dpi, **kwargs)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved


def _arr(a, ndim: int, name: str) -> np.ndarray:
    a = np.asarray(a, dtype=float)
    if a.ndim != ndim:
        raise ValueError(f"{name} must be {ndim}D")
    return a


def annotate_bars(ax, bars, fmt: str = "{:.2f}", fontsize: int = 10, padding: int = 3, rotation: int = 0, above=None) -> None:
    """Value above each bar. `above` (optional, one per bar) is the height to clear, for example the top of an error bar."""
    for i, b in enumerate(bars):
        top = b.get_height() if above is None else above[i]
        ax.annotate(fmt.format(b.get_height()), (b.get_x() + b.get_width() / 2, top), xytext=(0, padding), textcoords="offset points",
                    ha="center", va="bottom", fontsize=fontsize, rotation=rotation)


def make_grouped_bar(ax, categories, series, labels, ylabel: str = "Value", colors=None, annotate: bool = False, yerr=None,
                     hatches=None, alphas=None, edge_linewidth: float = 2.0, fmt: str = "{:.2f}", annotate_fontsize: int = 10,
                     annotate_rotation: int = 0, show_category_ticks: bool = True):
    """Grouped bars with black edges. series: one array per group, each as long as `categories`. yerr: per series either
    [K] or [2, K] (lower, upper). Returns the last BarContainer."""
    series = [_arr(s, 1, "series") for s in series]
    if any(len(s) != len(categories) for s in series) or len(labels) != len(series):
        raise ValueError("every series needs one value per category, and one label per series")
    colors = colors or [DEFAULT_COLORS[i % len(DEFAULT_COLORS)] for i in range(len(series))]
    n, x = len(series), np.arange(len(categories))
    width = 0.84 / n
    bars = None
    for i, s in enumerate(series):
        e = None if yerr is None or yerr[i] is None else np.asarray(yerr[i], float)
        bars = ax.bar(x + (i - (n - 1) / 2) * width, s, width, label=labels[i], color=colors[i], edgecolor="black", linewidth=edge_linewidth,
                      hatch=None if hatches is None else hatches[i], alpha=None if alphas is None else alphas[i],
                      yerr=e, error_kw=dict(ecolor="black", elinewidth=1.6, capsize=3, capthick=1.6))
        if annotate:
            top = s if e is None else s + (e[1] if e.ndim == 2 else e)
            annotate_bars(ax, bars, fmt=fmt, fontsize=annotate_fontsize, rotation=annotate_rotation, above=top)
    ax.set_ylabel(ylabel)
    if show_category_ticks:
        ax.set_xticks(x); ax.set_xticklabels(categories)
    else:
        ax.set_xticks([])
    return bars


def make_trend(ax, x, y_series, labels, colors=None, ylabel=None, xlabel=None, show_shadow: bool = True, bands=None,
               linestyles=None, linewidth: float = 2.5, alpha: float = 0.95):
    """Lines with an optional uncertainty band. bands: per series None or (lower, upper), drawn when show_shadow."""
    x = _arr(x, 1, "x")
    colors = colors or [DEFAULT_COLORS[i % len(DEFAULT_COLORS)] for i in range(len(y_series))]
    for i, y in enumerate(y_series):
        y = _arr(y, 1, "y")
        if len(y) != len(x):
            raise ValueError("each series must be as long as x")
        ax.plot(x, y, color=colors[i], lw=linewidth, alpha=alpha, label=labels[i], ls="-" if linestyles is None else linestyles[i])
        if show_shadow and bands is not None and bands[i] is not None:
            ax.fill_between(x, bands[i][0], bands[i][1], color=colors[i], alpha=0.18, linewidth=0)
    if ylabel:
        ax.set_ylabel(ylabel)
    if xlabel:
        ax.set_xlabel(xlabel)
    return ax


def make_heatmap(ax, matrix, x_labels=None, y_labels=None, cmap: str = "magma", cbar_label=None, annotate: bool = False, fmt: str = "{:.2f}",
                 vmin=None, vmax=None, annotate_fontsize: int = 9):
    m = _arr(matrix, 2, "matrix")
    im = ax.imshow(m, cmap=cmap, aspect="auto", origin="lower", vmin=vmin, vmax=vmax)
    if x_labels is not None:
        ax.set_xticks(range(m.shape[1])); ax.set_xticklabels(x_labels)
    if y_labels is not None:
        ax.set_yticks(range(m.shape[0])); ax.set_yticklabels(y_labels)
    cb = ax.figure.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.outline.set_visible(False)
    if cbar_label:
        cb.set_label(cbar_label)
    if annotate:
        mid = np.nanmean([np.nanmin(m), np.nanmax(m)])
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                ax.text(j, i, fmt.format(m[i, j]), ha="center", va="center", fontsize=annotate_fontsize, color="white" if m[i, j] < mid else "black")
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def make_scatter(ax, x, y, label=None, color=None, size: float = 50, alpha: float = 0.7, marker: str = "o", xerr=None, yerr=None):
    x, y = _arr(x, 1, "x"), _arr(y, 1, "y")
    if len(x) != len(y):
        raise ValueError("x and y must have the same length")
    color = color or PALETTE["blue_main"]
    if xerr is not None or yerr is not None:
        ax.errorbar(x, y, xerr=xerr, yerr=yerr, fmt="none", ecolor=color, elinewidth=1.6, capsize=3, alpha=alpha, zorder=2)
    return ax.scatter(x, y, s=size, color=color, alpha=alpha, label=label, marker=marker, edgecolor="black", linewidth=1.5, zorder=3)


def legend_panel(ax, handles, labels, ncol: int = 1, loc: str = "center", **kwargs) -> None:
    """Dedicated legend panel (common-patterns.md): the axis is switched off and holds only the legend."""
    ax.set_axis_off()
    ax.legend(handles, labels, loc=loc, ncol=ncol, **kwargs)


def tighten_ylim(ax, values, lower=None, upper=None, margin: float = 0.25) -> None:
    """Dynamic y-axis scaling (common-patterns.md): limits from the data range plus a margin."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    span = max(float(v.max() - v.min()), 1e-9)
    lo, hi = v.min() - margin * span, v.max() + margin * span
    ax.set_ylim(lo if lower is None else max(lo, lower), hi if upper is None else min(hi, upper))


# ---- project layer: one fixed encoding per model, used in every figure ----
# (display name, color, hatch for bars, line style for curves, marker). Blue = proposed model and its controls,
# reds = sequence and graph baselines, greens = tabular models, neutral = clinical score.
MODEL_STYLE = {
    "hrtgnn": ("HR-TGNN", PALETTE["blue_main"], None, "-", "o"),
    "hrtgnn_no_lresp": ("HR-TGNN w/o $L_{resp}$", PALETTE["blue_secondary"], "//", "--", "s"),
    "hrtgnn_no_fast": ("HR-TGNN w/o fast path", PALETTE["blue_secondary"], "\\\\", ":", "^"),
    "hrtgnn_no_fast_no_lresp": ("HR-TGNN w/o both", PALETTE["blue_secondary"], "..", "-.", "D"),
    "lstm": ("LSTM", PALETTE["red_strong"], None, "-", "o"),
    "lstm_lresp": ("LSTM + $L_{resp}$", PALETTE["red_strong"], "//", "--", "s"),
    "transformer": ("Transformer", PALETTE["red_2"], None, "-", "^"),
    "transformer_lresp": ("Transformer + $L_{resp}$", PALETTE["red_2"], "//", "--", "D"),
    "grud": ("GRU-D", PALETTE["red_1"], None, ":", "v"),
    "tcn": ("TCN", PALETTE["red_1"], "\\\\", "-.", "P"),
    "mtgnn": ("MTGNN", PALETTE["teal"], None, "-", "o"),
    "raindrop": ("Raindrop", PALETTE["teal"], "//", "--", "s"),
    "stgcn": ("ST-GCN", PALETTE["teal"], "..", ":", "^"),
    "xgb": ("XGBoost", PALETTE["green_3"], None, "-", "o"),
    "rf": ("Random forest", PALETTE["green_3"], "//", "--", "s"),
    "lr": ("Logistic regression", PALETTE["green_2"], None, ":", "^"),
    "mlp": ("MLP", PALETTE["green_1"], None, "-.", "D"),
    "news2": ("NEWS2", PALETTE["neutral"], None, "-", "X"),
}
# Curve figures show at most four models per panel (design-theory.md, section 6): the proposed model against one family.
MODEL_FAMILIES = {
    "Mechanism controls": ["hrtgnn", "hrtgnn_no_lresp", "hrtgnn_no_fast", "hrtgnn_no_fast_no_lresp"],
    "Recurrent and attention baselines": ["hrtgnn", "lstm", "transformer", "grud", "tcn"],
    "Baselines with $L_{resp}$": ["hrtgnn", "lstm_lresp", "transformer_lresp"],
    "Graph baselines": ["hrtgnn", "mtgnn", "raindrop", "stgcn"],
    "Tabular models and score": ["hrtgnn", "xgb", "rf", "lr", "mlp", "news2"],
}


def model_handles(models, kind: str = "line"):
    """Legend handles for the fixed model encoding. kind: line | bar | marker."""
    hs, ls = [], []
    for m in models:
        name, col, hatch, lsty, mk = MODEL_STYLE[m]
        if kind == "bar":
            hs.append(plt.Rectangle((0, 0), 1, 1, facecolor=col, edgecolor="black", linewidth=2, hatch=hatch))
        elif kind == "marker":
            hs.append(plt.Line2D([], [], marker=mk, color=col, markeredgecolor="black", markeredgewidth=1.5, ls="", markersize=12))
        else:
            hs.append(plt.Line2D([], [], color=col, ls=lsty, lw=2.5))
        ls.append(name)
    return hs, ls
