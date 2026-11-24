"""House style for every paper figure, following the scientific-figure-making conventions of
https://github.com/ChenLiu-1996/figures4papers (commit daa2833): semantic palette (blue = proposed method, reds =
baselines and contrasts, greens = improvements/variants, neutral gray = reference), sans-serif, top and right spines off,
frameless legends placed in a dedicated legend panel, black bar edges, shaded uncertainty bands, PNG + PDF at 300 dpi.
No in-figure titles; one figure per dataset.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = {
    "blue_main": "#0F4D92", "blue_secondary": "#3775BA",
    "green_1": "#DDF3DE", "green_2": "#AADCA9", "green_3": "#8BCF8B",
    "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
    "neutral": "#CFCECE", "highlight": "#FFD700", "teal": "#42949E", "violet": "#9A4D8E",
    "gray_dark": "#4D4D4D", "gray_mid": "#767676",
}
DEFAULT_COLORS = [PALETTE[k] for k in ("blue_main", "green_3", "red_strong", "teal", "violet", "neutral")]

# One fixed color, line style and display name per model, used in every figure.
MODEL_STYLE = {
    "hrtgnn": ("HR-TGNN", PALETTE["blue_main"], "-"),
    "hrtgnn_no_lresp": ("HR-TGNN w/o $L_{resp}$", PALETTE["blue_secondary"], "--"),
    "hrtgnn_no_fast": ("HR-TGNN w/o fast path", PALETTE["blue_secondary"], ":"),
    "hrtgnn_no_fast_no_lresp": ("HR-TGNN w/o both", PALETTE["blue_secondary"], "-."),
    "lstm": ("LSTM", PALETTE["red_strong"], "-"), "lstm_lresp": ("LSTM + $L_{resp}$", PALETTE["red_strong"], "--"),
    "transformer": ("Transformer", PALETTE["red_2"], "-"), "transformer_lresp": ("Transformer + $L_{resp}$", PALETTE["red_2"], "--"),
    "grud": ("GRU-D", PALETTE["violet"], "-"), "tcn": ("TCN", PALETTE["violet"], "--"),
    "mtgnn": ("MTGNN", PALETTE["teal"], "-"), "raindrop": ("Raindrop", PALETTE["teal"], "--"), "stgcn": ("ST-GCN", PALETTE["teal"], ":"),
    "xgb": ("XGBoost", PALETTE["green_3"], "-"), "rf": ("Random forest", PALETTE["green_3"], "--"),
    "lr": ("Logistic regression", PALETTE["green_2"], "-"), "mlp": ("MLP", PALETTE["green_2"], "--"),
    "news2": ("NEWS2", PALETTE["gray_mid"], "-"),
}


@dataclass(frozen=True)
class FigureStyle:
    font_size: int = 16
    axes_linewidth: float = 2.0
    use_tex: bool = False
    font_family: tuple[str, ...] = ("Arial", "Helvetica", "DejaVu Sans", "sans-serif")


def apply_publication_style(style: FigureStyle | None = None) -> None:
    s = style or FigureStyle()
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": list(s.font_family), "font.size": s.font_size,
        "axes.linewidth": s.axes_linewidth, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": s.axes_linewidth, "ytick.major.width": s.axes_linewidth, "legend.frameon": False,
        "text.usetex": s.use_tex, "svg.fonttype": "none", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.facecolor": "white", "figure.facecolor": "white", "lines.linewidth": 2.5,
    })


def create_subplots(nrows: int = 1, ncols: int = 1, figsize=None, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize, squeeze=False, **kw)
    return fig, axes.ravel()


def legend_panel(ax, handles, labels, ncol: int = 1, **kw) -> None:
    """Dedicated legend panel: the legend never covers data."""
    ax.set_axis_off()
    ax.legend(handles, labels, loc="center left", ncol=ncol, **kw)


def finalize_figure(fig, out_path, formats=("png", "pdf"), dpi: int = 300, close: bool = True, pad: float = 2.0) -> list[Path]:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=pad)
    saved = []
    for f in formats:
        p = out_path.with_suffix("." + f)
        fig.savefig(p, dpi=dpi)
        saved.append(p)
    if close:
        plt.close(fig)
    return saved
