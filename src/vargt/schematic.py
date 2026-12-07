"""Overview schematic of VarGT and the study design (paper Fig 1), drawn with matplotlib in the house style of
`vargt.figstyle` (scientific-figure-making skill: semantic palette, sans-serif type, no in-figure title).

Every element states something in `docs/model_spec.md`, `docs/data_card.md` or `docs/analysis_plan.md`; the curves are
illustrations (fixed shapes, no data). Coordinates are millimetres on a 190 x 140 mm canvas, so the printed figure is
19 cm wide (the largest width PLOS Digital Health accepts) and 20.5 cm tall, with all text at 8 to 9 pt.
"""
from __future__ import annotations

import glob
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

from .figstyle import PALETTE

W, H = 190.0, 205.0
T, TT = 8, 9      # body and title sizes in pt (PLOS: 8 to 12 pt)
MM = 1 / 25.4
P = PALETTE
INK = "#272727"
BLUE, BLUE2, TEAL, VIOLET, RED = P["blue_main"], P["blue_secondary"], P["teal"], P["violet"], P["red_strong"]
CARD_FILL = {"blue": "#F3F7FC", "violet": "#F8F2F7", "gray": "#F6F6F6", "green": "#F2F9F2"}
CARD_EDGE = {"blue": BLUE, "violet": VIOLET, "gray": P["gray_dark"], "green": "#3F8F3F"}


def _fonts() -> list[str]:
    """PLOS asks for Arial, Times or Symbol in figures; Liberation Sans has Arial's metrics and is used when Arial is absent."""
    for f in glob.glob(os.path.expanduser("~/.local/share/fonts/**/*.ttf"), recursive=True):
        font_manager.fontManager.addfont(f)
    have = {f.name for f in font_manager.fontManager.ttflist}
    return [n for n in ("Arial", "Liberation Sans", "DejaVu Sans") if n in have]


# ----------------------------------------------------------------------------------------------- primitives
def card(ax, x, y, w, h, letter, title, tone="blue"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=2.2", fc=CARD_FILL[tone],
                                ec=CARD_EDGE[tone], lw=0.9, zorder=0))
    ax.add_patch(Circle((x + 5.0, y + h - 5.0), 3.2, fc=CARD_EDGE[tone], ec="none", zorder=3))
    ax.text(x + 5.0, y + h - 5.05, letter, color="white", fontsize=TT, fontweight="bold", ha="center", va="center", zorder=4)
    ax.text(x + 10.0, y + h - 5.0, title, color=INK, fontsize=TT, fontweight="bold", ha="left", va="center", zorder=4)


def text(ax, x, y, s, size=T, color=INK, **kw):
    kw.setdefault("ha", "center"); kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=size, color=color, zorder=kw.pop("zorder", 5), **kw)


def arrow(ax, p, q, color=INK, lw=1.0, style="-|>", rad=0.0, ms=6, ls="-", z=2, shrink=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, color=color, lw=lw, linestyle=ls,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=shrink, shrinkB=shrink, zorder=z))


def pill(ax, x, y, w, h, s, fc, ec=None, color="white", size=T, bold=False):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={h / 2}", fc=fc,
                                ec=ec or fc, lw=0.7, zorder=4))
    text(ax, x, y, s, size=size, color=color, fontweight="bold" if bold else "normal", zorder=6)


def node(ax, x, y, r, label, fc=BLUE, color="white", size=T, ec="white", lw=0.8, z=5):
    ax.add_patch(Circle((x, y), r, fc=fc, ec=ec, lw=lw, zorder=z))
    text(ax, x, y, label, size=size, color=color, fontweight="bold", zorder=z + 1)


# ----------------------------------------------------------------------------------------------- icons
def icon_monitor(ax, x, y, w=15, h=10.5):
    """Bedside monitor: a screen with an ECG trace and a vital-sign readout."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.4", fc="#3A3F47", ec=INK, lw=0.8, zorder=4))
    ax.add_patch(Rectangle((x + 1.1, y + 1.2), w - 2.2, h - 2.4, fc="#11161C", ec="none", zorder=5))
    t = np.linspace(0, 1, 120)
    beat = np.zeros_like(t)
    for c in (0.18, 0.5, 0.82):
        beat += 1.0 * np.exp(-((t - c) / 0.012) ** 2) - 0.35 * np.exp(-((t - c - 0.03) / 0.015) ** 2) + 0.18 * np.exp(-((t - c + 0.09) / 0.03) ** 2)
    ax.plot(x + 1.5 + t * (w - 3.0), y + h * 0.58 + beat * h * 0.22, color="#5BE36B", lw=0.7, zorder=6)
    ax.plot(x + 1.5 + t * (w - 3.0), y + h * 0.27 + 0.6 * np.sin(t * 18) * 0.5, color="#4FC3F7", lw=0.55, zorder=6)
    ax.add_patch(Rectangle((x + w * 0.42, y - 2.2), w * 0.16, 2.2, fc="#3A3F47", ec=INK, lw=0.6, zorder=3))


def icon_hospital(ax, x, y, s=1.0, label=None, tone=TEAL):
    """Hospital building with a cross."""
    w, h = 13 * s, 10 * s
    ax.add_patch(Rectangle((x, y), w, h, fc="white", ec=tone, lw=0.9, zorder=4))
    ax.add_patch(Polygon([(x - 1 * s, y + h), (x + w / 2, y + h + 3.6 * s), (x + w + 1 * s, y + h)], closed=True, fc=tone, ec=tone, zorder=4))
    cx, cy = x + w / 2, y + h * 0.62
    ax.add_patch(Rectangle((cx - 0.7 * s, cy - 2.2 * s), 1.4 * s, 4.4 * s, fc=RED, ec="none", zorder=5))
    ax.add_patch(Rectangle((cx - 2.2 * s, cy - 0.7 * s), 4.4 * s, 1.4 * s, fc=RED, ec="none", zorder=5))
    for wx in (x + 1.6 * s, x + w - 3.6 * s):
        for wy in (y + 1.5 * s, y + 4.6 * s):
            ax.add_patch(Rectangle((wx, wy), 2.0 * s, 2.0 * s, fc="#CFE6EA", ec=tone, lw=0.4, zorder=5))
    ax.add_patch(Rectangle((cx - 1.2 * s, y), 2.4 * s, 2.8 * s, fc=tone, ec="none", zorder=5))
    if label:
        text(ax, x + w / 2, y - 3.0 * s, label, fontweight="bold", color=INK)


def icon_bolt(ax, x, y, s=1.0, color=P["highlight"]):
    pts = np.array([(0.2, 1.0), (-0.45, -0.05), (0.02, -0.05), (-0.25, -1.0), (0.5, 0.2), (0.03, 0.2), (0.3, 1.0)]) * s * 2.6
    ax.add_patch(Polygon(pts + (x, y), closed=True, fc=color, ec=INK, lw=0.5, zorder=7))


def icon_bell(ax, x, y, s=1.0, color=RED):
    t = np.linspace(0, np.pi, 30)
    top = np.c_[np.cos(t) * 1.25, 0.9 + np.sin(t) * 1.1]
    body = np.vstack([[(1.9, -0.9), (1.25, 0.9)], top, [(-1.25, 0.9), (-1.9, -0.9)]]) * s
    ax.add_patch(Polygon(body + (x, y), closed=True, fc=color, ec=INK, lw=0.4, zorder=7))
    ax.add_patch(Circle((x, y - 1.25 * s), 0.45 * s, fc=color, ec=INK, lw=0.4, zorder=7))


def icon_person(ax, x, y, s=1.0, color=P["gray_dark"]):
    ax.add_patch(Circle((x, y + 1.6 * s), 0.9 * s, fc=color, ec="none", zorder=6))
    ax.add_patch(FancyBboxPatch((x - 1.2 * s, y - 1.2 * s), 2.4 * s, 2.0 * s, boxstyle=f"round,pad=0,rounding_size={0.9 * s}", fc=color, ec="none", zorder=6))


def icon_clock(ax, x, y, r=1.8, color=INK):
    ax.add_patch(Circle((x, y), r, fc="white", ec=color, lw=0.7, zorder=7))
    ax.plot([x, x], [y, y + r * 0.7], color=color, lw=0.7, zorder=8)
    ax.plot([x, x + r * 0.5], [y, y], color=color, lw=0.7, zorder=8)


# ----------------------------------------------------------------------------------------------- panels
G = None  # set in draw_overview: gray for secondary text


def panel_record(ax, x0, y0, w, h):
    card(ax, x0, y0, w, h, "A", "Hourly ICU record")
    icon_monitor(ax, x0 + 4, y0 + h - 25, 17, 12)
    text(ax, x0 + 24, y0 + h - 18.5, "34 vital signs and\nlaboratory values,\n3 static covariates", ha="left")
    rows = [("HR", "v"), ("MAP", "v"), ("SpO$_2$", "v"), ("Lactate", "l"), ("WBC", "l")]
    gx0, gx1, top, dy = x0 + 15, x0 + w - 3, y0 + h - 33.5, 6.7
    tnow = gx0 + 0.72 * (gx1 - gx0)
    ybot, ytop = top - (len(rows) - 1) * dy - 3.4, top + 4.2
    ax.add_patch(Rectangle((tnow, ybot), gx1 - tnow, ytop - ybot, fc="white", ec=P["neutral"], lw=0.5, hatch="////", zorder=2))
    text(ax, (tnow + gx1) / 2, (ybot + ytop) / 2, "not used", rotation=90, color=G, zorder=8,
         bbox=dict(fc="white", ec="none", pad=0.6))
    hrs = np.linspace(0, 1, 24)
    rng = np.random.default_rng(3)
    shapes = {"HR": 0.4 + 0.07 * np.sin(hrs * 7) + 0.4 * np.clip((hrs - 0.5) / 0.22, 0, 1),
              "MAP": 0.65 - 0.05 * np.sin(hrs * 5) - 0.4 * np.clip((hrs - 0.5) / 0.2, 0, 1),
              "SpO$_2$": 0.75 + 0.05 * np.cos(hrs * 9) - 0.25 * np.clip((hrs - 0.56) / 0.18, 0, 1)}
    labs = {"Lactate": ([2, 9, 15], [0.2, 0.45, 0.85]), "WBC": ([4, 14], [0.35, 0.75])}
    xs = gx0 + hrs * (gx1 - gx0)
    seen = xs <= tnow + 0.01
    for i, (name, kind) in enumerate(rows):
        yc = top - i * dy
        text(ax, gx0 - 1.5, yc, name, ha="right")
        ax.plot([gx0, gx1], [yc - 2.8, yc - 2.8], color=P["neutral"], lw=0.4, zorder=1)
        if kind == "v":
            ys = yc - 2.8 + shapes[name] * 5.6 + rng.normal(0, 0.12, len(hrs))
            ax.plot(xs[seen], ys[seen], color=BLUE, lw=1.0, zorder=4)
        else:
            obs, vals = labs[name]
            for k, (o, v) in enumerate(zip(obs, vals)):
                xb = xs[obs[k + 1]] if k + 1 < len(obs) else tnow
                ax.plot([xs[o], xb], [yc - 2.8 + v * 5.6] * 2, color=BLUE2, lw=0.8, ls=(0, (1.5, 1.2)), zorder=3)
                ax.add_patch(Circle((xs[o], yc - 2.8 + v * 5.6), 0.85, fc=BLUE, ec="white", lw=0.3, zorder=5))
    ax.plot([tnow, tnow], [ybot, ytop], color=RED, lw=1.1, zorder=6)
    text(ax, tnow, ytop + 2.6, "hour $t$", color=RED, fontweight="bold")
    lx, ly = x0 + 5, y0 + 5
    ax.add_patch(Circle((lx, ly), 0.85, fc=BLUE, ec="white", lw=0.3, zorder=5))
    text(ax, lx + 2, ly, "measured", ha="left")
    ax.plot([lx + 18, lx + 23], [ly] * 2, color=BLUE2, lw=0.8, ls=(0, (1.5, 1.2)))
    text(ax, lx + 24.5, ly, "carried forward", ha="left")


def panel_memory(ax, x0, y0, w, h):
    card(ax, x0, y0, w, h, "B", "Per-variable memory over time")
    chans = [("value", BLUE), ("mask", BLUE2), ("$\\Delta t$", P["neutral"]), ("diff", VIOLET), ("dev", P["red_2"])]
    lx = x0 + 4
    for lab, c in chans:
        ax.add_patch(Rectangle((lx, y0 + h - 14.6), 2.4, 2.4, fc=c, ec="white", lw=0.3, zorder=4))
        text(ax, lx + 3.1, y0 + h - 13.4, lab, ha="left")
        lx += 3.4 + {"value": 8.2, "mask": 7.4, "$\\Delta t$": 4.4, "diff": 5.2, "dev": 5.2}[lab]
    cx0 = x0 + 4
    for k, lab in enumerate(["$t-2$", "$t-1$", "$t$"]):
        text(ax, cx0 + 32 + k * 9.6, y0 + h - 20, lab, color=G)
    for j, name in enumerate(["HR", "MAP", "Lac"]):
        yc = y0 + h - 27 - j * 9.6
        for i, (_, c) in enumerate(chans):
            ax.add_patch(Rectangle((cx0 + i * 2.7, yc - 1.25), 2.3, 2.5, fc=c, ec="white", lw=0.3, zorder=4))
        arrow(ax, (cx0 + 13.6, yc), (cx0 + 16.6, yc), color=G, lw=0.7, ms=5)
        node(ax, cx0 + 21, yc, 4.0, name, fc=BLUE, size=7.5)
        for k in range(3):
            gx = cx0 + 28 + k * 9.6
            ax.add_patch(FancyBboxPatch((gx, yc - 2.2), 8.0, 4.4, boxstyle="round,pad=0,rounding_size=1.0", fc="white", ec=BLUE, lw=0.8, zorder=4))
            text(ax, gx + 4.0, yc, "GRU", color=BLUE, fontweight="bold")
            arrow(ax, (gx - 1.6 if k else cx0 + 25.1, yc), (gx, yc), color=BLUE, lw=0.7, ms=4.5)
    for k in range(3):   # "more variables"; drawn, so no fallback math font is embedded
        ax.add_patch(Circle((cx0 + 21, y0 + h - 27 - 3 * 9.6 + 5.5 - k * 1.6), 0.45, fc=G, ec="none", zorder=5))
    text(ax, x0 + w / 2, y0 + 6, "one node per variable (34 nodes);\nweights shared; forward in time only", color=G)


def _ring(cx, cy, r, n, start=90):
    a = np.deg2rad(start - np.arange(n) * 360 / n)
    return np.c_[cx + r * np.cos(a), cy + r * np.sin(a)]


def panel_graph(ax, x0, y0, w, h):
    card(ax, x0, y0, w, h, "C", "Variables share information")
    labels = ["HR", "MAP", "SpO$_2$", "RR", "Temp", "Lac", "Cr", "WBC"]
    cx, cy = x0 + w / 2, y0 + h - 33
    pos = _ring(cx, cy, 14.5, len(labels))
    edges = [(1, 0, 2.0), (2, 3, 1.2), (5, 1, 1.6), (3, 0, 0.9), (6, 5, 0.8), (7, 4, 1.1), (4, 0, 1.4), (5, 7, 0.6), (2, 1, 0.7), (6, 1, 0.5)]
    for s, t, wgt in edges:
        arrow(ax, tuple(pos[s]), tuple(pos[t]), color=BLUE if t == 0 else P["gray_mid"], lw=0.5 + 0.5 * wgt, ms=5 + wgt,
              rad=0.18, shrink=12.5, z=3)
    for i, (p, lab) in enumerate(zip(pos, labels)):
        node(ax, p[0], p[1], 4.3, lab, fc=BLUE if i == 0 else TEAL, size=7.2 if len(lab) > 3 else 8)
    text(ax, x0 + w / 2, y0 + 9.5, "one learned directed graph for all patients:\nthe $k$ strongest sources of each variable;\n"
         "attention reweights the edges every hour", color=INK)


def panel_fast(ax, x0, y0, w, h):
    card(ax, x0, y0, w, h, "D", "Fast path: only the changes in the current hour", tone="violet")
    xs = np.linspace(0, 1, 40)
    ys = 0.72 - 0.03 * np.sin(xs * 12) - 0.52 * (xs > 0.78)
    bx, by, bw, bh = x0 + 7, y0 + 25, 30, 18
    ax.plot(bx + xs * bw, by + ys * bh, color=VIOLET, lw=1.2, drawstyle="steps-post", zorder=4)
    icon_bolt(ax, bx + bw * 0.88, by + bh * 0.72, s=1.2)
    text(ax, bx + bw / 2, by - 5, "MAP falls\nabruptly at hour $t$", color=G)
    arrow(ax, (bx + bw + 2, by + bh / 2), (bx + bw + 8, by + bh / 2), color=VIOLET, lw=1.0, ms=7)
    px = bx + bw + 16
    for k, (lab, c) in enumerate([("diff", VIOLET), ("dev", P["red_2"]), ("mask", BLUE2)]):
        pill(ax, px, by + bh - 2.5 - k * 6.2, 12, 4.8, lab, c)
    text(ax, px, by - 5, "change\nfeatures", color=G)
    arrow(ax, (px + 8, by + bh / 2), (px + 14, by + bh / 2), color=VIOLET, lw=1.0, ms=7)
    gx, gy = px + 25, by + bh / 2
    pts = _ring(gx, gy, 7.5, 5, start=90)
    for s, t in [(1, 0), (2, 0), (3, 2), (4, 0), (4, 3)]:
        arrow(ax, tuple(pts[s]), tuple(pts[t]), color=VIOLET, lw=0.7, ms=5, rad=0.15, shrink=6.5, z=3)
    for p in pts:
        ax.add_patch(Circle(tuple(p), 2.4, fc=VIOLET, ec="white", lw=0.6, zorder=5))
    text(ax, gx, by - 5, "one graph\nlayer", color=G)
    arrow(ax, (gx + 10.5, gy), (gx + 16.5, gy), color=VIOLET, lw=1.0, ms=7)
    fx = gx + 23
    ax.add_patch(Polygon([(fx - 5, gy + 6.5), (fx + 5, gy + 6.5), (fx + 1.5, gy - 1), (fx + 1.5, gy - 6), (fx - 1.5, gy - 6), (fx - 1.5, gy - 1)],
                         closed=True, fc="white", ec=VIOLET, lw=0.9, zorder=4))
    text(ax, fx, by - 5, "attention\npooling", color=G)
    text(ax, fx + 10, gy, "$f_t$", size=10, color=VIOLET, fontweight="bold")
    text(ax, x0 + w / 2, y0 + 5, "no recurrence: a sudden change reaches the output in one step", color=G)


def panel_readout(ax, x0, y0, w, h):
    card(ax, x0, y0, w, h, "E", "Gated hourly risk and alarms")
    gx, gy = x0 + 22, y0 + h - 18
    text(ax, x0 + 5, gy + 5.5, "$r_t$", size=10, color=BLUE, fontweight="bold")
    text(ax, x0 + 5, gy - 5.5, "$f_t$", size=10, color=VIOLET, fontweight="bold")
    arrow(ax, (x0 + 8, gy + 5), (gx - 4.6, gy + 1.2), color=BLUE, lw=0.9, ms=6)
    arrow(ax, (x0 + 8, gy - 5), (gx - 4.6, gy - 1.2), color=VIOLET, lw=0.9, ms=6)
    node(ax, gx, gy, 4.8, "gate", fc="white", color=INK, ec=INK, lw=0.9)
    arrow(ax, (gx + 5, gy), (gx + 10, gy), color=INK, lw=0.9, ms=6)
    pill(ax, gx + 16.5, gy, 12, 5.2, "MLP", BLUE, bold=True)
    text(ax, gx + 16.5, gy + 5.6, "+ static, time", color=G)
    arrow(ax, (gx + 23, gy), (gx + 28, gy), color=INK, lw=0.9, ms=6)
    text(ax, gx + 32.5, gy, "risk", fontweight="bold", color=BLUE)
    ax0, ay0, aw, ah = x0 + 8, y0 + 11, w - 12, 20
    ax.plot([ax0, ax0 + aw], [ay0, ay0], color=INK, lw=0.7); ax.plot([ax0, ax0], [ay0, ay0 + ah], color=INK, lw=0.7)
    text(ax, ax0 - 2.6, ay0 + ah / 2, "risk", rotation=90)
    text(ax, ax0 + aw, ay0 - 6.6, "hours", ha="right", color=G)
    t = np.linspace(0, 1, 200)
    r = 0.12 + 0.05 * np.sin(t * 17) + 0.62 / (1 + np.exp(-(t - 0.64) / 0.05))
    onset, six_h, thr = 0.84, 0.22, 0.45
    ax.add_patch(Rectangle((ax0 + (onset - six_h) * aw, ay0), (1 - onset + six_h) * aw, ah, fc=P["red_1"], ec="none", alpha=0.65, zorder=1))
    ax.plot(ax0 + t * aw, ay0 + r * ah, color=BLUE, lw=1.2, zorder=4)
    ax.plot([ax0, ax0 + aw], [ay0 + thr * ah] * 2, color=INK, lw=0.7, ls=(0, (2, 1.5)), zorder=3)
    text(ax, ax0 + 1, ay0 + thr * ah + 2.4, "threshold", ha="left")
    ta = t[np.argmax(r >= thr)]
    icon_bell(ax, ax0 + ta * aw, ay0 + ah + 3.0, s=1.0)
    ax.plot([ax0 + ta * aw] * 2, [ay0, ay0 + ah], color=RED, lw=0.7, ls=(0, (1, 1)), zorder=3)
    ax.plot([ax0 + onset * aw] * 2, [ay0, ay0 + ah + 1], color=INK, lw=0.9, zorder=3)
    text(ax, ax0 + onset * aw + 1, ay0 + ah + 3.0, "onset", ha="left")
    arrow(ax, (ax0 + ta * aw, ay0 - 2.8), (ax0 + onset * aw, ay0 - 2.8), color=RED, lw=0.9, style="<|-|>", ms=5)
    text(ax, ax0 + ta * aw - 1.5, ay0 - 2.8, "lead time", color=RED, fontweight="bold", ha="right")


def panel_training(ax, x0, y0, w, h):
    card(ax, x0, y0, w, h, "F", "Training: risk should not fall when a value worsens", tone="green")
    t = np.linspace(0, 1, 60)
    base = 0.62 + 0.05 * np.sin(t * 10)
    push = np.where(t >= 0.45, base - 0.34, base)
    bx, by, bw, bh = x0 + 7, y0 + 17, 34, 20
    for ox in (bx, bx + bw + 10):
        ax.plot([ox, ox + bw], [by, by], color=INK, lw=0.6); ax.plot([ox, ox], [by, by + bh], color=INK, lw=0.6)
        text(ax, ox + bw, by - 2.6, "hours", ha="right")
    ax.plot(bx + t * bw, by + base * bh, color=BLUE, lw=1.1, zorder=4)
    ax.plot(bx + t * bw, by + push * bh, color=RED, lw=1.1, ls=(0, (2.2, 1.2)), zorder=4)
    arrow(ax, (bx + 0.62 * bw, by + 0.6 * bh), (bx + 0.62 * bw, by + 0.32 * bh), color=RED, lw=0.8, ms=5)
    text(ax, bx + bw / 2, by + bh + 5, "MAP and a copy pushed 0.5\nto 2 SD in the adverse direction")
    rx = bx + bw + 10
    r0 = 0.30 + 0.25 * np.clip((t - 0.3) / 0.6, 0, 1)
    r1 = r0 + np.where(t >= 0.45, -0.10 * np.sin((t - 0.45) * 6) + 0.16 * (t - 0.45), 0)
    ax.fill_between(rx + t * bw, by + r1 * bh, by + r0 * bh, where=r1 < r0, color=P["highlight"], alpha=0.75, lw=0, zorder=3)
    ax.plot(rx + t * bw, by + r0 * bh, color=BLUE, lw=1.1, zorder=4)
    ax.plot(rx + t * bw, by + r1 * bh, color=RED, lw=1.1, ls=(0, (2.2, 1.2)), zorder=4)
    text(ax, rx + bw / 2, by + bh + 5, "predicted risk: a drop for\nthe worse copy is penalized")
    text(ax, x0 + w / 2, y0 + 7.4, "loss = cross-entropy + $\\lambda\\,L_{resp}$ + $\\mu\\,$(graph prior)")
    text(ax, x0 + w / 2, y0 + 3.4, "$L_{resp}$ = mean ReLU(logit$_{real}$ $-$ logit$_{copy}$)")


def panel_evaluation(ax, x0, y0, w, h):
    card(ax, x0, y0, w, h, "G", "Evaluation across two hospitals", tone="gray")
    icon_hospital(ax, x0 + 6, y0 + 24, s=1.0, label="Hospital A")
    icon_hospital(ax, x0 + 42, y0 + 24, s=1.0, label="Hospital B")
    arrow(ax, (x0 + 15, y0 + 39), (x0 + 46, y0 + 39), color=INK, lw=1.1, rad=-0.3, ms=8)
    text(ax, x0 + 30.5, y0 + 46.5, "applied unchanged", fontweight="bold")
    arrow(ax, (x0 + 41, y0 + 30), (x0 + 20.5, y0 + 30), color=P["gray_mid"], lw=0.9, ms=6, ls=(0, (3, 2)))
    text(ax, x0 + 30.7, y0 + 32.6, "mirror", color=P["gray_mid"])
    sx, sy, sw = x0 + 4, y0 + 10.5, 52
    for f0, f1, c in [(0, 0.64, BLUE), (0.64, 0.80, BLUE2), (0.80, 1.0, P["gray_dark"])]:
        ax.add_patch(Rectangle((sx + f0 * sw, sy), (f1 - f0) * sw, 3.4, fc=c, ec="white", lw=0.5, zorder=4))
    text(ax, sx + 0.32 * sw, sy + 1.7, "train", color="white", fontweight="bold")
    text(ax, sx + sw / 2, sy - 3.4, "patient split: train / val / test", color=G)
    qx = x0 + 62
    text(ax, qx - 1.5, y0 + 46.5, "at matched sensitivity\nor alarm burden:", ha="left", fontweight="bold")
    icon_clock(ax, qx + 1, y0 + 35.5, r=2.0)
    text(ax, qx + 4.5, y0 + 35.5, "lead time", ha="left")
    icon_bell(ax, qx + 1, y0 + 26.5, s=1.0)
    text(ax, qx + 4.5, y0 + 26.5, "false alarms\nper patient-day", ha="left")
    icon_person(ax, qx + 1, y0 + 16.5, s=1.05)
    text(ax, qx + 4.5, y0 + 16.8, "share of sepsis\nstays detected", ha="left")


def draw_overview(out_stem) -> list:
    fam = _fonts()
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": fam, "mathtext.fontset": "custom",
                         "mathtext.rm": fam[0], "mathtext.it": f"{fam[0]}:italic", "mathtext.bf": f"{fam[0]}:bold", "mathtext.sf": fam[0], "mathtext.cal": fam[0],
                         "pdf.fonttype": 42, "svg.fonttype": "none"})
    fig = plt.figure(figsize=(W * MM, H * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.set_aspect("equal"); ax.axis("off")
    global G
    G = P["gray_dark"]
    r1y, r1h, r2y, r2h, r3h = 131.5, 72.0, 66.5, 61.5, 61.5
    panel_record(ax, 1.5, r1y, 60, r1h)
    panel_memory(ax, 65, r1y, 61, r1h)
    panel_graph(ax, 129.5, r1y, 59, r1h)
    panel_fast(ax, 1.5, r2y, 124.5, r2h)
    panel_readout(ax, 129.5, r2y, 59, r2h)
    panel_training(ax, 1.5, 1.5, 92.5, r3h)
    panel_evaluation(ax, 97.5, 1.5, 91, r3h)
    ym = r1y + r1h - 27
    arrow(ax, (61.5, ym), (65, ym), color=BLUE, lw=1.4, ms=9)
    arrow(ax, (126, ym), (129.5, ym), color=BLUE, lw=1.4, ms=9)
    arrow(ax, (31.5, r1y), (31.5, r2y + r2h), color=VIOLET, lw=1.4, ms=9)
    arrow(ax, (159, r1y), (159, r2y + r2h), color=BLUE, lw=1.4, ms=9)
    arrow(ax, (126, r2y + r2h / 2 + 3), (129.5, r2y + r2h / 2 + 3), color=VIOLET, lw=1.4, ms=9)
    saved = []
    from pathlib import Path
    out = Path(out_stem)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ext, kw in (("pdf", {}), ("png", {"dpi": 300})):
        f = out.with_suffix("." + ext)
        fig.savefig(f, facecolor="white", **kw)
        saved.append(f)
    # PLOS figure file: TIFF, RGB without alpha, LZW, 600 dpi (journal range 300 to 600 dpi), 19 cm wide
    import io
    from PIL import Image
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=600, facecolor="white")
    plt.close(fig)
    buf.seek(0)
    f = out.with_suffix(".tif")
    Image.open(buf).convert("RGB").save(f, compression="tiff_lzw", dpi=(600, 600))
    saved.append(f)
    return saved
