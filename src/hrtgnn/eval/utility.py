"""Official PhysioNet/CinC Challenge 2019 utility for Task S.

`normalized_utility_official` calls the vendored official `compute_prediction_utility` for every patient and normalizes
exactly as `evaluate_sepsis_score` does. `utility_curve` is a vectorized re-implementation used only to search a
threshold on the validation set; a unit test checks that both give the same number.
"""
from __future__ import annotations

import numpy as np

from ..vendor.evaluate_sepsis_score import compute_prediction_utility

DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0


def normalized_utility_official(labels: np.ndarray, pred: np.ndarray, offsets: np.ndarray) -> float:
    obs = best = inact = 0.0
    for a, b in zip(offsets[:-1], offsets[1:]):
        lab = labels[a:b].astype(float)
        n = b - a
        bp = np.zeros(n)
        if lab.any():
            t_sepsis = int(np.argmax(lab)) - DT_OPTIMAL
            bp[max(0, t_sepsis + DT_EARLY): min(t_sepsis + DT_LATE + 1, n)] = 1
        kw = dict(dt_early=DT_EARLY, dt_optimal=DT_OPTIMAL, dt_late=DT_LATE, max_u_tp=MAX_U_TP, min_u_fn=MIN_U_FN, u_fp=U_FP, u_tn=U_TN)
        obs += compute_prediction_utility(lab, pred[a:b].astype(float), **kw)
        best += compute_prediction_utility(lab, bp, **kw)
        inact += compute_prediction_utility(lab, np.zeros(n), **kw)
    return float((obs - inact) / (best - inact))


def _unit_utilities(labels: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row: utility of a positive prediction and of a negative prediction, following the official piecewise rule."""
    u_pos = np.full(len(labels), U_FP); u_neg = np.full(len(labels), U_TN)
    m1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY); b1 = -m1 * DT_EARLY
    m2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL); b2 = -m2 * DT_LATE
    m3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL); b3 = -m3 * DT_OPTIMAL
    for a, b in zip(offsets[:-1], offsets[1:]):
        lab = labels[a:b]
        if not lab.any():
            continue
        t_sepsis = int(np.argmax(lab)) - DT_OPTIMAL
        t = np.arange(b - a)
        d = t - t_sepsis
        up = np.where(d <= DT_OPTIMAL, np.maximum(m1 * d + b1, U_FP), m2 * d + b2)
        un = np.where(d <= DT_OPTIMAL, 0.0, m3 * d + b3)
        inside = t <= t_sepsis + DT_LATE
        u_pos[a:b] = np.where(inside, up, 0.0); u_neg[a:b] = np.where(inside, un, 0.0)
    return u_pos, u_neg


def utility_curve(labels: np.ndarray, score: np.ndarray, offsets: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Normalized utility of 'score >= threshold' for each threshold."""
    u_pos, u_neg = _unit_utilities(labels, offsets)
    inact = u_neg.sum()
    best = np.maximum(u_pos, u_neg).sum()
    order = np.argsort(-score, kind="stable")
    gain = np.cumsum((u_pos - u_neg)[order])
    k = np.searchsorted(-score[order], -np.asarray(thresholds), side="right")       # number of rows with score >= threshold
    obs = inact + np.where(k > 0, gain[np.maximum(k, 1) - 1], 0.0)
    return (obs - inact) / (best - inact)
