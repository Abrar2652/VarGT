"""Discrimination, threshold and calibration metrics (PLAN Phase 5). Inputs are numpy arrays; y in {0, 1}."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

ECE_BINS = 10


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def confusion(y: np.ndarray, pred: np.ndarray) -> dict[str, int]:
    y = y.astype(bool); pred = pred.astype(bool)
    return dict(tp=int((y & pred).sum()), fp=int((~y & pred).sum()), fn=int((y & ~pred).sum()), tn=int((~y & ~pred).sum()))


def threshold_metrics(y: np.ndarray, score: np.ndarray, thr: float) -> dict[str, float]:
    c = confusion(y, score >= thr)
    tp, fp, fn, tn = c["tp"], c["fp"], c["fn"], c["tn"]
    div = lambda a, b: float(a / b) if b > 0 else float("nan")
    return dict(threshold=float(thr), sensitivity=div(tp, tp + fn), specificity=div(tn, tn + fp), ppv=div(tp, tp + fp),
                npv=div(tn, tn + fn), f1=div(2 * tp, 2 * tp + fp + fn), accuracy=div(tp + tn, tp + fp + fn + tn), **c)


def _curve(y: np.ndarray, score: np.ndarray):
    """Distinct thresholds in decreasing order with cumulative tp and fp for 'score >= threshold'."""
    order = np.argsort(-score, kind="stable")
    s, yy = score[order], y[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(np.diff(s)), len(s) - 1]
    tp = np.cumsum(yy)[ends]
    return s[ends], tp, (ends + 1) - tp


def threshold_max_f1(y: np.ndarray, score: np.ndarray) -> float:
    thr, tp, fp = _curve(y, score)
    f1 = 2 * tp / (tp + fp + y.sum())
    return float(thr[int(np.argmax(f1))])


def threshold_for_sensitivity(y: np.ndarray, score: np.ndarray, target: float) -> float:
    """Largest threshold whose sensitivity is at least `target`."""
    thr, tp, _ = _curve(y, score)
    return float(thr[int(np.argmax(tp / y.sum() >= target))])


def brier(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y: np.ndarray, p: np.ndarray, bins: int = ECE_BINS) -> float:
    """Expected calibration error: equal-width bins on [0, 1], weighted by bin size."""
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    conf = np.bincount(b, weights=p, minlength=bins)
    acc = np.bincount(b, weights=y.astype(float), minlength=bins)
    nz = n > 0
    return float(np.sum(np.abs(acc[nz] - conf[nz])) / len(y))


def reliability(y: np.ndarray, p: np.ndarray, bins: int = ECE_BINS) -> dict[str, list]:
    b = np.minimum((p * bins).astype(int), bins - 1)
    n = np.bincount(b, minlength=bins)
    with np.errstate(invalid="ignore", divide="ignore"):
        return dict(n=n.tolist(), mean_predicted=(np.bincount(b, weights=p, minlength=bins) / n).tolist(),
                    observed=(np.bincount(b, weights=y.astype(float), minlength=bins) / n).tolist())


def reliability_quantile(y: np.ndarray, p: np.ndarray, bins: int = 10) -> dict[str, list]:
    """Reliability points on equal-count bins of the predicted risk (for plotting; ECE keeps equal-width bins)."""
    order = np.argsort(p, kind="stable")
    parts = np.array_split(order, bins)
    return dict(n=[len(i) for i in parts], mean_predicted=[float(p[i].mean()) for i in parts],
                observed=[float(y[i].mean()) for i in parts])


def calibration_slope_intercept(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """Logistic regression of the outcome on logit(p): returns (slope, intercept). Perfect calibration is (1, 0)."""
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    lr = LogisticRegression(C=1e12, solver="lbfgs", max_iter=1000).fit(np.log(pc / (1 - pc))[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def stay_level(y: np.ndarray, score: np.ndarray, offsets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Maximum score over the prediction hours of each stay, and whether the stay has any positive hour.
    Hours with y < 0 are not prediction hours. Stays without a prediction hour are dropped."""
    ys, ss = [], []
    for a, b in zip(offsets[:-1], offsets[1:]):
        k = y[a:b] >= 0
        if k.any():
            ys.append(int((y[a:b][k] == 1).any())); ss.append(score[a:b][k].max())
    return np.array(ys), np.array(ss)
