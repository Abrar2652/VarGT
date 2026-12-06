"""Phase 5 and 6 computations for one evaluation cohort, from saved predictions only (no model is run here).

A cohort is a dict: y [n_rows] (-1 = not a prediction hour), offsets [n+1], event_hour [n], patient_id [n].
A model's predictions are scores per row (logits, or a raw clinical score when is_prob is False).
Thresholds and recalibration are always fitted on the validation cohort and applied to the evaluation cohort.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression

from ..stats import bootstrap as bs
from . import alarms, metrics
from .basic import auroc_auprc

SENS_TARGETS = (0.70, 0.80, 0.90)
FA_TARGETS = (0.5, 1.0, 2.0)
PRIMARY = ("sensitivity", 0.80), ("false_alarms_per_patient_day", 1.0)
SUPPRESS = 6
SUPPRESS_SENSITIVITY = (1, 12)
MAX_K = 48


def rows_to_patient(cohort: dict) -> tuple[np.ndarray, int]:
    stay_pat, n = bs.patient_index(cohort["patient_id"])
    return np.repeat(stay_pat, np.diff(cohort["offsets"])), n


def platt_fit(y: np.ndarray, score: np.ndarray) -> tuple[float, float]:
    lr = LogisticRegression(C=1e12, max_iter=1000).fit(score[:, None], y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def discrimination(cohort: dict, score: np.ndarray) -> dict:
    keep = cohort["y"] >= 0
    inst = auroc_auprc(cohort["y"][keep], score[keep])
    ys, ss = metrics.stay_level(cohort["y"], score, cohort["offsets"])
    stay = auroc_auprc(ys, ss)
    return {**{f"instance_{k}": v for k, v in inst.items()}, **{f"stay_{k}": v for k, v in stay.items()}}


def discrimination_bootstrap(cohort: dict, scores: dict[str, np.ndarray], mult: np.ndarray, device: str = "cpu") -> dict[str, dict[str, np.ndarray]]:
    """Bootstrap samples [R] of instance- and stay-level AUROC/AUPRC for every model, on shared patient multiplicities."""
    keep = cohort["y"] >= 0
    row_pat, _ = rows_to_patient(cohort)
    stay_pat, _ = bs.patient_index(cohort["patient_id"])
    out = {}
    for name, s in scores.items():
        a, p = bs.WeightedRanker(cohort["y"][keep], s[keep], row_pat[keep], device)(mult)
        has = np.array([(cohort["y"][i:j] >= 0).any() for i, j in zip(cohort["offsets"][:-1], cohort["offsets"][1:])])
        ys, ss = metrics.stay_level(cohort["y"], s, cohort["offsets"])
        sa, sp = bs.WeightedRanker(ys, ss, stay_pat[has], device)(mult)
        out[name] = dict(instance_auroc=a, instance_auprc=p, stay_auroc=sa, stay_auprc=sp)
    return out


def threshold_and_calibration(val: dict, val_score: np.ndarray, cohort: dict, score: np.ndarray, is_prob: bool) -> dict:
    kv, kc = val["y"] >= 0, cohort["y"] >= 0
    yv, sv, yc, sc = val["y"][kv], val_score[kv], cohort["y"][kc], score[kc]
    out = {"max_f1": metrics.threshold_metrics(yc, sc, metrics.threshold_max_f1(yv, sv)),
           "sens80": metrics.threshold_metrics(yc, sc, metrics.threshold_for_sensitivity(yv, sv, 0.80))}
    if is_prob:
        for tag, (a, b) in (("raw", (1.0, 0.0)), ("platt", platt_fit(yv, sv))):
            p = metrics.sigmoid(a * sc + b)
            slope, icpt = metrics.calibration_slope_intercept(yc, p)
            out[f"calibration_{tag}"] = dict(brier=metrics.brier(yc, p), ece=metrics.ece(yc, p), slope=slope, intercept=icpt,
                                             reliability=metrics.reliability(yc, p), reliability_quantile=metrics.reliability_quantile(yc, p))
    return out


def operating_points(val: dict, val_score: np.ndarray, horizon: int, suppress: int = SUPPRESS) -> dict[str, dict]:
    """Thresholds on the validation cohort for every matched operating point."""
    kv = val["y"] >= 0
    tau = alarms.candidate_thresholds(val_score[kv])
    agg = alarms.aggregate(alarms.cohort_table(val_score, val["y"], val["offsets"], val["event_hour"], tau, horizon, suppress))
    ops = {}
    for metric, targets in (("sensitivity", SENS_TARGETS), ("false_alarms_per_patient_day", FA_TARGETS)):
        for t in targets:
            thr, reached = alarms.pick_threshold(agg, tau, metric, t)
            ops[f"{metric}={t:g}"] = dict(metric=metric, target=t, tau=thr, reached_on_validation=reached)
    return ops


def alarm_evaluation(cohort: dict, score: np.ndarray, tau: float, horizon: int, suppress: int = SUPPRESS,
                     mult: np.ndarray | None = None) -> tuple[dict, dict]:
    """Achieved alarm metrics at one threshold, with bootstrap intervals when `mult` is given. Also returns the per-stay table."""
    tab = alarms.cohort_table(score, cohort["y"], cohort["offsets"], cohort["event_hour"], np.array([tau]), horizon, suppress)
    a = alarms.aggregate(tab)
    res = {k: float(v[0]) for k, v in a.items()}
    res.update(alarms.lead_quantiles(tab, 0))
    ev = tab["has_event"][:, 0]
    lead0 = np.nan_to_num(tab["lead"][ev, 0])
    res["detected_at_least_k_hours"] = [float((lead0 >= k).mean()) if k > 0 else float(tab["detected"][ev, 0].mean()) for k in range(MAX_K + 1)]
    res["sensitivity_lookback48"] = float(tab["detected_lookback"][ev, 0].mean())
    res["mean_lead_lookback48_misses_zero"] = float(np.nan_to_num(tab["lead_lookback"][ev, 0]).mean())
    days = tab["monitored_hours"][:, 0].sum() / 24
    res["false_alarms_per_patient_day_lookback48"] = float(tab["n_false_lookback"][:, 0].sum() / days)
    if mult is not None:
        stay_pat, _ = bs.patient_index(cohort["patient_id"])
        samples = {k: [] for k in ("sensitivity", "ppv", "false_alarms_per_patient_day", "mean_lead_misses_zero", "mean_lead_detected")}
        for w in mult:
            ag = alarms.aggregate(tab, w[stay_pat])
            for k in samples:
                samples[k].append(ag[k][0])
        res["ci95"] = {k: bs.percentile_ci(np.array(v)) for k, v in samples.items()}
    return res, tab


def paired_lead(cohort: dict, tab_a: dict, tab_b: dict, mult: np.ndarray) -> dict:
    """Lead time of model A minus model B on the same event stays (misses count as zero)."""
    ev = tab_a["has_event"][:, 0]
    la, lb = np.nan_to_num(tab_a["lead"][:, 0]), np.nan_to_num(tab_b["lead"][:, 0])
    d = (la - lb) * ev
    stay_pat, _ = bs.patient_index(cohort["patient_id"])
    samples = np.array([(d * w[stay_pat]).sum() / max((ev * w[stay_pat]).sum(), 1) for w in mult])
    dd = (la - lb)[ev]
    try:
        p_w = float(wilcoxon(dd, zero_method="wilcox").pvalue) if np.any(dd != 0) else 1.0
    except ValueError:
        p_w = float("nan")
    return dict(mean_difference_hours=float(dd.mean()), median_difference_hours=float(np.median(dd)), ci95=bs.percentile_ci(samples),
                bootstrap_p=bs.paired_p_value(samples), wilcoxon_p=p_w, n_events=int(ev.sum()),
                n_a_earlier=int((dd > 0).sum()), n_b_earlier=int((dd < 0).sum()), n_tied=int((dd == 0).sum()))


def event_aligned(cohort: dict, risk: np.ndarray, max_back: int = 48) -> dict:
    """Mean risk at h hours before the event (event stays), and of non-event stays at the same ICU hour (time-matched)."""
    off, ev, y = cohort["offsets"], cohort["event_hour"], cohort["y"]
    Tmax = int(np.diff(off).max())
    s, n = np.zeros(Tmax), np.zeros(Tmax)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if not np.isfinite(ev[i]):
            k = y[a:b] >= 0
            s[:b - a][k] += risk[a:b][k]; n[:b - a][k] += 1
    ctrl = np.divide(s, n, out=np.full(Tmax, np.nan), where=n > 0)
    es, ec, en, e2 = np.zeros(max_back + 1), np.zeros(max_back + 1), np.zeros(max_back + 1), np.zeros(max_back + 1)
    for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
        if np.isfinite(ev[i]):
            e = int(ev[i])
            for h in range(max_back + 1):
                t = e - h
                if 0 <= t < b - a and y[a + t] >= 0 and t < Tmax and np.isfinite(ctrl[t]):
                    es[h] += risk[a + t]; e2[h] += risk[a + t] ** 2; ec[h] += ctrl[t]; en[h] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = es / en
        se = np.sqrt(np.maximum(e2 / en - mean ** 2, 0) / en)
        return dict(hours_before_event=list(range(max_back + 1)), event_mean=mean.tolist(), event_se=se.tolist(),
                    matched_non_event_mean=(ec / en).tolist(), n_event_stays=en.tolist())
