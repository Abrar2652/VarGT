"""Pre-specified alarm policy and lead time (PLAN Phase 6, docs/analysis_plan.md section 3).

Alarm at hour t when risk >= tau; an alarm suppresses further alarms for `suppress` hours. With event hour e and horizon h:
  true alarm    e - h <= t < e      (the event follows within the horizon)
  ignored       t >= e              (alarms at or after the event)
  false alarm   every other alarm, including alarms earlier than e - h in an event stay
Monitored time of a stay = its prediction hours before the event (all prediction hours without an event).
Lead time = e - (hour of the first true alarm); an event with no true alarm is a miss.
The secondary "48 h look-back" variant counts an alarm in [e - 48, e - h) as an early detection instead of a false alarm.
"""
from __future__ import annotations

import numpy as np


def alarm_hours(risk: np.ndarray, pred_ok: np.ndarray, tau: np.ndarray, suppress: int) -> np.ndarray:
    """risk [T], pred_ok [T] bool, tau [K] -> alarms [K, T] bool after suppression."""
    K, T = len(tau), len(risk)
    out = np.zeros((K, T), bool)
    last = np.full(K, -10 ** 9)
    over = (risk[None, :] >= tau[:, None]) & pred_ok[None, :]
    for t in range(T):
        fire = over[:, t] & (t - last > suppress)
        out[fire, t] = True
        last[fire] = t
    return out


def stay_summary(risk, pred_ok, event_hour, tau, horizon: int, suppress: int = 6, lookback: int = 48) -> dict[str, np.ndarray]:
    """Per-threshold summary of one stay. Arrays have shape [K]. `first_hour` offsets the row index if needed (not used)."""
    tau = np.atleast_1d(np.asarray(tau, dtype=np.float64))
    T = len(risk)
    al = alarm_hours(risk, pred_ok, tau, suppress)
    t = np.arange(T)
    has_event = np.isfinite(event_hour)
    if has_event:
        e = float(event_hour)
        true_zone = (t >= e - horizon) & (t < e)
        early_zone = (t >= e - lookback) & (t < e - horizon)
        before = t < e
        monitored = float((pred_ok & before).sum())
    else:
        true_zone = early_zone = np.zeros(T, bool)
        before = np.ones(T, bool)
        monitored = float(pred_ok.sum())
    true = al & true_zone
    false = al & before & ~true_zone
    detected = true.any(1)
    first = np.where(detected, true.argmax(1), 0)
    lead = np.where(detected, (event_hour - first) if has_event else 0.0, np.nan)
    early = al & early_zone
    any48 = (true | early).any(1)
    first48 = np.where(any48, (true | early).argmax(1), 0)
    return dict(n_true=true.sum(1), n_false=false.sum(1), n_false_lookback=(false & ~early_zone).sum(1), detected=detected,
                lead=lead, detected_lookback=any48, lead_lookback=np.where(any48, (event_hour - first48) if has_event else 0.0, np.nan),
                monitored_hours=np.full(len(tau), monitored), has_event=np.full(len(tau), bool(has_event) and monitored > 0))


def cohort_table(risk: np.ndarray, y: np.ndarray, offsets: np.ndarray, event_hour: np.ndarray, tau, horizon: int,
                 suppress: int = 6) -> dict[str, np.ndarray]:
    """Per-stay arrays [n_stays, K] for a cohort stored as concatenated rows. Bootstrap resamples the rows of these arrays."""
    keys = None
    rows = []
    for i, (a, b) in enumerate(zip(offsets[:-1], offsets[1:])):
        s = stay_summary(risk[a:b], y[a:b] >= 0, event_hour[i], tau, horizon, suppress)
        keys = keys or list(s)
        rows.append([s[k] for k in keys])
    return {k: np.stack([r[j] for r in rows]) for j, k in enumerate(keys)}


def aggregate(tab: dict[str, np.ndarray], w: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Cohort metrics per threshold from per-stay arrays; w = optional per-stay weights (bootstrap multiplicities)."""
    n = len(tab["detected"])
    w = np.ones(n) if w is None else np.asarray(w, dtype=float)
    W = w[:, None]
    ev = tab["has_event"] * W
    n_ev = ev.sum(0)
    det = (tab["detected"] * ev).sum(0)
    n_true = (tab["n_true"] * W).sum(0); n_false = (tab["n_false"] * W).sum(0)
    days = (tab["monitored_hours"] * W).sum(0) / 24.0
    with np.errstate(invalid="ignore", divide="ignore"):
        lead0 = (np.nan_to_num(tab["lead"]) * tab["detected"] * ev).sum(0) / n_ev
        return dict(sensitivity=det / n_ev, miss_rate=1 - det / n_ev, ppv=n_true / (n_true + n_false),
                    false_alarms_per_patient_day=n_false / days, mean_lead_misses_zero=lead0,
                    mean_lead_detected=(np.nan_to_num(tab["lead"]) * tab["detected"] * ev).sum(0) / det,
                    n_events=n_ev, patient_days=days)


def lead_quantiles(tab: dict[str, np.ndarray], k: int = 0) -> dict[str, float]:
    ev = tab["has_event"][:, k]
    lead = tab["lead"][ev, k]
    det = lead[np.isfinite(lead)]
    zero = np.nan_to_num(lead)
    q = lambda a: [float(x) for x in np.percentile(a, [25, 50, 75])] if len(a) else [float("nan")] * 3
    return dict(detected_q25_median_q75=q(det), misses_zero_q25_median_q75=q(zero))


def candidate_thresholds(risk: np.ndarray, n: int = 400) -> np.ndarray:
    """Decreasing grid of thresholds from the quantiles of the validation risks (denser at the top)."""
    q = np.unique(np.concatenate([np.linspace(0, 0.9, n // 4), 1 - np.logspace(-1, -5, 3 * n // 4)]))
    return np.unique(np.quantile(risk, q))[::-1]


def pick_threshold(agg: dict[str, np.ndarray], tau: np.ndarray, metric: str, target: float) -> tuple[float, bool]:
    """tau decreasing. 'sensitivity': largest tau with sensitivity >= target. 'false_alarms_per_patient_day': smallest tau
    with burden <= target. Returns (tau, reached); when the target cannot be reached the nearest achievable point is used."""
    v = agg[metric]
    ok = v >= target if metric == "sensitivity" else v <= target
    if not ok.any():
        return float(tau[int(np.nanargmin(np.abs(v - target)))]), False
    idx = int(np.argmax(ok)) if metric == "sensitivity" else int(np.flatnonzero(ok)[-1])
    return float(tau[idx]), True
