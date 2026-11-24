import numpy as np
import pytest
from sklearn.metrics import f1_score

from hrtgnn.eval import alarms, metrics

NAN = np.nan


def test_threshold_metrics_hand_computed():
    y = np.array([1, 1, 0, 0, 0]); s = np.array([0.9, 0.2, 0.8, 0.1, 0.3])
    m = metrics.threshold_metrics(y, s, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 2)
    assert m["sensitivity"] == 0.5 and m["specificity"] == pytest.approx(2 / 3) and m["ppv"] == 0.5 and m["npv"] == pytest.approx(2 / 3)
    assert m["f1"] == 0.5 and m["accuracy"] == 0.6


def test_threshold_selection():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.1).astype(int); s = rng.normal(size=2000) + 1.5 * y
    s = np.round(s, 1)                                   # ties
    t = metrics.threshold_max_f1(y, s)
    best = max(f1_score(y, s >= u) for u in np.unique(s))
    assert f1_score(y, s >= t) == pytest.approx(best)
    t80 = metrics.threshold_for_sensitivity(y, s, 0.8)
    sens = lambda u: (s[y == 1] >= u).mean()
    assert sens(t80) >= 0.8 and sens(np.unique(s)[np.searchsorted(np.unique(s), t80) + 1]) < 0.8


def test_calibration_metrics():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.01, 0.99, 200000); y = (rng.random(200000) < p).astype(int)
    assert metrics.ece(y, p) < 0.01 and metrics.brier(y, p) == pytest.approx(np.mean(p * (1 - p)), abs=0.003)
    slope, icpt = metrics.calibration_slope_intercept(y, p)
    assert slope == pytest.approx(1, abs=0.03) and icpt == pytest.approx(0, abs=0.03)
    over = metrics.sigmoid(2 * np.log(p / (1 - p)))       # overconfident predictions -> slope 0.5
    assert metrics.calibration_slope_intercept(y, over)[0] == pytest.approx(0.5, abs=0.02)
    assert metrics.ece(np.array([1, 0, 1, 1]), np.array([0.95, 0.95, 0.95, 0.15])) == pytest.approx((abs(2 / 3 - 0.95) * 3 + 0.85) / 4)


def test_stay_level():
    y = np.array([0, 0, 1, -1, 0, 0, -1, -1]); s = np.array([.1, .5, .2, .9, .3, .4, .8, .8])
    ys, ss = metrics.stay_level(y, s, np.array([0, 4, 6, 8]))
    assert ys.tolist() == [1, 0] and ss.tolist() == [0.5, 0.4]      # hours with y = -1 ignored; third stay dropped


def test_alarm_suppression():
    risk = np.array([.9, .9, .9, .1, .9, .9, .9, .9, .9, .9])
    al = alarms.alarm_hours(risk, np.ones(10, bool), np.array([0.5, 0.95]), suppress=3)
    assert np.flatnonzero(al[0]).tolist() == [0, 4, 8] and not al[1].any()
    ok = np.ones(10, bool); ok[:2] = False
    assert np.flatnonzero(alarms.alarm_hours(risk, ok, np.array([0.5]), 3)[0]).tolist() == [2, 6]


def test_true_false_ignored_alarms_and_lead_time():
    T = 40
    risk = np.zeros(T); ok = np.ones(T, bool)
    risk[[2, 20, 30, 36]] = 1.0                  # event at hour 32, horizon 12 -> true zone is hours 20..31
    s = alarms.stay_summary(risk, ok, 32.0, 0.5, horizon=12, suppress=6)
    assert s["n_true"][0] == 2 and s["n_false"][0] == 1            # hour 2 is too early: false; hour 36 is after the event: ignored
    assert s["detected"][0] and s["lead"][0] == 12 and s["monitored_hours"][0] == 32
    assert s["n_false_lookback"][0] == 0 and s["lead_lookback"][0] == 30          # 48 h look-back variant
    s2 = alarms.stay_summary(risk, ok, NAN, 0.5, horizon=12, suppress=6)      # hour 36 is inside the 6 h suppression of hour 30
    assert s2["n_false"][0] == 3 and s2["n_true"][0] == 0 and not s2["has_event"][0] and s2["monitored_hours"][0] == 40
    s3 = alarms.stay_summary(np.zeros(T), ok, 32.0, 0.5, horizon=12)
    assert not s3["detected"][0] and np.isnan(s3["lead"][0]) and s3["has_event"][0]
    s4 = alarms.stay_summary(risk, ok, 32.0, 0.5, horizon=12, suppress=30)        # alarm at 2 suppresses 20 and 30
    assert s4["n_true"][0] == 0 and not s4["detected"][0]
    risk5 = np.zeros(T); risk5[32] = 1
    assert not alarms.stay_summary(risk5, ok, 32.0, 0.5, horizon=12)["detected"][0]   # an alarm at the event hour is not advance warning


def test_cohort_aggregate_and_threshold_choice():
    # three stays of 24 h: event at 20 detected at hour 14 (lead 6); event at 20 missed; no event with two false alarms
    r = np.zeros(72); r[14] = 0.9; r[48 + 3] = 0.9; r[48 + 15] = 0.9; r[30] = 0.3
    y = np.zeros(72, int)
    off = np.array([0, 24, 48, 72]); ev = np.array([20.0, 20.0, NAN])
    tau = np.array([0.95, 0.5, 0.2])
    tab = alarms.cohort_table(r, y, off, ev, tau, horizon=12, suppress=6)
    a = alarms.aggregate(tab)
    assert a["sensitivity"].tolist() == [0, 0.5, 0.5]            # hour 6 of stay 2 (risk 0.3) is before the true zone
    days = (20 + 20 + 24) / 24
    assert a["false_alarms_per_patient_day"] == pytest.approx([0, 2 / days, 3 / days])
    assert a["ppv"][1] == pytest.approx(1 / 3) and a["mean_lead_misses_zero"][1] == 3 and a["mean_lead_detected"][1] == 6
    assert alarms.lead_quantiles(tab, 1)["misses_zero_q25_median_q75"][1] == 3
    assert alarms.pick_threshold(a, tau, "sensitivity", 0.5) == (0.5, True)
    assert alarms.pick_threshold(a, tau, "false_alarms_per_patient_day", 0.8) == (0.5, True)
    assert alarms.pick_threshold(a, tau, "sensitivity", 0.9)[1] is False
    w = np.array([2.0, 0.0, 1.0])                                  # bootstrap multiplicities
    assert alarms.aggregate(tab, w)["sensitivity"][1] == 1.0
