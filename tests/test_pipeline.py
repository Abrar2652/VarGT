"""End-to-end run of the Phase 5 and 6 computations on synthetic cohorts with a planted early signal."""
import numpy as np
import pytest

from hrtgnn.eval import pipeline as pl
from hrtgnn.stats import bootstrap as bs
from tests.fixtures.synth import make_stays


def cohort(seed, n=400):
    s = make_stays(n=n, seed=seed, min_len=30, max_len=80)
    c = dict(y=s.y, offsets=s.offsets, event_hour=s.event_hour, patient_id=s.patient_id)
    rng = np.random.default_rng(seed)
    good = rng.normal(size=len(s.y)); late = rng.normal(size=len(s.y))
    for i in range(len(s)):
        if np.isfinite(s.event_hour[i]):
            a, e = s.offsets[i], int(s.event_hour[i])
            t = np.arange(s.lengths[i])
            good[a:a + s.lengths[i]] += 4.0 * (t >= e - 10)       # rises 10 h before the event
            late[a:a + s.lengths[i]] += 4.0 * (t >= e - 3)        # rises 3 h before the event
    return c, good, late


def test_phase5_and_phase6_on_synthetic_cohorts():
    val, vg, vl = cohort(1)
    te, tg, tl = cohort(2)
    d = pl.discrimination(te, tg)
    assert d["stay_auroc"] > 0.9 and 0.5 < d["instance_auroc"] <= 1
    _, n = bs.patient_index(te["patient_id"])
    mult = bs.multiplicities(n, 200, seed=0)
    boot = pl.discrimination_bootstrap(te, {"good": tg, "late": tl}, mult)
    lo, hi = bs.percentile_ci(boot["good"]["instance_auroc"])
    assert lo < d["instance_auroc"] < hi and hi - lo < 0.1
    tc = pl.threshold_and_calibration(val, vg, te, tg, is_prob=True)
    assert tc["sens80"]["sensitivity"] == pytest.approx(0.8, abs=0.06)
    assert tc["calibration_platt"]["ece"] <= tc["calibration_raw"]["ece"] + 1e-9
    assert abs(tc["calibration_platt"]["slope"] - 1) < 0.25
    ops_g, ops_l = pl.operating_points(val, vg, horizon=12), pl.operating_points(val, vl, horizon=12)
    key = "false_alarms_per_patient_day=1"
    rg, tab_g = pl.alarm_evaluation(te, tg, ops_g[key]["tau"], 12, mult=mult)
    rl, tab_l = pl.alarm_evaluation(te, tl, ops_l[key]["tau"], 12, mult=mult)
    assert rg["false_alarms_per_patient_day"] == pytest.approx(1.0, abs=0.35)
    assert rg["ci95"]["sensitivity"][0] <= rg["sensitivity"] <= rg["ci95"]["sensitivity"][1]
    assert rg["detected_at_least_k_hours"][0] == pytest.approx(rg["sensitivity"])
    assert all(a >= b for a, b in zip(rg["detected_at_least_k_hours"], rg["detected_at_least_k_hours"][1:]))
    pair = pl.paired_lead(te, tab_g, tab_l, mult)
    assert pair["mean_difference_hours"] > 2 and pair["ci95"][0] > 0 and pair["wilcoxon_p"] < 0.01     # earlier by construction
    same = pl.paired_lead(te, tab_g, tab_g, mult)
    assert same["mean_difference_hours"] == 0 and same["wilcoxon_p"] == 1.0
    ea = pl.event_aligned(te, 1 / (1 + np.exp(-tg)))
    assert ea["event_mean"][2] > ea["matched_non_event_mean"][2] + 0.3 and abs(ea["event_mean"][30] - ea["matched_non_event_mean"][30]) < 0.15
    sens = pl.alarm_evaluation(te, tg, pl.operating_points(val, vg, 12)["sensitivity=0.8"]["tau"], 12)[0]["sensitivity"]
    assert sens == pytest.approx(0.8, abs=0.08)
