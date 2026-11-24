import numpy as np

from hrtgnn.paths import REPO
from hrtgnn.responsiveness import stress
from hrtgnn.train.data import apply_condition, LAB_VARS
from tests.fixtures.synth import make_stays

NAMES = ["HR", "O2Sat", "SBP", "MAP", "Lactate", "Resp"]


def setup():
    s = make_stays(n=40, V=6, seed=9, min_len=30, max_len=70)
    s.var_names[:] = NAMES
    s.X = np.where(np.isfinite(s.X), 80 + 5 * s.X, np.nan).astype(np.float32)
    s.X[:, 1] = np.where(np.isfinite(s.X[:, 1]), 98.0, np.nan)          # base stays have a normal SpO2
    zones = stress.load_zones(REPO / "configs" / "critical_zones.yaml", NAMES, np.array([True] * 5 + [False]))
    base = stress.choose_base(s, 6, seed=0)
    return s, zones, base


def test_cases_edit_only_what_they_claim():
    s, zones, base = setup()
    assert "Resp" not in zones["variables"] and all("Resp" not in p for p in zones["pairs"]) and "Temp" not in zones["variables"]
    assert np.isnan(s.event_hour[base]).all()
    cases, meta = stress.build(s, base, zones)
    assert len(cases) == len(meta) and cases.lengths.max() <= stress.MAX_HOURS
    j = NAMES.index("O2Sat")
    for i, m in enumerate(meta):
        x = cases.X[cases.rows(i)]
        x0 = s.X[s.rows(m["base"])][:stress.MAX_HOURS]
        if m["kind"] == "single" and m["var"] == "O2Sat":
            assert np.all(x[:, j] == np.float32(m["value"]))
            others = [k for k in range(6) if k != j]
            assert np.array_equal(x[:, others], x0[:, others], equal_nan=True)
        if m["kind"] == "trend" and m["var"] == "O2Sat":
            L = m["hours"]
            assert np.array_equal(x[:-L], x0[:-L], equal_nan=True)                      # nothing changes before the trend
            assert x[-1, j] == 91
            if m["shape"] == "step":
                assert np.all(x[-L:, j] == 91)
            else:
                assert np.all(np.diff(x[-L:, j]) <= 1e-4)                               # SpO2 falls towards the critical value
        if m["kind"] == "trend" and m["var"] == "shock":
            assert x[-1, NAMES.index("SBP")] == 90 and x[-1, NAMES.index("HR")] == 131 and x[-1, NAMES.index("Lactate")] == 4
    kinds = {m["kind"] for m in meta}
    assert kinds == {"base", "single", "normal", "critical", "trend", "pair"}


def test_summaries_on_a_known_risk_function():
    s, zones, base = setup()
    cases, meta = stress.build(s, base, zones)
    j = NAMES.index("O2Sat")
    filled = np.where(np.isfinite(cases.X[:, j]), cases.X[:, j], 98.0)
    risk = 1 / (1 + np.exp((filled - 92.0)))            # responds to low SpO2 only, monotonically
    out = stress.summarize(meta, cases.offsets, risk, 0.5, zones)
    assert out["critical_recognised_rate_by_variable"]["O2Sat"] == 1.0
    assert out["critical_recognised_rate_by_variable"]["Lactate"] == 0.0
    assert out["monotonicity_violation_rate"] == 0.0 and out["mean_risk_increase_normal_to_critical"] > 0
    g = out["trend_by_group"]
    assert 0 < g["step_6h_single"]["recognised_rate"] < 1 and out["trend_hours_to_crossing_median"] >= 1
    curve = out["single_attribute_curves"]["O2Sat"]
    assert curve["mean"][0] > 0.99 and curve["mean"][-1] < 0.01
    bad = stress.summarize(meta, cases.offsets, 1 - risk, 0.5, zones)        # a model that responds in the wrong direction
    assert bad["monotonicity_violation_rate"] > 0 and bad["critical_recognised_rate_by_variable"]["O2Sat"] == 0.0


def test_missingness_conditions():
    s = make_stays(n=30, seed=0)
    LAB_VARS["synthetic"] = ["v3", "v4", "v5"]
    v = apply_condition(s, "vitals_only", "synthetic")
    assert np.isnan(v.X[:, 3:]).all() and np.array_equal(v.X[:, :3], s.X[:, :3], equal_nan=True)
    d = apply_condition(s, "dropout50_r1", "synthetic")
    kept = np.isfinite(d.X).sum() / np.isfinite(s.X).sum()
    assert 0.42 < kept < 0.58 and not (np.isfinite(d.X) & ~np.isfinite(s.X)).any()
    assert np.array_equal(apply_condition(s, "dropout50_r1", "synthetic").X, d.X, equal_nan=True)
    assert not np.array_equal(apply_condition(s, "dropout50_r2", "synthetic").X, d.X, equal_nan=True)
