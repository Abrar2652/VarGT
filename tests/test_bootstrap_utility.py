import numpy as np
import pytest
from sklearn.metrics import average_precision_score, roc_auc_score

from hrtgnn.eval import utility
from hrtgnn.stats import bootstrap as bs


def data(n_pat=60, seed=0, ties=True):
    rng = np.random.default_rng(seed)
    lens = rng.integers(3, 20, n_pat)
    pid = np.repeat([f"p{i}" for i in range(n_pat)], lens)
    y = (rng.random(lens.sum()) < 0.2).astype(int)
    s = rng.normal(size=lens.sum()) + y
    return pid, y, (np.round(s, 1) if ties else s)


def test_weighted_ranker_equals_sklearn_with_sample_weights():
    pid, y, s = data()
    rp, n = bs.patient_index(pid)
    mult = bs.multiplicities(n, 20, seed=1)
    assert (mult.sum(1) == n).all()
    au, ap = bs.WeightedRanker(y, s, rp)(mult, chunk=7)
    for b in range(20):
        w = mult[b][rp]
        assert au[b] == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-10)
        assert ap[b] == pytest.approx(average_precision_score(y, s, sample_weight=w), abs=1e-10)
    one = np.ones((1, n), np.int32)
    au1, ap1 = bs.WeightedRanker(y, s, rp)(one)
    assert au1[0] == pytest.approx(roc_auc_score(y, s)) and ap1[0] == pytest.approx(average_precision_score(y, s))


def test_patients_move_together_and_resamples_are_reproducible():
    pid, _, _ = data()
    rp, n = bs.patient_index(pid)
    assert len(set(rp[pid == "p7"])) == 1 and rp[0] == 0
    assert np.array_equal(bs.multiplicities(n, 5), bs.multiplicities(n, 5))


def test_ci_p_value_and_holm():
    rng = np.random.default_rng(0)
    d = rng.normal(1.0, 0.1, 2000)
    lo, hi = bs.percentile_ci(d)
    assert lo == pytest.approx(0.8, abs=0.03) and hi == pytest.approx(1.2, abs=0.03)
    assert bs.paired_p_value(d) == pytest.approx(1 / 2001)
    assert bs.paired_p_value(rng.normal(0, 1, 2000)) > 0.5
    adj = bs.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_vectorized_utility_equals_official():
    rng = np.random.default_rng(3)
    labs, scores, off = [], [], [0]
    for i in range(80):
        T = int(rng.integers(8, 70))
        lab = np.zeros(T, int)
        if i % 3 == 0:
            lab[int(rng.integers(0, T)):] = 1
        labs.append(lab); scores.append(rng.random(T) + 0.3 * lab); off.append(off[-1] + T)
    lab, sc, off = np.concatenate(labs), np.concatenate(scores), np.array(off)
    thr = np.array([0.2, 0.5, 0.8, 1.1, 5.0])
    fast = utility.utility_curve(lab, sc, off, thr)
    for k, t in enumerate(thr):
        assert fast[k] == pytest.approx(utility.normalized_utility_official(lab, sc >= t, off), abs=1e-9)
    assert fast[-1] == 0                                   # never alarming scores 0 by construction
