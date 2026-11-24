import numpy as np
import pytest

from hrtgnn.data import preprocess as pp
from hrtgnn.data.container import Stays
from tests.fixtures.synth import make_stays

NAN = np.nan


def unit_stats(V=1, median=5.0):
    return pp.Stats(np.zeros(V, np.float32), np.ones(V, np.float32), np.full(V, median, np.float32),
                    np.zeros(1, np.float32), np.ones(1, np.float32), [f"v{i}" for i in range(V)])


def test_channels_hand_computed():
    x = np.array([[NAN], [2.0], [NAN], [NAN], [6.0], [NAN]], np.float32)
    ch = pp.sequence_channels(x, unit_stats())
    assert ch["value"][:, 0].tolist() == [5, 2, 2, 2, 6, 6]        # median before first obs, then forward fill
    assert ch["mask"][:, 0].tolist() == [0, 1, 0, 0, 1, 0]
    raw_delta = np.expm1(ch["delta"][:, 0] * np.log1p(pp.DELTA_CAP))
    assert np.allclose(raw_delta, [1, 0, 1, 2, 0, 1], atol=1e-4)   # never observed: hours since start + 1
    assert ch["diff"][:, 0].tolist() == [0, 0, 0, 0, 4, 4]         # needs two observations
    a = pp.EMA_ALPHA
    ema0 = 5.0; ema1 = (1 - a) * ema0 + a * 2
    assert ch["dev"][0, 0] == 0 and np.isclose(ch["dev"][1, 0], 2 - ema0) and np.isclose(ch["dev"][2, 0], 2 - ema1)


def test_no_backward_fill():
    x = np.array([[NAN], [NAN], [9.0]], np.float32)
    v = pp.sequence_channels(x, unit_stats())["value"][:, 0]
    assert v.tolist() == [5, 5, 9]


def test_delta_is_capped():
    x = np.full((200, 1), NAN, np.float32); x[0] = 1
    d = pp.sequence_channels(x, unit_stats())["delta"]
    assert d.max() == pytest.approx(1.0) and d[0, 0] == 0


def test_window_features_hand_computed():
    x = np.array([[1.0], [NAN], [3.0], [NAN], [NAN], [NAN], [NAN], [NAN], [NAN]], np.float32)
    f = pp.window_features(x, unit_stats())
    names = pp.window_feature_names(["v0"])
    g = lambda t, n: f[t, names.index(n)]
    assert g(2, "v0__mean6h") == 2 and g(2, "v0__min6h") == 1 and g(2, "v0__max6h") == 3
    assert g(2, "v0__sd6h") == pytest.approx(1.0) and g(2, "v0__slope6h") == pytest.approx(1.0)
    assert g(2, "v0__count6h") == pytest.approx(2 / 6)
    assert g(6, "v0__mean6h") == 3 and g(6, "v0__slope6h") == 0 and g(6, "v0__count6h") == pytest.approx(1 / 6)
    assert g(8, "v0__count6h") == 0 and g(8, "v0__mean6h") == 3 and g(8, "v0__sd6h") == 0   # empty window: filled value
    assert g(8, "v0__count12h") == pytest.approx(2 / 12) and g(8, "v0__mean12h") == 2
    assert f.shape[1] == len(names) and np.isfinite(f).all()


def test_future_invariance_of_all_inputs():
    """PLAN 1.5 item 2: replacing everything after t with noise leaves all inputs at <= t byte-identical."""
    stays = make_stays(n=40, seed=1)
    st = pp.fit_stats(stays)
    rng = np.random.default_rng(0)
    for i in rng.choice(len(stays), 25, replace=False):
        x = stays.X[stays.rows(i)].copy()
        t = int(rng.integers(0, len(x) - 1))
        x2 = x.copy()
        x2[t + 1:] = rng.normal(size=x2[t + 1:].shape) * 100
        x2[t + 1:][rng.random(x2[t + 1:].shape) < 0.3] = NAN
        a, b = pp.sequence_channels(x, st), pp.sequence_channels(x2, st)
        for k in a:
            assert a[k][:t + 1].tobytes() == b[k][:t + 1].tobytes(), k
        assert pp.window_features(x, st)[:t + 1].tobytes() == pp.window_features(x2, st)[:t + 1].tobytes()


def test_stats_use_training_split_only():
    stays = make_stays(n=30, seed=2)
    tr = stays.subset(np.arange(15))
    other = stays.subset(np.arange(15, 30))
    other.X[:] = 1e6
    st1 = pp.fit_stats(tr)
    assert np.allclose(st1.mean, np.nanmean(tr.X, 0)) and np.allclose(st1.median, np.nanmedian(tr.X, 0))
    assert st1.mean.max() < 1e3


def test_variable_absent_from_training_is_always_missing_everywhere():
    stays = make_stays(n=10, seed=3)
    train = stays.subset(np.arange(5))
    train.X[:, 2] = NAN
    st = pp.fit_stats(train)
    assert st.available.tolist() == [True, True, False, True, True, True]
    other = stays.subset(np.arange(5, 10))
    x = other.X[other.rows(0)].copy()
    x[:, 2] = 123.0                                   # observed elsewhere, but the model never saw it in training
    ch = pp.sequence_channels(x, st)
    assert ch["mask"][:, 2].sum() == 0 and np.all(ch["value"][:, 2] == 0) and np.all(ch["diff"][:, 2] == 0)
    f = pp.window_features(x, st)
    names = pp.window_feature_names(stays.var_names)
    assert all(np.all(f[:, i] == f[0, i]) or n.endswith("__delta") for i, n in enumerate(names) if n.startswith("v2__"))
    assert pp.Stats.from_json(st.to_json()).available.tolist() == st.available.tolist()


def test_static_features_missing_flag():
    st = unit_stats()
    out = pp.static_features(np.array([[NAN], [2.0]], np.float32), st)
    assert out.tolist() == [[0, 1], [2, 0]]


def test_tabular_matrix_shape_and_roundtrip(tmp_path):
    stays = make_stays(n=12, seed=4)
    st = pp.fit_stats(stays)
    M, names = pp.tabular_matrix(stays, st)
    assert M.shape == (len(stays.X), len(names)) and np.isfinite(M).all() and len(set(names)) == len(names)
    stays.save(tmp_path / "s.npz")
    back = Stays.load(tmp_path / "s.npz")
    assert np.array_equal(back.X, stays.X, equal_nan=True) and back.var_names == stays.var_names
    st2 = pp.Stats.from_json(st.to_json())
    assert np.array_equal(st2.mean, st.mean)
