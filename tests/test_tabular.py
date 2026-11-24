import numpy as np
import pytest

from hrtgnn.data import preprocess as pp
from hrtgnn.eval.basic import auroc_auprc
from hrtgnn.train import tabular
from tests.fixtures.synth import make_stays

HP = {"lr": dict(C=1.0, class_weight="balanced"),
      "rf": dict(max_depth=6, min_samples_leaf=5, max_features="sqrt", max_samples=0.5, class_weight="none"),
      "xgb": dict(learning_rate=0.1, max_depth=3, min_child_weight=1.0, subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0, imbalance="none"),
      "mlp": dict(hidden=32, layers=1, dropout=0.0, lr=3e-3, weight_decay=1e-5, imbalance="none")}


@pytest.fixture()
def fake_task(monkeypatch):
    stays = make_stays(n=300, seed=11, signal=3.0, miss=0.3)
    tr, va = stays.subset(np.arange(200)), stays.subset(np.arange(200, 300))
    st = pp.fit_stats(tr)
    cache = {("synthetic", s): (pp.tabular_matrix(d, st)[0], d.y.copy()) for s, d in (("train", tr), ("val", va))}
    monkeypatch.setattr(tabular, "_CACHE", cache)
    monkeypatch.setattr(tabular, "N_JOBS", 2)
    return "synthetic"


@pytest.mark.parametrize("model", ["lr", "rf", "xgb", "mlp"])
def test_tabular_models_learn_a_planted_signal_and_roundtrip(model, fake_task, tmp_path):
    import joblib
    sc, info = tabular.fit(fake_task, model, HP[model], seed=0)
    X, y = tabular.features(fake_task, "val")
    s = sc.score(X)
    assert auroc_auprc(y, s)["auroc"] > 0.75, model
    joblib.dump(sc, tmp_path / "m.joblib")
    assert np.allclose(joblib.load(tmp_path / "m.joblib").score(X), s, atol=1e-5)
    perm = np.random.default_rng(0).permutation(len(y))
    assert np.allclose(sc.score(np.asarray(X)[perm]), s[perm], atol=1e-4)         # row-wise: no dependence on row order
