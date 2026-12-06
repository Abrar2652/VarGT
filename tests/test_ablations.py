import numpy as np
import torch

from hrtgnn.models import build
from hrtgnn.train import ablations, loop
from tests.fixtures import synth


def test_withhold_removes_only_named_variables():
    stays = synth.make_stays(n=6, seed=0)
    v = stays.var_names[1]
    out = loop.withhold(stays, [v])
    j = stays.var_names.index(v)
    assert np.isnan(out.X[:, j]).all()
    keep = [k for k in range(stays.X.shape[1]) if k != j]
    assert np.array_equal(out.X[:, keep], stays.X[:, keep], equal_nan=True)
    assert np.isfinite(stays.X[:, j]).any(), "the input object is not modified"
    assert loop.withhold(stays, []) is stays


def test_groups_use_known_variable_names():
    from hrtgnn.data.challenge2019 import VARS
    for vs in list(ablations.GROUPS["challenge2019"].values()) + [ablations.VITALS["challenge2019"]]:
        assert set(vs) <= set(VARS)
    from hrtgnn.train.data import LAB_VARS
    assert sorted(ablations.VITALS["challenge2019"] + LAB_VARS["challenge2019"]) == sorted(VARS)


def test_temporal_graph_window_limits_the_receptive_field_of_the_graph_step():
    """With the LSTM replaced by identity, hour t depends on hours t - window + 1 .. t only (one layer)."""
    torch.manual_seed(0)
    m = build("tsgraph", 5, 2, {}, hidden=16, layers=1, heads=2, window=4, dropout=0.0).eval()

    class Id(torch.nn.Module):
        def forward(self, h):
            return h, None
    m.rnn = Id()
    x, t, s = torch.randn(1, 20, 5, 3), torch.rand(1, 20), torch.randn(1, 2)
    y = m(x, t, s)
    x2 = x.clone(); x2[:, 5] += 3.0
    d = (m(x2, t, s) - y).abs()[0] > 1e-6
    assert d[5:9].all() and not d[:5].any() and not d[9:].any()
