import numpy as np
import torch

from hrtgnn.data import preprocess as pp
from hrtgnn.models.derive import EMA_ALPHA, derive
from hrtgnn.train.data import build_seq, length_bucketed_batches
from tests.fixtures.synth import make_stays


def test_batch_gather_matches_per_stay_channels():
    stays = make_stays(n=20, seed=5)
    st = pp.fit_stats(stays)
    sd = build_seq(stays, st)
    idx = np.array([3, 0, 11])
    b = sd.batch(idx)
    for j, i in enumerate(idx):
        ch = pp.sequence_channels(stays.X[stays.rows(i)], st)
        T = stays.lengths[i]
        assert np.array_equal(b["x"][j, :T, :, 0].numpy(), ch["value"]) and np.array_equal(b["x"][j, :T, :, 1].numpy(), ch["mask"])
        assert np.array_equal(b["y"][j, :T].numpy(), stays.y[stays.rows(i)]) and (b["y"][j, T:] == -1).all()
        assert b["valid"][j].sum() == T and (b["x"][j, T:] == 0).all()


def test_torch_derive_equals_numpy_preprocess():
    assert EMA_ALPHA == pp.EMA_ALPHA
    stays = make_stays(n=20, seed=6)
    st = pp.fit_stats(stays)
    sd = build_seq(stays, st)
    idx = np.arange(20)
    b = sd.batch(idx)
    diff, dev = derive(b["x"][..., 0], b["x"][..., 1])
    for j, i in enumerate(idx):
        ch = pp.sequence_channels(stays.X[stays.rows(i)], st)
        T = stays.lengths[i]
        assert np.allclose(diff[j, :T].numpy(), ch["diff"], atol=1e-5) and np.allclose(dev[j, :T].numpy(), ch["dev"], atol=1e-4)


def test_batches_cover_every_stay_once_and_respect_budget():
    lengths = np.random.default_rng(0).integers(8, 337, 500)
    for rng in (None, np.random.default_rng(1)):
        bs = length_bucketed_batches(lengths, 2048, rng)
        assert sorted(np.concatenate(bs).tolist()) == list(range(500))
        assert all(len(b) * lengths[b].max() <= 2048 or len(b) == 1 for b in bs)
