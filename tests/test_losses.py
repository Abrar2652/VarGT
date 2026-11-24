import numpy as np
import pytest
import torch

from hrtgnn.data import preprocess as pp
from hrtgnn.paths import REPO
from hrtgnn.train import losses


def stats(names):
    V = len(names)
    return pp.Stats(np.full(V, 10, np.float32), np.full(V, 2, np.float32), np.zeros(V, np.float32), np.zeros(1, np.float32),
                    np.ones(1, np.float32), names, np.array([True] * (V - 1) + [False]))


def test_classification_losses_ignore_padding_and_weight_positives():
    z = torch.tensor([[0.0, 2.0, -1.0, 9.0]]); y = torch.tensor([[1, 0, 1, -1]])
    base = losses.classification_loss(z, y, "none", 5.0)
    assert base == pytest.approx(torch.nn.functional.binary_cross_entropy_with_logits(z[0, :3], torch.tensor([1.0, 0, 1])).item())
    assert losses.classification_loss(z, y, "pos_weight", 5.0) > base
    assert 0 < losses.classification_loss(z, y, "focal", 5.0) < base


def test_directions_and_perturbation():
    names = ["O2Sat", "Lactate", "HR", "Chloride", "SBP"]          # SBP is unavailable in these statistics
    d = losses.Directions(stats(names), REPO / "configs" / "clinical_directions.yaml").to("cpu")
    assert d.sign.tolist() == [-1, 1, 0, 0, 0] and d.two.tolist() == [False, False, True, False, False]
    assert d.constrained.tolist() == [0, 1, 2] and d.lo[2] == pytest.approx((60 - 10) / 2)
    B, T, V = 64, 10, 5
    x = torch.zeros(B, T, V, 3)
    x[:, :, 2, 0] = torch.linspace(20, 60, T)                       # HR z-values: below, inside and above the normal range
    gen = torch.Generator().manual_seed(0)
    L = torch.full((B,), T)
    xp, push = losses.perturb_adverse(x, L, d, gen)
    diff = (xp - x)[..., 0]
    assert (xp[..., 1:] == x[..., 1:]).all() and (diff[:, :, 3:] == 0).all()        # unconstrained/unavailable untouched
    assert (diff[:, :, 0] <= 0).all() and (diff[:, :, 1] >= 0).all()                # O2Sat down, lactate up
    hr = diff[:, :, 2]
    lo, hi = d.lo[2], d.hi[2]
    v = x[:, :, 2, 0]
    assert (hr[(v >= lo) & (v <= hi)] == 0).all() and (hr[v < lo] <= 0).all() and (hr[v > hi] >= 0).all()
    assert ((diff != 0).sum(-1) <= 1).all()                                         # one variable per stay
    changed = diff.abs().sum(-1) > 0
    assert (changed == push).all()
    first = changed.float().argmax(1)
    for b in range(B):                                                              # causal: nothing before the start hour
        assert not changed[b, :first[b]].any()
    assert 0.5 <= diff.abs()[diff != 0].min() and diff.abs().max() <= 2.0


def test_responsiveness_loss_is_a_hinge_on_decreases():
    a = torch.tensor([[1.0, 1.0, 1.0]]); b = torch.tensor([[0.0, 3.0, 0.5]])
    push = torch.tensor([[True, True, False]]); valid = torch.ones(1, 3, dtype=torch.bool)
    assert losses.responsiveness_loss(a, b, push, valid) == pytest.approx(0.5)      # mean(relu(1-0), relu(1-3))
    assert losses.responsiveness_loss(a, b, torch.zeros(1, 3, dtype=torch.bool), valid) == 0
