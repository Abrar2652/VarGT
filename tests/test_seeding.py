import numpy as np
import torch

from hrtgnn.seeding import seed_everything


def test_seed_reproduces_draws():
    seed_everything(7); a = (np.random.rand(3), torch.rand(3))
    seed_everything(7); b = (np.random.rand(3), torch.rand(3))
    assert np.array_equal(a[0], b[0]) and torch.equal(a[1], b[1])
