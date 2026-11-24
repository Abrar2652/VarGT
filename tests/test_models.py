"""PLAN 3.3 implementation tests, run for every sequence and graph model, plus GATv2 equivalence with PyG."""
import numpy as np
import pytest
import torch

from hrtgnn.models import SEQ_MODELS, build
from hrtgnn.models.gat import DenseGATv2

V, S = 7, 4
NAMES = sorted(SEQ_MODELS)
VARIANTS = [dict(), dict(fast_path=False), dict(graph="prior"), dict(graph="full"), dict(graph="identity"),
            dict(temporal="none"), dict(order="graph_first"), dict(static_attention=True)]


def graphs():
    g = torch.Generator().manual_seed(0)
    a = torch.rand(V, V, generator=g)
    return {"corr_topk": (a + a.T) / 2, "pcorr": torch.rand(V, V, generator=g)}


def inputs(B=3, T=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, T, V, 3, generator=g)
    x[..., 1] = (torch.rand(B, T, V, generator=g) > 0.5).float()
    x[..., 2] = torch.rand(B, T, V, generator=g)
    return x, torch.rand(B, T, generator=g).cumsum(1) / T, torch.randn(B, S, generator=g)


def make(name, **hp):
    torch.manual_seed(0)
    return build(name, V, S, graphs(), **hp).eval()


@pytest.mark.parametrize("name", NAMES)
def test_shape_and_finite(name):
    x, t, s = inputs()
    y = make(name)(x, t, s)
    assert y.shape == (3, 30) and torch.isfinite(y).all()


@pytest.mark.parametrize("name", NAMES)
def test_outputs_are_causal(name):
    """PLAN 1.5 item 2 on model outputs: noise after hour t leaves every output at <= t unchanged."""
    m = make(name)
    x, t, s = inputs()
    with torch.no_grad():
        y = m(x, t, s)
        for cut in (0, 7, 19, 28):
            x2 = x.clone()
            x2[:, cut + 1:] = torch.randn_like(x2[:, cut + 1:]) * 50
            x2[:, cut + 1:, :, 1] = (torch.rand_like(x2[:, cut + 1:, :, 1]) > 0.5).float()
            t2 = t.clone(); t2[:, cut + 1:] = 9.0
            y2 = m(x2, t2, s)
            assert torch.allclose(y[:, :cut + 1], y2[:, :cut + 1], atol=1e-5), (name, cut)
            assert not torch.allclose(y[:, cut + 1:], y2[:, cut + 1:], atol=1e-5)


@pytest.mark.parametrize("hp", VARIANTS, ids=lambda h: ",".join(f"{k}={v}" for k, v in h.items()) or "full")
def test_hrtgnn_variants_are_causal(hp):
    m = make("hrtgnn", **hp)
    x, t, s = inputs()
    with torch.no_grad():
        y = m(x, t, s)
        x2 = x.clone(); x2[:, 11:] = torch.randn_like(x2[:, 11:]) * 50
        x2[..., 1] = (x2[..., 1] > 0.5).float()
        assert torch.allclose(y[:, :11], m(x2, t, s)[:, :11], atol=1e-5)


@pytest.mark.parametrize("name", NAMES)
def test_batched_equals_single_stay_with_padding(name):
    m = make(name)
    x, t, s = inputs()
    lengths = [30, 17, 9]
    with torch.no_grad():
        xb, tb = x.clone(), t.clone()
        for i, L in enumerate(lengths):
            xb[i, L:] = 0; tb[i, L:] = 0            # padding as produced by SeqData.batch
        yb = m(xb, tb, s)
        for i, L in enumerate(lengths):
            yi = m(x[i:i + 1, :L], t[i:i + 1, :L], s[i:i + 1])
            assert torch.allclose(yb[i, :L], yi[0], atol=1e-4), name


@pytest.mark.parametrize("name", NAMES)
def test_gradients_reach_every_parameter(name):
    m = make(name).train()
    x, t, s = inputs()
    loss = m(x, t, s).pow(2).mean()
    if name == "hrtgnn":
        loss = loss + m.regularizer(1.0)
    loss.backward()
    dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())]
    assert not dead, dead
    zero = [n for n, p in m.named_parameters() if p.grad is not None and p.grad.abs().sum() == 0]
    assert len(zero) <= 2, zero      # a bias in front of a normalization layer may legitimately receive zero gradient


@pytest.mark.parametrize("name", NAMES)
def test_overfits_a_tiny_batch(name):
    m = make(name, dropout=0.0).train()
    x, t, s = inputs(B=4, T=12, seed=3)
    y = (torch.rand(4, 12, generator=torch.Generator().manual_seed(1)) > 0.5).float()
    opt = torch.optim.Adam(m.parameters(), 1e-2)
    for _ in range(400):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(m(x, t, s), y)
        loss.backward(); opt.step()
    m.eval()
    with torch.no_grad():
        acc = ((m(x, t, s) > 0).float() == y).float().mean().item()
    assert acc >= 0.95, (name, acc, loss.item())


def test_dense_gatv2_equals_pyg():
    from torch_geometric.nn import GATv2Conv
    torch.manual_seed(0)
    Vn, K, d, H = 6, 3, 8, 2
    nbr = torch.stack([torch.cat([torch.tensor([i]), torch.tensor([j for j in range(Vn) if j != i])[torch.randperm(Vn - 1)[:K - 1]]]) for i in range(Vn)])
    ours = DenseGATv2(d, d, H)
    ref = GATv2Conv(d, d // H, heads=H, add_self_loops=False, share_weights=False)
    with torch.no_grad():
        ref.lin_l.weight.copy_(ours.lin_s.weight); ref.lin_l.bias.copy_(ours.lin_s.bias)
        ref.lin_r.weight.copy_(ours.lin_t.weight); ref.lin_r.bias.copy_(ours.lin_t.bias)
        ref.att.copy_(ours.att[None]); ref.bias.copy_(ours.bias)
    h = torch.randn(Vn, d)
    edge_index = torch.stack([nbr.reshape(-1), torch.arange(Vn).repeat_interleave(K)])    # row 0 = source, row 1 = target
    out, alpha = ours(h, nbr)
    assert torch.allclose(out, ref(h, edge_index), atol=1e-5)
    assert torch.allclose(alpha.sum(-2), torch.ones(Vn, H))
    batched, _ = ours(h[None, None].expand(2, 3, Vn, d), nbr)
    assert torch.allclose(batched[1, 2], out, atol=1e-6)


def test_graph_direction_and_modes():
    from hrtgnn.models.hrtgnn import VariableGraph
    prior = torch.zeros(4, 4); prior[0, 3] = 1.0; prior[2, 1] = 0.5       # edges 3 -> 0 and 1 -> 2
    g = VariableGraph(4, "prior", k=1, prior=prior)
    nbr, lp, A = g()
    assert nbr[:, 0].tolist() == [0, 1, 2, 3]                              # slot 0 is the self loop
    assert nbr[0, 1] == 3 and nbr[2, 1] == 1 and lp[0, 1] == pytest.approx(0, abs=1e-5)
    assert VariableGraph(4, "identity")()[0].shape == (4, 1) and VariableGraph(4, "full")()[0].shape == (4, 4)
    torch.manual_seed(0)
    A = VariableGraph(5, "learned", k=2)()[2]
    assert (A.diagonal() == 0).all() and ((A > 0) & (A.T > 0)).sum() == 0   # learned edges are one-directional
