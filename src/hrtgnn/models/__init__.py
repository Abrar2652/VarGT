from __future__ import annotations

import torch

from .graph_baselines import MTGNNCausal, RaindropCausal, STGCN
from .hrtgnn import HRTGNN
from .sequence import GRUD, TCN, CausalTransformer, LSTMModel
from .temporal_graph import TemporalGraph

SEQ_MODELS = {"lstm": LSTMModel, "grud": GRUD, "tcn": TCN, "transformer": CausalTransformer, "stgcn": STGCN,
              "mtgnn": MTGNNCausal, "raindrop": RaindropCausal, "hrtgnn": HRTGNN, "tsgraph": TemporalGraph}


def build(name: str, n_vars: int, n_static: int, graphs: dict[str, torch.Tensor] | None = None, **hp):
    """graphs: {'corr': [V, V], 'pcorr': [V, V]} from the training split (needed by stgcn and by hrtgnn priors)."""
    graphs = graphs or {}
    if name == "stgcn":
        hp["adj"] = graphs["corr_topk"]
    if name == "hrtgnn":
        hp["prior"] = graphs.get("pcorr")
    return SEQ_MODELS[name](n_vars=n_vars, n_static=n_static, **hp)
