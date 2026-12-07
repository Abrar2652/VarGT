from __future__ import annotations

import os
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
_cfg = yaml.safe_load((REPO / "configs" / "paths.yaml").read_text())
DATA_ROOT = Path(os.environ.get("DATA_ROOT") or (REPO / _cfg["data_root"]))
SPLIT_SEED = int(_cfg["split_seed"])


def processed(dataset: str) -> Path:
    return DATA_ROOT / dataset / "processed"
