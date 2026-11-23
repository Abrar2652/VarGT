import json

import pytest

from hrtgnn import registry

REC = dict(experiment="e", task="S", dataset="challenge2019_A", dataset_version="1.0.0", split="val",
           model="lr", seed=0, metric="auroc", value=0.5)
GIT = ("abc123", False)


def test_append_and_load_roundtrip(tmp_path):
    p = tmp_path / "r.jsonl"
    out = registry.append(REC, {"a": 1}, path=p, _git=GIT)
    registry.append({**REC, "seed": 1}, {"a": 1}, path=p, _git=GIT)
    rows = registry.load(p)
    assert len(rows) == 2 and rows[0] == out
    for k in ("git_commit", "config_hash", "timestamp", "seed", "dataset_version"):
        assert k in rows[0]


def test_config_hash_is_order_invariant_and_sensitive():
    assert registry.config_hash({"a": 1, "b": [1, 2]}) == registry.config_hash({"b": [1, 2], "a": 1})
    assert registry.config_hash({"a": 1}) != registry.config_hash({"a": 2})


def test_rejects_incomplete_or_malformed(tmp_path):
    p = tmp_path / "r.jsonl"
    with pytest.raises(ValueError):
        registry.append({k: v for k, v in REC.items() if k != "seed"}, {}, path=p, _git=GIT)
    with pytest.raises(ValueError):
        registry.append({**REC, "split": "test"}, {}, path=p, _git=GIT)
    with pytest.raises(TypeError):
        registry.append({**REC, "value": "0.9"}, {}, path=p, _git=GIT)
    assert not p.exists()


def test_refuses_dirty_tree(tmp_path):
    p = tmp_path / "r.jsonl"
    with pytest.raises(RuntimeError):
        registry.append(REC, {}, path=p, _git=("abc", True))
    out = registry.append(REC, {}, path=p, _git=("abc", True), allow_dirty=True)
    assert out["git_dirty"] is True


def test_nan_is_stored_as_null(tmp_path):
    p = tmp_path / "r.jsonl"
    registry.append({**REC, "value": float("nan")}, {}, path=p, _git=GIT)
    assert json.loads(p.read_text())["value"] is None
