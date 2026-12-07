"""Append-only results registry (PLAN 0.1 rule 1).

Every reported number is written here by a script, together with the git commit,
config hash, seed, dataset version and timestamp. Tables and figures are generated
from this file only. Records are never edited or deleted; a superseded or excluded
run is handled by a new record plus an entry in docs/decisions.md.
"""
from __future__ import annotations

import datetime as _dt
import fcntl
import hashlib
import json
import math
import subprocess
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
DEFAULT_PATH = REPO / "results" / "registry.jsonl"
SPLITS = ("train", "val", "test_internal", "test_external")
REQUIRED = ("experiment", "task", "dataset", "dataset_version", "split", "model", "seed", "metric", "value")


def config_hash(config: dict[str, Any]) -> str:
    """Stable hash of a config: key order and whitespace do not matter."""
    blob = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


APPEND_ONLY = ("results/registry.jsonl", "results/test_access_log.jsonl")


def git_state(repo: Path = REPO) -> tuple[str, bool]:
    def run(*a: str) -> str:
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True, check=True).stdout.strip()

    # The append-only logs are tracked for release; appending to them is not a code change, so they do not make the tree dirty.
    return run("rev-parse", "HEAD"), bool(run("status", "--porcelain", "--untracked-files=no", "--", ".", *(f":!{p}" for p in APPEND_ONLY)))


def append(record: dict[str, Any], config: dict[str, Any], path: Path = DEFAULT_PATH,
           allow_dirty: bool = False, _git: tuple[str, bool] | None = None) -> dict[str, Any]:
    missing = [k for k in REQUIRED if k not in record]
    if missing:
        raise ValueError(f"registry record is missing fields: {missing}")
    if record["split"] not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    value = record["value"]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("value must be a number")
    if not isinstance(record["seed"], int):
        raise TypeError("seed must be an int")
    commit, dirty = _git if _git is not None else git_state()
    if dirty and not allow_dirty:
        raise RuntimeError("working tree has uncommitted changes; commit before writing results")
    out = dict(record)
    out["value"] = None if math.isnan(value) else float(value)
    out.update(git_commit=commit, git_dirty=dirty, config_hash=config_hash(config),
               timestamp=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"))
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        fh.write(json.dumps(out, sort_keys=True) + "\n")
    return out


def load(path: Path = DEFAULT_PATH) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
