"""Guards for the data-use rules (PLAN 0.2): data file types can never be committed."""
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", ["data/mimic/x.txt", "a.csv", "x/b.parquet", "c.npz", "runs/e/0/ckpt.pt", "d.psv", "e.csv.gz"])
def test_data_paths_are_ignored(path):
    assert subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", path]).returncode == 0


def test_generated_tables_are_tracked():
    assert subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "results/tables/hparams.csv"]).returncode == 1


def test_no_data_files_tracked():
    files = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True, text=True).stdout.split()
    bad = [f for f in files if f.endswith((".parquet", ".npz", ".pt", ".psv", ".pkl")) or (f.endswith(".csv") and not f.startswith("results/tables/"))]
    assert not bad


def test_data_package_is_tracked():
    assert subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", "src/hrtgnn/data/__init__.py"]).returncode == 1
