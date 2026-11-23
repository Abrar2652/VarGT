import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _launch(exp, cmd):
    return subprocess.run([sys.executable, str(REPO / "scripts/launch.py"), "--exp", exp, "--seed", "0", "--", *cmd],
                          capture_output=True, text=True).stdout


def _wait(d):
    for _ in range(100):
        if (d / "DONE").exists() or (d / "FAILED").exists():
            return
        time.sleep(0.1)
    raise AssertionError("job did not finish")


def test_markers_and_skip():
    import shutil
    for exp, cmd, marker in (("_test_ok", ["true"], "DONE"), ("_test_fail", ["false"], "FAILED")):
        d = REPO / "runs" / exp / "0"
        shutil.rmtree(d.parent, ignore_errors=True)
        try:
            assert "started" in _launch(exp, cmd)
            _wait(d)
            assert (d / marker).exists() and (d / "job.json").exists()
            if marker == "DONE":
                assert "skip (DONE)" in _launch(exp, cmd)
        finally:
            shutil.rmtree(d.parent, ignore_errors=True)
