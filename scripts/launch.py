#!/usr/bin/env python
"""Site equivalent of sbatch (this machine has no scheduler; see docs/cluster.md).

Starts a detached job that survives the session, under runs/<exp>/<seed>/, with
job.json, stdout.log and a DONE or FAILED marker. Refuses to start a job whose
directory is already RUNNING or DONE, so re-launching a sweep resumes only what is
missing. The job itself is responsible for resuming from its own checkpoint.

  scripts/launch.py --exp lstm_taskS --seed 0 [--gpu auto|none|N] -- python scripts/train.py ...
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def pick_gpu(min_free_mib: int) -> int:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout
    free = sorted(((int(t) - int(u), int(i)) for i, t, u in (l.split(", ") for l in out.strip().splitlines())), reverse=True)
    if not free or free[0][0] < min_free_mib:
        sys.exit(f"no GPU with {min_free_mib} MiB free (best: {free[0][0] if free else 0} MiB)")
    return free[0][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--gpu", default="none")
    ap.add_argument("--min-free-mib", type=int, default=8000)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    if not cmd:
        sys.exit("no command given")
    d = REPO / "runs" / a.exp / str(a.seed)
    d.mkdir(parents=True, exist_ok=True)
    if (d / "DONE").exists():
        print(f"skip (DONE): {d}")
        return
    job = d / "job.json"
    if job.exists() and alive(json.loads(job.read_text()).get("pid", -1)):
        print(f"skip (RUNNING): {d}")
        return
    (d / "FAILED").unlink(missing_ok=True)
    env = dict(os.environ, HRTGNN_RUN_DIR=str(d), HRTGNN_SEED=str(a.seed))
    gpu = None if a.gpu == "none" else pick_gpu(a.min_free_mib) if a.gpu == "auto" else int(a.gpu)
    env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
    wrapped = f"{shlex.join(cmd)}; rc=$?; if [ $rc -eq 0 ]; then touch {shlex.quote(str(d / 'DONE'))}; else echo $rc > {shlex.quote(str(d / 'FAILED'))}; fi"
    with open(d / "stdout.log", "ab") as log:
        p = subprocess.Popen(["bash", "-c", wrapped], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
    job.write_text(json.dumps({"pid": p.pid, "cmd": cmd, "gpu": gpu, "host": os.uname().nodename,
                               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, indent=1))
    print(f"started pid {p.pid} gpu {gpu}: {d}")


if __name__ == "__main__":
    main()
