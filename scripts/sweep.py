#!/usr/bin/env python
"""Queue supervisor for a machine without a scheduler. Reads a job list (JSON lines: {"exp", "seed", "cmd", "mib"}),
starts each job through scripts/launch.py on the GPU with the most free memory once `mib` MiB are free there (counting
memory reserved by jobs this supervisor started in the last 3 minutes), at most --max-jobs at a time. Jobs that are DONE
are skipped, so the supervisor can be restarted at any time. Usage: sweep.py JOBS.jsonl [--max-jobs N] [--gpus 0,5,6]"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("jobs"); ap.add_argument("--max-jobs", type=int, default=6); ap.add_argument("--gpus", default="")
ap.add_argument("--headroom", type=int, default=600)
a = ap.parse_args()
jobs = [json.loads(l) for l in Path(a.jobs).read_text().splitlines() if l.strip()]
allowed = {int(g) for g in a.gpus.split(",")} if a.gpus else None


def run_dir(j): return REPO / "runs" / j["exp"] / str(j["seed"])
def is_done(j): return (run_dir(j) / "DONE").exists()
def is_failed(j): return (run_dir(j) / "FAILED").exists()


def free_mib() -> dict[int, int]:
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.total,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    f = {int(i): int(t) - int(u) for i, t, u in (l.split(", ") for l in out.strip().splitlines())}
    return {g: m for g, m in f.items() if allowed is None or g in allowed}


running: dict[str, dict] = {}
pending = [j for j in jobs if not is_done(j)]
retries: dict[str, int] = {}
print(f"{len(jobs)} jobs, {len(pending)} pending", flush=True)
while pending or running:
    for name, r in list(running.items()):
        if is_done(r["job"]):
            print("done", name, flush=True); del running[name]
        elif is_failed(r["job"]):
            retries[name] = retries.get(name, 0) + 1
            print("FAILED", name, "attempt", retries[name], flush=True); del running[name]
            if retries[name] < 3:
                pending.append(r["job"])
    if pending and len(running) < a.max_jobs:
        free = free_mib()
        now = time.time()
        for r in running.values():
            if now - r["t"] < 180:
                free[r["gpu"]] = free.get(r["gpu"], 0) - r["job"]["mib"]
        for k, j in enumerate(pending):            # first job in the list that fits on the freest GPU
            gpu = max(free, key=free.get)
            if free[gpu] < j["mib"] + a.headroom:
                continue
            pending.pop(k)
            out = subprocess.run([sys.executable, str(REPO / "scripts/launch.py"), "--exp", j["exp"], "--seed", str(j["seed"]),
                                  "--gpu", str(gpu), "--", *j["cmd"]], capture_output=True, text=True).stdout.strip()
            print(out, flush=True)
            if out.startswith("started") or out.startswith("skip (RUNNING)"):
                running[f"{j['exp']}/{j['seed']}"] = dict(job=j, gpu=gpu, t=now if out.startswith("started") else 0)
            break
    time.sleep(20)
print("sweep finished; permanently failed:", [n for n, k in retries.items() if k >= 3], flush=True)
