#!/usr/bin/env python
"""Job lists for the final training of one task, in the same form as those used for S_AtoB:
configs/jobs_final_<T>_1.jsonl (lambda selection of the three L_resp bases and every final run without L_resp) and
configs/jobs_final_<T>_2.jsonl (runs that need a chosen lambda). Usage: make_jobs_final.py TASK"""
import json
import sys

from hrtgnn.paths import REPO
from hrtgnn.train import variants

T = sys.argv[1]
MIB = dict(hrtgnn=5200, lstm=1500, transformer=1800, news2=300, lr=300, rf=300, xgb=300, mlp=3500, grud=1300, tcn=1500,
           stgcn=2200, mtgnn=3600, raindrop=2200)
PY = ".venv/bin/python"
one = [dict(exp=f"lambda_{T}_{b}", seed=0, cmd=[PY, "scripts/select_lambda.py", T, b], mib=MIB[b]) for b in ("hrtgnn", "lstm", "transformer")]
two = []
for name, v in variants.VARIANTS.items():
    seeds = (0,) if v["kind"] == "score" else variants.FINAL_SEEDS
    jobs = [dict(exp=f"final_{T}_{name}", seed=s, cmd=[PY, "scripts/train_final.py", T, name, str(s)], mib=MIB[v.get("base", "news2")]) for s in seeds]
    (two if v.get("lresp") else one).extend(jobs)
for k, jobs in (("1", one), ("2", two)):
    f = REPO / "configs" / f"jobs_final_{T}_{k}.jsonl"
    f.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    print(f, len(jobs), "jobs")
