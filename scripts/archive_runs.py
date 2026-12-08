#!/usr/bin/env python
"""Archive runs/ (checkpoints, saved predictions, tuning studies, job logs) as assets of a GitHub release.

build : pack runs/ into a few .tar.zst parts (each under the 2 GiB release-asset limit) in OUT, and write
        results/runs_archive/MANIFEST.json and SHA256SUMS (part names, sizes, checksums, contents, file counts).
upload: create the release TAG on the GitHub repository and upload the parts. Needs a token with write access to the
        repository contents in the environment variable GITHUB_TOKEN (the SSH key used for git push cannot create releases).
verify: download nothing; compare the assets listed by the release with the manifest (names, sizes).
Restore: download every part from the release, check `sha256sum -c SHA256SUMS`, then `tar -I zstd -xf <part>` in the
repository root for each part; this recreates runs/ exactly.
Usage: archive_runs.py build --out DIR | upload --out DIR [--tag runs-v1] | verify [--tag runs-v1]"""
import argparse
import hashlib
import json
import os
import subprocess
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from vargt.paths import REPO

REPO_SLUG = "Abrar2652/VarGT"
LIMIT = 2_000_000_000          # stay below 2 GB (GitHub enforces 2 GiB per asset; some reports say 2 GB)
MAN = REPO / "results" / "runs_archive"
BIG = ("final/S_AtoB", "final/S_BtoA", "tune", "lambda", "ablation")


def groups() -> dict[str, list[str]]:
    runs = REPO / "runs"
    rest = sorted(p.name for p in runs.iterdir() if p.name not in ("final", "tune", "lambda", "ablation"))
    extra = sorted(p.name for p in (runs / "final").iterdir() if p.name not in ("S_AtoB", "S_BtoA"))
    assert not extra, f"unexpected folders under runs/final: {extra}"
    return {"runs_final_S_AtoB": ["runs/final/S_AtoB"], "runs_final_S_BtoA": ["runs/final/S_BtoA"],
            "runs_tune_lambda_ablation": ["runs/tune", "runs/lambda", "runs/ablation"], "runs_job_logs": [f"runs/{n}" for n in rest]}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def build(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    parts, n_total = [], 0
    for name, paths in groups().items():
        files = [p for q in paths for p in ([REPO / q] if (REPO / q).is_file() else (REPO / q).rglob("*")) if p.is_file()]
        n_total += len(files)
        tgt = out / f"{name}.tar.zst"
        subprocess.run(["tar", "--sort=name", "--owner=0", "--group=0", "--numeric-owner", "-I", "zstd -10 -T8", "-cf", str(tgt), "-C", str(REPO), *paths], check=True)
        size = tgt.stat().st_size
        assert size < LIMIT, f"{tgt.name} is {size} bytes; split the group"
        parts.append(dict(name=tgt.name, bytes=size, sha256=sha256(tgt), contents=paths, n_files=len(files),
                          uncompressed_bytes=sum(p.stat().st_size for p in files)))
        print(tgt.name, size, len(files), flush=True)
    MAN.mkdir(parents=True, exist_ok=True)
    man = dict(created=datetime.now(timezone.utc).isoformat(timespec="seconds"), repository_commit=commit, repository=REPO_SLUG,
               release_tag="runs-v1", n_files=n_total, parts=parts,
               restore="download every part, check `sha256sum -c SHA256SUMS`, then run `tar -I zstd -xf <part>` in the repository root for each part")
    (MAN / "MANIFEST.json").write_text(json.dumps(man, indent=1))
    (MAN / "SHA256SUMS").write_text("".join(f"{p['sha256']}  {p['name']}\n" for p in parts))
    print("written", MAN / "MANIFEST.json")


def api(method: str, url: str, token: str, data: bytes | None = None, ctype: str = "application/json") -> dict:
    req = urllib.request.Request(url, data=data, method=method, headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                                                         "X-GitHub-Api-Version": "2022-11-28", "Content-Type": ctype, "User-Agent": "archive-runs"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read() or b"{}")


def release(tag: str, token: str | None = None) -> dict:
    req = urllib.request.Request(f"https://api.github.com/repos/{REPO_SLUG}/releases/tags/{tag}", headers={"Accept": "application/vnd.github+json", "User-Agent": "archive-runs",
                                                                                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())


def upload(out: Path, tag: str) -> None:
    token = os.environ["GITHUB_TOKEN"]
    man = json.loads((MAN / "MANIFEST.json").read_text())
    for p in man["parts"]:
        assert sha256(out / p["name"]) == p["sha256"], f"{p['name']} does not match the manifest"
    try:
        rel = release(tag, token)
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        body = ("Model checkpoints, saved predictions, tuning studies and job logs (`runs/`) behind every number in `results/registry.jsonl`. "
                "Restore: download every asset, check `sha256sum -c SHA256SUMS`, then `tar -I zstd -xf <part>` in the repository root for each part. "
                f"Parts and contents: `results/runs_archive/MANIFEST.json` (repository commit {man['repository_commit'][:7]}).")
        rel = api("POST", f"https://api.github.com/repos/{REPO_SLUG}/releases", token,
                  json.dumps(dict(tag_name=tag, target_commitish=man["repository_commit"], name=f"Run outputs ({tag})", body=body, draft=False, prerelease=False)).encode())
    have = {x["name"] for x in rel.get("assets", [])}
    up = rel["upload_url"].split("{")[0]
    for name in [p["name"] for p in man["parts"]] + ["SHA256SUMS", "MANIFEST.json"]:
        if name in have:
            print("already uploaded", name); continue
        f = out / name if name.endswith(".zst") else MAN / name
        print("uploading", name, f.stat().st_size, flush=True)
        api("POST", f"{up}?name={name}", token, f.read_bytes(), "application/octet-stream")
    verify(tag)


def verify(tag: str) -> None:
    man = json.loads((MAN / "MANIFEST.json").read_text())
    got = {x["name"]: x["size"] for x in release(tag)["assets"]}
    bad = [p["name"] for p in man["parts"] if got.get(p["name"]) != p["bytes"]]
    print("release", tag, "assets:", len(got), "missing or wrong size:", bad or "none")
    assert not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("build", "upload", "verify")); ap.add_argument("--out", type=Path); ap.add_argument("--tag", default="runs-v1")
    a = ap.parse_args()
    build(a.out) if a.cmd == "build" else upload(a.out, a.tag) if a.cmd == "upload" else verify(a.tag)
