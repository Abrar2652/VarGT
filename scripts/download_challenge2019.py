#!/usr/bin/env python
"""Download the open-access PhysioNet/CinC Challenge 2019 training sets A and B (v1.0.0).

Resumable: files already present and non-empty are skipped. Writes MANIFEST.json with
per-set file counts and a SHA-256 over the sorted (name, sha256) pairs as the dataset version stamp.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BASE = "https://physionet.org/files/challenge-2019/1.0.0/training"  # file listing
# PhysioNet open-data mirror on AWS (same files; physionet.org itself redirects file requests)
MIRROR = "https://physionet-open.s3.amazonaws.com/challenge-2019/1.0.0/training"
EXPECTED = {"training_setA": 20336, "training_setB": 20000}


def fetch(url: str, tries: int = 8) -> bytes:
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "python-urllib"}), timeout=60) as r:
                return r.read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 + 3 * i)
    raise RuntimeError


def main(root: Path, workers: int = 32) -> None:
    manifest = {}
    for name, n_expected in EXPECTED.items():
        d = root / name
        d.mkdir(parents=True, exist_ok=True)
        files = sorted(set(re.findall(r'href="(p\d+\.psv)"', fetch(f"{BASE}/{name}/").decode())))
        if len(files) != n_expected:
            sys.exit(f"{name}: listing has {len(files)} files, expected {n_expected}")

        def one(f: str) -> None:
            p = d / f
            if p.exists() and p.stat().st_size > 0:
                return
            data = fetch(f"{MIRROR}/{name}/{f}")
            if not data.startswith(b"HR|"):
                raise RuntimeError(f"{f}: unexpected content")
            tmp = p.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.rename(p)

        with ThreadPoolExecutor(workers) as ex:
            for i, _ in enumerate(ex.map(one, files)):
                if i % 2000 == 0:
                    print(name, i, flush=True)
        h = hashlib.sha256()
        for f in files:
            h.update(f.encode() + hashlib.sha256((d / f).read_bytes()).digest())
        manifest[name] = {"n_files": len(files), "sha256_of_files": h.hexdigest()}
    manifest["source"] = MIRROR
    manifest["version"] = "1.0.0"
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
    print("complete", manifest, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
