# Compute inventory (Phase 0, recorded 2026-11-23)

This is a single shared server, not a scheduled cluster.

| Item | Finding |
|---|---|
| Host | `ckg11`, Ubuntu 22.04.5, kernel 5.15 |
| Scheduler | None. `sbatch`, `squeue`, `sinfo` and environment modules are not installed. Jobs run as detached processes through `scripts/launch.py` |
| Partitions, time limits | Not applicable; no wall-clock limit is enforced |
| CPU, memory | 40 logical cores (Xeon Gold 5215), 755 GB RAM, about 680 GB available at survey time |
| GPUs | 8 x NVIDIA RTX A5000, 24 GB each, driver 580.173.02 (supports CUDA up to 13.0) |
| GPU availability at survey time | All 8 cards were 64% to 94% full with the owner's own model servers from other projects (four `ollama` servers, two two-card `vLLM` servers). Free memory per card was 1.5 to 8.8 GB. No card had room for a training job |
| Other nodes | `ckg08` and `ckg12` timed out on SSH from here; `ckg10` refused key login. None is usable from this session |
| Storage | Repository and data on `/nas/ckgfs` (NFS, 145 TB, 12 TB free, 93% full, shared, no per-user quota reported). Local disk `/` has 340 GB free and can serve as fast scratch for processed tensors |
| Python | System 3.10.12. Project environment: `uv` virtual environment at `.venv`, Python 3.12.13 |
| Deep learning stack | PyTorch 2.5.1 with CUDA 12.4 wheels, PyTorch Geometric 2.8.1; `torch.cuda.is_available()` is true and all 8 devices are visible. Full pins in `environment.lock` |
| Network | `physionet.org` is reachable, so the open Challenge 2019 files can be downloaded here |

## Consequences for the plan

- "Through the scheduler" (PLAN 0.3 rule 1) is met by `scripts/launch.py`: detached process, one directory per job under `runs/<exp>/<seed>/`, `DONE` or `FAILED` marker, skip when already done or running.
- Tuning sweeps need an explicit concurrency cap, since nothing queues jobs. The sweep driver (Phase 2) will run at most N jobs at a time and choose cards by free memory.
- Training cannot start until GPU memory is freed. Preprocessing, tabular baselines, tests, and bootstrap statistics are CPU work and are not blocked.
- Credentialed data placed on `/nas/ckgfs` sits on a file system shared with other groups. Directory permissions must restrict it to the credentialed user (see the open question in `STATE.md`).
