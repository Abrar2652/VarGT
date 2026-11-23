# STATE

Last updated: 2026-11-23. Repository: `/nas/ckgfs/jaunts/jahin/HR-TGNN` on `ckg11`.

## Current phase

Phase 0 (preflight) complete. **Waiting at STOP 0 for the user.** Nothing in Phase 1 has been started; no dataset has been downloaded or opened.

## Completed

- Machine inventory: `docs/cluster.md` (single server, no scheduler, 8 x A5000 all occupied at survey time).
- Dataset search: none of the plan's datasets is on disk (`docs/decisions.md` item 5). `DATA_ROOT` is unset.
- Environment: `.venv` (Python 3.12.13, PyTorch 2.5.1 + CUDA 12.4, PyTorch Geometric 2.8.1), frozen in `environment.lock`.
- Scaffold: layout of PLAN 0.4, `.gitignore` per 0.2, `CLAUDE.md`, results registry (`src/hrtgnn/registry.py`), seeding, job launcher (`scripts/launch.py`), 16 passing tests.
- `docs/analysis_plan.md` written and committed before any data access.

## Jobs in flight

None.

## Open questions for the user (STOP 0)

1. Which credentialed datasets do you hold (MIMIC-III v1.4, eICU-CRD v2.0, HiRID, AmsterdamUMCdb, SICdb), and where will they be placed? Proposed: set `DATA_ROOT` to a directory readable only by you.
2. Have you confirmed that running Claude Code on this machine is compatible with your data use agreements (PhysioNet credentialed DUA and its LLM policy)? Until this is answered yes, Track C is not touched.
3. Do you approve the study design in PLAN section 1 (ReXErr-v1 and the Two-Tiered data dropped; Tasks S, D, M)?
4. Do you approve the values fixed in `docs/analysis_plan.md` section 8?
5. GPUs: every card on `ckg11` is filled by model servers from your other projects. Which of them may be stopped, or which cards or node should training use?

## Next action (after confirmation)

Phase 1.1, Track O: download Challenge 2019 training sets A and B (open access), read the official documentation into `docs/data_card.md`, build the parser, splits, causal preprocessing, and the leakage tests of PLAN 1.5 on synthetic fixtures first.

## How to resume

`cd /nas/ckgfs/jaunts/jahin/HR-TGNN && .venv/bin/python -m pytest`, then read PLAN.md, this file, and `docs/decisions.md`.
