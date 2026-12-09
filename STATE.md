# STATE

## Current phase

Last updated 2026-12-08. Track O (PhysioNet/CinC Challenge 2019, Task S) is complete in both directions: develop on hospital A, test on hospital B (`S_AtoB`, with ablations, stress tests and graph checks) and the mirror (`S_BtoA`). Results are summarized in `REPORT.md`; every number is in `results/registry.jsonl`. On 2026-12-08 two post-hoc analyses were added (`docs/decisions.md` items 26 and 27): a same-patient comparison of the two development hospitals (`REPORT.md` section 9) and the no-graph ablation in the mirror direction (`REPORT.md` section 6b). Next phase: the manuscript for PLOS Digital Health. Track C (credentialed data) not started: blocked on the user questions below.

## Completed

- Phases 0 to 9 for Track O in both directions (see `REPORT.md`, `docs/decisions.md` items 1 to 25, `docs/methods_facts.md`).
- Model and project renamed to VarGT (package `vargt`) on 2026-12-07; the internal model identifier `hrtgnn` is kept in the registry, run directories and result files (`docs/decisions.md` item 25).
- Overview schematic (paper Fig 1): `scripts/make_figures.py overview` (`src/vargt/schematic.py`), PLOS figure limits tested in `tests/test_schematic.py`.
- Repository published at https://github.com/Abrar2652/VarGT (history rewritten once before the first push to remove one line from STATE.md; old to new commit hashes in `docs/commit_map.tsv`, which also resolves the `git_commit` field of registry rows written before the rewrite).

- 2026-12-08: gaps closed for the submission. Same-patient comparison (`scripts/crossed_hospital.py`); mirror no-graph ablation (`configs/jobs_ablation_S_BtoA.jsonl`); main figures redrawn at printed size for PLOS (`scripts/make_paper_figures.py`, output `results/figures/main/`, TIFF at 600 dpi, limits tested in `tests/test_paper_figures.py`); the large figures of `scripts/make_figures.py` become supporting figures; TRIPOD+AI evidence map (`docs/tripod_ai_checklist.md`); draft submission statements (`paper/inputs/statements.md`); `runs/` archive (`scripts/archive_runs.py`, manifest in `results/runs_archive/`). The archive was uploaded to the GitHub release `runs-v1` on 2026-12-08 (6 assets, sizes verified against the manifest; two parts downloaded from the public URL passed `sha256sum -c`).

- 2026-12-09: participant flow diagram (Fig 2) and calibration figure (Fig 4) added to `scripts/make_paper_figures.py`; main figures renumbered in citation order: Fig 1 overview, Fig 2 participant flow, Fig 3 discrimination, Fig 4 calibration, Fig 5 same-patient transfer, Fig 6 lead time against alarm burden, Fig 7 ablations.

- 2026-12-09: manuscript drafted for PLOS Digital Health in `paper/manuscript/` (not in git; `build.sh` makes `main.pdf` with figures, `submission/main_submission.pdf` without figures, and `submission/Fig1.tif` to `Fig7.tif`). Drafted by PaperOrchestra (Google reference implementation) with OpenAI gpt-6.2-astra through `paper/orchestra/run_orchestra.py` (Gemini calls routed to OpenAI; the Gemini literature search replaced by the verified citation pool; 17 calls, 1.17M prompt and 74k completion tokens); the pipeline reviewer scored the first draft 7/10 (accept) and its revision 6/10, so the first draft was kept. Then a two-reader claim audit against the evidence: 10 errors corrected (`paper/manuscript/apply_audit_fixes.py`), abstract rewritten at 300 words, `paper/orchestra/check_numbers.py` finds no number outside the evidence. REPORT.md corrected (VarGT developed on B chose focal loss).

## Hosts

Training ran on ckg11 (GPUs 3 and 7); the mirror evaluation and the ablation evaluation ran on ckg08 GPU 0; the mirror no-graph ablation trained on ckg08 GPUs 0 and 3 (2026-12-08). Both share the NAS. No jobs are in flight.

## Next actions (in order)

1. Manuscript: the authors read `paper/manuscript/main.pdf`, fill the author items (names, affiliations, ethics determination, funding, conflicts, patient involvement, license; `[AUTHOR]` and bracketed fields) and decide on the open limitation that hourly AUPRC counts post-onset hours (a pre-onset-only AUPRC would be a new post hoc analysis). Cover letter not yet written.
2. Before submission: fill the author-only items of `docs/tripod_ai_checklist.md` and `paper/inputs/statements.md` (ethics, funding, conflicts, patient involvement, data dates, license, optional Zenodo DOI).

Figures are made only by `scripts/make_figures.py` (scientific-figure-making skill API in `src/vargt/figstyle.py`). Development happens in the worktree `../VarGT-dev` (branch `dev`) and is fast-forwarded into `master`.

## Open questions for the user

1. Which credentialed datasets do you hold (MIMIC-III v1.4, eICU-CRD v2.0, HiRID, AmsterdamUMCdb, SICdb), and where will they be placed?
2. Have you confirmed that running Claude Code on this machine is compatible with your data use agreements (PhysioNet credentialed DUA and its LLM policy)? Track C is not touched until the answer is yes.
3. `configs/clinical_directions.yaml` and `configs/critical_zones.yaml` need sign-off by a clinician co-author.
4. Deviation to acknowledge: shuffled-label control criterion (`docs/decisions.md` item 17); amendments 18 to 25.
5. Target venue: new submission to PLOS Digital Health (user, 2026-12-07). Guidelines read from the official pages are in `paper/workspace/inputs/conference_guidelines.md`; template from the PLOS LaTeX template v3.8.
6. Permission to install a TeX distribution (or compile elsewhere).
7. License for the public repository.

## How to resume

`cd /nas/ckgfs/jaunts/jahin/VarGT && .venv/bin/python -m pytest -q`, then read PLAN.md, this file, `REPORT.md` and `docs/decisions.md`.
