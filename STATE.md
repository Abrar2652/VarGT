# STATE

## Current phase

Last updated 2026-12-07, 04:30 UTC. Track O, develop on hospital A (`S_AtoB`): fully evaluated (test split and hospital B, ablations, stress tests, graph checks); tables, figures, experimental log and `REPORT.md` are up to date. Mirror direction (`S_BtoA`): tuning, gates, lambda selection and all 18 final model variants done; the single final evaluation pass is running. Track C (credentialed) not started: blocked on the user questions below.

## Completed

- Phase 0, Phase 1 (Track O), all models, evaluation code: see git history up to fa0f537.
- Develop on A: tuning (30 trials per model, LR 14-point grid; gates pass, `docs/decisions.md` item 18); lambda LSTM 0.03 (outside tolerance, fallback of decision 21), Transformer 0.03 (inside), HR-TGNN 0.01 (outside); finals (5 seeds); `final_pass_S_AtoB` (test, hospital B, stress tests, graph checks); ablations (21 configurations x 3 seeds, `evaluate_ablations.py` run on ckg08 GPU 0); `make_report.py`, `make_figures.py`, `make_experimental_log.py`, `REPORT.md` sections 1 to 7.
- Mirror direction: tuning (12 studies), gates pass (`results/tables/gates_S_BtoA.json`, committed by the chain as b0d16be on master), lambda HR-TGNN 0.01 (outside tolerance), LSTM 0.03 (outside), Transformer 0.3 (inside); 18 final variants trained, no permanent failures (`runs/chain_mirror_S_BtoA/0/stdout.log`).
- Decisions 23 (learned-graph checks; no attribution claim) and 24 (mirror direction: no ablations, stress tests or graph checks).
- PaperOrchestra pre-flight on `paper/workspace/inputs` passes (warnings: template `\section*`, dataset-alignment heuristics).

## Hosts

Jobs up to 2026-12-06 ran on ckg11 (GPUs 3 and 7). This session runs on ckg08 (4x Quadro RTX 8000; ckg11 is not reachable by ssh from here, but both share the NAS, so markers and logs are visible). Other users' jobs share the ckg08 GPUs; they are left alone.

## Jobs in flight

- `final_pass_S_BtoA` (ckg08, GPU 0, started 04:20 UTC on 2026-12-07): `scripts/final_pass.sh S_BtoA A`, predictions on the test split and hospital A under 12 input conditions, then `evaluate.py` for both. Resumable; each step is skipped if its output exists.

## Next actions (in order)

1. When `final_pass_S_BtoA` is DONE: `make_report.py S_AtoB S_BtoA`, `make_figures.py S_AtoB S_BtoA`, `make_experimental_log.py S_AtoB S_BtoA`, mirror section in `REPORT.md`, `make_methods_facts.py S_AtoB S_BtoA` and commit `docs/methods_facts.md`. Commit before each registry write.
2. Paper (user request of 2026-12-06: available Claude skills plus PaperOrchestra at `/nas/ckgfs/jaunts/jahin/.tools/paperorchestra`), workspace `paper/workspace`: outline, plotting plan mapped to existing `results/figures/*`, literature from `refs.bib`, `lit_gaps.md`, `cache/closest_fulltext_check.md`, section writing with the gates, refinement, claim-evidence audit, simulated review (academic-paper-reviewer), response to reviewers from `docs/reviewer_map.md`. Proposed framing (user has not objected): a pre-registered two-hospital test with mostly negative results at matched alarm rates. No LaTeX compiler on ckg08/ckg11 (Tectonic download refused on 2026-12-06).

Figures are made only by `scripts/make_figures.py` (scientific-figure-making skill API in `src/hrtgnn/figstyle.py`). Development happens in the worktree `../HR-TGNN-dev` (branch `dev`) and is fast-forwarded into `master`, because the registry refuses to write while tracked files are modified.

## Open questions for the user

1. Which credentialed datasets do you hold (MIMIC-III v1.4, eICU-CRD v2.0, HiRID, AmsterdamUMCdb, SICdb), and where will they be placed?
2. Have you confirmed that running Claude Code on this machine is compatible with your data use agreements (PhysioNet credentialed DUA and its LLM policy)? Track C is not touched until the answer is yes.
3. `configs/clinical_directions.yaml` and `configs/critical_zones.yaml` need sign-off by a clinician co-author.
4. Deviation to acknowledge: shuffled-label control criterion (`docs/decisions.md` item 17); amendments 18 to 24.
6. Target venue: new submission to PLOS Digital Health (user, 2026-12-07; the old version went to npj Cardiovascular Health). Guidelines read from the official pages on 2026-12-07 are in `paper/workspace/inputs/conference_guidelines.md`; template `inputs/template.tex` from the PLOS LaTeX template v3.8.
7. Permission to install a TeX distribution (or compile elsewhere).

## How to resume

`cd /nas/ckgfs/jaunts/jahin/HR-TGNN && .venv/bin/python -m pytest -q`, then read PLAN.md, this file, and `docs/decisions.md`. Progress: `ls -d runs/final_*/*/DONE | wc -l` and `runs/final_pass_S_BtoA/0/stdout.log`.
