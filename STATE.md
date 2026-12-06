# STATE

## Current phase

Last updated 2026-12-06, 15:00 UTC. Track O, develop on hospital A: all 18 final model variants trained (5 seeds; NEWS2 has no seed). The single final evaluation pass (test split and hospital B) is running; ablations are training. Mirror direction: tuning running (7 of 12 studies done), then an automatic training chain. Track C (credentialed) not started: blocked on the user questions below.

## Completed

- Phase 0, Phase 1 (Track O), all models, evaluation code: see git history up to fa0f537.
- Phase 2/3 tuning, develop on A: 30 trials per model (LR 14-point grid). Validation AUROC 0.62 to 0.82 over all trials; gates pass (`docs/decisions.md` item 18).
- Lambda: LSTM 0.03 (outside tolerance, fallback rule of decision 21), Transformer 0.03 (inside), HR-TGNN 0.01 (outside: validation AUPRC 0.1197 at lambda 0, 0.1140 at 0.01).
- Decisions 23 (learned-graph checks, `scripts/graph_checks.py`; no attribution claim) and 24 (mirror direction: no ablations, stress tests or graph checks).
- `scripts/make_methods_facts.py` (generates `docs/methods_facts.md`; run in Phase 10 and commit).
- Code for Phase 4 (`src/hrtgnn/train/ablations.py`, `scripts/train_ablation.py`, `scripts/evaluate_ablations.py`), Phase 8 runner (`scripts/stress_test.py`), report generator (`scripts/make_report.py`). Dry runs on validation data only.

## Jobs in flight (ckg11, GPUs 3 and 7)

- `final_pass_S_AtoB` (`scripts/final_pass.sh S_AtoB B primary`, GPU 7): predictions on the test split and hospital B under 12 input conditions, `evaluate.py` for both, stress tests, graph checks on the test split. Every step is skipped if its output exists, and a failed step is retried every 2 minutes up to 20 times. The first launch failed at 14:51 with a CUDA out-of-memory error while loading hospital B (shared GPU); its log is `runs/final_pass_S_AtoB/0/stdout.oom1.log`, and the 614 predictions it had saved were reused.
- `sweep_ablation_S_AtoB` (`scripts/sweep.py runs/jobs_ablation_S_AtoB.jsonl --max-jobs 6 --gpus 3,7`): 21 ablation configurations x 3 seeds. `graph_full` (fully connected graph) ran out of memory at the 5,200 MiB budget, so its budget is 14,000 MiB; it starts when a card has that much free, which is likely only after the large mirror tuning studies end. It replaced `chain_train_rest_S_AtoB`, which was stopped after HR-TGNN with L_resp had finished.
- `chain_mirror_S_BtoA` (`scripts/chain_mirror.sh S_BtoA 3,7`): waits for all 12 tuning studies of S_BtoA, runs `make_hparams.py`, stops if a gate fails, **commits `hparams.csv` and `gates_S_BtoA.json` directly on master** (so merge master into `dev` before the next fast-forward), writes job lists, trains lambda selection and all finals.
- Mirror tuning: `sweep_tune_S_BtoA` (7 of 12 studies done at 14:55; mtgnn, grud, raindrop, hrtgnn, stgcn running).
- Other projects of the user load the CPUs heavily (load average above 100 on 2026-12-06); CPU steps are slow.

## Next actions (in order)

1. When `final_pass_S_AtoB` is DONE: `make_report.py S_AtoB`, `make_figures.py S_AtoB`, `make_experimental_log.py S_AtoB`, `REPORT.md`. When the ablation sweep is DONE: `evaluate_ablations.py S_AtoB`, then the report, figures and log again. Commit before each registry write.
2. Mirror direction: when `chain_mirror_S_BtoA` is DONE, `scripts/final_pass.sh S_BtoA A` through `launch.py` (no ablations, stress or graph checks), then the report, figures and experimental log for both tasks.
3. Paper (user request of 2026-12-06: available Claude skills plus PaperOrchestra at `/nas/ckgfs/jaunts/jahin/.tools/paperorchestra`): workspace `paper/workspace`; inputs `idea.md`, `template.tex`, `conference_guidelines.md` are written (guidelines unverified: the journal page needs a sign-in); `experimental_log.md` comes from `make_experimental_log.py` after step 1; verified citation pool `paper/workspace/refs.bib` and `citation_pool.json` from a background literature agent. Then outline, section writing, refinement, claim-evidence audit, simulated review (academic-paper-reviewer), response to reviewers from `docs/reviewer_map.md`. No LaTeX on ckg11; a download of the Tectonic binary was refused by the permission classifier on 2026-12-06, so compiling needs the user's permission or another machine.
4. `docs/methods_facts.md`, `docs/reviewer_map.md`, `REPORT.md`.

Figures are made only by `scripts/make_figures.py` (scientific-figure-making skill API in `src/hrtgnn/figstyle.py`). Development happens in the worktree `../HR-TGNN-dev` (branch `dev`) and is fast-forwarded into `master`, because the registry refuses to write while tracked files are modified.

## Open questions for the user

1. Which credentialed datasets do you hold (MIMIC-III v1.4, eICU-CRD v2.0, HiRID, AmsterdamUMCdb, SICdb), and where will they be placed?
2. Have you confirmed that running Claude Code on this machine is compatible with your data use agreements (PhysioNet credentialed DUA and its LLM policy)? Track C is not touched until the answer is yes.
3. GPUs: cards 3 and 7 are free as of 2026-12-06 and are used for Track O; the other six hold your model servers and are left alone.
4. `configs/clinical_directions.yaml` needs sign-off by a clinician co-author.
5. Deviation to acknowledge: shuffled-label control criterion (`docs/decisions.md` item 17); amendments 18 to 24.

## How to resume

`cd /nas/ckgfs/jaunts/jahin/HR-TGNN && .venv/bin/python -m pytest -q`, then read PLAN.md, this file, and `docs/decisions.md`. Progress: `ls -d runs/final_*/*/DONE | wc -l` and the supervisor logs in `runs/sweep_*/0/stdout.log`.
