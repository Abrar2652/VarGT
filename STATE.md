# STATE

## Current phase

Last updated 2026-12-06. Track O, develop on hospital A: tuning finished and gates passed (`results/tables/gates_S_AtoB.json`, `hparams.csv`); final 5-seed training, lambda selection and ablation tuning are running. No test or external prediction has been computed. Track C (credentialed) not started: blocked on the user questions below.

## Completed

- Phase 0, Phase 1 (Track O), all models, evaluation code: see git history up to fa0f537.
- Phase 2/3 tuning, develop on A: 30 trials per model (LR 14-point grid). Validation AUROC 0.62 to 0.82 over all trials; gates pass (`docs/decisions.md` item 18).
- Lambda: LSTM 0.03 (outside tolerance, fallback rule of decision 21), Transformer 0.03, HR-TGNN running.
- Code for Phase 4 (`src/hrtgnn/train/ablations.py`, `scripts/train_ablation.py`, `scripts/evaluate_ablations.py`), Phase 8 runner (`scripts/stress_test.py`), report generator (`scripts/make_report.py`). Dry runs on validation data only.

## Jobs in flight (started 2026-12-06 on ckg11, GPUs 3 and 7)

- `sweep_final_S_AtoB_1`: lambda selection (3 models) and final training of the variants without L_resp (`configs/jobs_final_S_AtoB_1.jsonl`).
- `sweep_final_S_AtoB_2a`: LSTM + L_resp and Transformer + L_resp, 5 seeds.
- `tune_S_AtoB_tsgraph`: 10-trial tuning of the nodes-as-timestamps ablation model.
- Restart any supervisor with `scripts/launch.py --exp <name> --seed 0 -- .venv/bin/python scripts/sweep.py <jobs file> --gpus 3,7` after deleting its `job.json`.

## Next actions (in order)

1. When `runs/lambda_S_AtoB_hrtgnn/0/DONE` exists: rerun `scripts/select_lambda.py S_AtoB hrtgnn` (cached, applies the fallback rule), then run the supervisor on `configs/jobs_final_S_AtoB_2b.jsonl` (HR-TGNN with L_resp, with and without the fast path).
2. Ablations: one job per name in `ablations.runs_needed` and seed 0 to 2 through `scripts/train_ablation.py` (needs steps 1 and the tsgraph tuning).
3. Single final evaluation pass: `predict_condition.py S_AtoB {test,external:B} {clean,vitals_only,dropout25_r0..4,dropout50_r0..4}`, `evaluate.py S_AtoB test`, `evaluate.py S_AtoB external:B`, `evaluate_ablations.py S_AtoB`, `stress_test.py S_AtoB`, `make_report.py S_AtoB`. Commit before each registry write.
4. Mirror direction (develop on B): tabular features, tuning, then steps 1 to 3 with task `S_BtoA`.
5. `docs/methods_facts.md`, `docs/reviewer_map.md`, `REPORT.md`.

Development happens in the worktree `../HR-TGNN-dev` (branch `dev`) and is fast-forwarded into `master`, because the registry refuses to write while tracked files are modified and jobs are writing results.

## Open questions for the user

1. Which credentialed datasets do you hold (MIMIC-III v1.4, eICU-CRD v2.0, HiRID, AmsterdamUMCdb, SICdb), and where will they be placed?
2. Have you confirmed that running Claude Code on this machine is compatible with your data use agreements (PhysioNet credentialed DUA and its LLM policy)? Track C is not touched until the answer is yes.
3. GPUs: cards 3 and 7 are free as of 2026-12-06 and are used for Track O; the other six hold your model servers and are left alone.
4. `configs/clinical_directions.yaml` needs sign-off by a clinician co-author.
5. Deviation to acknowledge: shuffled-label control criterion (`docs/decisions.md` item 17).

## How to resume

`cd /nas/ckgfs/jaunts/jahin/HR-TGNN && .venv/bin/python -m pytest -q`, then read PLAN.md, this file, and `docs/decisions.md`. Progress: `ls -d runs/final_*/*/DONE | wc -l` and the supervisor logs in `runs/sweep_*/0/stdout.log`.
