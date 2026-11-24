# STATE

Last updated: 2026-11-24. Repository: `/nas/ckgfs/jaunts/jahin/HR-TGNN` on `ckg11`.

## Current phase

Track O (open Challenge 2019 data), Phase 2 and Phase 3 tuning in flight for the primary direction (develop on hospital A, external test on B). Track C (credentialed) not started: blocked on the two user questions below.

## Completed

- Phase 0: inventory, environment, scaffold, analysis plan (commit 19f7983).
- Phase 1.1 and 1.4, Track O: 40,336 patient files downloaded and hashed; parser, patient-level splits for both directions (written once), causal preprocessing, training-split statistics and variable graphs; `docs/data_card.md` generated.
- Phase 1.5 on real data (`results/tables/track_o_leakage_tests.json`): patient disjointness, future-invariance of inputs, label audit pass. Shuffled-label control: literal criterion not met on single runs, investigated over 5 seeds, no leak (`docs/decisions.md` item 17).
- Models: LSTM, GRU-D, causal TCN, causal Transformer, ST-GCN-style, MTGNN (causal adaptation), Raindrop (causal adaptation), HR-TGNN v1 (`docs/model_spec.md`); logistic regression, random forest, XGBoost, MLP, NEWS2. Implementation tests of PLAN 3.3 pass for all.
- Evaluation code with unit tests: discrimination, thresholds, calibration, alarm policy and lead time, patient-level bootstrap, Holm, official Challenge utility, the Phase 5/6 pipeline (`src/hrtgnn/eval/pipeline.py`), the gated prediction script (`scripts/predict_condition.py`), the metric script (`scripts/evaluate.py`), and the Phase 8 stress-test generator (`src/hrtgnn/responsiveness/stress.py`, method notes in `docs/pias2025_method_notes.md`). Not yet run on real predictions.
- Scripts ready for after tuning: `scripts/select_lambda.py`, `scripts/train_final.py` (variants in `src/hrtgnn/train/variants.py`). Still to write: ablation definitions (Phase 4), the stress-test runner, `scripts/make_report.py` (figures use `src/hrtgnn/figstyle.py`).

## Jobs in flight (started 2026-11-24)

All are detached and resumable; each writes `runs/<exp>/0/stdout.log` and a `DONE` or `FAILED` marker. Optuna studies are in `runs/tune/S_AtoB/<model>/study.db`; trial tables are exported to `results/tables/tuning_S_AtoB_<model>.csv`.

- `sweep_tune_S_AtoB`: supervisor for `tune_S_AtoB_{hrtgnn,mtgnn,lstm,grud,tcn,transformer,stgcn,raindrop,mlp}` on GPUs 0, 4, 5, 6 in the memory left free by the user's model servers. Restart: `OMP_NUM_THREADS=4 .venv/bin/python scripts/launch.py --exp sweep_tune_S_AtoB --seed 0 -- .venv/bin/python scripts/sweep.py configs/jobs_tune_S_AtoB.jsonl --max-jobs 7 --gpus 0,4,5,6 --headroom 300` (delete `runs/sweep_tune_S_AtoB/0/job.json` first if the old process is gone).
- `tune_S_AtoB_lr`, `tune_S_AtoB_xgb`, `tune_S_AtoB_rf`: CPU.

## Next actions

1. When tuning finishes: check sanity gates (PLAN 2.3), export `results/tables/hparams.csv`, report validation results (STOP 2 report).
2. Choose lambda for L_resp by the tolerance rule; train LSTM + L_resp and Transformer + L_resp, HR-TGNN without L_resp and without the fast path.
3. Retrain every best configuration with 5 seeds; write validation metrics to the registry.
4. Phase 4 ablations (3 seeds), then the single test and external evaluation (Phases 5 to 7), stress tests (Phase 8), report.
5. Mirror direction (develop on B, test on A): `scripts/build_graphs.py S_BtoA` is done; tabular features and tuning are not started.

## Open questions for the user

1. Which credentialed datasets do you hold (MIMIC-III v1.4, eICU-CRD v2.0, HiRID, AmsterdamUMCdb, SICdb), and where will they be placed?
2. Have you confirmed that running Claude Code on this machine is compatible with your data use agreements (PhysioNet credentialed DUA and its LLM policy)? Track C is not touched until the answer is yes.
3. GPUs: every card is 64% to 94% full with model servers from your other projects. Track O fits in what is left, slowly. May any of them be stopped?
4. `configs/clinical_directions.yaml` needs sign-off by a clinician co-author.
5. Deviation to acknowledge: shuffled-label control criterion (`docs/decisions.md` item 17).

## How to resume

`cd /nas/ckgfs/jaunts/jahin/HR-TGNN && .venv/bin/python -m pytest -q`, then read PLAN.md, this file, and `docs/decisions.md`. Progress of tuning: `grep -c '^trial' runs/tune_S_AtoB_*/0/stdout.log`.
