# VarGT: hourly sepsis prediction with a temporal graph over physiological variables

Code for a pre-registered, two-hospital evaluation of VarGT (Variable-Graph Temporal network) against twelve comparison models on the open PhysioNet/Computing in Cardiology Challenge 2019 data (task: hourly sepsis prediction; develop on hospital A and test externally on hospital B, and the mirror direction).

## Contents

- `src/hrtgnn/`: data processing, models (VarGT and baselines), training, evaluation metrics, alarm policy, stress tests, results registry.
- `scripts/`: entry points, in pipeline order: `download_challenge2019.py`, `build_track_o.py`, `check_track_o.py`, `build_graphs.py`, `make_data_card.py`; tuning (`tune.py`, `tune_tabular.py`, `sweep.py` with `configs/jobs_tune_*.jsonl`, `make_hparams.py`); final training (`select_lambda.py`, `train_final.py`, `make_jobs_final.py`); evaluation (`final_pass.sh`, `predict_condition.py`, `evaluate.py`, `stress_test.py`, `graph_checks.py`, `train_ablation.py`, `evaluate_ablations.py`); outputs (`make_report.py`, `make_figures.py`, `make_methods_facts.py`). Each script states its usage in its docstring.
- `configs/`: search spaces, clinical directions and critical zones, variable ranges, and the job lists that were run.
- `docs/`: pre-specified analysis plan (`analysis_plan.md`), data card, model specification, decisions and deviations (`decisions.md`), methods facts, reviewer map.
- `results/`: generated tables and figures. Every number comes from `results/registry.jsonl`, which the scripts append to with the git commit, configuration hash, seed and dataset version.
- `tests/`: unit tests for every data transform and metric, with synthetic fixtures.
- `PLAN.md`: the experiment plan; `STATE.md`: progress log; `REPORT.md`: summary of results.

## Reproducing

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.in -e .   # exact versions: environment.lock
.venv/bin/python -m pytest -q
.venv/bin/python scripts/download_challenge2019.py data/challenge2019   # open-access data (data/ is gitignored)
```

Long jobs are started with `scripts/launch.py` (detached, resumable, one directory per job under `runs/`, with a `DONE` or `FAILED` marker). The order of the full run and the decisions taken along the way are recorded in `STATE.md` and `docs/decisions.md`.

## Data

The Challenge 2019 data are open access (https://physionet.org/content/challenge-2019/). No patient-level data are stored in this repository. The vendored files in `src/hrtgnn/vendor/` keep their original licenses (`LICENSE_*.txt`).

## Model identifier

The model was renamed from its earlier name on 2026-12-07 (`docs/decisions.md` item 25). Its internal identifier in the registry, run directories and result files remains `hrtgnn` (variants `hrtgnn_no_lresp`, `hrtgnn_no_fast`, `hrtgnn_no_fast_no_lresp`); tables and figures print it as VarGT.

## Commit references in the registry

Registry rows record the git commit that produced them. The history was rewritten once, before the first public push, to remove one line from an internal progress note; no code or result changed. `docs/commit_map.tsv` maps every earlier commit hash to its rewritten one, so the `git_commit` field of rows written before the rewrite can be resolved.

## Patient splits and data version

`results/splits/` holds the patient-level split files used for every result (`split_devA.json`, `split_devB.json`, seed 20261123) and the checksums of the downloaded Challenge 2019 files (`challenge2019_raw_MANIFEST.json`). `scripts/build_track_o.py` writes the splits to `data/challenge2019/processed/`; compare them with these copies (`SHA256SUMS`) after a rebuild.

## Checkpoints and saved predictions

`runs/` (model checkpoints, saved predictions on every split, tuning studies and job logs behind every number in the registry) is not in the git history; it is attached to the GitHub release `runs-v1` of this repository as a few `.tar.zst` parts. `results/runs_archive/MANIFEST.json` lists each part with its size, checksum, contents and file count. To restore, download every asset of the release into the repository root, then run `sha256sum -c SHA256SUMS` and `tar -I zstd -xf <part>` for each part. With `runs/` restored, every table and figure can be regenerated from the saved predictions without retraining (`scripts/evaluate.py`, `scripts/make_report.py`, `scripts/make_figures.py`, `scripts/make_paper_figures.py`). The archive is built and uploaded with `scripts/archive_runs.py`.
