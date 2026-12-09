# TRIPOD+AI checklist: where each item is addressed

Checklist version of 11 January 2024 (Collins GS, Moons KGM, Dhiman P, et al. BMJ 2024;385:e078378, doi:10.1136/bmj-2023-078378), item text from the official checklist PDF at https://www.tripod-statement.org/. This study develops models on one hospital and evaluates them on a held-out split of that hospital and on a second hospital, in both directions, so development (D) and evaluation (E) items both apply. The "Reported on page" column of the official form is filled from the manuscript at submission; this file records the evidence each manuscript passage must draw on.

Status: **evidence ready** = every number and fact exists in the repository; **text** = needs manuscript prose only; **author** = needs information only the authors can give.

| Item | Topic | Where addressed (evidence) | Status |
|---|---|---|---|
| 1 | Title | Must name development and external evaluation, ICU adults, hourly sepsis prediction | text |
| 2 | Abstract | TRIPOD+AI for Abstracts checklist; PLOS limit 300 words | text |
| 3a | Background, rationale, existing models | `paper/literature/` (verified `refs.bib`, `lit_gaps.md`, closest full-text check) | text |
| 3b | Target population, intended purpose and users | Adult ICU patients; hourly risk for ICU clinicians; alarm policy in `docs/analysis_plan.md` section 3 | text |
| 3c | Known health inequalities | Literature on sepsis incidence and outcome by sex and age to be cited; no race or ethnicity variable in the data | text |
| 4 | Objectives (development and validation) | `PLAN.md` section 1; `docs/analysis_plan.md` section 1 | text |
| 5a | Data sources, rationale, representativeness | `docs/data_card.md` (Track O source; set A Beth Israel Deaconess, set B Emory, per Reyna et al. 2020) | evidence ready |
| 5b | Dates of data collection | The dataset page gives no accrual dates; take them from Reyna et al. 2020 or state that they are not published | author |
| 6a | Setting, number and location of centres | Two US academic hospital systems, ICU; `docs/data_card.md` | evidence ready |
| 6b | Eligibility criteria | Every released record is used; record audit in `docs/data_card.md` | evidence ready |
| 6c | Treatments and how handled | Antibiotics and cultures enter only the released Sepsis-3 label definition, not the inputs; state this | text |
| 7 | Pre-processing and quality checks, across groups | `docs/data_card.md` (impossible values, preprocessing, leakage tests); identical rules for every patient | evidence ready |
| 8a | Outcome and horizon, assessment, rationale | `docs/data_card.md` (Sepsis-3, six-hour label shift, onset, 12 h alarm horizon); algorithmic, so identical across groups | evidence ready |
| 8b | Outcome assessors | Not applicable: the label is computed by the Challenge organizers' algorithm | text |
| 8c | Blinding of outcome assessment | Labels were released by the organizers before this study; no assessor | text |
| 9a | Choice of predictors | All 34 time-varying Challenge variables plus age, sex, hospital-to-ICU time and ICU hour; `Unit1`/`Unit2` excluded (`docs/data_card.md`) | evidence ready |
| 9b | Definition and timing of predictors | `docs/data_card.md` (variables, units, hourly grid, causal forward fill) | evidence ready |
| 9c | Predictor assessors | Not applicable (routine measurements) | text |
| 10 | Sample size | Fixed by the released data: internal test 358 and 228 sepsis patients, external 1,142 and 1,790 (`docs/data_card.md`); precision shown by bootstrap intervals; compare with minimum-sample-size guidance for external validation | text |
| 11 | Missing data | Causal forward fill, training-median fill, mask and time-since-observation channels (`docs/data_card.md`); robustness to withheld labs and extra dropout (`results/tables/missingness_*.csv`) | evidence ready |
| 12a | Use of data, partitioning | Patient-level 20% internal test held out first, 80/20 train/validation, other hospital as external test (`results/splits/`) | evidence ready |
| 12b | Handling of predictors | z-scoring on training statistics, window features for tabular models (`docs/methods_facts.md`) | evidence ready |
| 12c | Model type, building steps, tuning, internal validation | `docs/model_spec.md`, `docs/methods_facts.md`, `results/tables/hparams.csv`; Optuna, 30 trials per model, validation AUPRC | evidence ready |
| 12d | Heterogeneity across clusters | Two hospitals, both directions; same-patient comparison of the two development hospitals (`docs/decisions.md` item 26, exploratory) | evidence ready |
| 12e | Performance measures and model comparison | `docs/analysis_plan.md` sections 2 and 3 (AUROC, AUPRC, calibration, alarms, lead time, utility; paired bootstrap, Holm) | evidence ready |
| 12f | Model updating | Logistic recalibration on 10% of external patients, evaluated on the other 90% (`docs/analysis_plan.md` section 4) | evidence ready |
| 12g | How predictions were calculated for evaluation | Saved checkpoints and code; `scripts/train_final.py`, `scripts/predict_condition.py`, `scripts/evaluate.py` | evidence ready |
| 13 | Class imbalance | Tuned choice among none, positive-class weight, focal loss; Platt scaling on validation (`REPORT.md` section 4, `hparams.csv`) | evidence ready |
| 14 | Fairness approaches | None applied; performance reported by age band and sex (`results/eval/*/test.json`, subgroups) | text |
| 15 | Model output and thresholds | Hourly probability; thresholds fixed on validation at matched operating points (`docs/analysis_plan.md` section 3) | evidence ready |
| 16 | Differences between development and evaluation data | `docs/data_card.md` (variable comparison between hospitals, prevalence, missingness) | evidence ready |
| 17 | Ethics approval and consent | Public, de-identified open-access data; state the institution's position (exempt or not human-subjects research) | author |
| 18a | Funding | Entered in the PLOS submission system | author |
| 18b | Conflicts of interest | Entered in the PLOS submission system | author |
| 18c | Protocol | `PLAN.md` and `docs/analysis_plan.md`, committed before any test evaluation (git history and `docs/commit_map.tsv`) | evidence ready |
| 18d | Registration | Not registered in a public registry; the analysis plan's commit time precedes every test evaluation in `results/test_access_log.jsonl` | text |
| 18e | Data availability | Open-access PhysioNet release; patient split files and raw-data checksums in `results/splits/` | evidence ready |
| 18f | Code availability | https://github.com/Abrar2652/VarGT; checkpoints and predictions as release assets (`results/runs_archive/MANIFEST.json`) | evidence ready |
| 19 | Patient and public involvement | State whether there was any | author |
| 20a | Participant flow | Flow diagram `results/figures/main/fig2_participant_flow` (manuscript Fig 2); record audit and split tables in `docs/data_card.md` (counts with and without sepsis per split) | evidence ready |
| 20b | Characteristics per source | `docs/data_card.md` (age, sex, record length, prevalence, missingness per hospital) | evidence ready |
| 20c | Predictor distributions, development against evaluation | `docs/data_card.md` (variable comparison between hospitals); `results/figures/missingness_*` | evidence ready |
| 21 | Participants and events per analysis | `docs/data_card.md` split tables; tuning uses training and validation only | evidence ready |
| 22 | Full model specification | Code, configs, hyperparameters and checkpoints (repository plus release assets) | evidence ready |
| 23a | Performance with intervals, subgroups | `results/tables/discrimination_*`, `calibration_*`, `alarms_*` (manuscript Fig 3 discrimination, Fig 4 calibration); subgroups in `results/eval/*/` | evidence ready |
| 23b | Heterogeneity across clusters | Both directions (`REPORT.md` sections 1 and 7); same-patient comparison (`results/tables/crossed_hospital_*.csv`) | evidence ready |
| 24 | Model updating results | `results/tables/recalibration_*.csv` | evidence ready |
| 25 | Interpretation, fairness, previous studies | `REPORT.md` section 8 (claim limits) | text |
| 26 | Limitations | Two hospitals of one country; set A shares its hospital with MIMIC-III; label from an algorithm; no prospective use; clinician sign-off of stress-test zones pending | text |
| 27a | Poor-quality or unavailable inputs at implementation | Mask channels; missingness robustness tables; impossible-value rule | text |
| 27b | User interaction and expertise | No user input beyond routine charting; alarm policy | text |
| 27c | Next steps | More sites, prospective silent evaluation, alarm-burden-matched comparison | text |
