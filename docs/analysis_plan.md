# Pre-specified analysis plan

Status: written in Phase 0, before any dataset was downloaded or opened. Committed to git before any test-set evaluation (PLAN 0.1 rule 5). Any later change is recorded in `docs/decisions.md` as a deviation, with date and reason. Source: PLAN.md Phases 5 to 9 and sections 1 to 3.

## 1. Tasks, data roles, and units of analysis

| Task | Prediction | Development | Internal test | External test |
|---|---|---|---|---|
| S | Hourly sepsis label, Challenge 2019 | Hospital A train and validation | Held-out 20% of A | All of hospital B. The mirror direction (develop on B, test on A) is run as a second, separate experiment |
| D (primary, credentialed) | At each hour t >= 4, death in the ICU within (t, t + 24 h] | MIMIC-III v1.4 train and validation | MIMIC-III test (20% of patients) | eICU-CRD v2.0, plus a third dataset if available |
| M (secondary) | In-hospital death from the first 48 h | MIMIC-III | MIMIC-III test | eICU-CRD |

- Each task is trained separately. No pooled training.
- Splits are by patient. The unit of resampling in every bootstrap is the patient, so all hours and all stays of a patient move together.
- Test and external data are evaluated once, after all configurations are frozen. Model selection, early stopping, thresholds, and calibration fitting use training and validation data only.
- Every model in PLAN 2.1 and 3.2 is evaluated with the same code path. No model, seed, or dataset is dropped from a table; an excluded run is logged with its reason.

## 2. Discrimination and calibration (PLAN Phase 5)

1. Discrimination: AUROC and AUPRC, with label prevalence printed beside every AUPRC.
2. Threshold metrics: sensitivity, specificity, PPV, NPV, F1, accuracy, and the confusion matrix, at two thresholds fixed on the validation set: the one that maximizes F1 and the one that gives 80% sensitivity.
3. Calibration: Brier score, expected calibration error, calibration slope and intercept (logistic regression of the outcome on the logit of predicted risk), reliability diagrams.
4. Hourly tasks (S, D) are reported at instance level (every patient-hour) and at stay level (maximum risk over the stay against whether the stay had the event).
5. Uncertainty: mean and SD across the 5 seeds for every metric; 95% confidence interval from a patient-level cluster bootstrap with 2,000 resamples of the seed-averaged predictions (percentile interval).
6. Comparisons: HR-TGNN against each baseline by paired patient-level bootstrap of the difference in AUROC and in AUPRC (same resampled patients for both models), with 95% interval and two-sided p-value, Holm-corrected across baselines within each task and dataset. Task M also gets the DeLong test. No t-tests across seeds.

## 3. Early-warning evaluation (PLAN Phase 6). This phase alone carries the "earlier detection" claim

Alarm policy:
- An alarm fires at hour t when risk >= tau. After an alarm, further alarms are suppressed for 6 h. Sensitivity analysis: 1 h and 12 h.
- True alarm: the event occurs within the horizon after the alarm. Task D: 24 h. Task S: the window of the official Challenge utility function, copied into `docs/data_card.md` from the official documentation in Phase 1, before any model is trained.
- False alarm: any other alarm. False alarms per patient-day = false alarms / total monitored patient-days over all patients.
- Alarms after the event time are ignored.

Lead time:
- For each event stay, lead time = event time minus time of the first true alarm, looking back at most 48 h. An event with no true alarm is a miss.
- Reported: miss rate; lead-time distribution among detected events; lead-time distribution with misses counted as zero.
- Event-aligned risk trajectories: mean predicted risk with interval from 48 h before the event to the event, per model, with time-matched trajectories from non-event stays.

Matched operating points (thresholds chosen per model on validation, applied to test; the values actually achieved on test are reported):
- (a) stay-level sensitivity 0.80 (primary), also 0.70 and 0.90: compare lead time and false alarms per patient-day;
- (b) false-alarm burden 1 per patient-day (primary), also 0.5 and 2: compare sensitivity and lead time.

Outputs and tests:
- One table per operating point: sensitivity, PPV, false alarms per patient-day, median lead time with IQR, miss rate, every model.
- Fraction of events detected at least k hours ahead, k = 0 to 48.
- Paired lead-time difference, HR-TGNN minus each baseline on the same event stays (misses as zero): patient-level bootstrap 95% interval and Wilcoxon signed-rank test, Holm-corrected across baselines.
- Task S: the official Challenge utility score.

Decision rule: the manuscript states "earlier detection" only for a comparison whose paired lead-time difference has a 95% interval excluding zero at a matched operating point, and states it with the number of hours and the false-alarm burden. Internal and external data are judged separately. If the interval includes zero, the manuscript says so.

## 4. External validation (PLAN Phase 7)

1. Frozen models (all seeds), frozen preprocessing statistics, frozen thresholds. No refitting.
2. Everything in sections 2 and 3 is reported on each external dataset beside the internal result, with the change in each metric.
3. Recalibration, labeled as such and reported separately: intercept and slope fitted on a random 10% of external patients, evaluated on the other 90%.
4. Subgroups, internal and external: age band, sex; for eICU, the distribution of per-hospital AUROC. Cells under 10 are suppressed.
5. Missingness robustness: labs withheld at inference (vitals only), and extra random dropout of observations.

## 5. Responsiveness stress tests (PLAN Phase 8). These measure input sensitivity and are never described as early detection

Method after Pias et al. 2025 (doi:10.1038/s43856-025-00775-0), credited as the source; its Methods are read before the test cases are built. Base cases are real stays from the internal test split. All trained models are tested.

1. Single-attribute sweeps across the plausibility range.
2. Multi-attribute sweeps of clinically meaningful pairs on a grid.
3. Deteriorating time series: linear and step trends toward the critical zone over the last 6, 12, and 24 h; single and combined variables.
4. Critical-zone cases from `configs/critical_zones.yaml` (ranges with sources; clinician sign-off requested).

Summaries per model with bootstrap intervals: recognized rate (share of critical-zone and deteriorating cases above the model's operating threshold, which is the threshold for 80% stay-level sensitivity); mean risk increase from normal to critical; monotonicity violation rate; hours from trend onset to threshold crossing. Results are split into perturbation types used by L_resp in training and types never used, and shown beside each model's false-alarm burden from section 3.

## 6. Mechanism controls and ablations (PLAN 3.2 and Phase 4)

- LSTM + L_resp and Transformer + L_resp; HR-TGNN without L_resp; HR-TGNN without the fast path. These rows appear in every Phase 5, 6, and 8 table.
- Ablations on Task D and Task S, 3 seeds, hyperparameters of the full model unless capacity changes. The "full model" row is the headline model itself (seeds 0 to 2 of its 5), not a separate run.

## 7. Explanation checks (PLAN Phase 9, optional)

Integrated gradients with deletion and insertion curves against random attribution; across-seed rank correlation of learned edge weights; edge knockout against random edges. A failed check is reported as failed.

## 8. Values fixed here because PLAN.md leaves them open (for approval at STOP 0)

| Item | Value |
|---|---|
| Expected calibration error | 10 equal-width bins on [0, 1], bin-size weighted |
| Bootstrap | 2,000 resamples, generator seed 20261123, percentile intervals; the same resample indices are used for every model on a dataset |
| Bootstrap p-value for a difference d | two-sided: 2 * min(share of resampled d <= 0, share >= 0), floor 1/2,001 |
| Family for Holm correction | all baselines compared with HR-TGNN, within one task, one dataset, one metric |
| Seeds | 0 to 4 for final models, 0 to 2 for ablations; tuning uses seed 0 |
| Tolerance for tuning lambda of L_resp | validation AUPRC may fall by at most 0.005 absolute and validation ECE may rise by at most 0.01 relative to lambda = 0; the largest lambda inside the tolerance is chosen |
| Lead time under suppression | the first true alarm is found on the alarm sequence after the 6 h suppression rule is applied |
| Matched thresholds | chosen on validation by search over the model's validation risk values; when no threshold reaches the target, the nearest achievable point is used and flagged |
| Age bands | 18 to 44, 45 to 64, 65 to 79, 80 and over |
| Per-hospital AUROC (eICU) | hospitals with at least 20 event stays and 20 non-event stays |
| Random observation dropout | additional 25% and 50% of observed values removed at inference, 5 repetitions |
| Recalibration split | patient-level, generator seed 20261123 |
| Primary metric for tuning and early stopping | validation AUPRC (instance level for S and D) |

## 9. What is not claimed

No number, figure, or conclusion from the earlier manuscript is a target. A result that favors a baseline is reported as it stands.

## 10. Amendments made before any test-set evaluation

Dated 2026-11-24. No test or external prediction had been computed. Reasons are in `docs/decisions.md`, items 9 to 17.

1. Task S event time is the first positive label plus 6 h (the official scorer's onset); the alarm horizon is 12 h.
2. Lead time, primary definition: event time minus the hour of the first true alarm, so it is at most the horizon. Secondary definition (48 h look-back): an alarm between 48 h and the horizon before the event counts as a detection and not as a false alarm; both are reported, and the decision rule in section 3 uses the primary definition.
3. Monitored time of an event stay ends at the event; an alarm at the event hour or later is ignored.
4. Task S also reports the official normalized utility, computed with the official code. Its threshold is the one that maximizes utility on the validation set.
5. A variable never observed in the development training split is always missing for that direction (EtCO2 when developing on hospital A).
6. Shuffled-label control: criterion amended as in `docs/decisions.md` item 17.
7. Instance-level bootstrap intervals for AUROC and AUPRC are computed with patient multiplicities as row weights, which is the same resampling without re-sorting.

Dated 2026-12-06. No test or external prediction had been computed. Reasons are in `docs/decisions.md`, items 18 to 24.

8. Ablation feature groups, the reduced tuning budget of the nodes-as-timestamps model, and the splits on which ablations are reported are fixed as in `docs/decisions.md` item 19.
9. Stress tests use 100 base stays; the split into perturbation types used and never used by L_resp is fixed as in `docs/decisions.md` item 20.
10. Lambda of L_resp when no grid value is inside the tolerance: the grid value with the highest validation AUPRC, flagged as outside the tolerance (`docs/decisions.md` item 21).
11. Stress tests also report recognition among cases below the threshold before the change (`docs/decisions.md` item 22).
12. Explanation checks are limited to the learned graph (stability across seeds and edge knockout); no attribution claim is made (`docs/decisions.md` item 23).
13. The mirror direction has no ablations, stress tests or graph checks (`docs/decisions.md` item 24).
