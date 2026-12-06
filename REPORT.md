# Report: Track O, Task S (PhysioNet/CinC Challenge 2019)

Status 2026-12-07: direction develop on hospital A, test on hospital B (`S_AtoB`) is evaluated; ablations are finishing; the mirror direction (`S_BtoA`) is training. Track C (credentialed data) has not started. Every number below is copied from a generated table in `results/tables/` (named in each section), whose values are in `results/registry.jsonl`. Seed-averaged prediction with a 95% patient-level bootstrap interval unless stated; "significant" means a Holm-adjusted p < 0.05 with the interval of the paired difference excluding zero.

## 1. Discrimination (`discrimination_S_AtoB_test.csv`, `discrimination_S_AtoB_external-B.csv`)

Internal test split (hospital A): HR-TGNN has hourly AUROC 0.763 (0.740, 0.786) and AUPRC 0.094 (0.079, 0.113). It is significantly below XGBoost (AUROC 0.830), MTGNN (0.823), ST-GCN (0.814), MLP (0.809), random forest (0.808), TCN (0.805) and logistic regression (0.799) in AUROC, and below ST-GCN in AUPRC (difference -0.016). It is above Raindrop and NEWS2, and not distinguishable from the LSTM, Transformer and GRU-D. On hospital A, HR-TGNN does not improve on the baselines.

External hospital B: HR-TGNN has AUROC 0.779 (0.766, 0.792) and AUPRC 0.086 (0.076, 0.098). In AUPRC it is significantly above every sequence baseline, Raindrop, logistic regression, MLP, XGBoost (0.073) and random forest (0.073), and not distinguishable from MTGNN (0.090) or ST-GCN (0.080). In AUROC it is significantly below ST-GCN (0.816), XGBoost (0.812), random forest (0.807) and MTGNN (0.804).

Transfer (`internal_vs_external_S_AtoB_external-B.csv`): from hospital A to hospital B, the hourly AUPRC of HR-TGNN changes by -0.008, against -0.042 for the LSTM, -0.036 for XGBoost and -0.023 for MTGNN. HR-TGNN loses less on transfer, but starts lower on hospital A, so the result is "comparable to the best graph baselines on the unseen hospital", not "better".

## 2. Mechanism controls (same tables)

Removing L_resp does not lower discrimination: HR-TGNN without L_resp is significantly higher in internal AUROC (0.779 against 0.763) and in external AUROC by 0.003. L_resp was given lambda 0.01 by the fallback rule because no grid value kept validation AUPRC inside the tolerance (`docs/decisions.md` item 21). Removing the fast path does not change internal discrimination but lowers external AUPRC by 0.010 (0.076 against 0.086, significant) and external AUROC by 0.028.

## 3. Early detection (`alarms_S_AtoB_*.csv`; pre-specified decision rule in `docs/analysis_plan.md` section 3)

Internal test split: at the primary operating points (80% stay-level sensitivity; 1 false alarm per patient-day), the earlier-detection criterion is not met against any trained baseline. HR-TGNN alarms later than XGBoost at 1 false alarm per patient-day (-0.82 h, 95% interval -1.24 to -0.42) later than MTGNN (-0.69 h) and XGBoost (-0.76 h) at 0.5 false alarms per patient-day, and later than TCN, MTGNN, ST-GCN, XGBoost, random forest and MLP at 2 false alarms per patient-day. It is earlier than NEWS2 at 0.5 and 1 false alarm per patient-day (+2.30 h).

External hospital B: thresholds are carried over from validation data, and the models do not stay matched. At the nominal 80% sensitivity point the achieved sensitivity ranges from 0.58 (MLP) to 0.83 (NEWS2), and HR-TGNN reaches 0.72 with 0.96 false alarms per patient-day. The criterion is met against TCN, MTGNN, ST-GCN, XGBoost, logistic regression, MLP and HR-TGNN without L_resp at this point, but each of these models reached a lower false-alarm burden than HR-TGNN (MTGNN 0.69, XGBoost 0.65, ST-GCN 0.56 per patient-day). Because misses count as zero lead time, mean lead time grows with the alarm rate. Figure `lead_vs_false_alarms_S_AtoB_external-B` shows HR-TGNN on the common trend: random forest, at 0.90 false alarms per patient-day, has 5.66 h against 5.46 h for HR-TGNN. At the nominal 1-per-patient-day point, HR-TGNN is not distinguishable from MTGNN (+0.03 h) or XGBoost (+0.11 h) and alarms later than random forest (-0.52 h). These external lead-time differences do not support an earlier-detection claim over the strong baselines.

## 4. Calibration and utility (`calibration_S_AtoB_*.csv`, `utility_S_AtoB_*.csv`, `recalibration_S_AtoB_external-B.csv`)

Raw ECE reflects the class-imbalance option each model chose in tuning (`hparams.csv`): models trained with positive-class weighting or focal loss (LSTM, Transformer, GRU-D, TCN, MTGNN, ST-GCN, Raindrop, MLP) have raw internal ECE 0.11 to 0.27, and models trained without it (HR-TGNN, XGBoost, random forest, logistic regression) 0.002 to 0.009. After Platt scaling fitted on validation data, every model has internal ECE between 0.0016 and 0.0032, HR-TGNN at the top of that range. Calibration is therefore not a distinguishing result. Normalized Challenge utility: internally HR-TGNN 0.359, XGBoost 0.448 (highest); on hospital B HR-TGNN 0.309, ST-GCN 0.339 (highest), XGBoost 0.317, MTGNN 0.304.

## 5. Responsiveness stress tests (`stress_summary_S_AtoB.csv`; input sensitivity, not early detection)

On synthetic deteriorations of physiologic attributes, HR-TGNN raises its risk for 0.459 of seen-attribute cases and 0.658 of unseen-attribute cases, against 0.197 and 0.348 for XGBoost and 0.205 and 0.318 for MTGNN. These proportions are taken at each model's 80%-sensitivity threshold, at which HR-TGNN has 1.30 false alarms per patient-day against 1.08 for XGBoost and 1.06 for MTGNN. HR-TGNN's mean risk increase from normal to critical values is small (0.001), and its monotonicity-violation rate is 0.342 against 0.030 for XGBoost and 0.127 for MTGNN. L_resp does not make HR-TGNN monotone in these tests.

## 6. Learned graph (`results/eval/S_AtoB/graph_checks_test.json`, `docs/decisions.md` item 23)

Stability: across the five seeds, the Spearman correlation of the off-diagonal learned weights averages 0.000 (range -0.058 to 0.073), the Jaccard overlap of the 136 selected edges is 0.073 against 0.065 expected by chance, and no edge is selected in all five seeds. Knockout: disabling the highest-weight edges changes predicted risk more than all 10 random knockouts in 4 of 5 seeds at each fraction, which meets the pre-specified criterion. The effect is very small: at 50% of the edges, the mean absolute risk change is 0.0015 and the AUPRC change -0.0018. The graph that each seed learns carries some information the model uses, but it differs from seed to seed, so no individual learned edge can be interpreted clinically.

## 7. What the paper can and cannot claim

Supported: an architecture that is competitive with the best graph baselines on an unseen hospital in AUPRC, loses less discrimination on transfer than the sequence models, and whose fast path helps on the external hospital. Not supported: higher discrimination than the baselines on the development hospital; earlier detection at a matched alarm burden; any benefit of L_resp for discrimination, lead time or monotonicity; interpretable learned edges. Ablations and the mirror direction may change this list; they are reported when finished.
