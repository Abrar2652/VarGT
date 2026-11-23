# Reviewer points mapped to outputs

Copied from PLAN.md section 12. The third column is filled in Phase 10 with the file names of the outputs.


| Reviewer point | Where it is addressed | Output files | pending |
|---|---|---|
| R1.1 Are abstract metrics averages; SD; 95% CI | Phase 5, items 4 and 5 | pending |
| R1.5 Develop on one dataset, validate independently on others | Section 1, Phase 7 | pending |
| R2 Not distinguished from existing temporal graph models; needs comparisons and ablations | 2.1 graph baselines, 3.1, 3.2, Phase 4 | pending |
| R2 Responsiveness testing already exists (Pias et al.) | Phase 8 uses it as an evaluation method, credited; the contribution claimed is the model and the event-aligned evidence | pending |
| R2 "LSTMs treat variables independently" is inaccurate | No experiment. Remove the claim; the LSTM baseline here is multivariate | pending |
| R2 Dataset provenance, linkage, cohort counts, endpoint and window definitions | Section 1, Phase 1, data card | pending |
| R2 Patient-level separation, causal preprocessing, future-information leakage | 1.2 item 6, 1.4, 1.5 | pending |
| R2 Nodes described inconsistently; graph construction, edge direction, attention undisclosed | 3.1, `docs/model_spec.md`, ablation 7 | pending |
| R2 Lead time at matched sensitivity or false-alarm burden; calibration; AUPRC; false alarms per patient-day; independent validation | Phases 5, 6, 7 | pending |
| R2 Perturbation surfaces do not show earlier detection | Phase 6 carries the claim; Phase 8 is labelled input sensitivity | pending |
| R2 Activation maps are not faithful explanations | Phase 9 | pending |
| R2 AUROC 0.94 vs 0.98 vs 0.85 across sections | Single registry, generated tables, ablation baseline = headline model | pending |
| R2 Logistic regression accuracy 0.07 | Sanity gates, 2.3 | pending |
| R1.2, 1.3, 1.4, 1.6, R2 unrelated text (tumour MRI, CNN-GNN) | Writing tasks, outside this plan | pending |
