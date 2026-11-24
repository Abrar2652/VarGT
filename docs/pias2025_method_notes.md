# Method notes: Pias et al. 2025 (source of the Phase 8 stress tests)

Pias TS, Afrose S, Tuli MD, Trisha IH, Deng X, Nemeroff CB, Yao DD. Low responsiveness of machine learning models to critical or deteriorating health conditions. Commun Med (Lond). 2025;5:62. doi:10.1038/s43856-025-00775-0. Read from the open-access full text (PMC11897252) on 2026-11-24; the text copy is kept outside git under `data/_refs/pias2025/`.

What the Methods state, in the order used here:

- **Tasks and models.** 48-h in-hospital mortality on the MIMIC-III benchmark (21,139 samples, 13.2% deaths) and the eICU benchmark (30,681 samples, 11.5% deaths); 5-year breast and lung cancer survivability on SEER. Mortality models: LSTM, channel-wise LSTM, Transformer, logistic regression, AdaBoost, XGBoost, random forest.
- **Seeds.** Real records of surviving patients whose 48-h mean of each attribute lies in an ideal range (their Supplementary Table 13) and whose per-attribute SD is at most the dataset mean SD (Supplementary Table 14). Five seeds for attribute tests, three other randomly chosen survivors for deterioration tests.
- **Single-attribute variation.** For attribute A: take its observed minimum and maximum in the dataset; for every value in that range with step 1, build a case in which A takes values generated around that value for each of the 48 h (random values using the dataset variance), all other attributes inherited from the seed.
- **Multi-attribute variation.** Two or more attributes changed together: (a) one set of medically correlated attributes from one condition (for example high systolic and diastolic pressure); (b) correlated attributes from several conditions. One set changes systolic and diastolic pressure, glucose, respiratory rate, heart rate, and temperature at once. Six multi-attribute and twelve deteriorating cases were labeled by a physician (Supplementary Tables 7 and 8).
- **Deteriorating time series.** Gradient ascent on the LSTM's loss from a healthy seed, step size 0.001 to 0.2 depending on the attribute (Supplementary Table 9), for one attribute or several at once.
- **Glasgow Coma Scale cases.** All (eye, verbal, motor) combinations for each total, and double-attribute cases.
- **Statistics.** Mean and SD over 9 or 15 trials (3 model instances, each on 3 to 5 test sets); distribution shift of the synthetic sets by the mean per-feature Wasserstein distance.

Not in the article body: the numeric ideal ranges and critical zones (supplementary tables). They must be taken from the supplement or from cited clinical sources and recorded with their source in `configs/critical_zones.yaml`.

How Phase 8 of this project differs, and why: base cases are real stays from the internal test split, as PLAN.md specifies; deterioration is imposed as linear and step trends of fixed length (6, 12, 24 h) instead of gradient ascent on one model, because a trend that does not depend on any model can be applied identically to every model; summaries are tied to each model's operating threshold and false-alarm burden.
