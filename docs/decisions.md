# Decision and deviation log

Entries are dated and append-only. Excluded runs, deviations from `docs/analysis_plan.md`, and interpretations of `PLAN.md` are recorded here.

## 2026-11-23, Phase 0

1. **No scheduler.** The machine has no Slurm. `scripts/launch.py` is used as the site equivalent (PLAN 0.3 rule 1). Details in `docs/cluster.md`.
2. **Cross-references in PLAN.md read by content, not by number.** Rule 0.1.6 cites sanity gates in "section 3.3"; the gates are in 2.3 (3.3 holds the implementation tests), and both are treated as blocking. Section 1.3 cites recalibration in "section 8.3"; it is Phase 7 item 3. Section 3.2 cites responsiveness tests in "Phase 7"; they are Phase 8. Phase 0 step 5 says the analysis plan comes from "sections 6 to 10"; it was written from Phases 5 to 9, the phases that define metrics, operating points, and tests. PLAN.md itself was not edited.
3. **Values the plan leaves open were fixed in `docs/analysis_plan.md` before any data was seen** and are listed in its section 8 for the user's approval at STOP 0: bin count for calibration error, bootstrap seed and p-value formula, the tolerance for tuning lambda, age bands, the minimum events per hospital, the dropout rates for the missingness test, and how lead time is computed under alarm suppression.
4. **Environment.** PyTorch 2.5.1 with CUDA 12.4 wheels was chosen as a stable pairing with PyTorch Geometric 2.8.1 under driver 580. Python 3.12.
5. **No datasets on disk.** A name search (MIMIC, eICU, HiRID, PhysioNet, Challenge 2019, sepsis, AmsterdamUMCdb, SICdb) to depth 3 under `/nas/ckgfs`, `/nas/ckgfs/jaunts`, the home directory, `/data`, and `/scratch` found nothing. Only directory names were inspected.
