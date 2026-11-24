# CS 441 final project: variable star light-curve classifier (solo)

Goal: classify light curves (time, mag, err) into 6 classes:
RRab, RRc, classical Cepheid, delta Scuti, non-contact EB, contact EB.
Train/validate on OGLE (I band). Test on hand-vetted ZTF (r band) stars from VSX.

Rules
- One feature function (src/varstar/features.py) used for train, test and the app.
- Always use the period found by varstar.period.find_period (data only, never the catalog period) for features.
- Never tune on the test set; model selection uses OGLE cross-validation only.
- Log every test-set evaluation to reports/test_runs.log.
- Cache all downloads; scripts must be safe to rerun.
- Seed = 441 everywhere.
- Metrics: macro-F1, balanced accuracy, confusion matrix.
- Windows machine: use pathlib, no shell-specific commands in Python.
