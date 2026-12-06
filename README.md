# Variable-star light-curve classifier (CS 441, Fall 2026)

Classifies a periodic variable-star light curve (time, magnitude, error) into one of six classes:
RRab, RRc, classical Cepheid (DCEP), delta Scuti (DSCT), non-contact eclipsing binary (EB_NC) and
contact eclipsing binary (EB_C).

The model is trained and cross-validated on I-band light curves from **OGLE-IV** and tested once on
**705 hand-vetted r-band light curves from ZTF**, labelled with types from the AAVSO **VSX** catalogue.
The two surveys differ in filter, cadence, number of points and noise, so most of the work went into a
period search and features that survive that domain shift.

| Result | Value |
| --- | --- |
| ZTF test macro-F1 (single logged run) | **0.918** (bootstrap 95% interval 0.899–0.937) |
| ZTF test balanced accuracy / accuracy | 0.915 / 0.913 (644 of 705) |
| OGLE cross-validation macro-F1 on ZTF-like rows | 0.947 ± 0.004 |
| Period recovery on held-out OGLE stars (within 1%) | 92.5% (plain Lomb-Scargle peak: 63%) |

Solo project by William King (UIUC). 

## Quick start

Tested on Windows 11 with Python 3.14.4. Other platforms should work; replace `.venv/Scripts/python`
with `.venv/bin/python`.

```
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python -m pip install -e .
```

Versions used: numpy 2.5.5, pandas 3.1.1, scipy 1.18.1, astropy 8.0.3, scikit-learn 1.9.1,
streamlit 1.67.0. **scikit-learn must be 1.9.1** to load the saved model; the app checks this and says so
if it differs.

The trained model, the feature tables and the test-set vetting decisions are committed, so the three
commands below work straight after installing, with no downloads:

```
# Tests (39, under a minute; includes the frozen model on the six app examples)
.venv/Scripts/python -I -m pytest -q

# The app, opens at http://localhost:8501
.venv/Scripts/python -I -m streamlit run app/app.py

# Statistics of the logged test run (reads stored results; does not load the model)
.venv/Scripts/python -I scripts/15_posthoc_test_analysis.py
```

## The app

`app/app.py` is a Streamlit page; its logic is in `src/varstar/predict.py` so it can be unit-tested.

- **Input:** a CSV or text file of time (days), magnitude and error, with or without a header. ZTF
  light-curve tables downloaded from IRSA work as is (r band kept, flagged rows dropped). Without an error
  column, 0.02 mag is assumed. The sidebar offers six examples, one per class; these are OGLE
  **training** stars, so they show the plumbing, not generalisation.
- **Output:** class probabilities, the period found (and the period before the half-period doubling step),
  the raw and folded light curve, all 33 features with their training ranges, and a CSV download.
- **Cautions** when the top probability is below 60%, when a feature is outside the training range, or when
  the light curve has more nights than 95% of training curves (where the ZTF test went wrong). The ZTF
  test precision and recall of the predicted class are always shown.
- **Demo input:** `app/demo_inputs/synthetic_dense_EB_C.csv` is a synthetic light curve (not a real star):
  a contact binary on a dense ZTF-like cadence (416 nights), made to show the many-nights caution. Upload it
  in the sidebar; `app/demo_inputs/make_synthetic.py` regenerates it (seed 441).

## How it works

1. **Period search** (`src/varstar/period.py`): Lomb-Scargle and box least-squares candidates, model
   selection by BIC, and a test for whether to double the period (eclipsing binaries are often found at
   half their true period). The catalogue period is never used for features.
2. **Features** (`src/varstar/features.py`): one function, `extract_features`, used for training, testing
   and the app. 33 survey-independent features (Fourier shape, amplitude ratios, eclipse depths, evidence
   statistics); the model uses 26. Each night of observations is weighted once (`cadence.py`).
3. **ZTF-like augmentation** (`src/varstar/augment.py`): each OGLE light curve gets two degraded copies
   resampled to real ZTF cadence and noise, so training covers sparser data.
4. **Model selection** on OGLE 5-fold cross-validation only: 26 configurations from seven model families,
   plus ablations. The selected model is HistGradientBoosting (lr 0.05, 31 leaves, l2 1) with temperature
   scaling, saved in `models/classifier.joblib` with metadata in `models/classifier.json`.
5. **Test set**: VSX stars of the six types in the ZTF sky, drawn with a fixed seed, with any star within
   2″ of a training star removed, then checked by eye against folded light curves (708 accepted; 3 had
   too few usable points, leaving 705). The frozen model was evaluated on it once.

## Test protocol

- Model selection used OGLE cross-validation only; nothing from the test results was used to change the model.
- The model was trained from commit `0af5df4` and frozen before the test set was evaluated.
- Every evaluation of the test set is logged to `reports/test_runs.log`, which holds exactly one run
  (27 Nov 2026, macro-F1 0.918). `scripts/12_evaluate_test.py` refuses to run without `--confirm "<reason>"`
  and appends to the log before printing any metric. **Please don't rerun it**, since that adds a log entry.
- Seed 441 everywhere.

## Rebuilding from scratch

The numbered scripts in `scripts/` rebuild everything in order. Each caches its downloads and is safe to
rerun. A full rebuild downloads well over 1 GB from OGLE, VSX and IRSA (the OGLE eclipsing-binary archive alone is 929 MB) and takes many hours (about 2 h for
features on 16 cores, 1.5 h of rate-limited VSX queries).

| Script | Purpose | Main output |
| --- | --- | --- |
| `01_fetch_ogle.py` | Smoke test: one class, 20 stars, folded plot | `data/interim/ogle_smoke_*.csv` |
| `02_check_periods.py` | Evaluate and tune the period search on OGLE | `reports/period_check_run.log`, `period_fix_*.png` |
| `03_sample_ogle.py` | Draw the training sample (1,600 per class, seed 441) | `data/interim/ogle_sample.parquet` |
| `04_vsx_overlap.py` | Cross-match training stars with VSX (leakage guard) | `data/interim/test_exclusion.parquet` |
| `05_build_features.py` | Features for each star plus two ZTF-like copies | `data/processed/ogle_features.parquet` |
| `06_feature_report.py` | Period recovery, feature stability, sanity baseline | `reports/phase1_summary.md` |
| `07_augmentation_figure.py` | Augmentation illustration | `reports/figures/phase1_augmentation_example.png` |
| `08_model_selection.py` | Model comparison, ablations, calibration, final model | `reports/phase2_*`, `models/classifier.*` |
| `09_ztf_candidates.py` | Test step 1: VSX candidates, leakage veto, seeded draw | `data/interim/ztf_candidates.parquet` |
| `10_ztf_fetch.py` | Test step 2: download ZTF light curves, vetting pages | `data/interim/ztf_vetting/` |
| `11_ztf_features.py` | Test step 3: features for accepted stars | `data/processed/ztf_features.parquet` |
| `12_evaluate_test.py` | Final test evaluation (logged; see above) | `reports/test_runs.log`, `reports/test_run_*.md` |
| `13_ztf_cadence_reference.py` | Real ZTF cadence from a separate reference set (times only) | `reports/figures/cadence_reference.png` |
| `14_dense_night_check.py` | Diagnostic: effect of densely sampled nights | `reports/dense_night_check.md` |
| `15_posthoc_test_analysis.py` | Post-hoc statistics of the logged run | `reports/posthoc_test_analysis.md` |

Rerunning `08_model_selection.py` retrains the model; it marks the result as frozen only on a clean,
committed tree.

## Data

Raw downloads (`data/raw/`) are not committed; the scripts fetch them from the public services below.
Committed derived data:

| File | Contents |
| --- | --- |
| `data/interim/ogle_sample.parquet` | The 9,549 training stars (OGLE IDs, class, coordinates, catalogue period) |
| `data/processed/ogle_features.parquet` | Training features: each star plus two ZTF-like copies (28,647 rows) |
| `data/interim/ztf_candidates.parquet` | Test candidates drawn from VSX |
| `data/interim/ztf_vetting/decisions_*.csv`, `sheet.csv` | Hand-vetting decisions for every test candidate |
| `data/processed/ztf_features.parquet` | Test features for the accepted stars |
| `data/interim/test_exclusion.parquet` | Training stars found in VSX (leakage guard) |

Sources: OGLE-IV Collection of Variable Stars, Galactic disk fields
(https://www.astrouw.edu.pl/ogle/ogle4/OCVS); ZTF public light curves via the NASA/IPAC Infrared Science
Archive (IRSA); AAVSO International Variable Star Index (VSX, https://vsx.aavso.org). None of these is a
dataset prepared for machine learning; the training sample, the test set and its labels were assembled
and vetted for this project.

## Repository layout

```
src/varstar/      package: period search, features, augmentation, cadence, OGLE/ZTF/VSX access, app logic
scripts/          numbered pipeline (01-15)
tests/            unit tests (pytest)
app/              Streamlit app, six example light curves, synthetic demo input
models/           frozen, calibrated classifier and its metadata
data/             interim and processed data (raw downloads are git-ignored)
reports/          logs, summaries, figures, test-run report
CLAUDE.md         project rules
HANDOFF.md        detailed technical notes and decision log
```

## Acknowledgements

This work uses data from the OGLE project, the Zwicky Transient Facility (via IRSA) and the AAVSO VSX
catalogue. 