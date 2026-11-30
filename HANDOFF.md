# Handoff: CS 441 variable-star light-curve classifier

Status as of 2026-11-27 (evening):
- **Done:** Phase 0 (setup) and Phase 1 (training sample, period search,
  features, augmentation, robustness report).
- **Phase 2 done: the model is frozen.** Track B (B1–B5) is complete:
  - 26 model features;
  - ZTF-reference augmentation ranges;
  - night-weighted features (v3);
  - temperature-scaled probabilities.

  ZTF-like CV macro-F1 is 0.947. See section 2a.
- **ZTF test set: vetted.** 708 stars were accepted, and 705 have features.
  See section 2b.
- **Test evaluation done: run once, on 2026-11-27.** Macro-F1 is **0.918** and
  balanced accuracy 0.915, against 0.947 in CV. See section 2c.
- **App built** (2026-11-27): `app/app.py`, logic in `src/varstar/predict.py`,
  12 tests. See section 2d.
- **Post-hoc test analysis** saved as `scripts/15_posthoc_test_analysis.py`
  (no model loaded) -> `reports/posthoc_test_analysis.md`.
- **Plan for what's next** (the write-up and video): section 11.

Read [CLAUDE.md](CLAUDE.md) first: it holds the project rules, and everything
below follows them.

---

## 1. Project in one paragraph

Classify a light curve (time, magnitude, error) into one of six classes: RRab,
RRc, classical Cepheid (DCEP), delta Scuti (DSCT), non-contact eclipsing
binary (EB_NC) and contact eclipsing binary (EB_C). Train and validate on
OGLE-IV I-band light curves. Test on hand-vetted ZTF r-band light curves of
stars typed in VSX. The difficulty is the domain shift between the two surveys
(band, cadence, number of points, noise), so most of the work so far went into
a period search and features that survive that shift.

## 2. OGLE numbers (Phase 1; the ZTF test result is in section 2c)

The training sample has 9,549 stars: 1,600 per class, except Cepheids, which
have 1,549 (all that have at least 30 points). Each star appears three times:
the original OGLE light curve and two ZTF-like degraded copies. That gives
28,647 rows, none empty. These are features v3 (night-weighted) and
augmentation v5 (ZTF-reference ranges); see sections 7 and 8.

**Period recovery** (found period within 1% of the OGLE catalog period):

| Class | OGLE original | ZTF-like copy (v5) | ZTF-like copy (v4, before B2) |
|---|---|---|---|
| RRab | 97.9% | 95.7% | 94.8% |
| RRc | 92.8% | 87.8% | 86.8% |
| DCEP | 96.2% | 93.6% | 92.8% |
| DSCT | 93.3% | 78.5% | 73.9% |
| EB_NC | 87.2% | 51.7% | 51.3% |
| EB_C | 93.6% | 84.5% | 82.9% |

For comparison, the single highest Lomb-Scargle peak alone recovers 63% on
average. The full period pipeline reaches 92.5% on held-out stars that were
never inspected during development.

**Sanity baseline.** This is HistGradientBoosting with balanced class weights,
5-fold cross-validation grouped by star, trained on original plus augmented
rows. It is a smoke test, not model selection.

| Rows scored | Macro-F1 | Balanced accuracy |
|---|---|---|
| OGLE originals | 0.976 | 0.976 |
| ZTF-like copies | 0.946 | 0.946 |

(It was 0.943 on the ZTF-like copies before B2/B5.) Per-class results of the
selected model are in section 2a.

**Feature stability** is the within-class Spearman ρ between a star's
original and ZTF-like feature values, median over the classes:

- Most stable:
  - amp_fit 0.97 and amp_p5_95 0.95;
  - log10_period_base 0.92 and log10_period 0.88;
  - skew 0.83, frac_faint 0.75.
- Least stable, all ρ below 0.5: from_bls 0.25, bdip2_sep 0.37,
  odd_log10_p 0.39, doubled 0.40, bdip2_rel 0.44, log_bdip2_snr_base 0.45,
  log_bdip2_snr 0.49. These are exactly the 7 features left out of the model
  (B1, section 7).

The unstable ones are the "strength of evidence" statistics, which naturally
weaken with fewer points.

Full report: [reports/phase1_summary.md](reports/phase1_summary.md).

Figures in [reports/figures/](reports/figures/):
- `phase1_period_recovery_ztf.png`
- `phase1_feature_stability.png`
- `phase1_period_amplitude.png`
- `phase1_baseline_confusion.png`

## 2a. Phase 2 model selection: final (OGLE CV only; features v3, augmentation v5)

`scripts/08_model_selection.py` evaluated 26 configurations:
- 12 HistGradientBoosting (HGB) settings;
- 4 random forest;
- 2 extra trees;
- 2 RBF-SVM;
- 2 MLP;
- 3 logistic regression;
- 1 kNN.

Each configuration uses 5-fold cross-validation grouped by star, is trained on
original plus ZTF-like rows, and is selected by mean macro-F1 on the held-out
**ZTF-like** rows. Model input: the 26 `MODEL_FEATURES` (B1). The full run
takes about 20 min: 9 min for the 26 configurations and 6 min for
calibration. Results are cached per configuration and fold, so a rerun on the
same feature table takes a few minutes.

| Family (best setting) | ZTF-like macro-F1 (± sd over folds) | OGLE macro-F1 | Before B1/B2/B5 |
|---|---|---|---|
| **HGB lr=0.05, 31 leaves, l2=1** (selected) | **0.947 ± 0.004** | 0.976 | 0.944 |
| Random forest | 0.946 ± 0.005 | 0.975 | 0.942 |
| Extra trees | 0.943 ± 0.003 | 0.974 | 0.939 |
| MLP 128-64 | 0.941 ± 0.003 | 0.971 | 0.936 |
| RBF-SVM | 0.941 ± 0.003 | 0.973 | 0.937 |
| Logistic regression | 0.921 ± 0.005 | 0.960 | 0.917 |
| kNN (k = 15) | 0.910 ± 0.007 | 0.953 | 0.903 |

- **Choosing among HGB settings is noise.** All 12 are within 0.0012 of each
  other, less than one fold standard deviation. The winner's CV score is
  slightly optimistic because the same folds chose it; the honest number will
  come from the ZTF test set.
- **The augmentation helps.** Training on OGLE rows only drops ZTF-like
  macro-F1 to 0.934 ± 0.006, down from 0.947.
- **Dropping the 7 least-stable features costs nothing.** With all 33 the score
  is 0.947 ± 0.003, the same as with the 26.
- **Permutation importance** on the ZTF-like rows:
  - `log10_period_base` dominates, with a macro-F1 drop of 0.34;
  - then skew (0.031), `log10_period` (0.015), r21, ls_power, amp_fit and the
    φ21 terms.
- **Per-class out-of-fold results on ZTF-like rows** (uncalibrated):

  | | RRab | RRc | DCEP | DSCT | EB_NC | EB_C |
  |---|---|---|---|---|---|---|
  | Recall | 0.98 | 0.96 | 0.98 | 0.95 | 0.91 | 0.91 |
  | F1 | 0.98 | 0.95 | 0.98 | 0.94 | 0.92 | 0.91 |

  The binaries remain the weakest classes.

**Calibration (B3).** `CalibratedClassifierCV(ensemble=True)` inside each
outer training set: 5 inner folds split by star (`StratifiedGroupKFold`), with
the calibrators fitted on the inner held-out ZTF-like rows only. Scored on the
outer held-out ZTF-like rows and chosen by log-loss.

| Method | Log-loss | ECE | Brier | Macro-F1 | Mean confidence | Accuracy |
|---|---|---|---|---|---|---|
| none | 0.208 | 0.032 | 0.086 | 0.947 | 0.979 | 0.947 |
| **temperature** (chosen) | **0.155** | **0.005** | **0.078** | 0.947 | 0.950 | 0.947 |
| sigmoid | 0.167 | 0.015 | 0.080 | 0.947 | 0.933 | 0.947 |
| isotonic | 0.172 | 0.013 | 0.081 | 0.947 | 0.936 | 0.947 |

Temperature scaling wins on every calibration metric and doesn't change the
predictions. Mean confidence (0.950) now matches accuracy (0.947).

**Frozen model (B4).** The final model is the selected HGB with temperature
scaling, fitted on all 28,647 rows: `models/classifier.joblib`.
`models/classifier.json` records:
- config, calibration method and per-method calibration scores;
- the feature list and the features not used;
- features, augmentation and period-parameter versions;
- training-data md5, seed and CV scores;
- the git commit it was trained from (`0af5df4`), and `frozen: true`.

The model is 45 MB (5 calibrated HGB copies from `ensemble=True`).

`12_evaluate_test.py` refuses any model that isn't frozen.

Files:
- Report: [reports/phase2_model_selection.md](reports/phase2_model_selection.md)
  and `reports/phase2_cv_results.csv`.
- Figures:
  - `phase2_model_comparison.png`
  - `phase2_confusion_ztf_like.png`
  - `phase2_permutation_importance.png`
  - `phase2_calibration.png`

## 2c. ZTF test result (the single logged run)

On 2026-11-27, `12_evaluate_test.py --confirm "final evaluation of frozen
model 0af5df4"` was run once:
- **Model:** the frozen model from `0af5df4`.
- **Code and data state:** `ca2bc4b`, with the final decisions and test
  features committed before the run.
- **Logged** in `reports/test_runs.log`, with the model and test-feature md5s.

**Macro-F1 0.918, balanced accuracy 0.915** on 705 stars. The 3 stars with too
few nights were excluded, and the log records them as unusable. For
comparison, the ZTF-like CV estimate was 0.947.

| | n | Recall | F1 |
|---|---|---|---|
| RRab | 91 | 1.000 | 1.000 |
| RRc | 103 | 0.796 | 0.882 |
| DCEP | 121 | 0.967 | 0.983 |
| DSCT | 128 | 0.953 | 0.957 |
| EB_NC | 128 | 0.992 | 0.858 |
| EB_C | 134 | 0.784 | 0.830 |

Confusion counts (rows are the true class, columns the prediction):

| | RRab | RRc | DCEP | DSCT | EB_NC | EB_C |
|---|---|---|---|---|---|---|
| RRab | 91 | 0 | 0 | 0 | 0 | 0 |
| RRc | 0 | 82 | 0 | 2 | 6 | 13 |
| DCEP | 0 | 0 | 117 | 0 | 4 | 0 |
| DSCT | 0 | 0 | 0 | 122 | 6 | 0 |
| EB_NC | 0 | 0 | 0 | 0 | 127 | 1 |
| EB_C | 0 | 1 | 0 | 3 | 25 | 105 |

- **EB_NC acts as a catch-all.** 25 EB_C, 6 RRc, 6 DSCT and 4 DCEP were
  predicted EB_NC, so EB_NC has recall 0.99 but F1 0.86.
- **RRc predicted as binaries: 19 of 103** (13 EB_C, 6 EB_NC). This fits the
  known period-search weakness, where an RRc can look like a contact binary
  at half its period (section 6). Not yet checked star by star.
- RRab, DCEP and DSCT carried over from OGLE to ZTF with little loss.

Files: [reports/test_run_20261127-220119.md](reports/test_run_20261127-220119.md),
`reports/figures/test_confusion_20261127-220119.png` and
`reports/test_runs.log`.

**This number is final.** Any further look at the test set (for example error
analysis of the misclassified stars) is analysis for the write-up. Any model
change would need a new freeze and a second logged run, and both runs must be
reported.

## 2d. Streamlit app

Run from the project root:

    .venv/Scripts/python -I -m streamlit run app/app.py

- `src/varstar/predict.py` holds the logic, so it is testable without
  Streamlit:
  - `load_model` refuses a model that is not frozen or whose feature version
    or feature list differs from the code;
  - `read_lightcurve_table` parses CSV/whitespace text, with or without a
    header. For ZTF IRSA tables it keeps one filter (zr by default),
    catflags == 0 and the best-sampled oid. Without an error column it
    assumes 0.02 mag and says so;
  - `classify` calls `extract_features` and the model, and returns the
    probabilities, both periods, points and nights used, and the model
    features outside the training range.
- **Range check.** A feature counts as outside the training range below the
  0.1% or above the 99.9% quantile of all 28,647 training rows. The cos/sin
  phase features are skipped because they are bounded. 2.4% of training light
  curves trip at least one feature; at 1-99% it was 20%, too many false alarms.
- **Cautions shown in the app:**
  - top probability below 60%;
  - any feature outside the training range;
  - more nights than 95% of training light curves (214), the regime where the
    ZTF test errors were (report section 11).
- **Always shown:** the ZTF test precision and recall of the predicted class,
  read from the last entry of `reports/test_runs.log` (display only), and a
  note that the probabilities are calibrated on simulated data only.
- **Examples.** `app/examples/` holds one OGLE training star per class (the
  first star with draw_rank >= 600 whose period the pipeline recovers),
  labelled in the app as training stars. No ZTF test or cadence-reference star
  is used anywhere in the app.
- Tested with streamlit 1.67.0 (`AppTest`) and scikit-learn 1.9.1. All six
  examples come out as their own class at p > 0.98, in 1-4 s each.

## 2b. ZTF test-set builder: state

- **Candidates** (`09_ztf_candidates.py`, about 1 min).
  - Source: VSX through VizieR. The CDS and CfA servers were down, so it uses
    the IDIA mirror; every response is validated.
  - Constraints: exact type codes, V=0, dec > −30°, a period that is not
    flagged uncertain, and magnitude at maximum 13.5–18.5.
  - **Leakage veto:** 1,154 VSX stars within 2″ of a training star were
    removed. `test_exclusion.parquet` removed none beyond those.
  - Pool: up to 2,000 per class in a fixed seed-441 draw order. DCEP has only
    991.
  - Label sources differ by class:

    | Class | Most common VSX label sources in the first 150 |
    |---|---|
    | DSCT, EB_C, EB_NC | ZTF (Chen+ 2020 periodic catalog, typed from ZTF data) |
    | RRab, RRc | PS1 and Gaia |
    | DCEP | mixed |

    Labels typed from ZTF data are another reason the hand vetting matters.
- **Light curves and vetting pages** (`10_ztf_fetch.py`). Downloads come from
  IRSA with 4 concurrent requests, cached in `data/raw/ztf/lc/` (222 MB). Batch
  1 is 150 per class, 900 stars, fetched in 37 min with no failed downloads.

  | | RRab | RRc | DCEP | DSCT | EB_NC | EB_C |
  |---|---|---|---|---|---|---|
  | With ≥ 30 clean r points (to vet) | 111 | 111 | 135 | 145 | 143 | 148 |
  | Median clean points | 497 | 540 | 978 | 943 | 956 | 939 |
  | 10th percentile of points | 132 | 104 | 115 | 446 | 388 | 438 |

  - The other 107 stars were auto-rejected for too few points. Most are RR
    Lyrae (39 per class), which are mostly faint PS1 and Gaia discoveries.
  - The median baseline is about 2,700 d for every class.
  - **Real ZTF light curves are much richer than the ZTF-like copies:** a
    median of about 500–980 points over about 2,700 d, against 60–400 points
    over 900–1,800 d. B2 widened the copies (section 8) using a separate
    cadence reference set (below).
  - RRab and RRc have only 111 stars each to vet. Reaching about 100 accepted
    would take about 90% acceptance, so they will probably need extending
    (`--n-per-class 250`).
  - **Dense nights, a second domain mismatch.** About half of all ZTF points
    come from nights with several observations, from the high-cadence
    programs.
    - The densest night typically holds 50–130 points, about 12% of a light
      curve.
    - In 151 of 793 stars, one night holds more than 20% of the points.

    Training never sees this: OGLE has about one point per night, and the
    augmentation enforces at most one. Point-weighted statistics (skew,
    kurtosis, amp_p5_95, beyond1std, stetson_k, the Fourier fits) were then
    dominated by the phases covered that night. **Fixed by B5:** since
    features v3 each night counts once (section 7).
  - 16 candidates carry OGLE names (e.g. OGLE-BLG-RRLYR-…, typed by OGLE). They
    are not training stars (the 2″ veto passed; training is disk-only), but
    their labels come from OGLE. The `source` column allows reporting them
    separately.
  - Vetting pages: `data/interim/ztf_vetting/<label>.html`, one per class,
    with criteria at the top. Keys: **a** accept, **r** reject, **u** unsure.
    Notes can be typed per star. Decisions persist in the browser; **Export
    CSV** writes `decisions_<label>.csv`, which goes into
    `data/interim/ztf_vetting/`.
  - The vetting plots show only the raw light curve and folds at the VSX
    period and twice it. They deliberately show **nothing from our pipeline
    or model**, so vetting can't favour stars our method already handles.
  - Stars with fewer than 30 clean points are auto-rejected.
- **Cadence reference set** (`13_ztf_cadence_reference.py`, B2). The last
  100 candidates per class in draw order (`ztf.reference_mask`: draw_rank
  1,900–1,999, or 891–990 for DCEP) are a separate set used **only for their
  observation times**: no magnitudes, labels or features. They can never become
  test stars: `10_ztf_fetch.py` refuses to fetch any of them for vetting, and
  `13` refuses if any of them is in `sheet.csv`. 600 fetched, 520 usable
  (≥ 30 points). Light curves are cached in `data/raw/ztf/ref_lc/`; the
  statistics are in `data/interim/ztf_cadence_reference.parquet` and the
  times in `ztf_cadence_reference_times.parquet`.

  | Percentile | 5% | 10% | 25% | 50% | 75% | 90% | 95% |
  |---|---|---|---|---|---|---|---|
  | Distinct nights | 48 | 110 | 329 | 537 | 667 | 738 | 760 |
  | Baseline (d) | 2,152 | 2,569 | 2,680 | 2,732 | 2,751 | 2,753 | 2,762 |
  | Share of points on the densest night | 0.7% | 0.8% | 3% | 12% | 17% | 27% | 32% |

  Median nights by class: RRab 223, RRc 341, DCEP 567, DSCT 564, EB_C 569,
  EB_NC 602. Figure: `reports/figures/cadence_reference.png` (ZTF vs OGLE vs
  the current copies).
- **Dense-night check** (`14_dense_night_check.py --compare-rev 6439a03`,
  B5 diagnostic): 120 synthetic stars (OGLE templates sampled at real
  reference-star times, 0.02 mag noise), features from all points vs one
  point per night, shift in units of the OGLE IQR.
  - Median shift over model features: 0.024 → 0.011 (features v2 → v3); 90th
    percentile 0.266 → 0.091.
  - stetson_k 0.133 → 0.020, skew 0.120 → 0.011, bic_gap 0.125 → 0.019,
    beyond1std 0.121 → 0.025, kurtosis 0.104 → 0.013.
  - ls_power is unchanged (0.030) because the period search uses all points
    by design.

  Report: `reports/dense_night_check.md`.
- **`11_ztf_features.py`**:
  - merges the sheet with the exported decisions;
  - re-checks the 2″ leakage veto;
  - computes `extract_features` for accepted stars into
    `data/processed/ztf_features.parquet`;
  - never loads a model.
- **`12_evaluate_test.py`**:
  - requires `--confirm "<reason>"`;
  - refuses on a feature-version, feature-list or training-data mismatch,
    and refuses a model whose `classifier.json` is not `frozen` (B4);
  - **appends to `reports/test_runs.log` before printing any metric**;
  - writes `reports/test_run_<timestamp>.md` and a confusion figure.

  It has been run **once**; results in section 2c.
- **Vetting result** (finished 2026-11-27; `decisions_<label>.csv`, committed
  in `ca2bc4b`):

  | | RRab | RRc | DCEP | DSCT | EB_NC | EB_C |
  |---|---|---|---|---|---|---|
  | Accepted | 92 | 105 | 121 | 128 | 128 | 134 |
  | Rejected | 18 | 6 | 13 | 17 | 15 | 14 |
  | Unsure or undecided | 1 | 0 | 1 | 0 | 0 | 0 |
  | Auto-rejected (< 30 points) | 39 | 39 | 15 | 5 | 7 | 2 |

  - 708 accepted in total.
  - `11` produced features for 705; RRab 7068117, RRc 676941 and RRc 1056466
    have too few nights.
  - Unsure and undecided stars are not in the test set.
  - Some RRab accepts carry notes such as "no", "no sawtooth" and "two peaks".
    You confirmed all decisions as final before the test run.
  - RRab was kept at 92 (target about 100) and not extended.

---

## 3. Environment and how to run

- Windows 11, Python 3.14.4, virtual environment in `.venv/`.
- The package `varstar` is installed editable from `src/`.
- Library versions:
  - numpy 2.5.5
  - pandas 3.1.1
  - scikit-learn 1.9.1
  - astropy 8.0.3
  - scipy 1.18.1
- Run everything with `.venv/Scripts/python -I ...`. The `-I` flag isolates
  the interpreter from the current directory; the package is found because it
  is installed.
- Tests: `.venv/Scripts/python -I -m pytest -q`. There are 39 tests, they take
  under a minute and all pass (`test_predict.py` loads the frozen model).
- `tabulate` is not installed, so use `to_string()` instead of
  `to_markdown()`.
- `nifty-ls` (a faster Lomb-Scargle) could not be installed because the
  install was blocked. astropy's `fasper` backend is used instead.

### Pipeline scripts (run in order; all are safe to rerun and cache their downloads)

| Script | Purpose | Runtime | Main output |
|---|---|---|---|
| `scripts/01_fetch_ogle.py [--cls EB_C --n 20]` | Phase 0 smoke test: one class catalog, photometry for 20 stars, folded plot of 3 | minutes | `data/interim/ogle_catalog_<cls>.parquet`, `ogle_smoke_<cls>.csv`, `reports/figures/smoke_<cls>_folded.png` |
| `scripts/02_check_periods.py [--tune] [--from-cache] [--n-jobs 12]` | Evaluates (and optionally grid-tunes) the period pipeline on 300 tune and 300 eval stars per class | about 40 min; seconds with `--from-cache` | `data/interim/period_candidates.parquet`, `reports/period_check_run.log`, `period_fix_*.png` |
| `scripts/03_sample_ogle.py` | Draws the training sample (1,600 per class, at least 30 points, seed 441) | download-bound the first time | `data/interim/ogle_sample.parquet` |
| `scripts/04_vsx_overlap.py [--cache-only]` | Cross-matches ZTF-sky training stars with VSX through the AAVSO API (leakage guard) | about 1.5 h for the remaining stars at 2 s per request | `data/interim/test_exclusion.parquet`, `reports/vsx_overlap.log` |
| `scripts/05_build_features.py [--n-aug 2] [--n-jobs 16]` | Features for every sample star: original plus 2 ZTF-like copies | about 2.2 h on 16 workers (v3); cached per star | `data/processed/ogle_features.parquet` |
| `scripts/06_feature_report.py` | Period recovery, feature stability, sanity baseline | a few minutes | `reports/phase1_summary.md`, `phase1_*.png` |
| `scripts/07_augmentation_figure.py [--out PATH]` | 2×2 illustration: OGLE original vs ZTF-like copy | seconds | `reports/figures/phase1_augmentation_example.png` |
| `scripts/08_model_selection.py [--quick] [--n-jobs 12]` | Phase 2: candidate models on OGLE CV, ablations, permutation importance, calibration, final model (frozen only on a clean git tree) | about 20 min (cached per config and fold) | `reports/phase2_*`, `models/classifier.{joblib,json}` |
| `scripts/09_ztf_candidates.py [--pool 2000]` | ZTF test step 1: VSX candidates by type, leakage veto, seeded draw | about 1 min | `data/interim/ztf_candidates.parquet` |
| `scripts/10_ztf_fetch.py [--n-per-class 150] [--n-jobs 4]` | ZTF test step 2: download r-band light curves, vetting plots, pages and sheet | about 35 min per 900 stars | `data/interim/ztf_vetting/` |
| `scripts/11_ztf_features.py` | ZTF test step 3: features for accepted stars (no model, no metrics) | minutes | `data/processed/ztf_features.parquet` |
| `scripts/12_evaluate_test.py --confirm "<reason>"` | Final test evaluation; logs every run | seconds | `reports/test_runs.log`, `reports/test_run_*.md` |
| `scripts/13_ztf_cadence_reference.py [--n-jobs 4]` | B2: ZTF cadence of the reference set (times only, never test stars) | download-bound the first time; seconds from cache | `data/interim/ztf_cadence_reference*.parquet`, `reports/figures/cadence_reference.png` |
| `scripts/14_dense_night_check.py [--per-class 20] [--compare-rev REV]` | B5 diagnostic: feature shift from dense nights on synthetic stars | about 2 min | `reports/dense_night_check.md` |
| `scripts/15_posthoc_test_analysis.py` | Post-hoc analysis of the logged test run (report section 11): bootstrap/Wilson intervals, feature shift, period recovery on real ZTF. Never loads a model | about 30 s | `reports/posthoc_test_analysis.md` |
| `.venv/Scripts/python -I -m streamlit run app/app.py` | The app (section 2d) | starts in a few seconds | browser page |

---

## 4. Repository map

```
CLAUDE.md                project rules (authoritative)
HANDOFF.md               this file
pyproject.toml           setuptools package in src/; pytest config (pythonpath=src, "slow" marker)
requirements.txt         numpy pandas scipy pyarrow requests tqdm astropy astroquery scikit-learn
                         matplotlib joblib streamlit pytest
.gitignore               data/raw/, .venv/, __pycache__/, *.py[cod], *.egg-info/, .pytest_cache/
src/varstar/
  paths.py               ROOT, DATA_DIR, RAW_DIR, INTERIM_DIR, PROCESSED_DIR, MODELS_DIR,
                         REPORTS_DIR, FIGURES_DIR, SEED = 441
  classes.py             ClassSpec per label: OGLE directory, catalog files, ident subtypes,
                         photometry tarball, VSX type codes; LABELS, DISPLAY_NAMES,
                         label_from_vsx_type
  ogle.py                download/caching, README column-spec parser, catalog loader,
                         photometry extraction, read_photometry
  period.py              period search (section 6)
  features.py            THE feature function, extract_features (section 7)
  augment.py             ZTF-like degradation for training augmentation (section 8)
  cadence.py             night definition (day boundary in the largest time-of-day gap),
                         night_index, night_weights (1 / points that night)
  plotstyle.py           shared figure palette/style and confusion-matrix figure
  predict.py             app logic: load_model (checks), read_lightcurve_table, classify,
                         training ranges, last logged test run (section 2d)
  vsx.py                 bulk VSX queries via VizieR mirrors, validated (raises on DB errors)
  ztf.py                 IRSA ZTF light-curve download (cached) and reader (r band, catflags=0,
                         best-sampled ZTF object); reference_mask (cadence reference set)
scripts/01..15           pipeline (section 3)
tests/
  test_period.py         synthetic sinusoid, sawtooth pulsator, contact binary, detached binary
  test_features.py       names/finite, time+mag offset invariance, determinism, NaN handling,
                         augmentation determinism and window regressions, Fourier-gap regression,
                         contact-binary shape
  test_ogle_readme.py    README byte-table parser
  test_ztf_vsx.py        VSX TSV parser (incl. DB-error and truncation), ZTF reader
  test_cadence.py        night definition, night weights, weighted quantile, MODEL_FEATURES,
                         dense-night robustness of the features
  test_predict.py        app input parsing; frozen model on the six bundled examples
app/app.py               Streamlit app (section 2d)
app/examples/            one OGLE training star per class (CSV t, mag, err)
models/                  frozen, calibrated classifier.joblib + classifier.json (section 2a)
data/raw/                downloads, git-ignored (OGLE tarballs and .dat files, VSX JSON)
data/interim/            catalogs, sample, candidate cache, exclusion list, per-star feature caches
data/processed/          ogle_features.parquet
reports/                 logs, summaries, figures
```

---

## 5. Data

### OGLE training data

- Source: the OGLE-IV Collection of Variable Stars, Galactic disk fields
  (`gd/`), at `https://www.astrouw.edu.pl/ogle/ogle4/OCVS`.
- All six classes come from the same footprint, so survey or field
  differences cannot leak into the label.
- The Galactic disk is also the closest OGLE analogue to the ZTF sky.

| Label | OGLE dir | Catalog file(s) | ident.dat subtype | Photometry | VSX types used for test |
|---|---|---|---|---|---|
| RRab | `gd/rrlyr` | RRab.dat | RRab | `phot.tar.gz` → `phot/I` | RRAB |
| RRc | `gd/rrlyr` | RRc.dat | RRc | `phot.tar.gz` → `phot/I` | RRC |
| DCEP | `gd/cep` | cepF.dat, cep1O.dat | F, 1O (single mode only) | `phot.tar.gz` → `phot/I` | DCEP, DCEPS |
| DSCT | `gd/dsct` | dsct.dat | singlemode, multimode | `phot_ogle4.tar.gz` → `phot_ogle4/I` | DSCT, HADS |
| EB_NC | `gd/ecl` | ecl.dat | NC | `phot_ogle4.tar.gz` → `phot_ogle4/I` | EA |
| EB_C | `gd/ecl` | ecl.dat | C | `phot_ogle4.tar.gz` → `phot_ogle4/I` | EW |

Implementation notes:
- Catalogs are fixed-width. Their column specs are parsed from each
  directory's README byte table (`ogle.parse_readme_colspecs`). The parser
  handles open-ended and single-byte columns and duplicate names. The
  catalog's period column is renamed to `period_catalog`.
- Photometry comes as tarballs; the ecl one is 929 MB.
  `ensure_photometry` extracts only the members it needs, in one pass, with
  `filter="data"`. Times are normalised to full HJD.
- Downloads stream via a `.part` file. A 404 leaves a `.missing` marker so it
  isn't retried.
- VSX matching (`label_from_vsx_type`) accepts exact type codes only.
  Uncertain types (`:`) and combined types (`EA+DSCT`, `DSCT|GDOR`) are
  rejected.

### Training sample (`data/interim/ogle_sample.parquet`)

- Columns: `id, label, subtype, ra_deg, dec_deg, period_catalog, n_obs,
  phot_path, draw_rank, period_tuning`.
- Selection: per class, the catalog is shuffled with seed 441 and walked until
  1,600 stars with at least 30 points are found. DCEP runs out at 1,549.
- Median n_obs per class:

  | RRab | RRc | DCEP | DSCT | EB_NC | EB_C |
  |---|---|---|---|---|---|
  | 122 | 122 | 184 | 148 | 176 | 159 |

- `period_tuning`: draw_rank < 600, about 3,540 stars. These are the stars used
  to design and tune the period search. You decided to **keep them in the
  training sample** ("reuse is fine"). The shuffle matches `02_check_periods.py`,
  so they are the first stars of each class.
- The cap of 1,600 per class was approved by you.

### VSX leakage guard (`data/interim/test_exclusion.parquet`)

- Of the training stars, 2,626 are in the ZTF sky (dec > −30°). Each one gets
  a 2″ cone search against the AAVSO VSX API
  (`vsx.aavso.org/index.php?view=api.list`). Only public OGLE coordinates are
  sent.
- CDS XMatch and TAP were unreachable from this machine. A VizieR mirror
  returned a database error that astroquery silently reported as zero matches.
  So 04 validates every response, and anything malformed raises an error
  instead of counting as "no match".
- AAVSO returned HTTP 405 after 213 requests at 0.15 s spacing. The script
  now waits 2 s between requests, stops cleanly when blocked
  (403/405/429), caches every answer in `data/raw/vsx/cone/{id}.json`, and
  resumes on rerun.
- **Status: 213 of 2,626 checked, 2,413 remaining.**
  - All 213 checked stars were RRab, and all 213 are in VSX.
  - About 10% carry a different VSX type: RR, RRC, RS, CWB, YSO, EB or
    DCEP(B).
  - 198 would be potential test stars.

  Conclusion: essentially every ZTF-sky training star is in VSX.
- **The real guard therefore belongs in the future ZTF test-set builder.** It
  must veto any candidate within 2″ of *any* of the 9,549 training positions,
  and also apply `test_exclusion.parquet`. Overlaps are removed from the test
  side, never from training, because training is the scarce side (DCEP).

---

## 6. Period search (`src/varstar/period.py`)

`find_period(t, mag, err, params=DEFAULT_PARAMS) -> PeriodResult`. Every
statistic used by the decisions is returned, so features can carry the
evidence and not only the decision.

1. **Cleaning** (`clean`). Time-independent:
   - errors get a floor of 0.005 mag;
   - points with an error above 5× the median error are dropped;
   - points brighter than median − 10 × MAD are dropped (spurious spikes).

   **Faint points are never clipped**: in a detached binary they are the
   eclipses. An earlier fit-residual clip deleted eclipses, which is why it
   was replaced. `clean` returns `t - t.min()` and empty arrays for empty
   input.
2. **Candidates** (`period_candidates`):
   - Lomb-Scargle: the top 10 peaks, using astropy `fasper` on a coarse grid
     plus local refinement, over 0.03–100 d.
   - Box Least Squares: the top 3 peaks over 0.3–60 d. It runs a coarse pass
     with q = 0.05/0.1/0.2, refines the top 15 with q = 0.015–0.12, and works
     on the median-centred, sign-flipped magnitudes.
   - Every candidate is then sharpened by `refine_period`: a multi-harmonic
     (K = 8) χ² scan over ±1/baseline followed by bounded Brent. Without this,
     BLS periods were only good to about 1e-5 relative, which smears a fold
     over thousands of cycles and broke offset invariance.
3. **Selection** (`choose`, vectorised). For each candidate, Fourier fits with
   K = 1…12 are compared and the best BIC wins. The top LS peak is replaced
   only if another candidate beats its BIC by `select_margin` = 20, so
   multi-periodic DSCT keep their dominant mode. `bic_gap` is the BIC distance
   to the runner-up, ignoring candidates within 1% of the chosen period.
4. **Doubling** (the half-period problem in binaries). The period is doubled
   if either test fires:
   - **odd test:** an odd-harmonic F-test at 2P (log10 p < −6 and odd/even
     amplitude ratio > 0.1);
   - **shape test:** cos φ21 > 0.7 and R21 > 0.03.

   **Veto:** a significant, well-separated second dip in the phase-binned
   median curve (bdip2_snr > 4 and bdip2_sep > 0.4) means P is already the
   full orbit. Binned, because a many-harmonic Fourier fit to a narrow eclipse
   rings and produces phantom dips.
5. **Fourier fit guard (added this session).** `_bic_fit` rejects any K ≥ 2
   whose curve has `ptp(over all phases) / ptp(at observed phases)` >
   `EXCURSION_MAX` = 1.2, and `_fourier4` drops harmonics under the same
   rule. Without it, near daily aliases the fit oscillated freely inside
   phase gaps:
   - fitted amplitudes reached about 3×10⁵ mag;
   - it corrupted the shape features;
   - it could flatter alias periods in the BIC.

   After the fix, the largest amplitude is 2.2 mag. Recovery is unchanged
   (tune 94.0 → 94.1%, eval 92.4 → 92.5%), and only 0.3% of normal fits
   changed K.

**Tuning protocol.** `02_check_periods.py` draws 600 stars per class with seed
441:
- the first 300 (inspected during development) are the **tune** split;
- the next 300 (never inspected) are the **eval** split.

Thresholds are grid-searched on tune only, from the cached candidate table.
The latest grid (19,440 settings) preferred `asym_max=0.3` by 0.0006
(about one star). It was **not** adopted, to avoid churn.

Latest recovery from `reports/period_check_run.log`:

| Split | Highest LS peak | Full pipeline |
|---|---|---|
| Tune | 0.639 | 0.941 |
| Eval | 0.631 | 0.925 |

Remaining eval errors by class:

| Class | Eval recovery | Main errors |
|---|---|---|
| EB_NC | 85.3% | 5.3% doubled wrongly, 8% other |
| RRc | 91.7% | 5.3% wrongly doubled; RRc can look like a contact binary at half period |
| DSCT | 91.7% | 7% other (multi-periodic) |
| EB_C | 95.2% | 3.4% left at half period |

These are left for the classifier to absorb through the evidence features.

The parameter defaults live in `Params` (frozen dataclass). A hash of
`DEFAULT_PARAMS.as_dict()` is part of the feature cache key, so changing a
parameter automatically invalidates the feature cache.

## 7. Features (`src/varstar/features.py`)

`extract_features(t, mag, err) -> dict[name, float]` is the **only** feature
function. It is used for train, test and the app. There are 33 features
(`FEATURE_NAMES`); all are NaN when fewer than 20 points or fewer than 20
distinct nights (`MIN_NIGHTS`) survive cleaning.

**Model input (B1).** The model uses `MODEL_FEATURES`, 26 of the 33.
`UNSTABLE_FEATURES` holds the 7 left out: from_bls, odd_log10_p,
log_bdip2_snr_base, bdip2_sep, doubled, bdip2_rel, log_bdip2_snr.
`extract_features` still computes all 33, so the table and the ablation keep
them.

**Night weighting (B5, since v3).** Each night counts once. The period search
(`find_period`) still uses every point, unweighted. Everything after it uses
night weights `w = 1 / (points that night)`, which sum to the number of nights:
- Fourier fits: weights `sw·√w`, and BIC, the K limits and the odd F-test use
  n_eff = number of nights (`candidate_stats(..., w)`, `fit_fourier`);
- the binned dips use weighted medians, and their counts are nights per bin;
- bic_gap is recomputed night-weighted against `PeriodResult.alt_period`, the
  runner-up candidate;
- amp_p5_95 uses `period.wquantile`; mean, sd, skew, kurtosis, beyond1std,
  stetson_k and resid_frac are weighted.

For a light curve with one point per night (all OGLE rows and copies) v3
equals v2 to machine precision; only dense-night light curves (ZTF, the app)
change. Nights come from `varstar.cadence`: 1-day bins with the boundary in
the middle of the largest time-of-day gap, so they follow the site, not UTC.

| Group | Features |
|---|---|
| Period and how it was decided | log10_period, log10_period_base, doubled, from_bls, ls_power, bic_gap (clipped 0–200, NaN → 200), odd_log10_p (floor −50), odd_amp_ratio |
| Shape at adopted period | r21, r31, cos/sin_phi21, cos/sin_phi31, asym, frac_faint, bdip2_rel, log_bdip2_snr, bdip2_sep, k_best |
| Shape at undoubled period | r21_base, cos/sin_phi21_base, asym_base, frac_faint_base, log_bdip2_snr_base |
| Amplitude and distribution | amp_fit, amp_p5_95, resid_frac, skew, kurtosis, beyond1std, stetson_k |

Design rules, enforced by tests where possible:
- **Period from data only.** A catalog period is never an input.
- **Evidence, not decisions.** The undoubled period and the shape at both
  periods are included, so a wrong doubling is recoverable by the model.
- **Survey-independent.** No n_points, baseline, mean magnitude, error level
  or cadence-sensitive statistics. Phases are encoded as cos/sin.
- **Invariant** to time-origin and magnitude-zero-point shifts (tested to
  1e-4), and deterministic.

`FEATURES_VERSION = "3"`. Bump it whenever feature or period code changes:
it's part of the cache key.

## 8. ZTF-like augmentation (`src/varstar/augment.py`)

`ztf_like(t, mag, err, label, rng)` degrades an OGLE light curve. It uses the
training label (allowed for training augmentation only; never applied to test
data).

1. **Window.** A random baseline window of 2,150–2,760 d (`WINDOW_D`, the
   5th–95th percentile ZTF reference baseline). The window is anchored on an
   observation, as its first or its last night, and must contain at least 50
   distinct nights (`varstar.cadence.night_index`); if none does, the fullest
   window is taken.
2. **Cadence.** At most 1 point per night (randomly chosen), then a random
   subset of nights with N log-uniform in 50–760 (`N_POINTS`, the 5th–95th
   percentile ZTF reference nights), capped by the nights OGLE has in the
   window.
3. **Amplitude, I → r.** The light curve is stretched about its median:
   pulsators by U(1.15, 1.45), binaries by U(0.95, 1.10).
4. **Noise.** Target scatter σ is log-uniform in 0.01–0.08 mag. Noise is added
   in quadrature where OGLE errors are smaller, and the error bars are updated.

The generator is deterministic per (star, copy):
`default_rng([441, crc32(id), k])`. `AUGMENT_VERSION = "5"` is part of the
feature cache key. (v4 used 900–1,800 d and 60–400 nights.)

Known limitation, still there after B2: the copies cannot have more nights
than OGLE has (median about 120–180 per class), while the median real ZTF light
curve has 537 nights. The copies now cover the ZTF baseline wherever OGLE
does (DCEP and EB; the RR Lyrae and DSCT fields span only about 1,300–1,600 d),
but their night counts sit around 50–300 (see `cadence_reference.png`). The
augmentation is therefore still harsher than real ZTF, which is why EB_NC
recovery on copies is only 52%.

### Feature table (`data/processed/ogle_features.parquet`)

- Columns: `id, label, version (ogle|ztf1|ztf2), fold, <33 features>,
  diag_n_points, diag_baseline_d, diag_period_catalog`.
- **`diag_*` columns are diagnostics, never model inputs.** Using
  `diag_period_catalog` as a feature would break the "never the catalog
  period" rule.
- `fold` is a 5-fold StratifiedKFold assigned **per star** (seed 441). All
  three versions of a star share a fold, so copies never leak across folds.
- Per-star cache: `data/interim/features_v3_aug5_878254d6/{id}.parquet`.
  The four older cache folders (v1, v1_aug2, v2_aug3, v2_aug4) were deleted
  on 2026-11-27.

---

## 9. Chronological log of work and decisions

**Phase 0, setup**
- Built the repo layout, `.gitignore`, `requirements.txt`, `pyproject.toml`
  (editable install, pytest on `src`), `paths.py` and `classes.py`.
- `01_fetch_ogle.py` smoke test: the RRab catalog plus 20 stars with folded
  plots, then EB_C on request.
- The raw LS period failed on EB_C: it landed on half the orbital period, as
  expected for binaries. This started the period work.

**Half-period fix and "fix remaining problems"**
- Added candidate generation (LS peaks), BIC selection, and doubling by
  odd-harmonic F-test or shape.
- Replaced fit-based outlier clipping, which deleted eclipses, with
  time-independent cleaning.
- Added BLS candidates for narrow-eclipse detached binaries. BLS was made
  coarse-to-fine (from 50–140 s per star down to 3–9 s).
- Added the binned-median second-dip veto. BLS sometimes found the true orbit,
  and the shape rule then doubled it again because the Fourier fit rang.
- Fixed the synthetic contact-binary test: its ellipsoidal term had the wrong
  sign.
- Replaced the astropy `lra` LS, which ran out of memory on 22 workers, with
  `fasper` plus local refinement.
- Smoke tests after the fixes: 19 of 20 correct for both RRab and EB_C.

**Tricky cases** (you asked for robust features over speed)
- Built the tune/eval protocol and the threshold grid search on cached
  candidate statistics.
- Made features evidence-based: both periods, doubling statistics, and shape
  at both periods.
- An offset-invariance test exposed BLS period imprecision and near-duplicate
  candidates. This led to `refine_period`, centred BLS input and the 1%
  duplicate exclusion in `bic_gap`.

**Phase 1** (you approved the 1,600 cap, reusing the tuning stars, ZTF-like
augmentation in Phase 1, and running the VSX check)
- Built `03` (sample), `04` (VSX), `05` (features) and `06` (report).
- First feature build crashed: an augmentation window fell in a data gap. Fixed
  `clean`'s empty-input path and anchored the window on data.
- Review of the first report found two problems, fixed and rebuilt twice:
  - **Fourier overshoot in phase gaps** → `EXCURSION_MAX` guard (section 6).
    Period candidates recomputed and recovery re-verified.
  - **840 empty ZTF-like copies.** The window first counted points instead of
    nights, and could only start on an observation, so it never reached a late
    dense season. It now counts nights and may end on an observation: 4 empty
    rows remain. Two regression tests were added; the new one fails under the
    old rule.
- Earlier reports are kept: `reports/phase1_summary_v1.md` (before both fixes)
  and `_v2.md` (before the window fix). `reports/period_check_run_pre_excursion.log`
  and `data/interim/period_candidates_pre_excursion.parquet` hold the
  pre-guard period check.

**Phase 2 and ZTF scaffold** (after the first commit `6439a03`)
- Applied your decisions: the CLAUDE.md rule was reworded, the VSX check is
  left unfinished, the branch was renamed to `main` and the first commit was
  made.
- Added `07_augmentation_figure.py`. It reproduces your figure; your PNG was
  kept as it is.
- Model selection (`08`): preliminary results in section 2a.
- ZTF builder (`09`–`12`, plus `vsx.py` and `ztf.py`) scaffolded and tested
  offline (5 new tests); state in section 2b.

**Track B: finishing Phase 2** (2026-11-24/25, your decisions in section 10,
item 5)
- B2: drew the cadence reference set and fetched its times with `13`. The
  first download was cut off at the end of a session (289 of 600). The rerun
  finished with no failures, but the orphaned first process then crashed on a
  `.part` rename race. All 600 files were verified afterwards. New ranges in
  `augment.py` (v5).
- B5: `cadence.py` (nights), weighted statistics in `period.py`, and night
  weighting in `features.py` (v3). Checked with `14` (section 2b) and 5 new
  tests.
- Rebuilt the feature table (2.2 h; 0 empty rows, down from 4) and reran `06`
  (section 2).
- B1 and B3 in `08`; B4 freeze logic in `08` and `12`. Full `08` run (section
  2a), commit, then a rerun of `08` on the clean tree to freeze the model.
- The earlier `phase2_model_selection.md` (features v2) was overwritten; its
  numbers are kept in the "Before" column of section 2a.

**Vetting and test** (2026-11-27)
- You finished vetting batch 1 and exported the decisions.
- `11` computed the test features (log: `reports/ztf_features.log`).
- Decisions confirmed final, RRab kept at 92; decisions and test features
  committed (`ca2bc4b`).
- One logged run of `12` (section 2c), committed with its report and figure.

---

## 10. Decisions taken on the open items (2026-11-24)

1. **CLAUDE.md period rule reworded** (approved): features use "the period
   found by varstar.period.find_period (data only, never the catalog
   period)".
2. **VSX check: not finished, by decision.** 213 of 2,626 ZTF-sky stars were
   checked. Leakage is handled by the test-set builder's 2″ veto against
   **all** training positions; `test_exclusion.parquet` is applied as well.
3. **Git.** The branch is `main`. Per-star feature caches
   (`data/interim/features_*/`) are git-ignored. These files are committed:
   - `data/processed/ogle_features.parquet`
   - `data/interim/ogle_sample.parquet`
   - `data/interim/test_exclusion.parquet`
   - `data/interim/period_candidates.parquet`

   The other interim files are left untracked:
   - the parsed catalogs;
   - the smoke-test CSVs;
   - the `*_pre_excursion` and `period_check.parquet` snapshots.
4. **Augmentation figure.** `reports/figures/phase1_augmentation_example.png`
   was made outside the pipeline. `scripts/07_augmentation_figure.py` now
   reproduces it; pass `--out` to write elsewhere. The fold uses the catalog
   period, for display only.
5. **Track B decisions** (2026-11-24):
   - B1 yes: a model feature list without the 7 unstable features;
     `extract_features` unchanged.
   - B2 yes: a separate cadence-only reference set, widening `N_POINTS` and
     `WINDOW_D` within what OGLE allows.
   - B5 option a: equal weight per night in the distribution statistics and
     Fourier fits; the period search still uses all points.
   - B2 and B5 in one version bump and one rebuild; then B3 calibration and the
     B4 freeze.
   - Don't run `12_evaluate_test.py`.

   Committed, along with the cadence reference data, the vetting sheet and
   the frozen model:
   - `ztf_candidates.parquet`
   - `ztf_vetting/`
   - `ztf_cadence_reference*.parquet`
6. **Test-set decisions** (2026-11-27):
   - all vetting decisions final as exported, including accepts with
     contradictory-looking notes;
   - RRab kept at 92 accepted, not extended;
   - one run of `12`, with the 3 no-feature stars excluded and counted as
     unusable.

## 11. Plan: what's next

Tracks A and B are both done, and the single logged test run is in (section
2c). The app is built too. What remains is the write-up and video (step 3
under **Then: test and app** below), plus screenshots of the app.

**Track A: hand vetting: DONE** (2026-11-27; section 2b)
1. When the download finishes, open `data/interim/ztf_vetting/<label>.html`
   and vet batch 1 (150 per class). Export each page's CSV into
   `data/interim/ztf_vetting/`.
2. Target about 100 accepted stars per class. If a class falls short, extend
   it with `10_ztf_fetch.py --n-per-class 250`. Earlier decisions are kept,
   and the draw order is fixed, so the extension is unbiased.
3. Commit `sheet.csv` and the `decisions_*.csv` files as vetting progresses.

**Track B: finish Phase 2: DONE** (2026-11-25; results in section 2a). The
model is frozen. Any change to `features.py`, `period.py`, `augment.py` or `08`
from here on means a rebuild, a new freeze, and saying so in the write-up.
For reference, the steps were:

| Step | What | Decision needed from you? |
|---|---|---|
| B1 | Drop the 7 least-stable evidence features from the model input. CV is equal, and the model gets less exposure to features that shift with sampling. Implement as a model feature list; `extract_features` keeps computing them. | Yes (recommended) |
| B2 | Make the augmentation more ZTF-like. Real ZTF has more points and a longer baseline than the copies (section 2b). Measure ZTF cadence on a **separate reference set** of candidates that will never be test stars (e.g. draw_rank 1,500–1,599, cadence only, no labels or features). Then widen `N_POINTS` and `WINDOW_D`, bounded by what OGLE provides. Bump `AUGMENT_VERSION`, rebuild features (about 1 h) and rerun `08`. | Yes |
| B5 | Make features insensitive to dense nights (section 2b). Option a: weight each night equally in the distribution statistics and Fourier fits inside `extract_features`, while the period search still uses every point. Option b: add dense nights to the augmentation. Option a fixes the cause and also protects the app. Either needs a version bump, a feature rebuild (about 1 h) and a rerun of `08`. Do it together with B2, so there's one rebuild. | Yes (recommend a) |
| B3 | Calibrate probabilities: `CalibratedClassifierCV` (sigmoid vs isotonic) inside the per-star folds; pick by expected calibration error and log-loss on ZTF-like rows. Needed for the app. | No |
| B4 | Freeze the model: final `08` run, then commit `models/classifier.{joblib,json}` with its git hash. | No |

**Then: test and app**
1. **Done:** `11_ztf_features.py`, then **one** run of
   `12_evaluate_test.py --confirm "final evaluation of frozen model 0af5df4"`
   (section 2c). Any later run is also logged and must be reported, never used
   for tuning.
2. **Done (2026-11-27):** Streamlit app in `app/` (section 2d). Left: run it
   on this machine and take screenshots for the write-up.
3. Write-up: Phase 1 and 2 reports, the test run report, and the ablations
   (augmentation, unstable features). The post-hoc analysis is done
   (`15_posthoc_test_analysis.py`; report section 11). An optional deeper
   error analysis needs per-star predictions, which the logged run did not
   save: that means one more pass of the frozen model over the test set,
   logged in `test_runs.log` and reported as analysis, never used for tuning.
   Lead to check there: on real ZTF, contact binaries are doubled less often
   (45% vs 86% on OGLE), so their r21_base looks like a non-contact binary's
   (median 1.68 vs 0.23 on the copies).

## 12. Gotchas

- Use the Edit tool or a file for code edits. A shell heredoc turned `\n`
  inside f-strings into literal newlines and caused SyntaxErrors twice.
- Bump `FEATURES_VERSION` or `AUGMENT_VERSION` after changing `features.py`,
  `period.py` or `augment.py`. Otherwise `05` silently reuses stale per-star
  caches. (A parameter change in `Params` invalidates automatically.)
- `02_check_periods.py --tune` prints "differs from DEFAULT_PARAMS" whenever the
  grid optimum differs at all. Check the margin before adopting.
- The OGLE ecl tarball is 929 MB, so the first run of `03` is slow. Later runs
  hit the cache.
- AAVSO VSX rate-limits aggressive clients. Keep at least 2 s between requests.
- VizieR mirrors can answer HTTP 200 with a database-error INFO block and no
  rows. `varstar.vsx` raises on that; never trust an empty VizieR result
  without checking. In Nov 2026 only the IDIA mirror worked from here.
- Keep IRSA requests polite: at most 4 concurrent, a 1 s pause each.
- Never send anything but public catalog coordinates (OGLE and VSX stars) and
  catalog constraints to external services.
- Tests: there are 39 (17 core, 5 for VSX/ZTF, 5 for nights and weighting,
  12 for the app), all offline; the app tests need `models/classifier.joblib`.
- A download script left running from an earlier session can race a rerun on
  the same cache (a `.part` rename failed with WinError 32 once). Check that no
  old python process is still running before restarting a download.
- `05` takes over 2 h since v3 on 16 workers. Never edit `features.py`,
  `period.py` or `augment.py` without being ready to rebuild.
- `classifier.json` records `frozen: true` only when `08` ran on a clean git
  tree. To refreeze after a change: commit, then rerun `08` (cached, fast), then
  commit the model. **Don't redirect its output into `reports/`**: a shell
  redirect truncates the tracked `model_selection.log` before Python starts,
  and the tree counts as dirty. Write the log outside the repo and copy it in
  afterwards.
