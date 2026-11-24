# Handoff: CS 441 variable-star light-curve classifier

Status as of 2026-11-24. Phase 0 (setup) and Phase 1 (training sample, period
search, features, augmentation, robustness report) are done. Phase 2 (model
selection) has not started.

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

## 2. Current numbers (OGLE only; the ZTF test set has not been touched)

The training sample has 9,549 stars: 1,600 per class, except Cepheids, which
have 1,549 (all that have at least 30 points). Each star appears three times:
the original OGLE light curve and two ZTF-like degraded copies. That gives
28,647 rows, of which 4 are empty (too few nights to make a ZTF-like copy).

**Period recovery** (found period within 1% of the OGLE catalog period):

| Class | OGLE original | ZTF-like copy |
|---|---|---|
| RRab | 97.9% | 94.8% |
| RRc | 92.8% | 86.8% |
| DCEP | 96.2% | 92.8% |
| DSCT | 93.3% | 73.9% |
| EB_NC | 87.2% | 51.3% |
| EB_C | 93.6% | 82.9% |

For comparison, the single highest Lomb-Scargle peak alone recovers 63% on
average. The full period pipeline reaches 92.5% on held-out stars that were
never inspected during development.

**Sanity baseline.** This is HistGradientBoosting with balanced class weights,
5-fold cross-validation grouped by star, trained on original plus augmented
rows. It is a smoke test, not model selection.

| Rows scored | Macro-F1 | Balanced accuracy |
|---|---|---|
| OGLE originals | 0.976 | 0.976 |
| ZTF-like copies | 0.943 | 0.943 |

Per-class recall on the ZTF-like copies:

| RRab | RRc | DCEP | DSCT | EB_NC | EB_C |
|---|---|---|---|---|---|
| 0.98 | 0.96 | 0.97 | 0.95 | 0.90 | 0.89 |

The main confusions are EB_NC predicted as EB_C (5%) or DSCT (4%), and EB_C
predicted as DSCT (4%), RRc (3%) or EB_NC (3%).

**Feature stability** is the within-class Spearman ρ between a star's
original and ZTF-like feature values, median over the classes:

- Most stable:
  - amp_fit 0.96 and amp_p5_95 0.94;
  - log10_period_base 0.89 and log10_period 0.84;
  - skew and frac_faint about 0.72–0.75.
- Least stable, all ρ below 0.4:
  - from_bls;
  - odd_log10_p;
  - the bdip2_* features;
  - doubled.

The unstable ones are the "strength of evidence" statistics, which naturally
weaken with fewer points.

Full report: [reports/phase1_summary.md](reports/phase1_summary.md).

Figures in [reports/figures/](reports/figures/):
- `phase1_period_recovery_ztf.png`
- `phase1_feature_stability.png`
- `phase1_period_amplitude.png`
- `phase1_baseline_confusion.png`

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
- Tests: `.venv/Scripts/python -I -m pytest -q`. There are 17 tests, they take
  about 20 s and all pass.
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
| `scripts/05_build_features.py [--n-aug 2] [--n-jobs 16]` | Features for every sample star: original plus 2 ZTF-like copies | about 1 h; cached per star | `data/processed/ogle_features.parquet` |
| `scripts/06_feature_report.py` | Period recovery, feature stability, sanity baseline | a few minutes | `reports/phase1_summary.md`, `phase1_*.png` |
| `scripts/07_augmentation_figure.py [--out PATH]` | 2×2 illustration: OGLE original vs ZTF-like copy | seconds | `reports/figures/phase1_augmentation_example.png` |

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
scripts/01..06           pipeline (section 3)
tests/
  test_period.py         synthetic sinusoid, sawtooth pulsator, contact binary, detached binary
  test_features.py       names/finite, time+mag offset invariance, determinism, NaN handling,
                         augmentation determinism and window regressions, Fourier-gap regression,
                         contact-binary shape
  test_ogle_readme.py    README byte-table parser
app/                     empty (Streamlit app is a later phase)
models/                  empty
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
(`FEATURE_NAMES`); all are NaN when fewer than 20 points survive cleaning.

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

`FEATURES_VERSION = "2"`. Bump it whenever feature or period code changes:
it's part of the cache key.

## 8. ZTF-like augmentation (`src/varstar/augment.py`)

`ztf_like(t, mag, err, label, rng)` degrades an OGLE light curve. It uses the
training label (allowed for training augmentation only; never applied to test
data).

1. **Window.** A random baseline window of 900–1800 d. The window is anchored
   on an observation, as its first or its last night, and must contain at
   least 60 distinct nights; if none does, the fullest window is taken.
2. **Cadence.** At most 1 point per night (randomly chosen), then a random
   subset of nights with N log-uniform in 60–400.
3. **Amplitude, I → r.** The light curve is stretched about its median:
   pulsators by U(1.15, 1.45), binaries by U(0.95, 1.10).
4. **Noise.** Target scatter σ is log-uniform in 0.01–0.08 mag. Noise is added
   in quadrature where OGLE errors are smaller, and the error bars are updated.

The generator is deterministic per (star, copy):
`default_rng([441, crc32(id), k])`. `AUGMENT_VERSION = "4"` is part of the
feature cache key.

Known limitation: the copies cannot have more nights than OGLE has (median
about 150), while many real ZTF light curves have 300 or more epochs. The
augmentation is therefore harsher than real ZTF, which is why EB_NC
recovery on copies is only 51%.

### Feature table (`data/processed/ogle_features.parquet`)

- Columns: `id, label, version (ogle|ztf1|ztf2), fold, <33 features>,
  diag_n_points, diag_baseline_d, diag_period_catalog`.
- **`diag_*` columns are diagnostics, never model inputs.** Using
  `diag_period_catalog` as a feature would break the "never the catalog
  period" rule.
- `fold` is a 5-fold StratifiedKFold assigned **per star** (seed 441). All
  three versions of a star share a fold, so copies never leak across folds.
- Per-star cache: `data/interim/features_v2_aug4_878254d6/{id}.parquet`.
  These older cache folders are obsolete and can be deleted:
  - `features_v1_878254d6`
  - `features_v1_aug2_878254d6`
  - `features_v2_aug3_878254d6`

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

## 11. Suggested next steps (Phase 2 onwards)

1. **Model selection, OGLE cross-validation only.** Use the `fold` column and
   never split rows of one star.
   - Score on ZTF-like rows, which are the proxy for the test domain, and also
     report OGLE rows. Metrics: macro-F1, balanced accuracy, confusion matrix.
   - Candidate models: HistGradientBoosting (handles NaN natively), random
     forest, logistic regression on imputed and scaled features.
   - Seed 441 everywhere.
2. **Check reliance on unstable features.** Compare against an ablation without
   the low-ρ evidence features (from_bls, odd_log10_p, bdip2_*, doubled), and
   use permutation importance computed on the ZTF-like rows.
3. **Consider calibrating probabilities.** The app will show class
   probabilities.
4. **ZTF test-set builder** (new script):
   - select VSX stars with exact types for the six classes and dec > −30°;
   - apply the 2″ veto against all 9,549 training positions plus
     `test_exclusion.parquet`;
   - download ZTF r-band light curves (cached) and hand-vet;
   - extract features with the same `extract_features`.
5. **Final test evaluation.** Run it once, with the chosen model frozen. Append
   every test run to `reports/test_runs.log` (date, model, git hash,
   metrics). Never tune on it.
6. **Streamlit app** in `app/`: upload (t, mag, err), call `extract_features`,
   load the model from `models/`, show a folded light curve and class
   probabilities.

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
- Never send anything but public OGLE coordinates to external services.
