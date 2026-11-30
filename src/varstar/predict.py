"""Classify one light curve with the frozen model (used by the Streamlit app).

    from varstar.predict import load_model, read_lightcurve_table, classify
    model = load_model()                                   # frozen classifier + metadata checks
    lc = read_lightcurve_table(raw_bytes)                  # -> LightCurveTable (t, mag, err, notes)
    result = classify(lc.t, lc.mag, lc.err, model)         # -> Classification

Features come from varstar.features.extract_features, the same function used
for training and for the ZTF test set; the period comes from the data only.
Nothing here reads the ZTF test features.
"""

from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from varstar import period as per
from varstar.cadence import night_weights
from varstar.classes import DISPLAY_NAMES, LABELS
from varstar.features import FEATURE_NAMES, FEATURES_VERSION, MIN_NIGHTS, MIN_POINTS, MODEL_FEATURES, extract_features
from varstar.paths import MODELS_DIR, PROCESSED_DIR, REPORTS_DIR

MODEL_PATH = MODELS_DIR / "classifier.joblib"
TRAINING_FEATURES = PROCESSED_DIR / "ogle_features.parquet"
TEST_LOG = REPORTS_DIR / "test_runs.log"
RANGE_QUANTILES = (0.001, 0.999)     # "outside the training range" = beyond these quantiles of all training rows
DEFAULT_ERR = 0.02                   # mag, used only when a file has no error column

_TIME_NAMES = ("t", "time", "hjd", "bjd", "mjd", "jd", "obsmjd", "hmjd", "date")
_MAG_NAMES = ("mag", "magnitude", "m", "imag", "rmag", "flux_mag")
_ERR_NAMES = ("err", "magerr", "mag_err", "e_mag", "emag", "error", "sigma", "merr", "dmag")


# ----------------------------------------------------------------------------- model
@dataclass
class Model:
    clf: object
    meta: dict
    ranges: pd.DataFrame                 # index = range-checked feature, columns lo, hi (training quantiles)
    range_flag_rate: float               # share of training rows with at least one feature outside the range
    train_points_q95: float              # 95th percentile of points per training light curve (~nights for OGLE)
    test: dict | None                    # last logged ZTF test run, for display only

    @property
    def classes(self) -> list[str]:
        return [str(c) for c in self.clf.classes_]


def load_model(model_path: Path = MODEL_PATH) -> Model:
    """Load the frozen classifier and check it matches the current feature code."""
    import joblib

    meta = json.loads(Path(model_path).with_suffix(".json").read_text(encoding="utf-8"))
    problems = []
    if not meta.get("frozen", False):
        problems.append("the model is not frozen")
    if meta.get("features_version") != FEATURES_VERSION:
        problems.append(f"model features v{meta.get('features_version')} but code v{FEATURES_VERSION}")
    if list(meta.get("features", [])) != list(MODEL_FEATURES):
        problems.append("model feature list differs from varstar.features.MODEL_FEATURES")
    if problems:
        raise RuntimeError("Model does not match the code: " + "; ".join(problems))
    clf = joblib.load(model_path)
    ranges, rate = training_ranges(list(meta["features"]))
    n_train = pd.read_parquet(TRAINING_FEATURES, columns=["diag_n_points"])["diag_n_points"]
    return Model(clf=clf, meta=meta, ranges=ranges, range_flag_rate=rate,
                 train_points_q95=float(n_train.quantile(0.95)), test=last_test_run())


def range_checked(features) -> list[str]:
    """Model features whose training range is meaningful (cos/sin phase encodings are bounded, so skipped)."""
    return [f for f in features if not f.startswith(("cos_", "sin_"))]


def training_ranges(features=MODEL_FEATURES, path: Path = TRAINING_FEATURES) -> tuple[pd.DataFrame, float]:
    """Per-feature 0.1-99.9th percentile over all training rows (OGLE originals and ZTF-like copies),
    and the share of training rows that fall outside it on at least one feature (the false-alarm rate)."""
    cols = range_checked(features)
    df = pd.read_parquet(path, columns=cols)
    q = df.quantile(list(RANGE_QUANTILES)).T
    q.columns = ["lo", "hi"]
    out = (df < q["lo"]) | (df > q["hi"])
    return q, float(out.any(axis=1).mean())


def last_test_run(path: Path = TEST_LOG) -> dict | None:
    """The most recent logged ZTF test evaluation (shown in the app; never used for anything else)."""
    if not Path(path).exists():
        return None
    lines = [l for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
    if not lines:
        return None
    run = json.loads(lines[-1])
    cm = np.array(run["confusion_counts"]["matrix"], float)
    labels = run["confusion_counts"]["labels"]
    recall = np.diag(cm) / cm.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.diag(cm) / cm.sum(axis=0)
    run["recall"] = dict(zip(labels, recall.round(3).tolist()))
    run["precision"] = dict(zip(labels, precision.round(3).tolist()))
    return run


# ----------------------------------------------------------------------------- input
@dataclass
class LightCurveTable:
    t: np.ndarray
    mag: np.ndarray
    err: np.ndarray
    notes: list[str] = field(default_factory=list)
    columns: dict[str, str] = field(default_factory=dict)   # role -> source column


def _pick(cols: list[str], names: tuple[str, ...]) -> str | None:
    low = {c.lower().strip(): c for c in cols}
    for n in names:
        if n in low:
            return low[n]
    return None


def _looks_numeric(tokens) -> bool:
    try:
        [float(x) for x in tokens]
        return True
    except ValueError:
        return False


def read_lightcurve_table(raw: bytes | str, band: str = "zr") -> LightCurveTable:
    """Parse an uploaded light curve.

    Accepts comma-, tab- or whitespace-separated text, with or without a header,
    lines starting with '#' ignored. Without a header the first three columns are
    time, magnitude, error. With a header, columns are matched by name (e.g.
    t/time/hjd/mjd, mag, err/magerr). ZTF IRSA tables are recognised: rows are
    kept for one filter (``band``, default zr) and catflags == 0.
    """
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    lines = [l for l in text.splitlines() if l.strip() and not l.lstrip().startswith(("#", "\\", "|"))]
    if not lines:
        raise ValueError("The file is empty.")
    sep = "," if lines[0].count(",") >= 1 else r"\s+"
    first = [x for x in re.split(sep, lines[0].strip()) if x != ""]
    has_header = not _looks_numeric(first)
    df = pd.read_csv(io.StringIO("\n".join(lines)), sep=sep, header=0 if has_header else None,
                     engine="python")
    notes: list[str] = []
    if has_header:
        df.columns = [str(c).strip() for c in df.columns]
        cols = list(df.columns)
        tcol, mcol, ecol = _pick(cols, _TIME_NAMES), _pick(cols, _MAG_NAMES), _pick(cols, _ERR_NAMES)
        if tcol is None or mcol is None:
            raise ValueError(f"Could not find time and magnitude columns among {cols}. "
                             "Name them t, mag and err, or upload three columns without a header.")
        fcol = _pick(cols, ("filtercode", "filter", "band"))
        if fcol is not None and df[fcol].nunique() > 1:
            keep = df[fcol].astype(str).str.strip() == band
            if not keep.any():
                raise ValueError(f"No rows with {fcol} = {band}; available: {sorted(df[fcol].astype(str).unique())}.")
            notes.append(f"Kept {int(keep.sum())} of {len(df)} rows with {fcol} = {band}.")
            df = df[keep]
        elif fcol is not None and len(df) and str(df[fcol].iloc[0]).strip() != band:
            notes.append(f"All rows have {fcol} = {df[fcol].iloc[0]}; the model was built for red/near-infrared data.")
        ccol = _pick(cols, ("catflags",))
        if ccol is not None:
            keep = pd.to_numeric(df[ccol], errors="coerce") == 0
            if (~keep).any():
                notes.append(f"Dropped {int((~keep).sum())} rows with catflags != 0.")
            df = df[keep]
        ocol = _pick(cols, ("oid",))
        if ocol is not None and df[ocol].nunique() > 1:
            best = df[ocol].value_counts().idxmax()
            notes.append(f"Several ZTF objects in the file; kept the best-sampled one (oid {best}).")
            df = df[df[ocol] == best]
    else:
        if df.shape[1] < 2:
            raise ValueError("Need at least two columns: time and magnitude (and preferably error).")
        df.columns = [f"col{i + 1}" for i in range(df.shape[1])]
        tcol, mcol = "col1", "col2"
        ecol = "col3" if df.shape[1] >= 3 else None
    t = pd.to_numeric(df[tcol], errors="coerce").to_numpy(float)
    mag = pd.to_numeric(df[mcol], errors="coerce").to_numpy(float)
    if ecol is None:
        err = np.full(len(df), DEFAULT_ERR)
        notes.append(f"No error column found; assumed {DEFAULT_ERR} mag for every point.")
    else:
        err = pd.to_numeric(df[ecol], errors="coerce").to_numpy(float)
    ok = np.isfinite(t) & np.isfinite(mag) & np.isfinite(err)
    if (~ok).any():
        notes.append(f"Dropped {int((~ok).sum())} rows with missing or non-numeric values.")
    order = np.argsort(t[ok], kind="stable")
    return LightCurveTable(t[ok][order], mag[ok][order], err[ok][order], notes,
                           {"time": str(tcol), "mag": str(mcol), "err": str(ecol) if ecol else "(assumed)"})


# ----------------------------------------------------------------------------- classification
@dataclass
class Classification:
    features: dict[str, float]
    probabilities: pd.Series            # index = label, sorted descending
    period: float                       # adopted period (days)
    period_base: float                  # period before any doubling
    doubled: bool
    n_points: int                       # points surviving cleaning
    n_nights: int
    outside_range: list[str]            # model features beyond the training 0.1-99.9th percentiles

    @property
    def top(self) -> str:
        return str(self.probabilities.index[0])


class NotEnoughData(ValueError):
    pass


def classify(t, mag, err, model: Model) -> Classification:
    t, mag, err = (np.asarray(a, float) for a in (t, mag, err))
    tc, _, _ = per.clean(t, mag, err)
    n_points = int(len(tc))
    n_nights = int(round(float(np.sum(night_weights(tc))))) if n_points else 0
    if n_points < MIN_POINTS or n_nights < MIN_NIGHTS:
        raise NotEnoughData(f"After cleaning, {n_points} points on {n_nights} nights remain; "
                            f"at least {MIN_POINTS} points on {MIN_NIGHTS} different nights are needed.")
    feats = extract_features(t, mag, err)
    if not np.isfinite(feats["log10_period"]):
        raise NotEnoughData("No period could be found for this light curve.")
    names = list(model.meta["features"])
    X = np.array([[feats[f] for f in names]])
    proba = model.clf.predict_proba(X)[0]
    probs = pd.Series(proba, index=model.classes).sort_values(ascending=False)
    rng = model.ranges
    outside = [f for f in rng.index if np.isfinite(feats[f])
               and not (rng.loc[f, "lo"] <= feats[f] <= rng.loc[f, "hi"])]
    return Classification(
        features=feats, probabilities=probs,
        period=float(10 ** feats["log10_period"]), period_base=float(10 ** feats["log10_period_base"]),
        doubled=bool(feats["doubled"]), n_points=n_points, n_nights=n_nights, outside_range=outside)


def fold_for_display(t, mag, err, period: float):
    """Cleaned points and phases for plotting, with phase 0 at minimum light of a binned median curve."""
    tc, y, sw = per.clean(t, mag, err)
    ph = per.phase_fold(tc, period, t0=0.0)
    nb = 20
    idx = np.minimum((ph * nb).astype(int), nb - 1)
    med = np.array([np.median(y[idx == b]) if np.any(idx == b) else -np.inf for b in range(nb)])
    phase0 = (int(np.argmax(med)) + 0.5) / nb
    return tc, y, 1.0 / sw, (ph - phase0) % 1.0


def display_name(label: str) -> str:
    return DISPLAY_NAMES.get(label, label)


__all__ = ["LABELS", "Model", "load_model", "read_lightcurve_table", "LightCurveTable", "classify",
           "Classification", "NotEnoughData", "fold_for_display", "display_name", "training_ranges", "range_checked"]
