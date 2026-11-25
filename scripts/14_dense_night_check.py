"""How much do the features depend on densely observed nights? (B5 diagnostic)

    python scripts/14_dense_night_check.py [--per-class 20] [--compare-rev 6439a03]

Synthetic stars with real ZTF sampling: each of ``--per-class`` OGLE training
stars per class is turned into a noiseless template (phase-binned median of its
OGLE light curve, folded at the period found by find_period, i.e. the
``log10_period`` of its original row in ogle_features.parquet), which is then
sampled at the observation times of a random ZTF cadence-reference star
(13_ztf_cadence_reference.py; times only) with 0.02 mag Gaussian noise.

Features are computed twice per synthetic star:
    all      every ZTF observation (dense nights included)
    nightly  one random observation per night
and the shift between the two is expressed in units of the feature's
interquartile range over the OGLE training rows. A feature that is
insensitive to dense nights has a shift near the noise floor.

With ``--compare-rev`` the same is done with features.py from that git
revision (the version before night weighting), for a before/after table.
No ZTF magnitudes, labels or test stars are used.

Output: reports/dense_night_check.md
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from varstar.cadence import night_index
from varstar.features import FEATURE_NAMES, MODEL_FEATURES
from varstar.ogle import read_photometry
from varstar.paths import INTERIM_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT, SEED

N_BINS = 50
NOISE = 0.02
_MODULES: dict[str, object] = {}


def _features_module(path: str | None):
    if path is None:
        import varstar.features as cur
        return cur
    if path not in _MODULES:
        spec = importlib.util.spec_from_file_location("features_ref", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _MODULES[path] = mod
    return _MODULES[path]


def template(t, mag, period):
    ph = (t / period) % 1.0
    b = np.minimum((ph * N_BINS).astype(int), N_BINS - 1)
    med = np.array([np.median(mag[b == i]) if np.any(b == i) else np.nan for i in range(N_BINS)])
    x = np.arange(N_BINS)
    good = np.isfinite(med)
    med = np.interp(x, x[good], med[good], period=N_BINS)
    centres = (x + 0.5) / N_BINS
    return lambda p: np.interp(p % 1.0, centres, med, period=1.0)


def one_star(star: dict, times: np.ndarray, seed: int, ref_path: str | None) -> dict:
    rng = np.random.default_rng([SEED, seed])
    lc = read_photometry(ROOT / star["phot_path"])
    P = 10 ** star["log10_period"]
    tmpl = template(lc["t"].to_numpy(), lc["mag"].to_numpy(), P)
    t = np.sort(times)
    y = tmpl(t / P + rng.uniform()) + rng.normal(0, NOISE, len(t))
    e = np.full(len(t), NOISE)
    night = night_index(t)
    pick = rng.permutation(len(t))
    _, first = np.unique(night[pick], return_index=True)
    keep = np.sort(pick[first])
    out = {"id": star["id"], "label": star["label"], "n_points": len(t), "n_nights": len(keep)}
    for code, path in (("new", None), ("old", ref_path)):
        if code == "old" and path is None:
            continue
        mod = _features_module(path)
        fa = mod.extract_features(t, y, e)
        fn = mod.extract_features(t[keep], y[keep], e[keep])
        for k in FEATURE_NAMES:
            out[f"{code}|{k}"] = fa[k] - fn[k]
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--compare-rev", default=None, help="git revision of features.py for 'before'")
    ap.add_argument("--n-jobs", type=int, default=12)
    args = ap.parse_args()

    ref_path = None
    if args.compare_rev:
        src = subprocess.run(["git", "show", f"{args.compare_rev}:src/varstar/features.py"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout
        tmp = Path(tempfile.mkdtemp()) / "features_ref.py"
        tmp.write_text(src, encoding="utf-8")
        ref_path = str(tmp)

    feats = pd.read_parquet(PROCESSED_DIR / "ogle_features.parquet")
    ogle = feats[feats["version"] == "ogle"].dropna(subset=["log10_period"])
    sample = pd.read_parquet(INTERIM_DIR / "ogle_sample.parquet")[["id", "phot_path"]]
    stars = (ogle[["id", "label", "log10_period"]].merge(sample, on="id")
             .groupby("label").sample(args.per_class, random_state=SEED))
    ref = pd.read_parquet(INTERIM_DIR / "ztf_cadence_reference_times.parquet")
    groups = [g["t"].to_numpy() for _, g in ref.groupby("vsx_oid")]
    rng = np.random.default_rng(SEED)
    pick = rng.integers(len(groups), size=len(stars))
    rows = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(one_star)(s, groups[j], i, ref_path)
        for i, (s, j) in enumerate(zip(stars.to_dict("records"), pick)))
    df = pd.DataFrame(rows)

    iqr = ogle[list(FEATURE_NAMES)].quantile(0.75) - ogle[list(FEATURE_NAMES)].quantile(0.25)
    iqr = iqr.where(iqr > 0, ogle[list(FEATURE_NAMES)].std())
    dense = (df["n_points"] / df["n_nights"]) > 1.5
    table = {}
    for code in ("old", "new"):
        cols = [f"{code}|{k}" for k in FEATURE_NAMES]
        if cols[0] not in df:
            continue
        shift = df[cols].abs().div(iqr.to_numpy(), axis=1)
        shift.columns = list(FEATURE_NAMES)
        table[f"{code}: median"] = shift.median()
        table[f"{code}: median, dense stars"] = shift[dense.to_numpy()].median()
        table[f"{code}: 90th pct"] = shift.quantile(0.9)
    t = pd.DataFrame(table)
    t["in model"] = ["yes" if k in MODEL_FEATURES else "no (B1)" for k in t.index]
    t = t.sort_values(t.columns[0], ascending=False)

    lines = ["# Dense-night check (B5)", "",
             f"{len(df)} synthetic stars ({args.per_class} OGLE templates per class) sampled at the times "
             f"of random ZTF cadence-reference stars; {int(dense.sum())} have > 1.5 points per night "
             f"(median {np.median(df['n_points'] / df['n_nights']):.2f}).", "",
             "Shift = |feature(all points) - feature(one point per night)| / IQR of the feature over "
             "OGLE training rows. 'old' = features.py at " + str(args.compare_rev) + " (no night "
             "weighting); 'new' = current (night-weighted). The 'one point per night' version is what "
             "the training data look like, so smaller is better.", "",
             "```", t.round(3).to_string(), "```", "",
             f"Median over model features: " + ", ".join(
                 f"{c} {t.loc[t['in model'] == 'yes', c].median():.3f}" for c in t.columns if c != "in model")]
    out = REPORTS_DIR / "dense_night_check.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
