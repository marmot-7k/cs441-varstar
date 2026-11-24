"""Phase 1: features for the OGLE training sample, plus ZTF-like augmented copies.

    python scripts/05_build_features.py [--n-aug 2] [--n-jobs 16]

For every star in data/interim/ogle_sample.parquet the single feature function
(varstar.features.extract_features) is applied to

    version "ogle"   the original OGLE I-band light curve
    version "ztf1".. ZTF-like degraded copies (varstar.augment.ztf_like)

Rows of the same star share a cross-validation fold (assigned per star,
stratified by class, seed 441), so augmented copies never leak across folds.

Per-star results are cached under data/interim/features_<version>_<params>/,
keyed by the feature version and a hash of the period-search parameters, so a
rerun only computes what changed.

Output: data/processed/ogle_features.parquet
    id, label, version, fold, <FEATURE_NAMES...>, diag_* (diagnostics, NOT features)
"""

from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from varstar.augment import AUGMENT_VERSION, rng_for, ztf_like
from varstar.features import FEATURE_NAMES, FEATURES_VERSION, extract_features
from varstar.ogle import read_photometry
from varstar.paths import INTERIM_DIR, PROCESSED_DIR, ROOT, SEED
from varstar.period import DEFAULT_PARAMS

N_FOLDS = 5


def cache_dir():
    h = hashlib.md5(json.dumps(DEFAULT_PARAMS.as_dict(), sort_keys=True).encode()).hexdigest()[:8]
    return INTERIM_DIR / f"features_v{FEATURES_VERSION}_aug{AUGMENT_VERSION}_{h}"


def star_rows(star: dict, n_aug: int, out_dir) -> pd.DataFrame:
    cache = out_dir / f"{star['id']}.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        if df["version"].nunique() == n_aug + 1:
            return df
    lc = read_photometry(ROOT / star["phot_path"])
    t, mag, err = lc["t"].to_numpy(), lc["mag"].to_numpy(), lc["err"].to_numpy()
    versions = [("ogle", t, mag, err)]
    for k in range(1, n_aug + 1):
        versions.append((f"ztf{k}", *ztf_like(t, mag, err, star["label"], rng_for(star["id"], k))))
    rows = []
    for name, tv, mv, ev in versions:
        f = extract_features(tv, mv, ev)
        rows.append({"id": star["id"], "label": star["label"], "version": name, **f,
                     "diag_n_points": len(tv), "diag_baseline_d": float(np.ptp(tv)),
                     "diag_period_catalog": star["period_catalog"]})
    df = pd.DataFrame(rows)
    part = cache.with_name(cache.name + ".part")
    df.to_parquet(part, index=False)
    part.replace(cache)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-aug", type=int, default=2)
    ap.add_argument("--n-jobs", type=int, default=16)
    args = ap.parse_args()

    sample = pd.read_parquet(INTERIM_DIR / "ogle_sample.parquet")
    out_dir = cache_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(sample)} stars x {args.n_aug + 1} versions; cache {out_dir.name}", flush=True)

    stars = sample.to_dict("records")
    parts = Parallel(n_jobs=args.n_jobs, verbose=5)(delayed(star_rows)(s, args.n_aug, out_dir) for s in stars)
    feats = pd.concat(parts, ignore_index=True)

    # folds per star, stratified by class
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    fold = pd.Series(-1, index=sample["id"])
    for k, (_, test_idx) in enumerate(skf.split(sample["id"], sample["label"])):
        fold.iloc[test_idx] = k
    feats["fold"] = feats["id"].map(fold).astype(int)

    cols = ["id", "label", "version", "fold", *FEATURE_NAMES] + [c for c in feats.columns if c.startswith("diag_")]
    feats = feats[cols]
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    feats.to_parquet(PROCESSED_DIR / "ogle_features.parquet", index=False)
    nan_rows = feats[list(FEATURE_NAMES)].isna().all(axis=1)
    print(f"\nwrote {len(feats)} rows ({feats['id'].nunique()} stars) to {PROCESSED_DIR / 'ogle_features.parquet'}")
    print(f"rows with all-NaN features (too few points): {int(nan_rows.sum())}")
    print(feats.groupby(["label", "version"]).size().unstack())


if __name__ == "__main__":
    main()
