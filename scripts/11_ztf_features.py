"""ZTF test set, step 3: features for the hand-vetted (accepted) test stars.

    python scripts/11_ztf_features.py

Decisions are read from data/interim/ztf_vetting/sheet.csv and, overriding it,
from any decisions_<label>.csv exported by the vetting pages into the same
folder. Only "accept" stars enter the test set.

Before computing anything, the leakage guard is re-checked: no accepted star
may lie within 2" of any OGLE training star.

Features come from the same single function used for training
(varstar.features.extract_features) on the clean ZTF r-band light curve
(varstar.ztf.read_lightcurve). This script computes features only; it never
loads a model or computes a metric (that is 12_evaluate_test.py, which logs
every run).

Output: data/processed/ztf_features.parquet
    vsx_oid, label, <FEATURE_NAMES...>, diag_* (diagnostics, NOT features)
"""

from __future__ import annotations

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord
from joblib import Parallel, delayed

from varstar.features import FEATURE_NAMES, FEATURES_VERSION, extract_features
from varstar.paths import INTERIM_DIR, PROCESSED_DIR, RAW_DIR
from varstar.ztf import read_lightcurve

VET_DIR = INTERIM_DIR / "ztf_vetting"
VETO_ARCSEC = 2.0
DECISIONS = ("accept", "reject", "unsure")


def load_decisions() -> pd.DataFrame:
    sheet = pd.read_csv(VET_DIR / "sheet.csv", dtype={"decision": str, "note": str}, keep_default_na=False)
    for f in sorted(VET_DIR.glob("decisions_*.csv")):
        d = pd.read_csv(f, dtype={"decision": str, "note": str}, keep_default_na=False)
        bad = set(d["decision"]) - set(DECISIONS) - {""}
        if bad:
            raise ValueError(f"{f.name}: unknown decisions {bad}")
        d = d.set_index("vsx_oid")
        hit = sheet["vsx_oid"].isin(d.index)
        unknown = set(d.index) - set(sheet["vsx_oid"])
        if unknown:
            raise ValueError(f"{f.name}: {len(unknown)} vsx_oid not in sheet.csv")
        for col in ("decision", "note"):
            sheet.loc[hit, col] = sheet.loc[hit, "vsx_oid"].map(d[col]).to_numpy()
    return sheet


def check_leakage(acc: pd.DataFrame) -> None:
    cand = pd.read_parquet(INTERIM_DIR / "ztf_candidates.parquet").set_index("vsx_oid")
    pos = cand.loc[acc["vsx_oid"], ["ra_deg", "dec_deg"]]
    train = pd.read_parquet(INTERIM_DIR / "ogle_sample.parquet")
    tc = SkyCoord(train["ra_deg"].to_numpy() * u.deg, train["dec_deg"].to_numpy() * u.deg)
    ac = SkyCoord(pos["ra_deg"].to_numpy() * u.deg, pos["dec_deg"].to_numpy() * u.deg)
    _, sep, _ = ac.match_to_catalog_sky(tc)
    if np.any(sep.arcsec < VETO_ARCSEC):
        raise RuntimeError(f"{int(np.sum(sep.arcsec < VETO_ARCSEC))} accepted test stars are training stars")


def star_features(row: dict) -> dict:
    lc = read_lightcurve(RAW_DIR / "ztf" / "lc" / f"{row['vsx_oid']}.csv")
    f = extract_features(lc["t"].to_numpy(), lc["mag"].to_numpy(), lc["err"].to_numpy())
    return {"vsx_oid": row["vsx_oid"], "label": row["label"], **f, "diag_n_points": len(lc),
            "diag_baseline_d": float(np.ptp(lc["t"])) if len(lc) else np.nan,
            "diag_period_vsx": row["period_vsx"], "diag_vsx_type": row["vsx_type"],
            "diag_source": row["source"]}


def main() -> None:
    sheet = load_decisions()
    print(pd.crosstab(sheet["label"], sheet["decision"].replace("", "(open)")).to_string())
    acc = sheet[sheet["decision"] == "accept"]
    if acc.empty:
        print("no accepted stars yet -- vet first (data/interim/ztf_vetting/<label>.html)")
        return
    check_leakage(acc)
    rows = Parallel(n_jobs=8)(delayed(star_features)(r) for r in acc.to_dict("records"))
    feats = pd.DataFrame(rows)
    feats["features_version"] = FEATURES_VERSION
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    out = PROCESSED_DIR / "ztf_features.parquet"
    feats.to_parquet(out, index=False)
    nan = feats[list(FEATURE_NAMES)].isna().all(axis=1)
    print(f"\nwrote {out}: {len(feats)} accepted stars, {int(nan.sum())} with too few points")
    print(feats.groupby("label").size().to_string())


if __name__ == "__main__":
    main()
