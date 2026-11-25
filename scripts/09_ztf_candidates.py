"""ZTF test set, step 1: draw candidate test stars from VSX (no light curves yet).

    python scripts/09_ztf_candidates.py [--pool 2000]

For each class, all VSX stars of the class's exact type codes
(varstar.classes: RRAB, RRC, DCEP/DCEPS, DSCT/HADS, EA, EW) are fetched through
VizieR with these catalog constraints:

    V = 0 (confirmed variable), dec > -30 (ZTF sky), a period is given,
    magnitude at maximum 13.5-18.5 (ZTF r saturates near 13, gets noisy past ~19)

then filtered locally:

    * period not flagged uncertain (u_Period ':') or as a limit (l_Period);
    * LEAKAGE GUARD: no training star within 2" (all 9,549 OGLE training
      positions, any class) and not in data/interim/test_exclusion.parquet.

The eligible stars of each class are shuffled with seed 441; the first
``--pool`` are kept with their ``draw_rank``. Step 2 (10_ztf_fetch.py) takes
them in draw_rank order, so the vetting batch can be extended later without
changing which stars come first.

Nothing here looks at light curves, features or the model: selection cannot
depend on how easy a star is to classify.

Output: data/interim/ztf_candidates.parquet
"""

from __future__ import annotations

import argparse

import astropy.units as u
import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord

from varstar.classes import CLASSES, label_from_vsx_type
from varstar.paths import INTERIM_DIR, RAW_DIR, SEED
from varstar.vsx import query_type

VETO_ARCSEC = 2.0
OUT = INTERIM_DIR / "ztf_candidates.parquet"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=int, default=2000, help="candidates kept per class (in draw order)")
    args = ap.parse_args()

    parts = []
    for spec in CLASSES.values():
        for t in spec.vsx_types:
            df = query_type(t, RAW_DIR / "vsx" / "types" / f"{t}.parquet")
            print(f"  VSX {t:5s}: {len(df):7d} stars (mirror {df['mirror'].iloc[0] if len(df) else '-'})", flush=True)
            parts.append(df)
    vsx = pd.concat(parts, ignore_index=True).drop_duplicates("OID")
    vsx["label"] = vsx["Type"].map(label_from_vsx_type)
    vsx = vsx.dropna(subset=["label"])
    n0 = vsx.groupby("label").size()

    ok_period = (vsx["u_Period"] == "") & (vsx["l_Period"] == "") & (vsx["Period"] > 0)
    vsx = vsx[ok_period]
    n1 = vsx.groupby("label").size()

    # leakage guard 1: 2" from ANY training position
    train = pd.read_parquet(INTERIM_DIR / "ogle_sample.parquet")
    tc = SkyCoord(train["ra_deg"].to_numpy() * u.deg, train["dec_deg"].to_numpy() * u.deg)
    vc = SkyCoord(vsx["RAJ2000"].to_numpy() * u.deg, vsx["DEJ2000"].to_numpy() * u.deg)
    _, sep, _ = vc.match_to_catalog_sky(tc)
    near_train = sep.arcsec < VETO_ARCSEC
    # leakage guard 2: VSX counterparts found by scripts/04_vsx_overlap.py
    excl = pd.read_parquet(INTERIM_DIR / "test_exclusion.parquet")
    excl_oids = set(pd.to_numeric(excl.loc[excl["in_vsx"].fillna(False).astype(bool), "vsx_oid"],
                                  errors="coerce").dropna().astype("int64"))
    in_excl = vsx["OID"].isin(excl_oids).to_numpy()
    vsx = vsx[~near_train & ~in_excl].copy()
    n2 = vsx.groupby("label").size()

    # deterministic draw per class
    out = []
    for label, g in vsx.groupby("label", sort=False):
        g = g.sort_values("OID")                      # canonical order before shuffling
        rng = np.random.default_rng(SEED)
        g = g.iloc[rng.permutation(len(g))].head(args.pool).copy()
        g["draw_rank"] = np.arange(len(g))
        out.append(g)
    cand = pd.concat(out, ignore_index=True)
    cand["source"] = cand["Name"].str.extract(r"^(\S+)")[0]
    cand = cand.rename(columns={"OID": "vsx_oid", "Name": "vsx_name", "Type": "vsx_type", "max": "max_mag",
                                "n_max": "max_band", "Period": "period_vsx", "RAJ2000": "ra_deg",
                                "DEJ2000": "dec_deg"})
    cand = cand[["vsx_oid", "vsx_name", "label", "vsx_type", "period_vsx", "max_mag", "max_band",
                 "ra_deg", "dec_deg", "source", "draw_rank"]]
    cand.to_parquet(OUT, index=False)

    summary = pd.DataFrame({"VSX (exact type, cuts)": n0, "period OK": n1,
                            "after leakage veto": n2, "kept (pool)": cand.groupby("label").size()})
    print(summary.fillna(0).astype(int).to_string())
    print(f"vetoed: {int(near_train.sum())} within {VETO_ARCSEC}\" of a training star, "
          f"{int((in_excl & ~near_train).sum())} more from test_exclusion.parquet")
    print("\nsource survey of the first 150 per class (VSX name prefix):")
    first = cand[cand["draw_rank"] < 150]
    print(pd.crosstab(first["source"], first["label"]).loc[lambda d: d.sum(axis=1) >= 5].to_string())
    print(f"\nwrote {OUT} ({len(cand)} rows)")


if __name__ == "__main__":
    main()
