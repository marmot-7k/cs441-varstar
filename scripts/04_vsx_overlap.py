"""Phase 1: cross-match the OGLE training sample against VSX (leakage guard).

    python scripts/04_vsx_overlap.py               # query (resumes from cache), ~2 s per request
    python scripts/04_vsx_overlap.py --cache-only  # summarise cached answers, no network

The ZTF test set will be drawn from VSX stars of our six types in the ZTF sky
(dec > -30). A star must never be both a training and a test star. This script
finds every training star in the ZTF sky that has a VSX counterpart within 2"
and writes an exclusion list that the test-set builder must apply.

Source: the AAVSO VSX API (vsx.aavso.org, cone search per star). CDS
XMatch / VizieR were unreachable from this machine when this was written, and
a VizieR mirror returned a database error that astroquery silently parsed as
"no match" -- so every response here is validated, and anything that is not a
well-formed VSX answer raises instead of counting as "no match".

Direction of the exclusion: overlapping stars are removed from the *test*
candidates, not from training. The test set is drawn from a far larger pool
(all of VSX in the north), whereas training has only ~1.5k Cepheids. The
test-set builder additionally vetoes anything within 2" of *any* training star
by position, so a VSX entry missed here cannot slip through.

Only public OGLE coordinates are sent. Responses are cached per star under
data/raw/vsx/cone/ (safe to rerun; delete the folder to re-query). AAVSO
rate-limits (HTTP 405 after ~200 requests at 0.15 s spacing), so requests are
spaced by DELAY_S and the run stops cleanly -- keeping what it has -- if the
server refuses; just rerun later to resume.

Output: data/interim/test_exclusion.parquet
"""

from __future__ import annotations

import argparse
import json
import re
import time

import astropy.units as u
import numpy as np
import pandas as pd
import requests
from astropy.coordinates import SkyCoord
from tqdm import tqdm

from varstar.classes import LABELS, label_from_vsx_type
from varstar.ogle import USER_AGENT
from varstar.paths import INTERIM_DIR, RAW_DIR

API = "https://vsx.aavso.org/index.php"
RADIUS_ARCSEC = 2.0
ZTF_DEC_MIN = -30.0
CONE_DIR = RAW_DIR / "vsx" / "cone"
DELAY_S = 2.0
BLOCKED = {403, 405, 429}


class VSXError(RuntimeError):
    pass


class VSXBlocked(RuntimeError):
    pass


def _parse(payload: dict) -> list[dict]:
    if not isinstance(payload, dict) or "VSXObjects" not in payload:
        raise VSXError(f"unexpected VSX response: {str(payload)[:200]}")
    objs = payload["VSXObjects"]
    if objs == [] or objs == {}:
        return []
    if not isinstance(objs, dict) or "VSXObject" not in objs:
        raise VSXError(f"unexpected VSXObjects block: {str(objs)[:200]}")
    rows = objs["VSXObject"]
    return [rows] if isinstance(rows, dict) else list(rows)


def cached(star_id: str) -> list[dict] | None:
    cache = CONE_DIR / f"{star_id}.json"
    return _parse(json.loads(cache.read_text())) if cache.exists() else None


def cone(session: requests.Session, star_id: str, ra: float, dec: float) -> list[dict]:
    cache = CONE_DIR / f"{star_id}.json"
    hit = cached(star_id)
    if hit is not None:
        return hit
    params = {"view": "api.list", "ra": f"{ra:.6f}", "dec": f"{dec:.6f}",
              "radius": f"{RADIUS_ARCSEC / 3600:.7f}", "format": "json"}
    for attempt in range(4):
        try:
            r = session.get(API, params=params, timeout=60)
            if r.status_code in BLOCKED:
                raise VSXBlocked(f"HTTP {r.status_code} from VSX (rate limit?)")
            r.raise_for_status()
            payload = r.json()
            rows = _parse(payload)          # validate before caching
            break
        except (requests.RequestException, ValueError, VSXError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)
    part = cache.with_name(cache.name + ".part")
    part.write_text(json.dumps(payload))
    part.replace(cache)
    time.sleep(DELAY_S)
    return rows


def base_type(vsx_type: str) -> str:
    """'RRAB/BL' -> 'RRAB', 'EA+DSCT' -> 'EA', 'EW:' -> 'EW' (for the conservative exclusion)."""
    return re.split(r"[/+|:]", vsx_type.strip())[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-only", action="store_true", help="no network; summarise cached answers")
    args = ap.parse_args()
    sample = pd.read_parquet(INTERIM_DIR / "ogle_sample.parquet")
    sample["ztf_sky"] = sample["dec_deg"] > ZTF_DEC_MIN
    todo = sample[sample["ztf_sky"]]
    print(f"{len(sample)} training stars, {len(todo)} in the ZTF sky (dec > {ZTF_DEC_MIN}): querying VSX")
    CONE_DIR.mkdir(parents=True, exist_ok=True)

    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    matches, checked = [], set()
    blocked = None
    for r in tqdm(todo.itertuples(), total=len(todo), desc="VSX cone"):
        try:
            rows = cached(r.id) if (args.cache_only or blocked) else cone(s, r.id, r.ra_deg, r.dec_deg)
        except VSXBlocked as e:
            blocked = str(e)
            rows = None
        if rows is None:
            continue
        checked.add(r.id)
        for o in rows:
            matches.append({"id": r.id, "vsx_name": o.get("Name"), "vsx_oid": o.get("OID"),
                            "vsx_type": (o.get("VariabilityType") or "").strip(),
                            "vsx_period": pd.to_numeric(o.get("Period"), errors="coerce"),
                            "vsx_ra": float(o["RA2000"]), "vsx_dec": float(o["Declination2000"])})
    m = pd.DataFrame(matches, columns=["id", "vsx_name", "vsx_oid", "vsx_type", "vsx_period", "vsx_ra", "vsx_dec"])
    if len(m):
        pos = sample.set_index("id").loc[m["id"], ["ra_deg", "dec_deg"]]
        m["vsx_sep_arcsec"] = SkyCoord(pos["ra_deg"].values * u.deg, pos["dec_deg"].values * u.deg).separation(
            SkyCoord(m["vsx_ra"].values * u.deg, m["vsx_dec"].values * u.deg)).arcsec
        m = m.sort_values("vsx_sep_arcsec").drop_duplicates("id")
    m["vsx_label"] = m["vsx_type"].map(label_from_vsx_type)
    m["vsx_label_loose"] = m["vsx_type"].map(lambda x: label_from_vsx_type(base_type(x)))

    out = sample[["id", "label", "ra_deg", "dec_deg", "ztf_sky"]].merge(m, on="id", how="left")
    out["vsx_checked"] = out["id"].isin(checked)
    out["in_vsx"] = out["vsx_name"].notna()
    out["potential_test_star"] = out["ztf_sky"] & out["vsx_label_loose"].notna()
    out.to_parquet(INTERIM_DIR / "test_exclusion.parquet", index=False)

    g = out.groupby("label")
    summary = pd.DataFrame({
        "train": g.size(),
        "in_ztf_sky": g["ztf_sky"].sum(),
        "vsx_checked": g["vsx_checked"].sum(),
        "in_vsx": g["in_vsx"].sum(),
        "potential_test_overlap": g["potential_test_star"].sum(),
        "vsx_exact_type_agrees": (out["vsx_label"] == out["label"]).groupby(out["label"]).sum(),
    }).reindex(LABELS)
    print("\nTraining sample vs VSX (2 arcsec, ZTF-sky stars only):")
    print(summary.to_string())
    mm = out[out["in_vsx"]]
    print("\nVSX types of matched training stars (top 8 per OGLE label):")
    for lab in LABELS:
        vc = mm[mm["label"] == lab]["vsx_type"].value_counts().head(8)
        print(f"  {lab:6s} " + ", ".join(f"{k}:{v}" for k, v in vc.items()))
    print(f"\n{int(out['potential_test_star'].sum())} training stars go on the test-set exclusion list; "
          f"all {len(out)} training positions are also vetoed (2\") when the test set is built.")
    print(f"wrote {INTERIM_DIR / 'test_exclusion.parquet'}")
    n_left = int((out["ztf_sky"] & ~out["vsx_checked"]).sum())
    if n_left:
        why = f"stopped: {blocked}" if blocked else "cache-only run"
        print()
        print(f"INCOMPLETE ({why}): {n_left} ZTF-sky stars not yet checked; rerun later to resume.")


if __name__ == "__main__":
    main()
