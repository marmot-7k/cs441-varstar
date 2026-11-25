"""ZTF r-band light curves from the IRSA light-curve service (public data releases).

    path = fetch_lightcurve(ra, dec, RAW_DIR / "ztf" / "lc" / f"{vsx_oid}.csv")
    lc = read_lightcurve(path)      # DataFrame t (HJD), mag, err, or empty

Only the public sky position is sent. The raw CSV (all r-band rows for every
ZTF object within the search radius) is cached as downloaded, so the choices
made in ``read_lightcurve`` can change later without re-downloading.

``read_lightcurve`` choices:
* r band only (filtercode "zr"), quality flags clean (catflags == 0), finite
  magnitudes and positive errors;
* ZTF splits a star into several object IDs (one per field / CCD quadrant),
  with small zero-point offsets between them. The object with the most good
  points is kept; the others are dropped rather than merged.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from varstar.ogle import USER_AGENT

IRSA_URL = "https://irsa.ipac.caltech.edu/cgi-bin/ZTF/nph_light_curves"
RADIUS_ARCSEC = 1.5
REQUIRED = ("oid", "hjd", "mag", "magerr", "catflags", "filtercode")


REFERENCE_N = 100    # last candidates per class in draw order: cadence reference, never test stars


class ZTFQueryError(RuntimeError):
    pass


def reference_mask(cand: pd.DataFrame) -> pd.Series:
    """True for the cadence-reference candidates (the last REFERENCE_N per class in draw order)."""
    n = cand.groupby("label")["draw_rank"].transform("count")
    return cand["draw_rank"] >= n - REFERENCE_N


def fetch_lightcurve(ra: float, dec: float, dest: Path, *, timeout: float = 120.0,
                     retries: int = 3, polite_delay: float = 1.0) -> Path:
    """Download (once) all ZTF r-band rows within RADIUS_ARCSEC of (ra, dec)."""
    if dest.exists():
        return dest
    params = {"POS": f"CIRCLE {ra:.6f} {dec:.6f} {RADIUS_ARCSEC / 3600:.6f}",
              "BANDNAME": "r", "FORMAT": "csv"}
    last: Exception | None = None
    for attempt in range(retries):
        try:
            r = requests.get(IRSA_URL, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
            if r.status_code in (403, 429):
                raise ZTFQueryError(f"IRSA refused the request (HTTP {r.status_code}); slow down")
            r.raise_for_status()
            head = r.text.split("\n", 1)[0].strip().split(",")
            if not set(REQUIRED) <= set(head):
                raise ZTFQueryError(f"unexpected IRSA response: {r.text[:200]!r}")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_name(dest.name + ".part")
            tmp.write_text(r.text, encoding="utf-8")
            tmp.replace(dest)
            time.sleep(polite_delay)
            return dest
        except ZTFQueryError:
            raise
        except requests.RequestException as e:
            last = e
            time.sleep(5.0 * (attempt + 1))
    raise ZTFQueryError(f"IRSA request failed after {retries} attempts: {last}")


def read_lightcurve(path: Path) -> pd.DataFrame:
    """Clean r-band light curve of the best-sampled ZTF object: columns t (HJD), mag, err, oid."""
    raw = pd.read_csv(path)
    empty = pd.DataFrame({"t": pd.Series(dtype=float), "mag": pd.Series(dtype=float),
                          "err": pd.Series(dtype=float), "oid": pd.Series(dtype="int64")})
    if raw.empty:
        return empty
    m = ((raw["filtercode"] == "zr") & (raw["catflags"] == 0) & np.isfinite(raw["mag"])
         & np.isfinite(raw["hjd"]) & (raw["magerr"] > 0))
    good = raw[m]
    if good.empty:
        return empty
    best = good["oid"].value_counts().idxmax()
    lc = good[good["oid"] == best].sort_values("hjd")
    return pd.DataFrame({"t": lc["hjd"].to_numpy(float), "mag": lc["mag"].to_numpy(float),
                         "err": lc["magerr"].to_numpy(float), "oid": lc["oid"].to_numpy("int64")})
