"""Bulk VSX (AAVSO Variable Star indeX) queries through VizieR (catalog B/vsx/vsx).

Used to draw ZTF test-set candidates by type. Every response is validated: a
VizieR mirror whose database is down still answers HTTP 200 with an error
INFO block and no rows, which a naive parser reads as "no stars". Here that
raises ``VSXQueryError`` instead.

Only catalog constraints (type, declination, magnitude) are sent; nothing
about the user or the project.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import requests

from varstar.ogle import USER_AGENT

# Mirrors tried in order. CDS (Strasbourg) and the CfA mirror were down or
# unreachable from this machine in Nov 2026; IDIA (South Africa) worked.
MIRRORS = ("https://vizier.idia.ac.za", "https://vizier.cds.unistra.fr", "https://vizier.cfa.harvard.edu")
COLUMNS = ("OID", "Name", "V", "Type", "l_max", "max", "u_max", "n_max",
           "l_Period", "Period", "u_Period", "RAJ2000", "DEJ2000")


class VSXQueryError(RuntimeError):
    pass


def _parse_tsv(text: str) -> pd.DataFrame:
    lines = text.replace("\r", "").split("\n")
    errors = [l for l in lines if l.startswith("#INFO") and "Error" in l]
    if errors:
        raise VSXQueryError("VizieR error: " + " | ".join(errors[:3]))
    if any("truncated" in l.lower() for l in lines if l.startswith("#")):
        raise VSXQueryError("VizieR output was truncated")
    try:
        h = next(i for i, l in enumerate(lines) if l.startswith("OID\t"))
    except StopIteration:
        raise VSXQueryError("no VSX table header in response") from None
    header = lines[h].split("\t")
    if tuple(header) != COLUMNS:
        raise VSXQueryError(f"unexpected columns {header}")
    body = [l for l in lines[h + 3:] if l.strip() and not l.startswith("#")]   # skip units + dashes
    df = pd.read_csv(io.StringIO("\n".join(body)), sep="\t", header=None, names=list(COLUMNS),
                     dtype=str, keep_default_na=False)
    df = df.apply(lambda c: c.str.strip())
    for c in ("OID", "V"):
        df[c] = pd.to_numeric(df[c], errors="raise").astype("int64")
    for c in ("max", "Period", "RAJ2000", "DEJ2000"):
        df[c] = pd.to_numeric(df[c].replace("", None), errors="coerce")
    return df


def query_type(vsx_type: str, cache: Path, *, dec_min: float = -30.0, max_mag=(13.5, 18.5),
               timeout: float = 600.0) -> pd.DataFrame:
    """All confirmed (V=0) VSX stars of exactly ``vsx_type`` with dec > dec_min, a period,
    and magnitude-at-maximum in ``max_mag``. Cached as parquet at ``cache``."""
    if cache.exists():
        return pd.read_parquet(cache)
    params = {"-source": "B/vsx/vsx", "-out": ",".join(COLUMNS), "-out.max": "unlimited",
              "Type": f"=={vsx_type}", "V": "==0", "DEJ2000": f">{dec_min}",
              "max": f"{max_mag[0]}..{max_mag[1]}", "Period": ">0"}
    last: Exception | None = None
    for base in MIRRORS:
        try:
            r = requests.get(f"{base}/viz-bin/asu-tsv", params=params, timeout=timeout,
                             headers={"User-Agent": USER_AGENT})
            r.raise_for_status()
            df = _parse_tsv(r.text)
            break
        except (requests.RequestException, VSXQueryError) as e:
            last = e
    else:
        raise VSXQueryError(f"all VizieR mirrors failed for {vsx_type}: {last}")
    bad = df[df["Type"] != vsx_type]
    if len(bad):
        raise VSXQueryError(f"{len(bad)} rows of another type returned for {vsx_type}")
    df["mirror"] = base
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_name(cache.name + ".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(cache)
    return df
