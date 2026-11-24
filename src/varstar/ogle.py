"""OGLE-IV OCVS access: cached downloads, README-driven catalog parsing, photometry.

Everything downloaded lands under ``data/raw/ogle/<ogle_dir>/`` mirroring the
server layout, so reruns are free: a file that already exists is never fetched
again. Stars whose photometry is missing on the server get a ``.missing``
marker so we don't re-request them either.
"""

from __future__ import annotations

import re
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from varstar.classes import OGLE_BASE_URL, ClassSpec
from varstar.paths import RAW_DIR

OGLE_RAW_DIR = RAW_DIR / "ogle"
USER_AGENT = "varstar-cs441-classifier/0.1 (python-requests)"

_session: requests.Session | None = None


def _get_session() -> requests.Session:
    global _session
    if _session is None:
        s = requests.Session()
        retry = Retry(total=5, backoff_factor=1.0, status_forcelist=(429, 500, 502, 503, 504))
        s.mount("https://", HTTPAdapter(max_retries=retry))
        s.headers["User-Agent"] = USER_AGENT
        _session = s
    return _session


def download(url: str, dest: Path, *, polite_delay: float = 0.0) -> Path | None:
    """Download ``url`` to ``dest`` unless it is already cached.

    Returns the path, or None if the server says 404 (a ``.missing`` marker is
    written so the request is not repeated on rerun). Writes go through a
    ``.part`` file so an interrupted download never leaves a truncated cache.
    """
    dest = Path(dest)
    missing_marker = dest.with_name(dest.name + ".missing")
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    if missing_marker.exists():
        return None

    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    with _get_session().get(url, timeout=60, stream=True) as resp:
        if resp.status_code == 404:
            missing_marker.touch()
            return None
        resp.raise_for_status()
        with part.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                fh.write(chunk)
    if polite_delay:
        time.sleep(polite_delay)
    part.replace(dest)
    return dest


def ogle_url(spec_dir: str, relpath: str) -> str:
    return f"{OGLE_BASE_URL}/{spec_dir}/{relpath}"


def ogle_local(spec_dir: str, relpath: str) -> Path:
    return OGLE_RAW_DIR.joinpath(*spec_dir.split("/"), *relpath.split("/"))


def fetch_ogle_file(spec_dir: str, relpath: str, **kw) -> Path | None:
    return download(ogle_url(spec_dir, relpath), ogle_local(spec_dir, relpath), **kw)


# --------------------------------------------------------------------------
# README column-spec parsing
# --------------------------------------------------------------------------

@dataclass(frozen=True)
class Column:
    start: int        # 0-based, inclusive
    end: int | None   # 0-based, exclusive; None = to end of line
    fmt: str          # Fortran-style format, e.g. "A20", "F6.3", "I2"
    units: str
    desc: str
    name: str


# "  1- 20  A20   ---  Star's ID"  |  "     41  A1  ---  Dec (sign)"  |  "103-     A  ---  Other"
_ROW_RE = re.compile(r"^\s*(\d+)(?:\s*-\s*(\d+)?)?\s+([AIF]\d*(?:\.\d+)?)\s+(\S+)\s+(.*\S)\s*$")


def _column_name(desc: str, units: str) -> str:
    d = desc.lower()
    if d.startswith("star's id"):
        return "id"
    if d.startswith(("subtype", "type", "mode")):
        return "subtype"
    if d.startswith("right ascension"):
        return f"ra_{units}"
    if d.startswith("declination"):
        return "dec_sign" if units == "---" else f"dec_{units}"
    return re.sub(r"[^a-z0-9]+", "_", d).strip("_")


def parse_readme_colspecs(readme_text: str, filename: str) -> list[Column]:
    """Extract the byte-by-byte column table for ``filename`` from an OCVS README."""
    lines = readme_text.splitlines()
    header_re = re.compile(rf"^\s*Format of .*(?<![\w-]){re.escape(filename)}(?![\w])")
    try:
        start = next(i for i, ln in enumerate(lines) if header_re.search(ln))
    except StopIteration:
        raise ValueError(f"No column table for {filename!r} in README") from None

    rows: list[list] = []
    n_rules = 0
    for ln in lines[start + 1:]:
        if re.fullmatch(r"\s*-{10,}\s*", ln):
            n_rules += 1
            if n_rules == 3:  # rule above header, rule below header, closing rule
                break
            continue
        if n_rules < 2:
            continue
        m = _ROW_RE.match(ln)
        if m:
            b0, b1, fmt, units, desc = m.groups()
            rows.append([int(b0), int(b1) if b1 else None, fmt, units, desc, ln])
        elif rows and ln.strip() and not ln.lstrip().startswith("#"):  # wrapped description
            rows[-1][4] += " " + ln.strip()

    if not rows:
        raise ValueError(f"Empty column table for {filename!r}")

    cols: list[Column] = []
    seen: dict[str, int] = {}
    for b0, b1, fmt, units, desc, raw in rows:
        # open-ended column ("103-     A") vs single byte ("     41  A1")
        open_ended = b1 is None and re.match(r"^\s*\d+\s*-", raw) is not None
        end = None if open_ended else (b1 if b1 is not None else b0)
        name = _column_name(desc, units)
        seen[name] = seen.get(name, 0) + 1
        if seen[name] > 1:
            name = f"{name}_{seen[name]}"
        cols.append(Column(b0 - 1, end, fmt, units, desc, name))
    return cols


def read_fwf_with_spec(path: Path, cols: list[Column]) -> pd.DataFrame:
    df = pd.read_fwf(
        path,
        colspecs=[(c.start, c.end) for c in cols],
        names=[c.name for c in cols],
        dtype=str,
        header=None,
    )
    for c in cols:
        if c.fmt[0] in "FI":
            df[c.name] = pd.to_numeric(df[c.name], errors="coerce")
        else:
            df[c.name] = df[c.name].str.strip()
    return df


# --------------------------------------------------------------------------
# Catalogs
# --------------------------------------------------------------------------

def _add_coords(ident: pd.DataFrame) -> pd.DataFrame:
    ra_h = ident["ra_h"] + ident["ra_m"] / 60 + ident["ra_s"] / 3600
    sign = np.where(ident["dec_sign"] == "-", -1.0, 1.0)
    dec = sign * (ident["dec_deg"] + ident["dec_arcmin"] / 60 + ident["dec_arcsec"] / 3600)
    out = ident.copy()
    out["ra_deg"] = ra_h * 15.0
    out["dec_deg"] = dec
    return out


def load_class_catalog(spec: ClassSpec) -> pd.DataFrame:
    """Download (cached) and parse the OGLE catalog for one class.

    Returns one row per star with ``id, label, subtype, ra_deg, dec_deg,
    period_catalog`` plus every other catalog column. ``period_catalog`` is for
    reference/sanity checks only -- features must use the Lomb-Scargle period.
    """
    readme_path = fetch_ogle_file(spec.ogle_dir, "README")
    ident_path = fetch_ogle_file(spec.ogle_dir, "ident.dat")
    readme = readme_path.read_text(encoding="latin-1")

    ident = read_fwf_with_spec(ident_path, parse_readme_colspecs(readme, "ident.dat"))
    ident = _add_coords(ident)[["id", "subtype", "ra_deg", "dec_deg"]]

    parts = []
    for fname in spec.catalog_files:
        cat_path = fetch_ogle_file(spec.ogle_dir, fname)
        cols = parse_readme_colspecs(readme, fname)
        cat = read_fwf_with_spec(cat_path, cols)
        period_col = next(
            c.name for c in cols
            if "period" in c.desc.lower() and "uncertainty" not in c.desc.lower()
        )
        cat = cat.rename(columns={period_col: "period_catalog"})
        cat["source_file"] = fname
        parts.append(cat)
    cat = pd.concat(parts, ignore_index=True)

    merged = cat.merge(ident, on="id", how="left", validate="one_to_one")
    merged = merged[merged["subtype"].isin(spec.ident_subtypes)].copy()
    merged.insert(1, "label", spec.label)
    lead = ["id", "label", "subtype", "ra_deg", "dec_deg", "period_catalog"]
    return merged[lead + [c for c in merged.columns if c not in lead]].reset_index(drop=True)


# --------------------------------------------------------------------------
# Photometry
# --------------------------------------------------------------------------

def phot_relpath(spec: ClassSpec, star_id: str) -> str:
    return f"{spec.phot_dir}/{star_id}.dat"


def fetch_photometry(spec: ClassSpec, star_id: str, **kw) -> Path | None:
    """Fetch one star's photometry file directly (slow: ~10-25 s/star on OGLE's server)."""
    return fetch_ogle_file(spec.ogle_dir, phot_relpath(spec, star_id), **kw)


def ensure_photometry(spec: ClassSpec, star_ids) -> dict[str, Path | None]:
    """Make sure photometry for ``star_ids`` is on disk, using the class tarball.

    Stars already on disk (from either route) are reused. Otherwise the
    archive is downloaded once (cached) and only the requested members are
    extracted, in a single streaming pass. Stars absent from the archive get a
    ``.missing`` marker. Returns {star_id: path or None}.
    """
    out: dict[str, Path | None] = {}
    need: set[str] = set()
    for sid in star_ids:
        p = ogle_local(spec.ogle_dir, phot_relpath(spec, sid))
        if p.exists() and p.stat().st_size > 0:
            out[sid] = p
        elif p.with_name(p.name + ".missing").exists():
            out[sid] = None
        else:
            need.add(sid)
    if not need:
        return out

    archive = fetch_ogle_file(spec.ogle_dir, spec.phot_archive)
    root = OGLE_RAW_DIR.joinpath(*spec.ogle_dir.split("/"))
    prefix = spec.phot_dir + "/"
    with tarfile.open(archive, "r:gz") as tf:
        for m in tf:
            name = m.name.removeprefix("./")
            if not (m.isfile() and name.startswith(prefix)):
                continue
            sid = PurePosixPath(name).stem
            if sid in need:
                tf.extract(m, path=root, filter="data")
                out[sid] = ogle_local(spec.ogle_dir, phot_relpath(spec, sid))
                need.discard(sid)
                if not need:
                    break
    for sid in need:
        p = ogle_local(spec.ogle_dir, phot_relpath(spec, sid))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.with_name(p.name + ".missing").touch()
        out[sid] = None
    return out


def read_photometry(path: Path) -> pd.DataFrame:
    """Read an OGLE photometry file as columns ``t`` (full HJD), ``mag``, ``err``.

    OCVS directories disagree on the epoch convention (some give HJD-2450000,
    some full HJD), so times are normalised to full HJD here.
    """
    df = pd.read_csv(path, sep=r"\s+", header=None, names=["t", "mag", "err"],
                     usecols=[0, 1, 2], dtype=float)
    df = df.dropna()
    if len(df) and df["t"].median() < 2_400_000:
        df["t"] = df["t"] + 2_450_000.0
    return df.sort_values("t", ignore_index=True)
