"""Offline checks of the VSX (VizieR TSV) parser and the ZTF light-curve reader."""

import pandas as pd
import pytest

from varstar.vsx import COLUMNS, VSXQueryError, _parse_tsv
from varstar.ztf import read_lightcurve

HEADER = "\t".join(COLUMNS)
UNITS = "\t".join([" "] * len(COLUMNS))
DASHES = "\t".join(["-" * 3] * len(COLUMNS))


def _tsv(*rows):
    return "\n".join(["#", "#Table\tB_vsx_vsx:", HEADER, UNITS, DASHES, *rows, ""])


def test_vsx_parses_rows():
    row = "\t".join([" 1558171", "ZTF J003247.32+465630.7  ", "0", "EW   ", " ", " 18.320", " ", "r  ",
                     " ", "     0.340519000000", " ", "  8.19718", " 46.94188"])
    df = _parse_tsv(_tsv(row))
    assert len(df) == 1
    r = df.iloc[0]
    assert r["OID"] == 1558171 and r["Type"] == "EW" and r["Name"] == "ZTF J003247.32+465630.7"
    assert abs(r["Period"] - 0.340519) < 1e-9 and abs(r["DEJ2000"] - 46.94188) < 1e-9


def test_vsx_database_error_raises_instead_of_returning_no_rows():
    text = '#INFO\tError\tThe database is not currently reachable.\n#INFO\tError\tPostgres connect error\n'
    with pytest.raises(VSXQueryError):
        _parse_tsv(text)


def test_vsx_truncated_output_raises():
    with pytest.raises(VSXQueryError):
        _parse_tsv("#INFO\tWarning: output truncated to 50 rows\n" + _tsv())


def test_ztf_reader_keeps_best_object_and_clean_r_points(tmp_path):
    rows = []
    for i in range(40):                                    # object A: 40 clean r points
        rows.append(dict(oid=1, hjd=2458200.0 + i, mag=15.0, magerr=0.02, catflags=0, filtercode="zr"))
    for i in range(10):                                    # object B: fewer points
        rows.append(dict(oid=2, hjd=2458300.0 + i, mag=15.1, magerr=0.02, catflags=0, filtercode="zr"))
    rows.append(dict(oid=1, hjd=2458400.0, mag=15.0, magerr=0.02, catflags=32768, filtercode="zr"))  # flagged
    rows.append(dict(oid=1, hjd=2458401.0, mag=15.0, magerr=0.02, catflags=0, filtercode="zg"))     # g band
    path = tmp_path / "lc.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    lc = read_lightcurve(path)
    assert len(lc) == 40 and set(lc["oid"]) == {1}
    assert lc["t"].is_monotonic_increasing


def test_ztf_reader_empty_file(tmp_path):
    path = tmp_path / "lc.csv"
    path.write_text("oid,expid,hjd,mjd,mag,magerr,catflags,filtercode\n")
    assert read_lightcurve(path).empty
