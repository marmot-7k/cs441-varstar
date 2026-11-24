"""README column-spec parsing (offline, using a snippet in the OCVS format)."""

from varstar.ogle import parse_readme_colspecs, read_fwf_with_spec

README = """\
Format of the file ident.dat:
--------------------------------------------------------------------------
 Bytes  Format Units   Description
--------------------------------------------------------------------------
  1- 18  A18   ---     Star's ID
 21- 23  A3    ---     Subtype (C - contact, NC - non-contact, CV - cata-
                       clysmic variable, ELL - ellipsoidal variable)
 25- 26  I2    h       Right ascension, equinox J2000.0 (hours)
 28- 29  I2    m       Right ascension, equinox J2000.0 (minutes)
 31- 35  F5.2  s       Right ascension, equinox J2000.0 (seconds)
     37  A1    ---     Declination, equinox J2000.0 (sign)
 38- 39  I2    deg     Declination, equinox J2000.0 (degrees)
 41- 42  I2    arcmin  Declination, equinox J2000.0 (arc minutes)
 44- 47  F4.1  arcsec  Declination, equinox J2000.0 (arc seconds)
 99-     A     ---     Other designation (from VSX)
# a comment line inside the table
--------------------------------------------------------------------------

Format of the files ecl.dat and ell.dat:
--------------------------------------------------------------------------
 Bytes  Format Units   Description
--------------------------------------------------------------------------
  1- 18  A18   ---     Star's ID
 35- 46  F12.7 days    Orbital period
--------------------------------------------------------------------------
"""


def test_ident_spec():
    cols = parse_readme_colspecs(README, "ident.dat")
    names = [c.name for c in cols]
    assert names[:2] == ["id", "subtype"]
    assert "dec_sign" in names and "ra_h" in names
    sign = cols[names.index("dec_sign")]
    assert (sign.start, sign.end) == (36, 37)          # single byte 37
    assert cols[-1].end is None                        # open-ended last column
    assert "comment" not in cols[-1].desc              # '#' lines are not descriptions
    assert "ellipsoidal" in cols[1].desc               # wrapped description joined


def test_catalog_spec_matches_filename_in_shared_header(tmp_path):
    cols = parse_readme_colspecs(README, "ell.dat")
    assert [c.name for c in cols] == ["id", "orbital_period"]
    line = "OGLE-GD-ECL-000001" + " " * 16 + "   0.5092440\n"
    f = tmp_path / "ell.dat"
    f.write_text(line)
    df = read_fwf_with_spec(f, cols)
    assert df.loc[0, "id"] == "OGLE-GD-ECL-000001"
    assert abs(df.loc[0, "orbital_period"] - 0.509244) < 1e-9
