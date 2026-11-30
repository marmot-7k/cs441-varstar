"""App support (varstar.predict): input parsing offline; the frozen model on the bundled examples."""

from pathlib import Path

import numpy as np
import pytest

from varstar.paths import ROOT
from varstar.predict import MODEL_PATH, NotEnoughData, classify, load_model, read_lightcurve_table

EXAMPLES = sorted((ROOT / "app" / "examples").glob("*.csv"))


def test_headerless_whitespace():
    lc = read_lightcurve_table("# comment\n2459000.1 15.20 0.01\n2459001.2 15.30 0.02\n2459002.3 15.10 0.01\n")
    assert len(lc.t) == 3 and lc.columns["time"] == "col1"
    assert np.allclose(lc.mag, [15.2, 15.3, 15.1]) and np.allclose(lc.err, [0.01, 0.02, 0.01])


def test_header_csv_sorted_and_cleaned():
    lc = read_lightcurve_table(b"MJD,Mag,MagErr\n3.0,15.3,0.02\n1.0,15.1,0.01\n2.0,nan,0.01\n")
    assert list(lc.t) == [1.0, 3.0]                       # sorted, non-numeric row dropped
    assert lc.columns == {"time": "MJD", "mag": "Mag", "err": "MagErr"}
    assert any("Dropped 1" in n for n in lc.notes)


def test_missing_error_column_is_assumed():
    lc = read_lightcurve_table("1 15.0\n2 15.1\n")
    assert np.all(lc.err == 0.02) and any("assumed" in n for n in lc.notes)


def test_ztf_irsa_table():
    rows = ["oid,hjd,mag,magerr,catflags,filtercode",
            "1,2459000.1,15.0,0.01,0,zr", "1,2459000.2,15.5,0.01,0,zg",
            "1,2459001.1,15.1,0.01,32768,zr", "1,2459002.1,15.2,0.01,0,zr",
            "2,2459003.1,15.3,0.01,0,zr"]
    lc = read_lightcurve_table("\n".join(rows))
    assert list(lc.mag) == [15.0, 15.2]                  # zr only, catflags 0, best-sampled oid
    assert len(lc.notes) == 3


def test_unreadable_header_raises():
    with pytest.raises(ValueError):
        read_lightcurve_table("hello,world\nfoo,bar\n")


@pytest.fixture(scope="module")
def model():
    if not MODEL_PATH.exists():
        pytest.skip("no frozen model in models/")
    return load_model()


@pytest.mark.slow
def test_too_little_data(model):
    t = np.arange(10.0)
    with pytest.raises(NotEnoughData):
        classify(t, 15 + 0.1 * np.sin(t), np.full(10, 0.01), model)


@pytest.mark.slow
@pytest.mark.parametrize("path", EXAMPLES, ids=[p.stem.split("_OGLE")[0] for p in EXAMPLES])
def test_examples_classified_as_their_class(model, path: Path):
    """The examples are OGLE training stars, so this checks the plumbing, not generalisation."""
    lc = read_lightcurve_table(path.read_bytes())
    res = classify(lc.t, lc.mag, lc.err, model)
    assert res.top == path.stem.split("_OGLE")[0]
    assert np.isclose(res.probabilities.sum(), 1.0)
    assert res.outside_range == []
