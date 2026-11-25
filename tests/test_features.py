"""Feature-function and augmentation checks (synthetic, offline)."""

import numpy as np
import pytest

from test_period import _contact_binary, _noisy, _sampling, _sawtooth_pulsator
from varstar.augment import N_POINTS, rng_for, ztf_like
from varstar.cadence import night_index
from varstar.features import FEATURE_NAMES, extract_features


@pytest.fixture(scope="module")
def pulsator():
    t, rng = _sampling()
    mag, err = _noisy(_sawtooth_pulsator(t, 0.5731), rng)
    return t, mag, err


def test_names_and_finite(pulsator):
    f = extract_features(*pulsator)
    assert tuple(f) == FEATURE_NAMES
    assert all(np.isfinite(v) for v in f.values())


def test_invariant_to_time_and_magnitude_offsets(pulsator):
    t, mag, err = pulsator
    a = extract_features(t, mag, err)
    b = extract_features(t + 2_458_000.0, mag + 3.0, err)
    for k in FEATURE_NAMES:
        assert np.isclose(a[k], b[k], rtol=1e-4, atol=1e-4), k   # period refinement converges to ~1e-4/T


def test_deterministic(pulsator):
    assert extract_features(*pulsator) == extract_features(*pulsator)


def test_too_few_points_gives_nan():
    t = np.arange(10.0)
    f = extract_features(t, np.sin(t), np.full(10, 0.01))
    assert all(np.isnan(v) for v in f.values())


def test_empty_and_all_bad_input_gives_nan():
    for t, m, e in [(np.array([]), np.array([]), np.array([])),
                    (np.arange(5.0), np.full(5, np.nan), np.full(5, 0.01))]:
        assert all(np.isnan(v) for v in extract_features(t, m, e).values())


def test_ztf_window_never_lands_in_a_gap():
    # two observing blocks separated by a 3000-day gap: every window must contain data
    t = np.r_[np.arange(0, 200, 1.0), np.arange(3200, 3400, 1.0)]
    mag = 15 + 0.1 * np.sin(t)
    err = np.full(t.size, 0.01)
    for k in range(50):
        ta, _, _ = ztf_like(t, mag, err, "RRab", rng_for("GAP", k))
        assert len(ta) >= N_POINTS[0]


def test_ztf_window_has_enough_nights_when_ogle_has_many_points_per_night():
    # a dense block (20 points/night for 10 nights) then two sparse ones (1/night, 100 nights):
    # a points-based anchor accepts short windows inside the dense block (only 10 nights)
    t = np.r_[np.arange(0, 10, 0.05), np.arange(1000, 1100, 1.0), np.arange(2500, 2600, 1.0)]
    mag = 15 + 0.1 * np.sin(t)
    err = np.full(t.size, 0.01)
    for k in range(30):
        ta, _, _ = ztf_like(t, mag, err, "RRab", rng_for("DENSE", k))
        assert len(ta) >= N_POINTS[0]


def test_ztf_window_can_end_on_the_last_season():
    # a few early nights, then a long gap, then a full season at the very end of the baseline:
    # windows that may only *start* on an observation can never reach the last season
    t = np.r_[np.arange(0, 600, 30.0), np.arange(2900, 3050, 1.0)]
    mag = 15 + 0.1 * np.sin(t)
    err = np.full(t.size, 0.01)
    for k in range(30):
        ta, _, _ = ztf_like(t, mag, err, "RRab", rng_for("LATE", k))
        assert len(ta) >= N_POINTS[0]


def test_fourier_fit_is_not_free_inside_phase_gaps():
    from varstar.period import _bic_fit, _excursion, EXCURSION_MAX
    # period of exactly 1 d sampled once per night at nearly the same time: phases cover ~0.15
    rng = np.random.default_rng(441)
    t = np.sort(np.arange(200) + rng.uniform(0, 0.15, 200))
    y = 0.3 * np.sin(2 * np.pi * t / 0.37) + rng.normal(0, 0.02, t.size)   # true P = 0.37 d
    sw = np.full(t.size, 50.0)
    _, K, coef = _bic_fit(t, y, sw, 1.0)
    assert K == 1 or _excursion(coef, (t / 1.0) % 1.0) <= EXCURSION_MAX
    amp = 2 * np.hypot(coef[1::2], coef[2::2]).sum()
    assert amp <= 2.0 * np.ptp(y)


def test_contact_binary_shape_features():
    t, rng = _sampling()
    P = 0.3712
    mag, err = _noisy(_contact_binary(t, P), rng)
    f = extract_features(t, mag, err)
    assert abs(f["log10_period"] - np.log10(P)) < 1e-3
    assert f["asym"] < 0.2                      # symmetric eclipses


def test_ztf_like_is_deterministic_and_degrades(pulsator):
    t, mag, err = pulsator
    a = ztf_like(t, mag, err, "RRab", rng_for("OGLE-X", 1))
    b = ztf_like(t, mag, err, "RRab", rng_for("OGLE-X", 1))
    c = ztf_like(t, mag, err, "RRab", rng_for("OGLE-X", 2))
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not np.array_equal(a[0], c[0]) or not np.array_equal(a[1], c[1])
    ta, ma, ea = a
    assert len(ta) <= len(t) and len(np.unique(night_index(ta))) == len(ta)   # <= 1 point per night
    assert np.all(ea >= np.interp(ta, t, err) - 1e-12)                      # errors never shrink
