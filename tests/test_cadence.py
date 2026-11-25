"""Nights, night weights, and robustness of the features to densely observed nights."""

import numpy as np
from scipy import stats

from varstar.cadence import day_boundary, night_index, night_weights
from varstar.features import MODEL_FEATURES, UNSTABLE_FEATURES, FEATURE_NAMES, extract_features
from varstar.period import wquantile


def _site_times(rng, n_nights, start_frac, length_d, per_night=1):
    """Observation times of a site whose nights run from start_frac to start_frac + length (days)."""
    nights = np.sort(rng.choice(np.arange(2000), size=n_nights, replace=False)).astype(float)
    t = [n + start_frac + rng.uniform(0, length_d, per_night) for n in nights]
    return np.sort(np.concatenate(t)), nights


def test_nights_follow_the_site_not_integer_days():
    rng = np.random.default_rng(441)
    # Palomar-like: nights from 0.65 to 1.05 of the HJD day, so they straddle the integer boundary
    t, nights = _site_times(rng, 80, 0.65, 0.40, per_night=5)
    idx = night_index(t)
    assert len(np.unique(idx)) == 80
    assert np.all(np.diff(idx)[np.diff(t) < 0.3] == 0)        # same night -> same label
    b = day_boundary(t)
    assert 0.05 < b < 0.65                                    # boundary falls in the daytime gap


def test_night_weights_sum_to_number_of_nights():
    rng = np.random.default_rng(441)
    t, _ = _site_times(rng, 50, 0.2, 0.3, per_night=1)
    t = np.sort(np.r_[t, t[10] + np.linspace(0.001, 0.05, 40)])      # one dense night
    w = night_weights(t)
    assert abs(w.sum() - 50) < 1e-9
    assert np.sum(np.isclose(w, 1 / 41)) == 41 and np.sum(w == 1.0) == 49


def test_weighted_quantile_matches_numpy_for_equal_weights():
    x = np.random.default_rng(441).normal(size=101)
    q = [0.05, 0.5, 0.95]
    assert np.allclose(wquantile(x, np.ones_like(x), q), np.quantile(x, q))


def test_model_features_drop_exactly_the_unstable_ones():
    assert set(MODEL_FEATURES) | set(UNSTABLE_FEATURES) == set(FEATURE_NAMES)
    assert not set(MODEL_FEATURES) & set(UNSTABLE_FEATURES)
    assert len(MODEL_FEATURES) == 26


def _rrab(t, P=0.57):
    ph = (t / P) % 1.0
    return 15.0 + np.where(ph < 0.15, 0.8 * (1 - ph / 0.15), 0.8 * (ph - 0.15) / 0.85) - 0.4


def test_a_dense_night_barely_moves_the_features():
    """A high-cadence night (120 points over 3 h, one phase range) added to 150 single-point
    nights: night weighting keeps the distribution statistics close to those without it, while
    the unweighted statistics would shift a lot."""
    rng = np.random.default_rng(441)
    t, _ = _site_times(rng, 150, 0.2, 0.3)
    dense = t[75] + np.linspace(0.0, 0.12, 120)              # covers ~20% of the phase, one night
    t2 = np.sort(np.r_[t, dense[1:]])
    y1 = _rrab(t) + rng.normal(0, 0.02, len(t))
    y2 = _rrab(t2) + rng.normal(0, 0.02, len(t2))
    f1 = extract_features(t, y1, np.full(len(t), 0.02))
    f2 = extract_features(t2, y2, np.full(len(t2), 0.02))
    assert abs(f1["log10_period"] - f2["log10_period"]) < 1e-3
    unweighted_shift = abs(stats.skew(y2) - stats.skew(y1))
    assert abs(f2["skew"] - f1["skew"]) < 0.25 * unweighted_shift
    for k, tol in (("skew", 0.15), ("kurtosis", 0.3), ("amp_p5_95", 0.06), ("amp_fit", 0.06),
                   ("beyond1std", 0.05), ("stetson_k", 0.03), ("r21", 0.08)):
        assert abs(f2[k] - f1[k]) < tol, (k, f1[k], f2[k])
