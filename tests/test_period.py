"""Synthetic sanity checks for varstar.period (no network, no OGLE data)."""

import numpy as np
import pytest

from varstar.period import find_period

SEED = 441


def _sampling(n=250, baseline=900.0):
    rng = np.random.default_rng(SEED)
    # nightly-ish sampling: random nights, random time within ~8 h window
    nights = np.sort(rng.choice(int(baseline), size=n, replace=True)).astype(float)
    return nights + rng.uniform(0, 0.33, size=n), rng


def _noisy(mag, rng, sigma=0.01):
    return mag + rng.normal(0, sigma, size=mag.size), np.full(mag.size, sigma)


def _sawtooth_pulsator(t, P):
    """RRab-like: fast rise, slow decline (skewed)."""
    ph = (t / P) % 1.0
    return 15.0 + np.where(ph < 0.15, 0.4 - ph / 0.15 * 0.8, -0.4 + (ph - 0.15) / 0.85 * 0.8)


def _contact_binary(t, P, depth1=0.40, depth2=0.36):
    """W UMa-like: continuous variation, two minima per orbit, V-shaped minima."""
    ph = (t / P) % 1.0
    d1 = depth1 * np.exp(-0.5 * ((ph - 0.0 + 0.5) % 1.0 - 0.5) ** 2 / 0.06**2)
    d2 = depth2 * np.exp(-0.5 * (ph - 0.5) ** 2 / 0.06**2)
    ellip = 0.12 * (1 + np.cos(4 * np.pi * ph)) / 2   # faintest at conjunctions (phase 0, 0.5)
    return 15.0 + d1 + d2 + ellip


def _detached_binary(t, P, depth1=0.6, depth2=0.25, width=0.025):
    ph = (t / P) % 1.0
    d1 = depth1 * (np.abs((ph + 0.5) % 1.0 - 0.5) < width)
    d2 = depth2 * (np.abs(ph - 0.5) < width)
    return 15.0 + d1 + d2


def _rel(a, b):
    return abs(a / b - 1)


def test_sinusoid_not_doubled():
    t, rng = _sampling()
    P = 0.3137
    mag, err = _noisy(15 + 0.2 * np.sin(2 * np.pi * t / P), rng)
    r = find_period(t, mag, err)
    assert _rel(r.period, P) < 1e-3
    assert not r.doubled


def test_skewed_pulsator_not_doubled():
    t, rng = _sampling()
    P = 0.5731
    mag, err = _noisy(_sawtooth_pulsator(t, P), rng)
    r = find_period(t, mag, err)
    assert _rel(r.period, P) < 1e-3
    assert not r.doubled


def test_contact_binary_is_doubled():
    t, rng = _sampling()
    P = 0.3712
    mag, err = _noisy(_contact_binary(t, P), rng)
    r = find_period(t, mag, err)
    assert _rel(r.period_ls, P / 2) < 1e-3     # LS lands on half the orbit ...
    assert _rel(r.period, P) < 1e-3            # ... and the pipeline fixes it,
    # either by selecting the full-orbit candidate or by doubling the half-orbit one
    assert r.doubled or _rel(r.period_base, P) < 1e-3


@pytest.mark.slow
def test_detached_binary_recovered():
    t, rng = _sampling(n=300, baseline=2000.0)
    P = 3.4164
    mag, err = _noisy(_detached_binary(t, P), rng)
    r = find_period(t, mag, err)
    assert _rel(r.period, P) < 2e-3
