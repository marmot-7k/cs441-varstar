"""ZTF-like degradation of OGLE light curves (training-set augmentation only).

The classifier is trained on OGLE I-band light curves but tested on ZTF r-band
ones. ZTF light curves differ in cadence, number of points, baseline, noise and,
for pulsating stars, amplitude. ``ztf_like`` produces a plausible ZTF-like
version of an OGLE light curve so the classifier sees that variety in training
and the feature-stability report can measure how much each feature moves.

Steps (all randomised with the caller's generator):

1. **Baseline window**: a random window of 2150-2760 d, or the whole light
   curve if shorter.
2. **Cadence / number of nights**: at most one point per night, then a random
   subset of nights so that N ~ log-uniform(50, 760), capped by the nights
   OGLE has in the window (OGLE light curves have ~120-180 nights, so most
   copies keep every night of their window).

Both ranges are the 5th-95th percentiles of real ZTF r-band light curves of
520 cadence-reference stars (scripts/13_ztf_cadence_reference.py; observation
times only, never test stars): distinct nights 48 / 537 / 760 (5th / median /
95th), baseline 2152 / 2732 / 2762 d. ZTF often has many points per night;
the features weight each night equally (varstar.features), so one point per
night is the matching training representation.
3. **Amplitude, I -> r**: pulsation amplitudes grow toward the blue
   (A_V / A_I ~ 1.6 for RR Lyrae and Cepheids; r lies between V and I), so
   pulsator light curves are stretched about their median by U(1.15, 1.45).
   Eclipse depths are nearly colour-independent: U(0.95, 1.10). These are
   approximate, physically motivated ranges; this uses the training label,
   which is legitimate for augmenting *training* data and is never applied to
   test data.
4. **Noise**: a target per-point scatter sigma ~ log-uniform(0.01, 0.08) mag
   (ZTF r from ~14 to ~19.5 mag); extra Gaussian noise is added in quadrature
   where the OGLE error is smaller, and the error bars are updated.
"""

from __future__ import annotations

import zlib

import numpy as np

from varstar.cadence import night_index
from varstar.paths import SEED

AUGMENT_VERSION = "5"        # bump whenever ztf_like changes (part of the feature cache key)
PULSATORS = {"RRab", "RRc", "DCEP", "DSCT"}
AMP_SCALE = {"pulsator": (1.15, 1.45), "binary": (0.95, 1.10)}
WINDOW_D = (2150.0, 2760.0)   # ZTF reference 5th-95th percentile baseline (d)
N_POINTS = (50, 760)          # ZTF reference 5th-95th percentile distinct nights
SIGMA = (0.01, 0.08)


def rng_for(star_id: str, version: int) -> np.random.Generator:
    """Deterministic generator per (star, augmentation index), seeded from 441."""
    return np.random.default_rng([SEED, zlib.crc32(star_id.encode()), version])


def _log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


def ztf_like(t, mag, err, label: str, rng: np.random.Generator):
    """Return (t, mag, err) of a ZTF-like version of an OGLE light curve."""
    t = np.asarray(t, float)
    mag = np.asarray(mag, float)
    err = np.asarray(err, float)
    order = np.argsort(t)
    t, mag, err = t[order], mag[order], err[order]

    # 1. baseline window
    width = rng.uniform(*WINDOW_D)
    span = t[-1] - t[0]
    if span > width:
        # Anchor the window on a real observation (as its first or its last night)
        # and require it to hold at least N_POINTS[0] distinct nights (OGLE light
        # curves can have multi-year gaps, and step 2 keeps one point per night);
        # if no window is that full, take the fullest one.
        starts = np.unique(np.clip(np.r_[t, t - width], t[0], t[-1] - width))
        _, first = np.unique(night_index(t), return_index=True)   # t is sorted
        first_t = t[first]                                 # first time of each night, ascending
        counts = (np.searchsorted(first_t, starts + width, side="right")
                  - np.searchsorted(first_t, starts, side="left"))
        full = np.flatnonzero(counts >= min(N_POINTS[0], len(first_t)))
        start = starts[rng.choice(full)] if len(full) else starts[int(np.argmax(counts))]
        m = (t >= start) & (t <= start + width)
        t, mag, err = t[m], mag[m], err[m]

    # 2. one point per night, then a random subset of nights
    night = night_index(t)
    shuffled = rng.permutation(len(t))                     # a random point within each night
    _, first = np.unique(night[shuffled], return_index=True)
    idx = np.sort(shuffled[first])
    n_target = int(round(_log_uniform(rng, *N_POINTS)))
    if len(idx) > n_target:
        idx = np.sort(rng.choice(idx, size=n_target, replace=False))
    t, mag, err = t[idx], mag[idx], err[idx]

    # 3. amplitude I -> r
    lo, hi = AMP_SCALE["pulsator" if label in PULSATORS else "binary"]
    med = np.median(mag)
    mag = med + rng.uniform(lo, hi) * (mag - med)

    # 4. noise
    sigma = _log_uniform(rng, *SIGMA)
    extra = np.sqrt(np.maximum(sigma**2 - err**2, 0.0))
    mag = mag + rng.normal(0.0, 1.0, size=mag.size) * extra
    err = np.sqrt(err**2 + extra**2)
    return t, mag, err
