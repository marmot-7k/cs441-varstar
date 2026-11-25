"""Nights and night weights, shared by features, augmentation and cadence reports.

A *night* is a 1-day bin whose boundary is placed in the middle of the largest
gap in the time-of-day distribution of the observations. A ground-based
survey never observes in its local daytime, so the boundary falls in daytime
and one observing night is one bin, whatever the site's longitude (HJD
integer boundaries fall in the Palomar night, for example). No site
information is needed, so the app can use the same definition on any upload.

Night weights give every night the same total weight (1 / points on that
night), so a night observed 100 times in a high-cadence sequence counts as
much as a night observed once. With one point per night they are all 1.
"""

from __future__ import annotations

import numpy as np


def day_boundary(t) -> float:
    """Fraction of the day (0..1) in the middle of the largest time-of-day gap."""
    frac = np.sort(np.mod(np.asarray(t, float), 1.0))
    if len(frac) < 2:
        return 0.0
    gaps = np.diff(np.r_[frac, frac[0] + 1.0])          # circular
    i = int(np.argmax(gaps))
    return float((frac[i] + gaps[i] / 2.0) % 1.0)


def night_index(t) -> np.ndarray:
    """Integer night label per observation (same label = same observing night)."""
    t = np.asarray(t, float)
    if len(t) == 0:
        return np.zeros(0, np.int64)
    return np.floor(t - day_boundary(t)).astype(np.int64)


def night_weights(t) -> np.ndarray:
    """1 / (number of points on the same night); sums to the number of nights."""
    night = night_index(t)
    _, inv, cnt = np.unique(night, return_inverse=True, return_counts=True)
    return 1.0 / cnt[inv]
