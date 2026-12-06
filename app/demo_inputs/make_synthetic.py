"""Synthetic, densely sampled ZTF-like contact-binary light curve for the app demo.

Not a real star: the light curve is a made-up W UMa-type shape sampled on a made-up
ZTF-like cadence (4 seasons, about half the nights observed, 1-3 visits per night).
Usage: python make_synthetic.py OUT.csv [PERIOD]
"""
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1])
P = float(sys.argv[2]) if len(sys.argv) > 2 else 0.3712
rng = np.random.default_rng(441)

t0 = 2458250.0                      # spring 2018, start of ZTF public survey
times = []
for season in range(4):
    start = t0 + 365.25 * season
    for night in range(240):        # ~8-month observing season
        if rng.random() > 0.45:     # weather, scheduling
            continue
        base = start + night + rng.uniform(0.70, 0.95)   # Palomar night in HJD fraction
        k = rng.choice([1, 2, 3], p=[0.35, 0.45, 0.20])
        times.extend(base + np.sort(rng.uniform(0.0, 0.12, k)))
t = np.array(times)

phi = ((t - t0) / P) % 1.0
# W UMa-type: continuous variation, minima at phase 0 and 0.5, primary slightly deeper,
# fairly sharp minima (harmonic at 4x the orbital frequency).
x = 2 * np.pi * phi
model = 16.40 + 0.20 * (1 + np.cos(2 * x)) / 2 + 0.025 * np.cos(x) + 0.03 * (1 + np.cos(4 * x)) / 2
err = 0.015 + 0.01 * rng.random(len(t))
mag = model + rng.normal(0, err)

with out.open("w", encoding="utf-8", newline="\n") as f:
    f.write("# SYNTHETIC light curve (not a real star): ZTF-like dense cadence, W UMa-type contact binary,\n")
    f.write(f"# true period {P} d. Made for the app demo of the many-nights caution.\n")
    f.write("hjd,mag,magerr\n")
    for a, b, c in zip(t, mag, err):
        f.write(f"{a:.6f},{b:.4f},{c:.4f}\n")
print(len(t), "points;", len(np.unique(np.floor(t - 0.5))), "nights")
