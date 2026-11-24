"""Illustration of the ZTF-like augmentation: original vs. degraded copy.

    python scripts/07_augmentation_figure.py [--out PATH] [--copy 1]

A 2x2 figure: one RR Lyrae (RRab) and one detached binary (EB_NC), the OGLE
original on the left and its ZTF-like copy (varstar.augment.ztf_like, the
same deterministic copy used in the feature table) on the right.

The light curves are folded on the OGLE *catalog* period. This is for display
only -- nothing here feeds features or models -- and it lets the reader see
the same star twice under the same fold.

Output: reports/figures/phase1_augmentation_example.png (default)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from varstar.augment import PULSATORS, rng_for, ztf_like
from varstar.classes import DISPLAY_NAMES
from varstar.ogle import read_photometry
from varstar.paths import FIGURES_DIR, INTERIM_DIR, ROOT

STARS = ("OGLE-GD-RRLYR-00392", "OGLE-GD-ECL-016421")

# same reference palette as scripts/06_feature_report.py
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
ORIGINAL, COPY = "#2a78d6", "#eb6834"


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def _fold(t, mag, period, epoch):
    ph = ((t - epoch) / period) % 1.0
    return np.r_[ph, ph + 1.0], np.r_[mag, mag]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=FIGURES_DIR / "phase1_augmentation_example.png")
    ap.add_argument("--copy", type=int, default=1, help="which ZTF-like copy (1 = ztf1 in the feature table)")
    args = ap.parse_args()

    sample = pd.read_parquet(INTERIM_DIR / "ogle_sample.parquet").set_index("id")
    fig, axes = plt.subplots(len(STARS), 2, figsize=(11, 7.2), facecolor=SURFACE, constrained_layout=True)
    for row, star_id in zip(axes, STARS):
        s = sample.loc[star_id]
        lc = read_photometry(ROOT / s["phot_path"])
        t, mag, err = lc["t"].to_numpy(), lc["mag"].to_numpy(), lc["err"].to_numpy()
        versions = [("OGLE original, I band", ORIGINAL, (t, mag)),
                    (f"ZTF-like copy (copy {args.copy})", COPY,
                     ztf_like(t, mag, err, s["label"], rng_for(star_id, args.copy))[:2])]
        # common epoch: maximum light for pulsators, deepest eclipse for binaries
        epoch = t[np.argmin(mag)] if s["label"] in PULSATORS else t[np.argmax(mag)]
        for ax, (what, color, (tv, mv)) in zip(row, versions):
            _style(ax)
            ph, m = _fold(tv, mv, s["period_catalog"], epoch)
            ax.scatter(ph, m, s=9, color=color, alpha=0.7, linewidths=0)
            n_nights = len(np.unique(np.floor(tv)))
            ax.set_title(f"{DISPLAY_NAMES[s['label']]}: {what}\n{star_id}, N = {len(tv)} points on "
                         f"{n_nights} nights, baseline {np.ptp(tv):,.0f} d", fontsize=9, color=INK)
            ax.set_xlim(0, 2)
            ax.set_xlabel("Phase (folded on catalog period, display only)", color=INK_2, fontsize=8)
        lo = min(a.get_ylim()[0] for a in row)
        hi = max(a.get_ylim()[1] for a in row)
        for ax in row:
            ax.set_ylim(hi, lo)                 # magnitudes: brighter up, same scale left and right
        row[0].set_ylabel("Magnitude", color=INK_2)
    fig.suptitle("ZTF-like augmentation: the same two stars before (left) and after (right) degradation",
                 color=INK, fontsize=11)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    plt.close(fig)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
