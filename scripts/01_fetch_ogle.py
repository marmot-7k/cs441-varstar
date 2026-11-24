"""Phase 0 smoke test: fetch one OGLE class catalog + I-band photometry for a sample.

    python scripts/01_fetch_ogle.py                 # RRab, 20 stars, plot 3
    python scripts/01_fetch_ogle.py --cls EB_C --n 20

Safe to rerun: every download is cached under data/raw/ogle/.
Outputs:
    data/interim/ogle_catalog_<label>.parquet   parsed catalog for the class
    data/interim/ogle_smoke_<label>.csv         sampled stars + LS period check
    reports/figures/smoke_<label>_folded.png    phase-folded light curves
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

from varstar.classes import CLASSES, DISPLAY_NAMES
from varstar.ogle import fetch_photometry, load_class_catalog, read_photometry
from varstar.paths import FIGURES_DIR, INTERIM_DIR, SEED
from varstar.period import find_period, phase_fold

# reference palette (dataviz skill): light surface, text inks, series slot 1
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
GRID = "#e4e3df"
SERIES = "#2a78d6"


def plot_folded(stars: list[tuple[str, pd.DataFrame, float, float]], label: str, out_path):
    fig, axes = plt.subplots(1, len(stars), figsize=(4.2 * len(stars), 3.6),
                             facecolor=SURFACE, constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (star_id, lc, p_found, p_cat) in zip(axes, stars):
        ph = phase_fold(lc["t"].to_numpy(), p_found, t0=lc["t"].iloc[lc["mag"].idxmin()])
        ph2 = np.concatenate([ph, ph + 1.0])  # show two cycles
        mag2 = np.concatenate([lc["mag"], lc["mag"]])
        ax.scatter(ph2, mag2, s=6, color=SERIES, alpha=0.55, linewidths=0)
        ax.invert_yaxis()  # brighter = up
        ax.set_facecolor(SURFACE)
        ax.set_xlim(0, 2)
        ax.set_xlabel("Phase", color=INK_2)
        ax.set_ylabel("I [mag]", color=INK_2)
        ax.set_title(f"{star_id}\nP = {p_found:.6f} d  (catalog {p_cat:.6f} d)",
                     fontsize=9, color=INK)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.tick_params(colors=INK_2, labelsize=8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.text(0.98, 0.03, f"N = {len(lc)}", transform=ax.transAxes,
                ha="right", va="bottom", fontsize=8, color=INK_2)
    fig.suptitle(f"OGLE-IV {DISPLAY_NAMES[label]}: folded on period from varstar.period.find_period",
                 color=INK, fontsize=11)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cls", default="RRab", choices=list(CLASSES))
    ap.add_argument("--n", type=int, default=20, help="number of stars to sample")
    ap.add_argument("--n-plot", type=int, default=3)
    args = ap.parse_args()

    spec = CLASSES[args.cls]
    cat = load_class_catalog(spec)
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    cat.to_parquet(INTERIM_DIR / f"ogle_catalog_{spec.label}.parquet", index=False)
    print(f"[{spec.label}] catalog: {len(cat)} stars from {spec.ogle_dir}/{','.join(spec.catalog_files)}")
    print(cat[["id", "subtype", "ra_deg", "dec_deg", "period_catalog"]].head().to_string(index=False))

    sample = cat.sample(n=min(args.n, len(cat)), random_state=SEED).reset_index(drop=True)

    rows, lcs = [], {}
    for _, r in tqdm(sample.iterrows(), total=len(sample), desc="photometry"):
        path = fetch_photometry(spec, r["id"], polite_delay=0.2)
        if path is None:
            rows.append({"id": r["id"], "n_obs": 0, "period_catalog": r["period_catalog"]})
            continue
        lc = read_photometry(path)
        res = find_period(lc["t"].to_numpy(), lc["mag"].to_numpy(), lc["err"].to_numpy())
        lcs[r["id"]] = (lc, res.period)
        rows.append({
            "id": r["id"], "n_obs": len(lc),
            "baseline_d": lc["t"].max() - lc["t"].min(),
            "period_catalog": r["period_catalog"], "period_ls": res.period_ls,
            "period_found": res.period, "doubled_by": res.doubled_by,
            "ratio_found_cat": res.period / r["period_catalog"],
        })

    summary = pd.DataFrame(rows)
    summary.to_csv(INTERIM_DIR / f"ogle_smoke_{spec.label}.csv", index=False)
    n_ok = int((summary["n_obs"] > 0).sum())
    match = np.isclose(summary["ratio_found_cat"], 1.0, rtol=1e-2).sum()
    print(f"\nphotometry: {n_ok}/{len(summary)} stars downloaded; "
          f"found period within 1% of catalog for {match}/{n_ok}")
    with pd.option_context("display.width", 140, "display.float_format", "{:.6g}".format):
        print(summary.to_string(index=False))

    plot_ids = [i for i in sample["id"] if i in lcs][: args.n_plot]
    stars = [(i, lcs[i][0], lcs[i][1], float(sample.loc[sample["id"] == i, "period_catalog"].iloc[0]))
             for i in plot_ids]
    out = FIGURES_DIR / f"smoke_{spec.label}_folded.png"
    plot_folded(stars, spec.label, out)
    print(f"\nfigure: {out}")


if __name__ == "__main__":
    main()
