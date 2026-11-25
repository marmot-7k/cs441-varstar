"""ZTF cadence reference set: how real ZTF r-band light curves are sampled.

    python scripts/13_ztf_cadence_reference.py [--n-jobs 4]

Used to set the ZTF-like augmentation ranges (varstar.augment) and to test the
night weighting of the features against real ZTF sampling patterns.

The reference stars are the LAST ``REFERENCE_N`` candidates of each class in
the fixed draw order of 09_ztf_candidates.py, far from the test draws at the
front of the order (10_ztf_fetch.py refuses to reach them). They are never
vetted, never test stars, and only their **observation times** are used:
magnitudes, labels and features of these stars feed nothing. (The class label
only stratifies the draw so every part of the sky/brightness mix is present.)

Light curves are cached separately from the test set, in data/raw/ztf/ref_lc/.

Outputs:
    data/interim/ztf_cadence_reference.parquet        per-star cadence summary
    data/interim/ztf_cadence_reference_times.parquet  vsx_oid, t (clean r-band times)
    reports/figures/cadence_reference.png             ZTF vs OGLE vs ZTF-like copies
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from varstar.cadence import night_index
from varstar.paths import FIGURES_DIR, INTERIM_DIR, PROCESSED_DIR, RAW_DIR
from varstar.plotstyle import CAT, INK, INK_2, SURFACE, style
from varstar.ztf import REFERENCE_N, ZTFQueryError, fetch_lightcurve, read_lightcurve, reference_mask

REF_LC_DIR = RAW_DIR / "ztf" / "ref_lc"
MIN_POINTS = 30          # same auto-reject threshold as the test set
SEASON_GAP_D = 60.0


def cadence_stats(t: np.ndarray) -> dict:
    night = night_index(t)
    _, per_night = np.unique(night, return_counts=True)
    gaps = np.diff(np.unique(night))
    return dict(n_points=len(t), n_nights=len(per_night), baseline_d=float(np.ptp(t)),
                max_per_night=int(per_night.max()), median_per_night=float(np.median(per_night)),
                frac_on_multi_nights=float(per_night[per_night > 1].sum() / len(t)),
                frac_on_densest_night=float(per_night.max() / len(t)),
                n_seasons=int(np.sum(gaps > SEASON_GAP_D) + 1))


def process(row: dict) -> tuple[dict, np.ndarray | None]:
    out = {"vsx_oid": row["vsx_oid"], "label": row["label"], "draw_rank": row["draw_rank"], "error": ""}
    try:
        path = fetch_lightcurve(row["ra_deg"], row["dec_deg"], REF_LC_DIR / f"{row['vsx_oid']}.csv")
    except ZTFQueryError as e:
        out["error"] = str(e)
        return out, None
    t = read_lightcurve(path)["t"].to_numpy()          # times only
    out["n_points"] = len(t)
    if len(t) >= MIN_POINTS:
        out.update(cadence_stats(t))
        return out, t
    return out, None


def _ecdf(ax, x, color, label):
    x = np.sort(np.asarray(x, float))
    ax.step(x, np.arange(1, len(x) + 1) / len(x), where="post", color=color, lw=1.6, label=label)


def figure(ref: pd.DataFrame, out) -> None:
    feats = pd.read_parquet(PROCESSED_DIR / "ogle_features.parquet",
                            columns=["version", "diag_n_points", "diag_baseline_d"])
    ogle, aug = feats[feats["version"] == "ogle"], feats[feats["version"] != "ogle"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE, constrained_layout=True)
    for ax, (zcol, ocol, xlabel) in zip(axes, (
            ("n_nights", "diag_n_points", "Distinct nights (OGLE and copies: ~ points)"),
            ("baseline_d", "diag_baseline_d", "Baseline (d)"))):
        style(ax)
        _ecdf(ax, ref[zcol], CAT[1], f"ZTF reference ({len(ref)} stars)")
        _ecdf(ax, ogle[ocol], CAT[0], "OGLE originals")
        _ecdf(ax, aug[ocol], CAT[2], "ZTF-like copies (current build)")
        ax.set_xscale("log" if zcol == "n_nights" else "linear")
        ax.set_xlabel(xlabel, color=INK_2)
        ax.set_ylabel("Fraction of light curves", color=INK_2)
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK)
    fig.suptitle("Sampling of real ZTF r-band light curves vs the training data", color=INK, fontsize=11)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-jobs", type=int, default=4, help="concurrent IRSA requests (keep it polite)")
    args = ap.parse_args()

    cand = pd.read_parquet(INTERIM_DIR / "ztf_candidates.parquet")
    ref = cand[reference_mask(cand)].sort_values(["label", "draw_rank"])
    sheet_path = INTERIM_DIR / "ztf_vetting" / "sheet.csv"
    if sheet_path.exists():
        test_oids = set(pd.read_csv(sheet_path, usecols=["vsx_oid"])["vsx_oid"])
        if test_oids & set(ref["vsx_oid"]):
            raise SystemExit("reference stars overlap the test candidates -- refusing")
    print(f"{len(ref)} reference stars ({REFERENCE_N} per class, last in draw order)", flush=True)

    res = Parallel(n_jobs=args.n_jobs, prefer="threads", verbose=5)(
        delayed(process)(r) for r in ref.to_dict("records"))
    stats = pd.DataFrame([r for r, _ in res])
    times = pd.concat([pd.DataFrame({"vsx_oid": r["vsx_oid"], "t": t}) for r, t in res if t is not None],
                      ignore_index=True)
    stats.to_parquet(INTERIM_DIR / "ztf_cadence_reference.parquet", index=False)
    times.to_parquet(INTERIM_DIR / "ztf_cadence_reference_times.parquet", index=False)

    ok = stats.dropna(subset=["n_nights"])
    print(f"\nfailed downloads: {int((stats['error'] != '').sum())}; "
          f"usable (>= {MIN_POINTS} points): {len(ok)} of {len(stats)}")
    q = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    cols = ["n_points", "n_nights", "baseline_d", "max_per_night", "frac_on_multi_nights",
            "frac_on_densest_night", "n_seasons"]
    print(ok[cols].quantile(q).round(3).to_string())
    print("\nmedian per class:")
    print(ok.groupby("label")[cols].median().round(2).to_string())
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    figure(ok, FIGURES_DIR / "cadence_reference.png")
    print(f"wrote {INTERIM_DIR / 'ztf_cadence_reference.parquet'} and {FIGURES_DIR / 'cadence_reference.png'}")


if __name__ == "__main__":
    main()
