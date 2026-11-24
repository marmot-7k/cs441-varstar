"""Check (and tune) the period pipeline in varstar.period on OGLE stars of all six classes.

    python scripts/02_check_periods.py                 # compute candidates, evaluate current Params
    python scripts/02_check_periods.py --tune          # also grid-search Params on the tune split
    python scripts/02_check_periods.py --from-cache    # reuse cached candidate statistics

Per class, N_TUNE + N_EVAL stars are drawn (seed 441). The first N_TUNE of
the draw are the "tune" split, the rest are "eval". Thresholds are chosen on
tune only; eval is the honest estimate. (The first 300 per class were already
looked at while designing the method, so they are always in tune; eval stars
have never been inspected.) OGLE only -- the ZTF test set is never touched.

A period counts as recovered if it is within 1% of the OGLE catalog period.
The catalog period is used only as ground truth for this check, never as an
input to the period search.

Outputs:
    data/interim/period_candidates.parquet   per-star, per-candidate statistics (the cache)
    reports/figures/period_fix_recovery.png
    reports/figures/period_fix_shape_plane.png
    reports/figures/period_fix_examples.png
"""

from __future__ import annotations

import argparse
import itertools

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from varstar import period as per
from varstar.classes import CLASSES, DISPLAY_NAMES, LABELS
from varstar.ogle import ensure_photometry, load_class_catalog, read_photometry
from varstar.paths import FIGURES_DIR, INTERIM_DIR, SEED

# reference palette (dataviz skill), light mode
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
BLUE, ORANGE = "#2a78d6", "#eb6834"
REGION = "#eda100"  # slot 4, only as a translucent "doubling region" fill

CACHE = INTERIM_DIR / "period_candidates.parquet"
MIN_OBS = 10


# --------------------------------------------------------------------- data

def outcome(ratio) -> np.ndarray:
    r = np.asarray(ratio, float)
    return np.select(
        [np.abs(r - 1) < 0.01, np.abs(r - 0.5) < 0.005, np.abs(r - 2) < 0.02],
        ["correct", "half", "double"], default="other")


def star_candidates(label, star_id, path, p_cat, split) -> pd.DataFrame | None:
    if path is None:
        return None
    lc = read_photometry(path)
    if len(lc) < MIN_OBS:
        return None
    c = per.period_candidates(lc["t"].to_numpy(), lc["mag"].to_numpy(), lc["err"].to_numpy(),
                              use_bls=True)
    return c.assign(label=label, id=star_id, period_catalog=p_cat, split=split, n_obs=len(lc))


def build_candidates(n_tune: int, n_eval: int, n_jobs: int) -> pd.DataFrame:
    jobs = []
    for label in LABELS:
        spec = CLASSES[label]
        cat = load_class_catalog(spec)
        sample = cat.sample(n=min(n_tune + n_eval, len(cat)), random_state=SEED).reset_index(drop=True)
        sample["split"] = np.where(sample.index < n_tune, "tune", "eval")
        print(f"[{label}] ensuring photometry for {len(sample)} stars ...", flush=True)
        paths = ensure_photometry(spec, sample["id"])
        jobs += [(label, r.id, paths.get(r.id), float(r.period_catalog), r.split)
                 for r in sample.itertuples()]
    print(f"computing candidates for {len(jobs)} stars ...", flush=True)
    parts = Parallel(n_jobs=n_jobs, verbose=5)(delayed(star_candidates)(*j) for j in jobs)
    n_drop = sum(p is None for p in parts)
    print(f"dropped {n_drop} stars (no photometry or <{MIN_OBS} points)")
    return pd.concat([p for p in parts if p is not None], ignore_index=True)


def evaluate(cands: pd.DataFrame, params: per.Params) -> pd.DataFrame:
    sel = per.choose(cands, params, key="id")
    top = cands[cands["rank"] == 0].set_index("id")["period"]
    sel["period_ls"] = sel["id"].map(top)
    sel["outcome_ls"] = outcome(sel["period_ls"] / sel["period_catalog"])
    sel["outcome"] = outcome(sel["period_final"] / sel["period_catalog"])
    return sel


def recovery(sel: pd.DataFrame) -> pd.DataFrame:
    g = sel.groupby("label")
    frac = lambda col, v: g[col].apply(lambda s: (s == v).mean())
    return pd.DataFrame({
        "n": g.size(),
        "ls_correct": frac("outcome_ls", "correct"),
        "correct": frac("outcome", "correct"),
        "half": frac("outcome", "half"),
        "double": frac("outcome", "double"),
        "other": frac("outcome", "other"),
    }).reindex(LABELS)


def tune(cands: pd.DataFrame) -> per.Params:
    t = cands[cands["split"] == "tune"]
    sel_grid = [dict(select_by="bic", select_margin=m, use_bls=b)
                for m in (0.0, 2.0, 6.0, 10.0, 20.0, 40.0) for b in (True, False)]
    sel_grid += [dict(select_by="rss4", select_margin=m, use_bls=b)
                 for m in (0.02, 0.05, 0.1) for b in (True, False)]
    dbl_grid = {
        "log10_p_max": [-6.0],          # flat in earlier runs
        "amp_ratio_min": [0.1],         # flat in earlier runs
        "cos_phi21_min": [0.6, 0.7, 0.8],
        "r21_min": [0.0, 0.03],
        "asym_max": [1.0, 0.3, 0.2],
        "frac_faint_max": [1.0, 0.5],
        "dip2_rel_max": [1.0, 0.5],             # Fourier-curve dip veto (rings); mostly off
        "bdip2_snr_max": [2.5, 3.0, 4.0, 5.0, 7.0],
        "bdip2_sep_min": [0.2, 0.3, 0.4],
    }
    results = []
    for sel_kw in sel_grid:
        base = per.choose(t, per.Params(**sel_kw), key="id")   # selection doesn't depend on dbl_grid
        base = base.assign(rank=0)                              # one row per star now
        for combo in itertools.product(*dbl_grid.values()):
            p = per.Params(**sel_kw, **dict(zip(dbl_grid, combo)))
            sel = per.choose(base, p, key="id")                 # re-applies doubling only
            ok = np.abs(sel["period_final"] / sel["period_catalog"] - 1) < 0.01
            rec = ok.groupby(sel["label"]).mean()
            results.append({**p.as_dict(), "macro": rec.mean(), "worst": rec.min()})
    res = pd.DataFrame(results).sort_values(["macro", "worst"], ascending=False)
    print()
    print(f"Top parameter sets on the TUNE split ({len(res)} evaluated; mean per-class recovery):")
    print(res.head(15).to_string(index=False))
    best = res.iloc[0].drop(["macro", "worst"]).to_dict()
    best["use_bls"] = bool(best["use_bls"])
    return per.Params(**best)


# --------------------------------------------------------------------- figures

def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def fig_recovery(rec: pd.DataFrame, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE, constrained_layout=True)
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(rec))[::-1]
    h = 0.36
    ax.barh(y + h / 2 + 0.01, rec["ls_correct"] * 100, height=h, color=BLUE, label="Highest Lomb-Scargle peak")
    ax.barh(y - h / 2 - 0.01, rec["correct"] * 100, height=h, color=ORANGE, label="Full period pipeline")
    for yi, a, b in zip(y, rec["ls_correct"], rec["correct"]):
        ax.text(a * 100 + 1, yi + h / 2, f"{a:.0%}", va="center", fontsize=8, color=INK_2)
        ax.text(b * 100 + 1, yi - h / 2, f"{b:.0%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [DISPLAY_NAMES[l] for l in rec.index], color=INK)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Stars with period within 1% of OGLE catalog (%)", color=INK_2)
    ax.set_title(f"Period recovery by class, held-out eval split (~{int(rec['n'].iloc[0])} stars/class)",
                 color=INK, fontsize=11, loc="left", pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              labelcolor=INK, borderaxespad=0.2)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_shape_plane(sel: pd.DataFrame, params: per.Params, out):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.4), sharex=True, sharey=True,
                             facecolor=SURFACE, constrained_layout=True)
    for ax, label in zip(axes.flat, LABELS):
        _style(ax)
        d = sel[sel["label"] == label]
        ax.axvspan(params.cos_phi21_min, 1.02, color=REGION, alpha=0.12, linewidth=0)
        ax.axvline(params.cos_phi21_min, color=REGION, linewidth=1)
        dbl = d["doubled"].to_numpy()
        ax.scatter(np.cos(d["phi21"])[~dbl], d["r21"][~dbl], s=10, color=BLUE, alpha=0.6,
                   linewidths=0, label="kept")
        ax.scatter(np.cos(d["phi21"])[dbl], d["r21"][dbl], s=10, color=ORANGE, alpha=0.6,
                   linewidths=0, label="doubled")
        ax.set_title(f"{DISPLAY_NAMES[label]}  ({dbl.mean():.0%} doubled)", fontsize=9, color=INK)
        ax.set_xlim(-1.02, 1.02)
        ax.set_ylim(0, 1.2)
    for ax in axes[1]:
        ax.set_xlabel("cos(φ21) at selected period", color=INK_2)
    for ax in axes[:, 0]:
        ax.set_ylabel("R21 = A2 / A1", color=INK_2)
    axes[0, 0].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.suptitle("Doubling decisions; shaded = binary-like shape region (points outside it were doubled by the odd-harmonic test)",
                 color=INK, fontsize=10.5)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_examples(sel: pd.DataFrame, out):
    """One eval-split star per problem type: highest LS peak (top) vs pipeline (bottom)."""
    ev = sel[sel["split"] == "eval"]
    picks = []
    for label, ls_outcome, title in [("EB_C", "half", "half period"),
                                     ("RRab", "other", "daily alias"),
                                     ("EB_NC", "other", "narrow eclipses")]:
        m = ev[(ev["label"] == label) & (ev["outcome_ls"] == ls_outcome) & (ev["outcome"] == "correct")]
        if len(m):
            picks.append((m.iloc[0], title))
    if not picks:
        return
    fig, axes = plt.subplots(2, len(picks), figsize=(4.2 * len(picks), 6.6), squeeze=False,
                             facecolor=SURFACE, constrained_layout=True)
    for j, (r, title) in enumerate(picks):
        spec = CLASSES[r["label"]]
        lc = read_photometry(ensure_photometry(spec, [r["id"]])[r["id"]])
        t0 = lc["t"].iloc[lc["mag"].idxmax()]
        for i, (P, tag) in enumerate([(r["period_ls"], "Highest LS peak"), (r["period_final"], "Pipeline")]):
            ax = axes[i, j]
            _style(ax)
            ph = per.phase_fold(lc["t"].to_numpy(), P, t0=t0)
            ax.scatter(np.r_[ph, ph + 1], np.r_[lc["mag"], lc["mag"]], s=6,
                       color=BLUE if i == 0 else ORANGE, alpha=0.6, linewidths=0)
            ax.invert_yaxis()
            ax.set_xlim(0, 2)
            head = f"{DISPLAY_NAMES[r['label']]}: {title}\n{r['id']}\n" if i == 0 else ""
            ax.set_title(f"{head}{tag}: P = {P:.5f} d  (catalog {r['period_catalog']:.5f})",
                         fontsize=8.5, color=INK)
            if j == 0:
                ax.set_ylabel("I [mag]", color=INK_2)
            if i == 1:
                ax.set_xlabel("Phase", color=INK_2)
                how = ["BLS candidate" if r["source"] == "bls" else
                       (f"LS peak #{int(r['rank']) + 1}" if r["rank"] else ""),
                       f"doubled ({r['doubled_by']})" if r["doubled"] else ""]
                ax.text(0.98, 0.03, ", ".join(h for h in how if h) or "unchanged",
                        transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=INK_2)
    fig.suptitle("Fixed examples from the eval split: highest LS peak (top) vs full pipeline (bottom)",
                 color=INK, fontsize=11)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------- main

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-tune", type=int, default=300, help="tune stars per class")
    ap.add_argument("--n-eval", type=int, default=300, help="eval stars per class (never inspected)")
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--tune", action="store_true", help="grid-search Params on the tune split")
    ap.add_argument("--from-cache", action="store_true", help=f"reuse {CACHE.name}")
    args = ap.parse_args()

    if args.from_cache and CACHE.exists():
        cands = pd.read_parquet(CACHE)
    else:
        cands = build_candidates(args.n_tune, args.n_eval, args.n_jobs)
        cands.to_parquet(CACHE, index=False)

    params = per.DEFAULT_PARAMS
    if args.tune:
        params = tune(cands)
        print(f"\nbest on tune split: {params}")
        if params != per.DEFAULT_PARAMS:
            print("NOTE: differs from DEFAULT_PARAMS in src/varstar/period.py -- update it to adopt.")

    sel = evaluate(cands, params)
    pd.set_option("display.width", 160)
    for split in ("tune", "eval"):
        rec = recovery(sel[sel["split"] == split])
        print(f"\n=== {split.upper()} split ===")
        print(rec.to_string(float_format=lambda v: f"{v:.3f}"))
        print(f"mean per-class recovery: highest LS peak {rec['ls_correct'].mean():.3f} -> "
              f"pipeline {rec['correct'].mean():.3f}")

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_recovery(recovery(sel[sel["split"] == "eval"]), FIGURES_DIR / "period_fix_recovery.png")
    fig_shape_plane(sel, params, FIGURES_DIR / "period_fix_shape_plane.png")
    fig_examples(sel, FIGURES_DIR / "period_fix_examples.png")
    print(f"\nfigures written to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
