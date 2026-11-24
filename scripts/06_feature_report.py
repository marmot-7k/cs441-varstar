"""Phase 1: robustness report for the OGLE feature table.

    python scripts/06_feature_report.py

Answers three questions using OGLE data only (no ZTF test data is touched):

1. Does the period survive ZTF-like light curves?  Recovery (within 1% of the
   OGLE catalog period) for original vs. ZTF-like versions, per class.
2. Which features are stable?  Within-class Spearman rank correlation between a
   star's original and ZTF-like feature values (median over classes).
3. Is there signal?  A quick sanity baseline (HistGradientBoosting, default-ish
   settings, 5-fold CV by star, trained on original + augmented rows) scored on
   the held-out ZTF-like rows. This is a smoke test, not model selection.

Outputs:
    reports/figures/phase1_period_recovery_ztf.png
    reports/figures/phase1_feature_stability.png
    reports/figures/phase1_period_amplitude.png
    reports/figures/phase1_baseline_confusion.png
    reports/phase1_summary.md
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from varstar.classes import DISPLAY_NAMES, LABELS
from varstar.features import FEATURE_NAMES
from varstar.paths import FIGURES_DIR, PROCESSED_DIR, REPORTS_DIR, SEED

# reference palette (dataviz skill), light mode; categorical slots 1-6 in fixed order
SURFACE, INK, INK_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
SEQ = ["#fcfcfb", "#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]


def _style(ax):
    ax.set_facecolor(SURFACE)
    ax.tick_params(colors=INK_2, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.grid(color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def period_recovery(df: pd.DataFrame) -> pd.DataFrame:
    ok = (np.abs(10 ** df["log10_period"] / df["diag_period_catalog"] - 1) < 0.01)
    kind = np.where(df["version"] == "ogle", "OGLE original", "ZTF-like")
    return ok.groupby([df["label"], kind]).mean().unstack().reindex(LABELS)


def stability(df: pd.DataFrame) -> pd.Series:
    o = df[df["version"] == "ogle"].set_index("id")
    z = df[df["version"] != "ogle"]
    rho = {}
    for f in FEATURE_NAMES:
        per_class = []
        for lab in LABELS:
            zz = z[z["label"] == lab]
            a = o.loc[zz["id"], f].to_numpy()
            b = zz[f].to_numpy()
            m = np.isfinite(a) & np.isfinite(b)
            if m.sum() > 20 and np.ptp(a[m]) > 0 and np.ptp(b[m]) > 0:
                per_class.append(spearmanr(a[m], b[m]).statistic)
        rho[f] = float(np.median(per_class)) if per_class else np.nan
    return pd.Series(rho).sort_values()


def baseline(df: pd.DataFrame):
    X = df[list(FEATURE_NAMES)].to_numpy()
    y = df["label"].to_numpy()
    pred = pd.Series(index=df.index, dtype=object)
    for k in sorted(df["fold"].unique()):
        tr, te = df["fold"] != k, df["fold"] == k
        clf = HistGradientBoostingClassifier(random_state=SEED, class_weight="balanced", max_iter=300)
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
    out = {}
    for name, m in [("OGLE original", df["version"] == "ogle"), ("ZTF-like", df["version"] != "ogle")]:
        out[name] = dict(macro_f1=f1_score(y[m], pred[m], average="macro"),
                         balanced_acc=balanced_accuracy_score(y[m], pred[m]),
                         cm=confusion_matrix(y[m], pred[m], labels=list(LABELS), normalize="true"))
    return out


def fig_recovery(rec: pd.DataFrame, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2), facecolor=SURFACE, constrained_layout=True)
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(rec))[::-1]
    h = 0.36
    for j, (col, color) in enumerate([("OGLE original", CAT[0]), ("ZTF-like", CAT[1])]):
        off = h / 2 + 0.01 if j == 0 else -h / 2 - 0.01
        ax.barh(y + off, rec[col] * 100, height=h, color=color, label=col)
        for yi, v in zip(y, rec[col]):
            ax.text(v * 100 + 1, yi + off, f"{v:.0%}", va="center", fontsize=8, color=INK if j else INK_2)
    ax.set_yticks(y, [DISPLAY_NAMES[l] for l in rec.index], color=INK)
    ax.set_xlim(0, 108)
    ax.set_xlabel("Stars with period within 1% of OGLE catalog (%)", color=INK_2)
    ax.set_title("Period recovery: original OGLE vs ZTF-like degraded light curves",
                 color=INK, fontsize=11, loc="left", pad=22)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              labelcolor=INK, borderaxespad=0.2)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_stability(rho: pd.Series, out):
    fig, ax = plt.subplots(figsize=(7.0, 8.0), facecolor=SURFACE, constrained_layout=True)
    _style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(rho))
    ax.barh(y, rho.values, height=0.7, color=CAT[0])
    for yi, v in zip(y, rho.values):
        ax.text(max(v, 0) + 0.01, yi, f"{v:.2f}", va="center", fontsize=7, color=INK_2)
    ax.set_yticks(y, rho.index, fontsize=8, color=INK)
    ax.set_xlim(min(0, np.nanmin(rho.values) - 0.05), 1.08)
    ax.set_xlabel("Spearman ρ, original vs ZTF-like (median over classes)", color=INK_2)
    ax.set_title("Feature stability under ZTF-like degradation", color=INK, fontsize=11, loc="left")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_period_amp(df: pd.DataFrame, out):
    o = df[df["version"] == "ogle"]
    fig, ax = plt.subplots(figsize=(7.5, 5.0), facecolor=SURFACE, constrained_layout=True)
    _style(ax)
    for lab, color in zip(LABELS, CAT):
        d = o[o["label"] == lab]
        ax.scatter(d["log10_period"], d["amp_fit"], s=5, color=color, alpha=0.45, linewidths=0,
                   label=DISPLAY_NAMES[lab])
    ax.set_yscale("log")
    ax.set_xlabel("log10 period found by varstar.period [d]", color=INK_2)
    ax.set_ylabel("Fourier amplitude, I band [mag]", color=INK_2)
    ax.set_title("Period-amplitude plane of the training sample (OGLE originals)", color=INK, fontsize=11, loc="left")
    leg = ax.legend(frameon=False, fontsize=8, markerscale=3, loc="upper right", labelcolor=INK)
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_confusion(cm: np.ndarray, title: str, out):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seq", SEQ)
    fig, ax = plt.subplots(figsize=(6.4, 5.4), facecolor=SURFACE, constrained_layout=True)
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=1)
    names = [DISPLAY_NAMES[l].replace("Eclipsing binary", "EB") for l in LABELS]
    ax.set_xticks(range(len(LABELS)), names, rotation=35, ha="right", fontsize=8, color=INK)
    ax.set_yticks(range(len(LABELS)), names, fontsize=8, color=INK)
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            v = cm[i, j]
            if v >= 0.005:
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                        color="#fcfcfb" if v > 0.55 else INK)
    ax.set_xlabel("Predicted", color=INK_2)
    ax.set_ylabel("True (OGLE catalog)", color=INK_2)
    ax.set_title(title, color=INK, fontsize=10.5, loc="left")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "ogle_features.parquet")
    df = df[df[list(FEATURE_NAMES)].notna().any(axis=1)].reset_index(drop=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    rec = period_recovery(df)
    rho = stability(df)
    base = baseline(df)

    fig_recovery(rec, FIGURES_DIR / "phase1_period_recovery_ztf.png")
    fig_stability(rho, FIGURES_DIR / "phase1_feature_stability.png")
    fig_period_amp(df, FIGURES_DIR / "phase1_period_amplitude.png")
    fig_confusion(base["ZTF-like"]["cm"],
                  "Sanity baseline, 5-fold CV by star, scored on ZTF-like rows\n(row-normalised; not model selection)",
                  FIGURES_DIR / "phase1_baseline_confusion.png")

    pd.set_option("display.width", 160)
    lines = ["# Phase 1 feature report (OGLE only)", "",
             f"Stars: {df['id'].nunique()}, rows: {len(df)} (versions: {', '.join(sorted(df['version'].unique()))})", "",
             "## Period recovery (within 1% of catalog)", "",
             "```", rec.round(3).to_string(), "```", "",
             f"Mean per class: original {rec['OGLE original'].mean():.3f}, ZTF-like {rec['ZTF-like'].mean():.3f}", "",
             "## Feature stability (Spearman rho original vs ZTF-like, median over classes)", "",
             "```", rho.round(3).to_frame("rho").to_string(), "```", "",
             "## Sanity baseline (HistGradientBoosting, 5-fold CV by star; not model selection)", ""]
    for name, r in base.items():
        lines.append(f"- {name}: macro-F1 {r['macro_f1']:.3f}, balanced accuracy {r['balanced_acc']:.3f}")
    (REPORTS_DIR / "phase1_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(rec.round(3).to_string())
    print(f"\nleast stable features:\n{rho.head(8).round(3).to_string()}")
    for name, r in base.items():
        print(f"baseline {name}: macro-F1 {r['macro_f1']:.3f}, balanced acc {r['balanced_acc']:.3f}")
    print(f"\nwrote {REPORTS_DIR / 'phase1_summary.md'} and figures in {FIGURES_DIR}")


if __name__ == "__main__":
    main()
