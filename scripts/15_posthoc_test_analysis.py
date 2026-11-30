"""Post-hoc analysis of the single logged ZTF test run (report Section 11).

    .venv/Scripts/python -I scripts/15_posthoc_test_analysis.py

This script does NOT evaluate any model and never loads one. It reads:

* the last logged run in reports/test_runs.log (its confusion matrix),
* data/processed/ztf_features.parquet (test-star features, labels, VSX periods),
* data/processed/ogle_features.parquet (training features),

and writes reports/posthoc_test_analysis.md with

1. bootstrap and Wilson intervals for the logged test metrics,
2. the shift of each model feature between ZTF-like training copies and real
   ZTF test stars,
3. period recovery and doubling rates on real ZTF against the VSX period.

Everything here is analysis for the write-up. Nothing in it may be used to
change the frozen model; a model change needs a new freeze and a second logged
test run (CLAUDE.md).
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from varstar.classes import LABELS
from varstar.features import MODEL_FEATURES
from varstar.paths import PROCESSED_DIR, REPORTS_DIR, SEED

N_BOOT = 20_000
TOL = 0.01                     # period recovered if within 1% (as in the OGLE period checks)
OUT = REPORTS_DIR / "posthoc_test_analysis.md"


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def metrics(cm: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tp = np.diag(cm).astype(float)
    rec = tp / cm.sum(axis=1)
    col = cm.sum(axis=0)
    prec = np.divide(tp, col, out=np.zeros_like(tp), where=col > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(tp), where=(prec + rec) > 0)
    return rec, prec, f1


def last_run() -> dict:
    runs = [json.loads(l) for l in (REPORTS_DIR / "test_runs.log").read_text(encoding="utf-8").splitlines()
            if l.strip()]
    runs = [r for r in runs if "confusion_counts" in r]
    if not runs:
        raise SystemExit("no logged test run in reports/test_runs.log")
    return runs[-1]


def section_uncertainty(run: dict) -> list[str]:
    labels = run["confusion_counts"]["labels"]
    cm = np.array(run["confusion_counts"]["matrix"])
    rec, prec, f1 = metrics(cm)
    rng = np.random.default_rng(SEED)
    boot_f1, boot_ba = np.empty(N_BOOT), np.empty(N_BOOT)
    for b in range(N_BOOT):                                   # stratified: class counts fixed
        cmb = np.array([rng.multinomial(row.sum(), row / row.sum()) for row in cm])
        r, _, f = metrics(cmb)
        boot_f1[b], boot_ba[b] = f.mean(), r.mean()
    rows = []
    for i, l in enumerate(labels):
        lo, hi = wilson(cm[i, i], cm[i].sum())
        rows.append({"class": l, "n": int(cm[i].sum()), "recall": rec[i], "recall_lo": lo, "recall_hi": hi,
                     "precision": prec[i], "f1": f1[i]})
    per_class = pd.DataFrame(rows).set_index("class")
    bins = [labels.index("EB_NC"), labels.index("EB_C")]
    merged_correct = np.trace(cm) + cm[bins[0], bins[1]] + cm[bins[1], bins[0]]
    cv = 0.947                                                 # ZTF-like CV macro-F1 of the frozen model
    return [
        "## 1. Uncertainty of the logged test metrics",
        "",
        f"Run {run['timestamp']} ({run['n_test']} stars, model git {run.get('model_git')}). "
        f"Stratified bootstrap of the confusion matrix, {N_BOOT:,} resamples, seed {SEED}.",
        "",
        "```",
        f"macro-F1           {f1.mean():.4f}   95% interval {np.percentile(boot_f1, 2.5):.3f}-{np.percentile(boot_f1, 97.5):.3f}",
        f"balanced accuracy  {rec.mean():.4f}   95% interval {np.percentile(boot_ba, 2.5):.3f}-{np.percentile(boot_ba, 97.5):.3f}",
        f"accuracy           {np.trace(cm) / cm.sum():.4f}   ({np.trace(cm)} of {cm.sum()})",
        f"accuracy with EB_NC and EB_C merged  {merged_correct / cm.sum():.4f}   ({merged_correct} of {cm.sum()})",
        f"share of resamples with macro-F1 >= CV value {cv}: {np.mean(boot_f1 >= cv):.4f}",
        "```",
        "",
        "Per class (recall interval: Wilson 95%):",
        "",
        "```",
        per_class.round(3).to_string(),
        "```",
        "",
    ]


def section_feature_shift(ztf: pd.DataFrame, ogle: pd.DataFrame) -> list[str]:
    copies = ogle[ogle["version"] != "ogle"]
    rows = []
    for f in MODEL_FEATURES:
        for l in LABELS:
            c = copies.loc[copies["label"] == l, f].dropna()
            t = ztf.loc[ztf["label"] == l, f].dropna()
            iqr = c.quantile(0.75) - c.quantile(0.25)
            lo, hi = c.quantile(0.01), c.quantile(0.99)
            rows.append({"feature": f, "label": l,
                         "shift": (t.median() - c.median()) / iqr if iqr > 0 else np.nan,
                         "outside": float(((t < lo) | (t > hi)).mean()),
                         "copies_median": c.median(), "ztf_median": t.median()})
    r = pd.DataFrame(rows)
    summary = (r.groupby("feature")
                 .agg(median_abs_shift=("shift", lambda x: np.nanmedian(np.abs(x))), outside=("outside", "mean"))
                 .sort_values("median_abs_shift", ascending=False))
    points = pd.DataFrame({
        "OGLE originals": ogle[ogle["version"] == "ogle"].groupby("label")["diag_n_points"].median(),
        "ZTF-like copies": copies.groupby("label")["diag_n_points"].median(),
        "real ZTF test": ztf.groupby("label")["diag_n_points"].median(),
    }).reindex(list(LABELS))
    detail = (r[r["feature"].isin(summary.index[:4])]
              .pivot(index="label", columns="feature", values=["copies_median", "ztf_median"])
              .reindex(list(LABELS)))
    return [
        "## 2. Feature shift: ZTF-like training copies vs real ZTF test stars",
        "",
        "Median points per light curve:",
        "",
        "```",
        points.round(0).to_string(),
        "```",
        "",
        "Per model feature: median over classes of |test median - copies median| / copies IQR, and the share "
        "of test stars outside the copies' 1st-99th percentile range (mean over classes).",
        "",
        "```",
        summary.round(3).to_string(),
        "```",
        "",
        "Class medians for the four most shifted features:",
        "",
        "```",
        detail.round(3).to_string(),
        "```",
        "",
    ]


def section_periods(ztf: pd.DataFrame, ogle: pd.DataFrame) -> list[str]:
    z = ztf.copy()
    ratio = 10 ** z["log10_period"] / z["diag_period_vsx"]
    ratio_b = 10 ** z["log10_period_base"] / z["diag_period_vsx"]
    z["recovered"] = (ratio - 1).abs() < TOL
    z["at_2x_vsx"] = (ratio - 2).abs() < 2 * TOL
    z["base_recovered"] = (ratio_b - 1).abs() < TOL
    z["base_alias_1d"] = ((1 / 10 ** z["log10_period_base"] - 1 / z["diag_period_vsx"]).abs() - 1).abs() < TOL
    z["base_at_2x_vsx"] = (ratio_b - 2).abs() < 2 * TOL
    o = ogle[ogle["version"] == "ogle"]
    tab = pd.DataFrame({
        "ZTF recovered": z.groupby("label")["recovered"].mean(),
        "ZTF doubled": z.groupby("label")["doubled"].mean(),
        "OGLE doubled": o.groupby("label")["doubled"].mean(),
        "ZTF base recovered": z.groupby("label")["base_recovered"].mean(),
    }).reindex(list(LABELS))
    src = (z.assign(ztf_source=z["diag_source"] == "ZTF")
             .groupby(["label", "ztf_source"])["recovered"].mean().unstack().reindex(list(LABELS)))
    src.columns = [f"label source {'ZTF' if c else 'other'}" for c in src.columns]
    # which doubling test fired, approximated from the stored features (main thresholds only)
    puls = z[z["label"].isin(["RRab", "RRc", "DCEP", "DSCT"]) & (z["doubled"] == 1)]
    odd = (puls["odd_log10_p"] < -6) & (puls["odd_amp_ratio"] > 0.1)
    shape = (puls["cos_phi21_base"] > 0.7) & (puls["r21_base"] > 0.03)
    which = pd.DataFrame({"odd test": odd, "shape test": shape, "label": puls["label"]}).groupby("label").sum()
    rrc = z[z["label"] == "RRc"]
    return [
        "## 3. Period search on real ZTF (against the VSX period)",
        "",
        f"Recovered = adopted period within {TOL:.0%} of the VSX period. Mean over classes: "
        f"{tab['ZTF recovered'].mean():.3f}.",
        "",
        "```",
        tab.round(3).to_string(),
        "",
        src.round(3).to_string(),
        "```",
        "",
        "Doubled pulsators, by the test that would fire (approximate reconstruction):",
        "",
        "```",
        which.to_string(),
        "```",
        "",
        f"RRc with a wrong period before doubling: {int((~rrc['base_recovered']).sum())} of {len(rrc)}; "
        f"one-day aliases {int(rrc['base_alias_1d'].sum())}, at twice the VSX period "
        f"{int(rrc['base_at_2x_vsx'].sum())}.",
        "",
    ]


def main() -> None:
    run = last_run()
    ztf = pd.read_parquet(PROCESSED_DIR / "ztf_features.parquet")
    ztf = ztf[ztf[list(MODEL_FEATURES)].notna().any(axis=1)]
    ogle = pd.read_parquet(PROCESSED_DIR / "ogle_features.parquet")
    lines = ["# Post-hoc analysis of the ZTF test run", "",
             "Generated by `scripts/15_posthoc_test_analysis.py`. No model was loaded or evaluated; this reads the "
             "logged confusion matrix and the stored features. Analysis for the write-up only, never for model "
             "changes.", ""]
    lines += section_uncertainty(run)
    lines += section_feature_shift(ztf, ogle)
    lines += section_periods(ztf, ogle)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten {OUT}")


if __name__ == "__main__":
    main()
