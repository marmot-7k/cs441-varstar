"""Phase 2: model selection by OGLE cross-validation (the ZTF test set is never touched).

    python scripts/08_model_selection.py [--n-jobs 12] [--quick]

Data: data/processed/ogle_features.parquet (original OGLE rows + ZTF-like
copies). The ``fold`` column is assigned per star, so the three rows of a star
are always on the same side of a split.

Protocol
--------
* Every candidate configuration is trained on all rows (original + ZTF-like)
  of 4 folds and scored on the held-out fold, separately on

    - ZTF-like rows  -> PRIMARY criterion (closest proxy for the ZTF test domain)
    - OGLE rows      -> reported for reference

  Metrics: macro-F1 (selection), balanced accuracy, confusion matrix.
* Selection: highest mean ZTF-like macro-F1 over the 5 folds. Because the same
  folds choose the configuration and estimate its score, the CV score of the
  winner is slightly optimistic; the honest number is the ZTF test set.
* Diagnostics for the selected configuration (same folds, no re-selection):
    - ablation A: trained on OGLE rows only (is the augmentation useful?)
    - ablation B: with all 33 features, i.e. including the 7 least-stable ones
      that the model does not use (B1; varstar.features.MODEL_FEATURES)
    - permutation importance on held-out ZTF-like rows
* Calibration (B3), selected configuration, same outer folds: no calibration
  vs CalibratedClassifierCV with temperature, sigmoid or isotonic. Inside each
  outer training set, 5 inner folds split by star (StratifiedGroupKFold, so
  the copies of a star stay together); calibrators are fitted on the inner
  held-out ZTF-like rows only (the test domain). Chosen by out-of-fold
  log-loss on the outer held-out ZTF-like rows; ECE, Brier and macro-F1 are
  reported.
* The selected configuration, with the chosen calibration, is refit on all
  rows and saved to models/classifier.joblib with a metadata JSON (B4: the
  model is frozen when this runs on a clean, committed tree; the JSON records
  the git hash, with "-dirty" otherwise).

Per-(configuration, fold) results are cached under
data/interim/model_selection/<data hash>/, so reruns only compute what changed.

Outputs:
    reports/phase2_cv_results.csv
    reports/phase2_model_selection.md
    reports/figures/phase2_model_comparison.png
    reports/figures/phase2_confusion_ztf_like.png
    reports/figures/phase2_permutation_importance.png
    reports/figures/phase2_calibration.png
    models/classifier.joblib, models/classifier.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from varstar.augment import AUGMENT_VERSION
from varstar.classes import DISPLAY_NAMES, LABELS
from varstar.features import FEATURE_NAMES, FEATURES_VERSION, MODEL_FEATURES, UNSTABLE_FEATURES
from varstar.paths import FIGURES_DIR, INTERIM_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT, SEED
from varstar.period import DEFAULT_PARAMS
from varstar.plotstyle import CAT, INK, INK_2, SURFACE, confusion_figure, style

FEATURES_PATH = PROCESSED_DIR / "ogle_features.parquet"
CAL_METHODS = ("none", "temperature", "sigmoid", "isotonic")
N_INNER = 5


# ----------------------------------------------------------------------------- candidates
def _scaled(model):
    """Imputation (+ missing indicators) and scaling for models without native NaN support."""
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), model)


def candidates(quick: bool = False) -> dict[str, callable]:
    c: dict[str, callable] = {}
    for lr in (0.05, 0.1):
        for leaves in (15, 31, 63):
            for l2 in (0.0, 1.0):
                c[f"hgb lr={lr} leaves={leaves} l2={l2:g}"] = (
                    lambda lr=lr, leaves=leaves, l2=l2: HistGradientBoostingClassifier(
                        learning_rate=lr, max_leaf_nodes=leaves, l2_regularization=l2, max_iter=400,
                        early_stopping=False, class_weight="balanced", random_state=SEED))
    for leaf in (1, 3):
        for mf in ("sqrt", 0.33):
            c[f"rf leaf={leaf} max_features={mf}"] = (
                lambda leaf=leaf, mf=mf: RandomForestClassifier(
                    n_estimators=500, min_samples_leaf=leaf, max_features=mf,
                    class_weight="balanced_subsample", n_jobs=1, random_state=SEED))
    for leaf in (1, 3):
        c[f"et leaf={leaf}"] = (lambda leaf=leaf: ExtraTreesClassifier(
            n_estimators=500, min_samples_leaf=leaf, class_weight="balanced_subsample",
            n_jobs=1, random_state=SEED))
    for C in (0.1, 1.0, 10.0):
        c[f"logreg C={C:g}"] = (lambda C=C: _scaled(LogisticRegression(
            C=C, max_iter=3000, class_weight="balanced", random_state=SEED)))
    for C in (1.0, 10.0):
        c[f"svc-rbf C={C:g}"] = (lambda C=C: _scaled(SVC(
            C=C, gamma="scale", class_weight="balanced", probability=False, random_state=SEED)))
    for alpha in (1e-4, 1e-2):
        c[f"mlp 128-64 alpha={alpha:g}"] = (lambda alpha=alpha: _scaled(MLPClassifier(
            hidden_layer_sizes=(128, 64), alpha=alpha, early_stopping=True, max_iter=500,
            random_state=SEED)))
    c["knn k=15"] = lambda: _scaled(KNeighborsClassifier(n_neighbors=15, weights="distance"))
    if quick:
        keep = ["hgb lr=0.1 leaves=31 l2=0", "rf leaf=1 max_features=sqrt", "logreg C=1"]
        c = {k: c[k] for k in keep}
    return c


# ----------------------------------------------------------------------------- CV core
def _scores(y, pred) -> dict:
    return dict(macro_f1=f1_score(y, pred, average="macro", labels=list(LABELS)),
                balanced_acc=balanced_accuracy_score(y, pred))


def run_fold(df: pd.DataFrame, make, fold: int, features, train_versions=None) -> dict:
    tr = df["fold"] != fold
    if train_versions is not None:
        tr &= df["version"].isin(train_versions)
    te = df["fold"] == fold
    clf = make()
    t0 = time.perf_counter()
    clf.fit(df.loc[tr, features].to_numpy(), df.loc[tr, "label"].to_numpy())
    fit_s = time.perf_counter() - t0
    pred = clf.predict(df.loc[te, features].to_numpy())
    out = dict(fold=int(fold), fit_s=fit_s, idx=np.flatnonzero(te.to_numpy()).tolist(), pred=pred.tolist())
    y = df.loc[te, "label"].to_numpy()
    ztf = (df.loc[te, "version"] != "ogle").to_numpy()
    for name, m in (("ztf", ztf), ("ogle", ~ztf)):
        for k, v in _scores(y[m], pred[m]).items():
            out[f"{name}_{k}"] = float(v)
    return out


def cached_fold(cache_dir, key: str, df, make, fold, features, train_versions=None) -> dict:
    path = cache_dir / (hashlib.md5(key.encode()).hexdigest()[:16] + f"_f{fold}.json")
    if path.exists():
        return json.loads(path.read_text())
    out = run_fold(df, make, fold, features, train_versions)
    out["key"] = key
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    return out


def summarise(results: list[dict]) -> dict:
    r = pd.DataFrame(results)
    s = {}
    for col in ("ztf_macro_f1", "ztf_balanced_acc", "ogle_macro_f1", "ogle_balanced_acc"):
        s[col] = r[col].mean()
        s[col + "_sd"] = r[col].std(ddof=1)
    s["fit_s"] = r["fit_s"].mean()
    return s


def oof_predictions(n_rows: int, results: list[dict]) -> np.ndarray:
    pred = np.empty(n_rows, dtype=object)
    for r in results:
        pred[r["idx"]] = r["pred"]
    return pred


# ----------------------------------------------------------------------------- diagnostics
def permutation_on_ztf(df, make, features, n_repeats: int = 5) -> pd.DataFrame:
    rows = []
    for k in sorted(df["fold"].unique()):
        tr, te = df["fold"] != k, (df["fold"] == k) & (df["version"] != "ogle")
        clf = make().fit(df.loc[tr, features].to_numpy(), df.loc[tr, "label"].to_numpy())
        pi = permutation_importance(clf, df.loc[te, features].to_numpy(), df.loc[te, "label"].to_numpy(),
                                    scoring="f1_macro", n_repeats=n_repeats, random_state=SEED, n_jobs=-1)
        rows.append(pd.Series(pi.importances_mean, index=features, name=k))
    imp = pd.concat(rows, axis=1)
    return pd.DataFrame({"mean": imp.mean(axis=1), "sd": imp.std(axis=1, ddof=1)}).sort_values("mean")


def inner_splits(sub: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    """Inner CV of a training set: split by star; calibration rows = held-out ZTF-like rows only."""
    sgk = StratifiedGroupKFold(n_splits=N_INNER, shuffle=True, random_state=SEED)
    ztf = (sub["version"] != "ogle").to_numpy()
    return [(tr, te[ztf[te]]) for tr, te in sgk.split(np.zeros(len(sub)), sub["label"], groups=sub["id"])]


def make_calibrated(make, method: str, sub: pd.DataFrame):
    """Unfitted model: the configuration itself, or wrapped in a calibrator fitted on ``sub``'s inner CV."""
    if method == "none":
        return make()
    return CalibratedClassifierCV(make(), method=method, cv=inner_splits(sub), ensemble=True)


def calib_fold(df, make, method: str, fold: int, features) -> dict:
    sub = df[df["fold"] != fold].reset_index(drop=True)
    clf = make_calibrated(make, method, sub).fit(sub[features].to_numpy(), sub["label"].to_numpy())
    te = ((df["fold"] == fold) & (df["version"] != "ogle")).to_numpy()
    p = clf.predict_proba(df.loc[te, features].to_numpy())
    return dict(fold=int(fold), idx=np.flatnonzero(te).tolist(), classes=[str(c) for c in clf.classes_],
                proba=np.round(p, 6).tolist())


def cached_calib_fold(cache_dir, key: str, df, make, method, fold, features) -> dict:
    path = cache_dir / (hashlib.md5(key.encode()).hexdigest()[:16] + f"_cal_f{fold}.json")
    if path.exists():
        return json.loads(path.read_text())
    out = calib_fold(df, make, method, fold, features)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(out))
    tmp.replace(path)
    return out


def ece_bins(conf, correct, n_bins: int = 10):
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    rows = [(np.mean(b == i), conf[b == i].mean(), correct[b == i].mean())
            for i in range(n_bins) if np.any(b == i)]
    ece = sum(w * abs(a - c) for w, c, a in rows)
    return float(ece), rows


def calibration_metrics(y, proba, classes) -> dict:
    classes = np.asarray(classes)
    proba = proba / proba.sum(axis=1, keepdims=True)       # undo the rounding of the cache
    conf = proba.max(axis=1)
    pred = classes[proba.argmax(axis=1)]
    correct = pred == y
    onehot = (y[:, None] == classes[None, :]).astype(float)
    ece, _ = ece_bins(conf, correct)
    return dict(log_loss=float(log_loss(y, proba, labels=list(classes))),
                ece=ece, brier=float(np.mean(np.sum((proba - onehot) ** 2, axis=1))),
                macro_f1=float(f1_score(y, pred, average="macro", labels=list(LABELS))),
                mean_confidence=float(conf.mean()), accuracy=float(correct.mean()))


def fig_calibration(curves: dict, chosen: str, out):
    fig, ax = plt.subplots(figsize=(5.2, 4.6), facecolor=SURFACE, constrained_layout=True)
    style(ax)
    ax.plot([0, 1], [0, 1], color=INK_2, lw=0.8, ls="--", label="perfect")
    for (name, rows), color in zip(curves.items(), CAT):
        c = [r[1] for r in rows]
        a = [r[2] for r in rows]
        ax.plot(c, a, "o-", ms=3.5, lw=2.2 if name == chosen else 1.2, color=color,
                label=f"{name}{'  (chosen)' if name == chosen else ''}")
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.set_xlabel("Top-class probability (bin mean)", color=INK_2)
    ax.set_ylabel("Accuracy in bin", color=INK_2)
    ax.set_title("Reliability on held-out ZTF-like rows (OGLE CV)", color=INK, fontsize=10.5, loc="left")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- figures
def fig_comparison(table: pd.DataFrame, best: str, out):
    t = table.sort_values("ztf_macro_f1")
    fig, ax = plt.subplots(figsize=(8.0, 0.32 * len(t) + 1.6), facecolor=SURFACE, constrained_layout=True)
    style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(t))
    for col, color, label, dy in (("ogle_macro_f1", CAT[0], "OGLE rows", 0.14),
                                  ("ztf_macro_f1", CAT[1], "ZTF-like rows (selection)", -0.14)):
        ax.errorbar(t[col], y + dy, xerr=t[col + "_sd"], fmt="o", ms=4, color=color, ecolor=color,
                    elinewidth=1, capsize=0, label=label)
    names = [f"{n}  ◀ selected" if n == best else n for n in t.index]
    ax.set_yticks(y, names, fontsize=8, color=INK)
    ax.set_xlabel("Macro-F1, 5-fold CV by star (mean ± sd over folds)", color=INK_2)
    ax.set_title("Model selection on OGLE cross-validation", color=INK, fontsize=11, loc="left", pad=18)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              labelcolor=INK, borderaxespad=0.1)
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def fig_importance(imp: pd.DataFrame, out):
    fig, ax = plt.subplots(figsize=(7.0, 8.0), facecolor=SURFACE, constrained_layout=True)
    style(ax)
    ax.grid(axis="y", visible=False)
    y = np.arange(len(imp))
    ax.barh(y, imp["mean"], xerr=imp["sd"], height=0.7, color=CAT[0], ecolor=INK_2,
            error_kw=dict(elinewidth=0.8))
    ax.set_yticks(y, imp.index, fontsize=8, color=INK)
    ax.set_xlabel("Drop in macro-F1 when the feature is shuffled (held-out ZTF-like rows)", color=INK_2)
    ax.set_title("Permutation importance of the selected model", color=INK, fontsize=10.5, loc="left")
    fig.savefig(out, dpi=150, facecolor=SURFACE)
    plt.close(fig)


# ----------------------------------------------------------------------------- main
def _git_hash() -> str:
    """Short HEAD hash, with "-dirty" if tracked files differ from it (model not frozen)."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                               capture_output=True, text=True, check=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-jobs", type=int, default=12)
    ap.add_argument("--quick", action="store_true", help="3 configurations only (smoke test)")
    args = ap.parse_args()
    git = _git_hash()                         # before this script rewrites any tracked output

    df = pd.read_parquet(FEATURES_PATH)
    df = df[df[list(FEATURE_NAMES)].notna().any(axis=1)].reset_index(drop=True)
    data_hash = hashlib.md5(FEATURES_PATH.read_bytes()).hexdigest()[:10]
    cache_dir = INTERIM_DIR / "model_selection" / data_hash
    cache_dir.mkdir(parents=True, exist_ok=True)
    features = list(MODEL_FEATURES)
    folds = sorted(int(k) for k in df["fold"].unique())
    print(f"{df['id'].nunique()} stars, {len(df)} rows, {len(features)} model features "
          f"(of {len(FEATURE_NAMES)}), folds {folds}; cache {cache_dir.relative_to(ROOT)}", flush=True)

    # 1. all candidates x folds
    cands = candidates(args.quick)
    jobs = [(name, k) for name in cands for k in folds]
    res = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(cached_fold)(cache_dir, f"{name}|model", df, cands[name], k, features) for name, k in jobs)
    by_name: dict[str, list] = {}
    for (name, _), r in zip(jobs, res):
        by_name.setdefault(name, []).append(r)
    table = pd.DataFrame({n: summarise(r) for n, r in by_name.items()}).T.sort_values(
        "ztf_macro_f1", ascending=False)
    best = table.index[0]
    print(table[["ztf_macro_f1", "ztf_macro_f1_sd", "ogle_macro_f1", "fit_s"]].round(4).to_string(), flush=True)
    print(f"\nselected: {best}", flush=True)

    # 2. ablations of the selected configuration (same folds; diagnostics, not re-selection)
    make = cands[best]
    abl_jobs = [("A: train on OGLE rows only", features, ["ogle"]),
                ("B: all 33 features (incl. 7 least-stable)", list(FEATURE_NAMES), None)]
    abl = {}
    for label, feats, versions in abl_jobs:
        r = Parallel(n_jobs=min(args.n_jobs, len(folds)))(
            delayed(cached_fold)(cache_dir, f"{best}|{label}", df, make, k, feats, versions) for k in folds)
        abl[label] = summarise(r)
    abl_table = pd.DataFrame({f"selected ({len(features)} model features, OGLE + ZTF-like rows)":
                              table.loc[best], **abl}).T

    # 3. out-of-fold confusion matrices of the selected configuration
    pred = oof_predictions(len(df), by_name[best])
    ztf = (df["version"] != "ogle").to_numpy()
    y = df["label"].to_numpy()
    cm_ztf = confusion_matrix(y[ztf], pred[ztf], labels=list(LABELS), normalize="true")
    cm_ogle = confusion_matrix(y[~ztf], pred[~ztf], labels=list(LABELS), normalize="true")
    per_class = pd.DataFrame({
        "ZTF-like recall": np.diag(cm_ztf), "OGLE recall": np.diag(cm_ogle),
        "ZTF-like F1": f1_score(y[ztf], pred[ztf], labels=list(LABELS), average=None)}, index=list(LABELS))

    # 4. permutation importance (selected configuration)
    imp = permutation_on_ztf(df, make, features)

    # 5. calibration (B3): same outer folds, calibrators fitted on inner held-out ZTF-like rows
    methods = [m for m in CAL_METHODS if m != "none" or hasattr(make(), "predict_proba")]
    cal_jobs = [(m, k) for m in methods for k in folds]
    cal_res = Parallel(n_jobs=args.n_jobs, verbose=5)(
        delayed(cached_calib_fold)(cache_dir, f"{best}|cal={m}", df, make, m, k, features) for m, k in cal_jobs)
    cal_rows, curves = {}, {}
    for m in methods:
        parts = [r for (mm, _), r in zip(cal_jobs, cal_res) if mm == m]
        idx = np.concatenate([r["idx"] for r in parts])
        proba = np.concatenate([np.asarray(r["proba"]) for r in parts])
        cal_rows[m] = calibration_metrics(y[idx], proba, parts[0]["classes"])
        classes = np.asarray(parts[0]["classes"])
        curves[m] = ece_bins(proba.max(axis=1), classes[proba.argmax(axis=1)] == y[idx])[1]
    cal_table = pd.DataFrame(cal_rows).T
    cal_method = str(cal_table["log_loss"].idxmin())
    print("\n" + cal_table.round(4).to_string() + f"\ncalibration chosen: {cal_method}", flush=True)

    # 6. figures
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig_comparison(table, best, FIGURES_DIR / "phase2_model_comparison.png")
    confusion_figure(cm_ztf, LABELS, DISPLAY_NAMES,
                     f"Selected model ({best}), out-of-fold predictions\non held-out ZTF-like rows "
                     "(row-normalised, OGLE CV)",
                     FIGURES_DIR / "phase2_confusion_ztf_like.png", ylabel="True (OGLE catalog)")
    fig_importance(imp, FIGURES_DIR / "phase2_permutation_importance.png")
    fig_calibration(curves, cal_method, FIGURES_DIR / "phase2_calibration.png")

    # 7. final model on all rows, with the chosen calibration
    final = make_calibrated(make, cal_method, df).fit(df[features].to_numpy(), df["label"].to_numpy())
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, MODELS_DIR / "classifier.joblib")
    meta = dict(config=best, calibration_method=cal_method, features=features,
                features_not_used=list(UNSTABLE_FEATURES), classes=[str(c) for c in final.classes_],
                features_version=FEATURES_VERSION, augment_version=AUGMENT_VERSION,
                period_params=DEFAULT_PARAMS.as_dict(), training_data=str(FEATURES_PATH.relative_to(ROOT)),
                training_data_md5=hashlib.md5(FEATURES_PATH.read_bytes()).hexdigest(),
                n_rows=int(len(df)), n_stars=int(df["id"].nunique()), seed=SEED, git=git,
                frozen=not git.endswith("-dirty") and git != "unknown",
                cv=dict(table.loc[best].astype(float)), calibration=cal_rows[cal_method],
                calibration_all=cal_rows, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    (MODELS_DIR / "classifier.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # 8. report
    table.to_csv(REPORTS_DIR / "phase2_cv_results.csv", index_label="config")
    cols = ["ztf_macro_f1", "ztf_macro_f1_sd", "ztf_balanced_acc", "ogle_macro_f1", "ogle_balanced_acc", "fit_s"]
    lines = ["# Phase 2 model selection (OGLE cross-validation only)", "",
             f"Data: `{FEATURES_PATH.relative_to(ROOT)}` (md5 {meta['training_data_md5'][:10]}; features v"
             f"{FEATURES_VERSION}, augmentation v{AUGMENT_VERSION}), {df['id'].nunique()} stars, {len(df)} rows. "
             "5-fold CV by star; trained on original + ZTF-like rows; selection = mean macro-F1 on "
             f"held-out ZTF-like rows. Model input: {len(features)} of {len(FEATURE_NAMES)} features "
             f"(not used: {', '.join(UNSTABLE_FEATURES)}).", "",
             f"**Selected: `{best}`** -- ZTF-like macro-F1 {table.loc[best, 'ztf_macro_f1']:.3f} "
             f"± {table.loc[best, 'ztf_macro_f1_sd']:.3f} (sd over folds), balanced accuracy "
             f"{table.loc[best, 'ztf_balanced_acc']:.3f}; OGLE macro-F1 {table.loc[best, 'ogle_macro_f1']:.3f}. "
             f"Calibration: **{cal_method}**.", "",
             "The winner's CV score is slightly optimistic (the same folds chose it); "
             "the honest estimate is the ZTF test set.", "",
             "## All configurations", "", "```", table[cols].round(4).to_string(), "```", "",
             "## Ablations of the selected configuration (same folds)", "", "```",
             abl_table[["ztf_macro_f1", "ztf_macro_f1_sd", "ogle_macro_f1"]].round(4).to_string(), "```", "",
             "## Per class (out-of-fold, uncalibrated)", "", "```", per_class.round(3).to_string(), "```", "",
             "## Permutation importance on held-out ZTF-like rows (top 12)", "", "```",
             imp.sort_values("mean", ascending=False).head(12).round(4).to_string(), "```", "",
             "## Calibration (held-out ZTF-like rows of the outer folds)", "",
             f"Calibrators fitted inside each outer training set on {N_INNER} inner folds split by star, "
             "using the inner held-out ZTF-like rows. Chosen by log-loss.", "",
             "```", cal_table.round(4).to_string(), "```", "",
             "Figures: `reports/figures/phase2_model_comparison.png`, `phase2_confusion_ztf_like.png`, "
             "`phase2_permutation_importance.png`, `phase2_calibration.png`.",
             f"Model: `models/classifier.joblib` + `models/classifier.json` (git {git}; "
             f"{'frozen' if meta['frozen'] else 'NOT frozen: uncommitted changes'})."]
    (REPORTS_DIR / "phase2_model_selection.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + abl_table[["ztf_macro_f1", "ztf_macro_f1_sd", "ogle_macro_f1"]].round(4).to_string())
    print("\n" + per_class.round(3).to_string())
    print(f"wrote {REPORTS_DIR / 'phase2_model_selection.md'}, figures, and {MODELS_DIR / 'classifier.joblib'} "
          f"(git {git})")


if __name__ == "__main__":
    main()
