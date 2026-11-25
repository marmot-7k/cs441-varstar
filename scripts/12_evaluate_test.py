"""Final evaluation on the hand-vetted ZTF test set. EVERY RUN IS LOGGED.

    python scripts/12_evaluate_test.py --confirm "<why this evaluation is being run>"

Project rules: never tune on the test set; log every test-set evaluation to
reports/test_runs.log. So this script

* refuses to run without --confirm and a reason (an accidental run would
  still be a look at the test set);
* refuses if the model or the test features were built with a different
  feature version, if the model's training data changed after the model, and
  if the model is not frozen (fitted from uncommitted code, see 08);
* appends one entry to reports/test_runs.log *before* printing any metric, so
  no evaluation can happen without being recorded.

Metrics: macro-F1, balanced accuracy, confusion matrix (counts and
row-normalised).

Outputs:
    reports/test_runs.log                          (append-only)
    reports/test_run_<timestamp>.md
    reports/figures/test_confusion_<timestamp>.png
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score

from varstar.classes import DISPLAY_NAMES, LABELS
from varstar.features import FEATURES_VERSION, MODEL_FEATURES
from varstar.paths import FIGURES_DIR, MODELS_DIR, PROCESSED_DIR, REPORTS_DIR, ROOT
from varstar.plotstyle import confusion_figure

LOG = REPORTS_DIR / "test_runs.log"


def _md5(path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def _git() -> str:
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
    ap.add_argument("--confirm", metavar="REASON", required=True,
                    help="why this test-set evaluation is being run (recorded in the log)")
    ap.add_argument("--model", default=str(MODELS_DIR / "classifier.joblib"))
    args = ap.parse_args()

    model_path = Path(args.model)
    model_path = model_path if model_path.is_absolute() else ROOT / model_path
    meta = json.loads(model_path.with_suffix(".json").read_text(encoding="utf-8"))
    test_path = PROCESSED_DIR / "ztf_features.parquet"
    test = pd.read_parquet(test_path)

    if meta["features_version"] != FEATURES_VERSION or set(test["features_version"]) != {FEATURES_VERSION}:
        raise SystemExit("feature version mismatch between model, test features and code -- rebuild first")
    train_path = ROOT / meta["training_data"]
    if _md5(train_path) != meta["training_data_md5"]:
        raise SystemExit("training data changed after the model was fit -- rerun 08_model_selection.py")
    if list(meta["features"]) != list(MODEL_FEATURES):
        raise SystemExit("model feature list differs from varstar.features.MODEL_FEATURES")
    if not meta.get("frozen", False):
        raise SystemExit(f"model is not frozen (git {meta.get('git')}): commit, rerun 08, commit the model")

    clf = joblib.load(model_path)
    features = list(meta["features"])
    usable = test[features].notna().any(axis=1)
    X = test.loc[usable, features].to_numpy()
    y = test.loc[usable, "label"].to_numpy()
    pred = clf.predict(X)
    macro_f1 = f1_score(y, pred, average="macro", labels=list(LABELS))
    bal_acc = balanced_accuracy_score(y, pred)
    cm = confusion_matrix(y, pred, labels=list(LABELS))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "reason": args.confirm, "git": _git(),
        "model": str(model_path.relative_to(ROOT)), "model_md5": _md5(model_path), "config": meta["config"],
        "calibration": meta.get("calibration_method"), "model_git": meta.get("git"),
        "test_features_md5": _md5(test_path), "n_test": int(usable.sum()),
        "n_unusable": int((~usable).sum()), "per_class_n": {l: int((y == l).sum()) for l in LABELS},
        "macro_f1": round(float(macro_f1), 4), "balanced_accuracy": round(float(bal_acc), 4),
        "confusion_counts": {"labels": list(LABELS), "matrix": cm.tolist()},
    }
    with LOG.open("a", encoding="utf-8") as fh:            # log first, then report
        fh.write(json.dumps(entry) + "\n")

    cm_norm = confusion_matrix(y, pred, labels=list(LABELS), normalize="true")
    fig = FIGURES_DIR / f"test_confusion_{stamp}.png"
    confusion_figure(cm_norm, LABELS, DISPLAY_NAMES,
                     f"ZTF test set ({usable.sum()} stars), model {meta['config']}\nrow-normalised",
                     fig, ylabel="True (hand-vetted VSX type)")
    per_class = pd.DataFrame({"n": [int((y == l).sum()) for l in LABELS],
                              "recall": np.diag(cm_norm),
                              "F1": f1_score(y, pred, labels=list(LABELS), average=None)}, index=list(LABELS))
    lines = [f"# Test run {entry['timestamp']}", "", f"Reason: {args.confirm}", "",
             f"Model `{meta['config']}` (git {entry['git']}); {entry['n_test']} test stars "
             f"({entry['n_unusable']} unusable).", "",
             f"**Macro-F1 {macro_f1:.3f}, balanced accuracy {bal_acc:.3f}**", "",
             "```", per_class.round(3).to_string(), "", "confusion (counts; rows = true, cols = predicted)",
             pd.DataFrame(cm, index=list(LABELS), columns=list(LABELS)).to_string(), "```", "",
             f"Figure: `{fig.relative_to(ROOT)}`. Logged in `reports/test_runs.log`."]
    report = REPORTS_DIR / f"test_run_{stamp}.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
