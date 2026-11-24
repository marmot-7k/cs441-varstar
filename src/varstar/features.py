"""The single feature function used for training (OGLE), testing (ZTF) and the app.

    from varstar.features import extract_features, FEATURE_NAMES
    feats = extract_features(t, mag, err)      # dict: name -> float (NaN if undefined)

Design principles
-----------------
* **Period from the data only.** The period comes from varstar.period.find_period
  (Lomb-Scargle + BLS candidates, selection, half-period doubling); a catalog
  period is never an input.
* **Evidence, not just decisions.** The half-period ambiguity (contact binary
  vs. symmetric RRc) cannot be resolved perfectly by a rule, so the classifier
  also gets the undoubled period, the doubling statistics and the shape at
  both periods. A wrong doubling then does not hide the information needed
  to recover from it.
* **Survey-independent.** Nothing that describes the survey rather than the
  star: no number of points, baseline, mean magnitude or typical error bar,
  no cadence-sensitive statistics (e.g. von Neumann eta). Phases are encoded as
  (cos, sin) so 0 and 2 pi coincide.
* **Invariant** to a shift of the time origin and of the magnitude zero point.

Known domain-shift risk: amplitudes of pulsators are larger in ZTF r than in
OGLE I, while eclipse depths are nearly colour-independent. Amplitude features
are kept, but the training set is augmented with ZTF-like versions whose
amplitudes are rescaled (varstar.augment).
"""

from __future__ import annotations

import numpy as np
from scipy import stats

from varstar import period as per

FEATURES_VERSION = "2"
MIN_POINTS = 20           # fewer usable points -> all features NaN

ODD_LOG10_P_FLOOR = -50.0
BIC_GAP_CAP = 200.0

FEATURE_NAMES: tuple[str, ...] = (
    # period and how it was decided
    "log10_period", "log10_period_base", "doubled", "from_bls", "ls_power",
    "bic_gap", "odd_log10_p", "odd_amp_ratio",
    # shape at the adopted period
    "r21", "r31", "cos_phi21", "sin_phi21", "cos_phi31", "sin_phi31",
    "asym", "frac_faint", "bdip2_rel", "log_bdip2_snr", "bdip2_sep", "k_best",
    # shape at the undoubled period (equal to the above when not doubled)
    "r21_base", "cos_phi21_base", "sin_phi21_base", "asym_base", "frac_faint_base",
    "log_bdip2_snr_base",
    # amplitude and period-free distribution statistics
    "amp_fit", "amp_p5_95", "resid_frac", "skew", "kurtosis", "beyond1std", "stetson_k",
)


def _nan_features() -> dict[str, float]:
    return {k: float("nan") for k in FEATURE_NAMES}


def _shape_block(st: dict, suffix: str = "", full: bool = True) -> dict[str, float]:
    phi21, phi31 = st["phi21"], st["phi31"]
    out = {
        f"r21{suffix}": st["r21"],
        f"cos_phi21{suffix}": np.cos(phi21),
        f"sin_phi21{suffix}": np.sin(phi21),
        f"asym{suffix}": st["asym"],
        f"frac_faint{suffix}": st["frac_faint"],
        f"log_bdip2_snr{suffix}": np.log1p(max(st["bdip2_snr"], 0.0)),
    }
    if full:
        out.update({
            "r31": st["r31"], "cos_phi31": np.cos(phi31), "sin_phi31": np.sin(phi31),
            "bdip2_rel": st["bdip2_rel"], "bdip2_sep": st["bdip2_sep"], "k_best": float(st["k_best"]),
        })
    return out


def _stetson_k(y: np.ndarray, e: np.ndarray) -> float:
    n = len(y)
    w = 1.0 / e**2
    mean = np.sum(w * y) / np.sum(w)
    delta = np.sqrt(n / (n - 1.0)) * (y - mean) / e
    return float(np.mean(np.abs(delta)) / np.sqrt(np.mean(delta**2)))


def extract_features(t, mag, err) -> dict[str, float]:
    """Feature dict for one light curve (time in days, magnitudes, magnitude errors)."""
    t = np.asarray(t, float)
    mag = np.asarray(mag, float)
    err = np.asarray(err, float)
    tc, y, sw = per.clean(t, mag, err)
    if len(tc) < MIN_POINTS:
        return _nan_features()

    res = per.find_period(t, mag, err)
    P, Pb = res.period, res.period_base

    base_stats = {c: getattr(res, c) for c in per.STAT_COLUMNS}
    final_stats = per.candidate_stats(tc, y, sw, P) if res.doubled else base_stats

    f: dict[str, float] = {
        "log10_period": np.log10(P),
        "log10_period_base": np.log10(Pb),
        "doubled": float(res.doubled),
        "from_bls": float(res.selected_source == "bls"),
        "ls_power": res.ls_power,
        "bic_gap": float(np.clip(res.bic_gap, 0.0, BIC_GAP_CAP)) if np.isfinite(res.bic_gap) else BIC_GAP_CAP,
        "odd_log10_p": max(res.odd_log10_p, ODD_LOG10_P_FLOOR),
        "odd_amp_ratio": res.odd_amp_ratio,
    }
    f.update(_shape_block(final_stats))
    f.update(_shape_block(base_stats, suffix="_base", full=False))

    # amplitude and residuals from the best-BIC Fourier fit at the adopted period
    _, K, coef = per.fit_fourier(tc, y, sw, P)
    A, phi = per.amp_phase(coef)
    th = np.linspace(0, 2 * np.pi, per.SHAPE_GRID, endpoint=False)
    k = np.arange(1, len(A) + 1)[:, None]
    model_curve = np.sum(A[:, None] * np.cos(k * th + phi[:, None]), axis=0) if len(A) else np.zeros(1)
    amp_fit = float(np.ptp(model_curve))
    X = per.design(tc, P, range(1, K + 1))
    resid = y - X @ coef
    p5, p95 = np.percentile(y, [5, 95])
    sd = np.std(y)
    e = 1.0 / sw
    f.update({
        "amp_fit": amp_fit,
        "amp_p5_95": float(p95 - p5),
        "resid_frac": float(np.std(resid) / amp_fit) if amp_fit > 0 else float("nan"),
        "skew": float(stats.skew(y)),
        "kurtosis": float(stats.kurtosis(y)),
        "beyond1std": float(np.mean(np.abs(y - y.mean()) > sd)) if sd > 0 else 0.0,
        "stetson_k": _stetson_k(y, e),
    })
    return {k: float(f[k]) for k in FEATURE_NAMES}
