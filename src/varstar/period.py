"""Period search, shared by features, scripts and the app.

Per project rules, features are always computed with the period found here,
never with a catalog period.

Pipeline
--------
0. **Cleaning (time-independent).** Drop points with grossly inflated error
   bars and implausible brightenings. Faint points are never clipped: in a
   detached binary they *are* the eclipses, and clipping against a fit at a
   wrong period would delete them.

1. **Candidates.** The top Lomb-Scargle peaks (astropy, Press-Rybicki "fasper"
   backend, each refined locally) plus the top Box Least Squares peaks. LS
   fits a sinusoid; BLS fits a box-shaped dip and catches detached binaries
   with narrow eclipses that barely register in LS.

2. **Selection.** For every candidate, Fourier series with K = 1..K_max
   harmonics are fitted and the lowest BIC is kept. BIC lets a narrow-eclipse
   light curve use many harmonics at its true period, while penalising
   longer trial periods that would need more terms to say the same thing
   (subharmonics cannot win by over-fitting). An alternative candidate
   replaces the highest LS peak only if it lowers BIC by a margin, so
   multi-periodic stars (delta Scuti) keep their dominant mode.

3. **Doubling (half-period problem).** A binary has two dips per orbit, so the
   selected period may be P_orb / 2. It is doubled if EITHER

   a) *alternate cycles differ*: fold at 2P; odd harmonics of 2P describe
      cycle-to-cycle differences (unequal eclipse depths, O'Connell effect).
      Nested F-test on the odd terms plus an odd/even amplitude-ratio floor.

   b) *the shape is a binary at half period*: one sharp, symmetric dip per
      cycle. Measured by phi21 = phi2 - 2 phi1 (cos ~ +1 for symmetric with
      sharp minima), the asymmetry of the curve about its minimum, the
      fraction of the cycle spent fainter than mid-light (< 0.5 for sharp
      minima).

   Veto: if the curve folded at P already shows a *significant second dip well
   separated from the first* (a secondary eclipse, ~0.5 in phase away), P is
   already the full orbit and is never doubled. The dips are measured on a
   phase-binned median curve, not on the Fourier fit: a many-harmonic fit to a
   narrow eclipse rings and produces phantom second dips.

Every statistic is returned for both the selected candidate and (via
``period_candidates``) all candidates, so features.py can give the classifier
the evidence rather than only the hard decision. All thresholds live in
``Params`` and were tuned on the OGLE "tune" split of
scripts/02_check_periods.py (OGLE data only).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from astropy.timeseries import BoxLeastSquares, LombScargle
from scipy import optimize, signal, stats

MIN_PERIOD_D = 0.03    # OGLE GD delta Scuti go down to 0.035 d
MAX_PERIOD_D = 100.0   # long-period Cepheids
SAMPLES_PER_PEAK = 5   # coarse LS grid; each candidate is refined locally
N_LS_CANDIDATES = 10

ERR_FLOOR = 0.005      # mag; OGLE errors on bright stars are underestimated
ERR_CLIP_FACTOR = 5.0  # drop points whose error bar is > this x the median error
BRIGHT_CLIP_MAD = 10.0 # drop points brighter than median - this x MAD (spurious spikes)

FIT_HARMONICS = 4      # fixed-K fit used for phi21 / phi31 (stable phase estimates)
BIC_MAX_HARMONICS = 12 # adaptive fit used for selection and the shape description
EXCURSION_MAX = 1.2    # max ptp(fit over all phases) / ptp(fit at observed phases); larger = the
                       # fit oscillates freely inside phase gaps (typical near daily aliases)
ODD_MAX_HARMONICS = 6  # harmonics of P in the restricted odd-harmonic model
SHAPE_GRID = 512       # phase samples for shape measurements
BIN_MIN, BIN_MAX, PTS_PER_BIN = 8, 60, 6   # phase bins for the non-parametric dip count

N_BLS_CANDIDATES = 3
BLS_MIN_PERIOD_D = 0.3            # shorter detached binaries have wide eclipses; LS finds them
BLS_MAX_PERIOD_D = 60.0
# coarse pass over the whole range ...
BLS_Q_COARSE = (0.05, 0.1, 0.2)   # eclipse duration / period
BLS_COARSE_FREQ_OVERSAMPLE = 2.0  # phase drift over the baseline < min(q) / this
BLS_COARSE_BIN_OVERSAMPLE = 3
BLS_N_REFINE = 15                 # coarse peaks refined
# ... then a fine pass around each coarse peak
BLS_Q_FINE = (0.015, 0.03, 0.06, 0.12)
BLS_FINE_FREQ_OVERSAMPLE = 4.0
BLS_FINE_BIN_OVERSAMPLE = 6

BIC_GAP_MIN_REL_DIFF = 0.01       # candidates closer than this to the chosen period are duplicates

REFINE_HARMONICS = 8              # multi-harmonic chi^2 used to sharpen each candidate period
REFINE_SCAN = 25                  # coarse scan points over +/- 1/baseline before Brent


@dataclass(frozen=True)
class Params:
    # step 2 -- selection
    select_by: str = "bic"          # "bic" or "rss4" (fixed 4-harmonic chi^2)
    select_margin: float = 20.0     # BIC units (fraction of chi^2 for "rss4")
    use_bls: bool = True
    # step 3a -- odd-harmonic test
    log10_p_max: float = -6.0
    amp_ratio_min: float = 0.10
    # step 3b -- binary shape at half period
    cos_phi21_min: float = 0.7
    r21_min: float = 0.03
    asym_max: float = 1.0           # 1 = off
    frac_faint_max: float = 1.0     # 1 = off
    dip2_rel_max: float = 0.5       # Fourier-curve second dip (rings on narrow eclipses); 1 = off
    # veto on any doubling: significant, well-separated 2nd dip in the binned curve
    bdip2_snr_max: float = 4.0
    bdip2_sep_min: float = 0.4
    cos_phi31_min: float = -1.0     # -1 = off
    cos_sum_min: float = -2.0       # cos(phi21) + cos(phi31); -2 = off

    def as_dict(self) -> dict:
        return asdict(self)


DEFAULT_PARAMS = Params()

STAT_COLUMNS = ("bic", "k_best", "rss4", "r21", "phi21", "r31", "phi31",
                "asym", "frac_faint", "dip2_rel", "bdip2_rel", "bdip2_snr", "bdip2_sep",
                "odd_log10_p", "odd_amp_ratio")


@dataclass(frozen=True)
class PeriodResult:
    period: float           # adopted period (period_base or 2 * period_base)
    period_base: float      # candidate chosen in step 2, before doubling
    period_ls: float        # highest Lomb-Scargle peak
    ls_power: float         # its power
    selected_rank: int      # rank of the chosen candidate (LS peaks first, then BLS)
    selected_source: str    # "ls" or "bls"
    doubled: bool
    doubled_by: str         # "", "odd", "shape" or "odd+shape"
    bic: float              # all statistics below refer to period_base
    k_best: int             # harmonics chosen by BIC
    rss4: float
    r21: float
    phi21: float
    r31: float
    phi31: float
    asym: float             # 0 = time-symmetric about the minimum, 1 = fully antisymmetric
    frac_faint: float       # fraction of the cycle fainter than mid-light
    dip2_rel: float         # Fourier curve: prominence of 2nd-deepest dip / peak-to-peak
    bdip2_rel: float        # binned median curve: same, without Fourier ringing
    bdip2_snr: float        # binned 2nd-dip prominence / per-bin noise
    bdip2_sep: float        # phase separation of the two deepest binned dips (0..0.5)
    odd_log10_p: float      # odd-harmonic F-test at 2 * period_base
    odd_amp_ratio: float
    bic_gap: float          # BIC(runner-up candidate) - BIC(chosen); small = ambiguous period
    alt_period: float       # the runner-up candidate's period (NaN if none)
    n_used: int

    def as_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------- helpers

def _design(t: np.ndarray, period: float, harmonics) -> np.ndarray:
    w = 2.0 * np.pi * t / period
    cols = [np.ones_like(t)]
    for k in harmonics:
        cols += [np.cos(k * w), np.sin(k * w)]
    return np.column_stack(cols)


def _wls(X: np.ndarray, y: np.ndarray, sw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted least squares; returns (coefficients, weighted residuals)."""
    coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
    return coef, (y - X @ coef) * sw


def clean(t, mag, err):
    """Time-independent cleaning; returns (t - t.min(), mag, 1/err) arrays."""
    t = np.asarray(t, float)
    y = np.asarray(mag, float)
    e = np.asarray(err, float)
    ok = np.isfinite(t) & np.isfinite(y) & np.isfinite(e) & (e > 0)
    t, y, e = t[ok], y[ok], e[ok]
    if len(t) == 0:
        return t, y, e
    med_e = np.median(e)
    med_y = np.median(y)
    mad = np.median(np.abs(y - med_y)) * 1.4826
    keep = (e < ERR_CLIP_FACTOR * max(med_e, ERR_FLOOR)) & (y > med_y - BRIGHT_CLIP_MAD * max(mad, 0.01))
    t, y, e = t[keep], y[keep], e[keep]
    return t - t.min(), y, 1.0 / np.maximum(e, ERR_FLOOR)


# --------------------------------------------------------------------- step 1

def _periodogram(t, y, sw, min_period=MIN_PERIOD_D, max_period=MAX_PERIOD_D):
    baseline = t.max() - t.min()
    fmin = max(1.0 / max_period, 2.0 / baseline)
    ls = LombScargle(t, y, 1.0 / sw)
    freq, power = ls.autopower(minimum_frequency=fmin, maximum_frequency=1.0 / min_period,
                               samples_per_peak=SAMPLES_PER_PEAK,
                               method_kwds={"algorithm": "fasper"})
    return ls, freq, power, baseline, fmin


def _top_peaks(x: np.ndarray, power: np.ndarray, n: int, min_sep: float) -> list[int]:
    """Indices of the n highest local maxima of ``power`` at least ``min_sep`` apart in x."""
    loc = np.flatnonzero((power[1:-1] > power[:-2]) & (power[1:-1] >= power[2:])) + 1
    if len(loc) == 0:
        loc = np.array([int(np.nanargmax(power))])
    out: list[int] = []
    for i in loc[np.argsort(power[loc])[::-1]]:
        if all(abs(x[i] - x[j]) > min_sep for j in out):
            out.append(int(i))
            if len(out) == n:
                break
    return out


def ls_candidates(t, y, sw, n=N_LS_CANDIDATES):
    """Top-n distinct LS peaks, each refined on a fine local grid. Sorted by power."""
    ls, freq, power, baseline, fmin = _periodogram(t, y, sw)
    out = []
    for i in _top_peaks(freq, power, n, min_sep=1.5 / baseline):
        f0 = freq[i]
        fine = np.linspace(max(f0 - 1.0 / baseline, fmin), f0 + 1.0 / baseline, 60)
        p = ls.power(fine)
        j = int(np.argmax(p))
        out.append((fine[j], float(p[j])))
    out.sort(key=lambda fp: -fp[1])
    return np.array([f for f, _ in out]), np.array([p for _, p in out])


def lomb_scargle_period(t, mag, err=None, min_period=MIN_PERIOD_D, max_period=MAX_PERIOD_D):
    """Return (period of the highest LS peak, its power)."""
    err = np.full(len(t), ERR_FLOOR) if err is None else err
    t, y, sw = clean(t, mag, err)
    ls, freq, power, baseline, fmin = _periodogram(t, y, sw, min_period, max_period)
    f0 = freq[int(np.argmax(power))]
    fine = np.linspace(max(f0 - 1.0 / baseline, fmin), f0 + 1.0 / baseline, 400)
    p = ls.power(fine)
    i = int(np.argmax(p))
    return 1.0 / fine[i], float(p[i])


def _bls_scan(bls, f, q_fracs, p_ref, oversample):
    """BLS SNR on frequency grid ``f`` with durations q * p_ref (all < shortest period)."""
    durations = [q * p_ref for q in q_fracs]
    res = bls.power(1 / f, durations, objective="snr", oversample=oversample)
    return np.nan_to_num(np.asarray(res.power, float), nan=-np.inf)


def bls_candidates(t, y, sw, n=N_BLS_CANDIDATES) -> list[tuple[float, float]]:
    """Top-n distinct Box Least Squares periods (eclipses = rises in magnitude) with SNR.

    Coarse-to-fine: wide boxes on a sparse grid over 0.3-60 d (in octaves so box
    durations scale with the period), then narrow boxes on a fine grid around
    each of the best coarse peaks.
    """
    baseline = t.max() - t.min()
    p_max = min(BLS_MAX_PERIOD_D, baseline / 2)
    if p_max <= BLS_MIN_PERIOD_D:
        return []
    bls = BoxLeastSquares(t, -(y - np.median(y)), 1.0 / sw)   # centred: zero-point invariant

    df_c = min(BLS_Q_COARSE) / (BLS_COARSE_FREQ_OVERSAMPLE * baseline)
    freqs, powers = [], []
    p_lo = BLS_MIN_PERIOD_D
    while p_lo < p_max:
        p_hi = min(2 * p_lo, p_max)
        f = np.arange(1 / p_hi, 1 / p_lo, df_c)
        if len(f) > 2:
            freqs.append(f)
            powers.append(_bls_scan(bls, f, BLS_Q_COARSE, 1 / f.max(), BLS_COARSE_BIN_OVERSAMPLE))
        p_lo = p_hi
    if not freqs:
        return []
    f = np.concatenate(freqs)
    p = np.concatenate(powers)
    order = np.argsort(f)
    f, p = f[order], p[order]

    df_f = min(BLS_Q_FINE) / (BLS_FINE_FREQ_OVERSAMPLE * baseline)
    refined = []
    for i in _top_peaks(f, p, BLS_N_REFINE, min_sep=1.5 / baseline):
        ff = np.arange(f[i] - 2 * df_c, f[i] + 2 * df_c, df_f)
        ff = ff[ff > 0]
        pf = _bls_scan(bls, ff, BLS_Q_FINE, 1 / ff.max(), BLS_FINE_BIN_OVERSAMPLE)
        j = int(np.argmax(pf))
        refined.append((ff[j], pf[j]))
    rf = np.array([r[0] for r in refined])
    rp = np.array([r[1] for r in refined])
    keep = []
    for i in np.argsort(rp)[::-1]:
        if all(abs(rf[i] - rf[j]) > 1.5 / baseline for j in keep):
            keep.append(int(i))
        if len(keep) == n:
            break
    return [(1.0 / rf[i], float(rp[i])) for i in keep]


# --------------------------------------------------------------------- statistics

_EXC_GRID = np.linspace(0.0, 1.0, SHAPE_GRID, endpoint=False)


def _excursion(coef, phase) -> float:
    """ptp of the Fourier curve over all phases / ptp at the observed phases (>= 1)."""
    K = (len(coef) - 1) // 2
    if K < 1:
        return 1.0
    k = np.arange(1, K + 1)[:, None]

    def curve(ph):
        arg = 2 * np.pi * k * ph[None, :]
        return coef[1::2] @ np.cos(arg) + coef[2::2] @ np.sin(arg)

    return float(np.ptp(curve(_EXC_GRID)) / max(np.ptp(curve(phase)), 1e-12))


def wquantile(x, w, q):
    """Weighted quantile(s), q in [0, 1]; equals np.quantile (linear) for equal weights.

    Sorted value i sits at cumulative position (W_i - w_i/2 - w_0/2) / (W - w_0/2 - w_last/2),
    W_i = cumulative weight; the quantile is linearly interpolated between positions.
    """
    x = np.asarray(x, float)
    w = np.asarray(w, float)
    o = np.argsort(x, kind="stable")
    x, w = x[o], w[o]
    if len(x) == 1:
        return np.full(np.shape(q), x[0]) if np.ndim(q) else float(x[0])
    cw = np.cumsum(w)
    pos = (cw - w / 2 - w[0] / 2) / (cw[-1] - w[0] / 2 - w[-1] / 2)
    return np.interp(q, pos, x)


def _bic_fit(t, y, sw, period, n_eff=None):
    """Best-BIC Fourier fit at ``period``: (bic, K, coefficients).

    Orders K >= 2 whose curve swings more than EXCURSION_MAX beyond its range
    at the observed phases are rejected: they are unconstrained inside phase
    gaps, so their amplitude and shape are artefacts (and their BIC would
    flatter alias periods with poor phase coverage).

    ``n_eff``: effective number of independent points when ``sw`` carries
    night weights (= number of nights); default len(t).
    """
    n = len(t) if n_eff is None else float(n_eff)
    k_max = int(min(BIC_MAX_HARMONICS, (n - 10) // 4))
    phase = (t / period) % 1.0
    best = (np.inf, 0, np.array([np.average(y, weights=sw**2)]))
    for K in range(1, k_max + 1):
        coef, r = _wls(_design(t, period, range(1, K + 1)), y, sw)
        if K >= 2 and _excursion(coef, phase) > EXCURSION_MAX:
            continue
        rss = float(r @ r)
        bic = n * np.log(max(rss, 1e-300) / n) + (2 * K + 1) * np.log(n)
        if bic < best[0]:
            best = (bic, K, coef)
    return best


def _amp_phase(coef):
    a, b = coef[1::2], coef[2::2]          # a cos + b sin = A cos(k theta + phi)
    return np.hypot(a, b), np.arctan2(-b, a)


def _shape(coef) -> dict:
    """Asymmetry, faint fraction and second-dip prominence of a fitted Fourier curve."""
    A, phi = _amp_phase(coef)
    K = len(A)
    nan = float("nan")
    if K == 0:
        return dict(asym=nan, frac_faint=nan, dip2_rel=nan)
    th = np.linspace(0, 2 * np.pi, SHAPE_GRID, endpoint=False)
    k = np.arange(1, K + 1)[:, None]
    model = np.sum(A[:, None] * np.cos(k * th + phi[:, None]), axis=0)   # magnitudes
    ptp = float(np.ptp(model))
    if ptp <= 0:
        return dict(asym=nan, frac_faint=nan, dip2_rel=nan)
    th0 = th[int(np.argmax(model))]                                    # deepest dip
    psi = np.arange(1, K + 1) * th0 + phi
    asym = float(np.sqrt(np.sum((A * np.sin(psi)) ** 2)) / max(np.sqrt(np.sum(A**2)), 1e-12))
    frac_faint = float(np.mean(model > model.min() + 0.5 * ptp))
    pk, prop = signal.find_peaks(np.tile(model, 3), prominence=0)
    mid = (pk >= SHAPE_GRID) & (pk < 2 * SHAPE_GRID)
    prom = np.sort(prop["prominences"][mid])[::-1]
    dip2_rel = float(prom[1] / ptp) if len(prom) > 1 else 0.0
    return dict(asym=asym, frac_faint=frac_faint, dip2_rel=dip2_rel)


def binned_dips(t, y, period, w=None) -> dict:
    """Second-dip statistics of the phase-binned median light curve (no ringing).

    ``w``: optional night weights; medians become weighted medians and the
    points per bin become the weight per bin (nights per bin).
    """
    if w is None:
        n = len(t)
        med_fn = lambda v, ww: np.median(v)
        cnt_fn = lambda idx, B: np.bincount(idx, minlength=B)
        w = np.ones(len(t))
    else:
        n = float(np.sum(w))
        med_fn = lambda v, ww: float(wquantile(v, ww, 0.5))
        cnt_fn = lambda idx, B: np.bincount(idx, weights=w, minlength=B)
    B = int(np.clip(n // PTS_PER_BIN, BIN_MIN, BIN_MAX))
    idx = np.minimum(((t / period) % 1.0 * B).astype(int), B - 1)
    cnt = cnt_fn(idx, B)
    med = np.full(B, np.nan)
    for b in np.flatnonzero(cnt):
        sel = idx == b
        med[b] = med_fn(y[sel], w[sel])
    good = np.isfinite(med)
    if good.sum() < 4:
        return dict(bdip2_rel=0.0, bdip2_snr=0.0, bdip2_sep=0.0)
    x = np.arange(B)
    med = np.interp(x, x[good], med[good], period=B)
    resid = y - med[idx]
    sig = 1.4826 * med_fn(np.abs(resid - med_fn(resid, w)), w)
    sig_bin = sig / np.sqrt(max(np.median(cnt[cnt > 0]), 1.0))
    curve = np.convolve(np.tile(med, 3), np.ones(3) / 3, mode="same")   # light circular smoothing
    pk, prop = signal.find_peaks(curve, prominence=0)
    mid = (pk >= B) & (pk < 2 * B)
    pk, prom = pk[mid] - B, prop["prominences"][mid]
    ptp = float(np.ptp(curve[B:2 * B]))
    if len(prom) < 2 or ptp <= 0:
        return dict(bdip2_rel=0.0, bdip2_snr=0.0, bdip2_sep=0.0)
    o = np.argsort(prom)[::-1]
    sep = abs(int(pk[o[1]]) - int(pk[o[0]])) / B
    return dict(bdip2_rel=float(prom[o[1]] / ptp),
                bdip2_snr=float(prom[o[1]] / max(sig_bin, 1e-6)),
                bdip2_sep=float(min(sep, 1 - sep)))


def _fourier4(t, y, sw, period, n_eff=None) -> dict:
    n = len(t) if n_eff is None else float(n_eff)
    K = int(min(FIT_HARMONICS, (n - 5) // 6))
    nan = float("nan")
    if K < 1:
        return dict(rss4=nan, r21=nan, phi21=nan, r31=nan, phi31=nan)
    phase = (t / period) % 1.0
    while True:   # drop harmonics until the fit is constrained by the phase coverage
        coef, r = _wls(_design(t, period, range(1, K + 1)), y, sw)
        if K == 1 or _excursion(coef, phase) <= EXCURSION_MAX:
            break
        K -= 1
    A, phi = _amp_phase(coef)
    two_pi = 2 * np.pi
    return dict(
        rss4=float(r @ r),
        r21=float(A[1] / max(A[0], 1e-12)) if K >= 2 else nan,
        phi21=float((phi[1] - 2 * phi[0]) % two_pi) if K >= 2 else nan,
        r31=float(A[2] / max(A[0], 1e-12)) if K >= 3 else nan,
        phi31=float((phi[2] - 3 * phi[0]) % two_pi) if K >= 3 else nan,
    )


def _odd_harmonic_test(t, y, sw, period, n_eff=None):
    """F-test: do alternate cycles differ when folding at 2 * period?"""
    n = len(t) if n_eff is None else float(n_eff)
    K = int(min(ODD_MAX_HARMONICS, (n - 10) // 8))
    if K < 1:
        return 0.0, 0.0
    P2 = 2.0 * period
    coef_f, r_f = _wls(_design(t, P2, range(1, 2 * K + 1)), y, sw)
    _, r_r = _wls(_design(t, P2, range(2, 2 * K + 1, 2)), y, sw)
    rss_f, rss_r = float(r_f @ r_f), float(r_r @ r_r)
    df1, df2 = 2 * K, n - (4 * K + 1)
    if df2 <= 5:
        return 0.0, 0.0
    F = max((rss_r - rss_f) / df1, 0.0) / (rss_f / df2)
    log10_p = float(stats.f.logsf(F, df1, df2) / np.log(10))
    amps = np.hypot(coef_f[1::2], coef_f[2::2])   # harmonic k = 1..2K
    odd, even = amps[0::2], amps[1::2]
    ratio = float(np.sqrt(np.sum(odd**2)) / max(np.sqrt(np.sum(even**2)), 1e-12))
    return log10_p, ratio


def refine_period(t, y, sw, period) -> float:
    """Sharpen a candidate period by minimising a multi-harmonic chi^2 near it.

    LS (sinusoid) and BLS (box) peaks are slightly off for non-sinusoidal light
    curves, and over thousands of cycles a 1e-5 relative error smears the fold.
    A coarse scan over +/- 1/baseline finds the basin; bounded Brent converges
    to the same optimum regardless of small differences in the starting value.
    """
    baseline = t.max() - t.min()
    K = int(max(1, min(REFINE_HARMONICS, (len(t) - 10) // 4)))
    f0 = 1.0 / period
    harm = range(1, K + 1)

    def chi2(f):
        _, r = _wls(_design(t, 1.0 / f, harm), y, sw)
        return float(r @ r)

    step = 2.0 / baseline / (REFINE_SCAN - 1)
    grid = f0 + np.linspace(-1.0, 1.0, REFINE_SCAN) / baseline
    grid = grid[grid > 0]
    vals = [chi2(f) for f in grid]
    fb = grid[int(np.argmin(vals))]
    res = optimize.minimize_scalar(chi2, bounds=(max(fb - step, 1e-9), fb + step), method="bounded",
                                   options={"xatol": 1e-4 / baseline})
    return 1.0 / float(res.x if res.fun <= min(vals) else fb)


def candidate_stats(t, y, sw, period, w=None) -> dict:
    """All statistics of one trial period.

    ``w``: optional per-point night weights (varstar.cadence.night_weights).
    The fits then use sw * sqrt(w) and the number of nights as the effective
    number of points, so a densely observed night counts once. The period
    search itself never passes ``w``.
    """
    n_eff = None
    if w is not None:
        sw, n_eff = sw * np.sqrt(w), float(np.sum(w))
    bic, k_best, coef = _bic_fit(t, y, sw, period, n_eff)
    odd_p, odd_r = _odd_harmonic_test(t, y, sw, period, n_eff)
    return dict(bic=float(bic), k_best=int(k_best), **_fourier4(t, y, sw, period, n_eff),
                **_shape(coef), **binned_dips(t, y, period, w),
                odd_log10_p=odd_p, odd_amp_ratio=odd_r)


def period_candidates(t, mag, err, n_ls=N_LS_CANDIDATES, n_bls=N_BLS_CANDIDATES,
                      use_bls: bool = True) -> pd.DataFrame:
    """One row per candidate (LS peaks by power, then BLS peaks) with all statistics."""
    t, y, sw = clean(t, mag, err)
    f, p = ls_candidates(t, y, sw, n_ls)
    cands = [(1.0 / fk, pk, "ls", float("nan")) for fk, pk in zip(f, p)]
    if use_bls:
        cands += [(P, float("nan"), "bls", snr) for P, snr in bls_candidates(t, y, sw, n_bls)]
    rows = []
    for rank, (P0, pk, src, snr) in enumerate(cands):
        P = refine_period(t, y, sw, P0)
        rows.append(dict(rank=rank, period=P, period_raw=P0, power=pk, source=src, bls_snr=snr,
                         n_used=len(t), **candidate_stats(t, y, sw, P)))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- rules (vectorised)

def choose(cands: pd.DataFrame, params: Params = DEFAULT_PARAMS, key: str | None = None) -> pd.DataFrame:
    """Apply selection + doubling to a candidate table.

    ``cands`` has the columns of ``period_candidates``; ``key`` names the star-id
    column when the table holds many stars. Returns one row per star: the
    selected candidate plus ``bic_gap``, ``doubled``, ``doubled_by`` and
    ``period_final``.
    """
    df = cands if key else cands.assign(_star=0)
    key = key or "_star"
    if not params.use_bls and "source" in df:
        df = df[df["source"] != "bls"]
    df = df.sort_values([key, "rank"], kind="stable").reset_index(drop=True)

    if params.select_by == "bic":
        score = df["bic"].astype(float)
        margin = lambda s0: s0 - params.select_margin
    else:
        score = df["rss4"].astype(float)
        margin = lambda s0: (1.0 - params.select_margin) * s0
    score = score.fillna(np.inf)

    g = score.groupby(df[key], sort=False)
    first = df.groupby(key, sort=False).head(1)            # highest LS peak per star
    first_idx = first.index.to_numpy()
    best_idx = g.idxmin().reindex(first[key].to_numpy()).to_numpy()
    s0 = score.loc[first_idx].to_numpy()
    s_best = score.loc[best_idx].to_numpy()
    switch = s_best < margin(s0)
    chosen = np.where(switch, best_idx, first_idx)
    sel = df.loc[chosen].copy()

    # how decisive was the choice: gap to the best candidate at a genuinely different
    # period (> BIC_GAP_MIN_REL_DIFF away; near-duplicates from LS and BLS are not alternatives)
    bic = df["bic"].astype(float).fillna(np.inf)
    chosen_period = pd.Series(df.loc[chosen, "period"].to_numpy(), index=df.loc[chosen, key].to_numpy())
    rel = (df["period"] / df[key].map(chosen_period) - 1.0).abs()
    others = bic.where(rel > BIC_GAP_MIN_REL_DIFF, np.inf)
    g_others = others.groupby(df[key], sort=False)
    runner_up = g_others.min().reindex(sel[key]).to_numpy()
    runner_idx = g_others.idxmin().reindex(sel[key]).to_numpy()
    with np.errstate(invalid="ignore"):
        gap = runner_up - bic.loc[chosen].to_numpy()
    sel["bic_gap"] = np.where(np.isfinite(gap), gap, np.nan)   # NaN: only one usable candidate
    sel["alt_period"] = np.where(np.isfinite(gap), df.loc[runner_idx, "period"].to_numpy(), np.nan)

    with np.errstate(invalid="ignore"):
        by_odd = (sel["odd_log10_p"] < params.log10_p_max) & (sel["odd_amp_ratio"] > params.amp_ratio_min)
        c21 = np.cos(sel["phi21"])
        c31 = np.cos(sel["phi31"].fillna(0))
        by_shape = (np.isfinite(sel["phi21"]) & (sel["r21"] > params.r21_min) & (c21 > params.cos_phi21_min)
                    & ((params.asym_max >= 1) | (sel["asym"] < params.asym_max))
                    & ((params.frac_faint_max >= 1) | (sel["frac_faint"] < params.frac_faint_max))
                    & ((params.dip2_rel_max >= 1) | (sel["dip2_rel"] < params.dip2_rel_max))
                    & ((params.cos_phi31_min <= -1) | (c31 > params.cos_phi31_min))
                    & ((params.cos_sum_min <= -2) | (c21 + c31 > params.cos_sum_min)))
        two_dips = (sel["bdip2_snr"] > params.bdip2_snr_max) & (sel["bdip2_sep"] > params.bdip2_sep_min)
    by_odd &= ~two_dips
    by_shape &= ~two_dips
    sel["doubled"] = by_odd | by_shape
    sel["doubled_by"] = np.select([by_odd & by_shape, by_odd, by_shape], ["odd+shape", "odd", "shape"], "")
    sel["period_final"] = np.where(sel["doubled"], 2 * sel["period"], sel["period"])
    return sel.drop(columns="_star", errors="ignore")


def find_period(t, mag, err, params: Params = DEFAULT_PARAMS) -> PeriodResult:
    """Adopted period for a light curve: candidates -> selection -> doubling."""
    cands = period_candidates(t, mag, err, use_bls=params.use_bls)
    s = choose(cands, params).iloc[0]
    top = cands.iloc[0]
    return PeriodResult(
        period=float(s["period_final"]), period_base=float(s["period"]),
        period_ls=float(top["period"]), ls_power=float(top["power"]),
        selected_rank=int(s["rank"]), selected_source=str(s["source"]),
        doubled=bool(s["doubled"]), doubled_by=str(s["doubled_by"]),
        **{c: (int(s[c]) if c == "k_best" else float(s[c])) for c in STAT_COLUMNS},
        bic_gap=float(s["bic_gap"]), alt_period=float(s["alt_period"]), n_used=int(s["n_used"]),
    )


def phase_fold(t, period: float, t0: float | None = None) -> np.ndarray:
    t = np.asarray(t, float)
    if t0 is None:
        t0 = t.min()
    return ((t - t0) / period) % 1.0


# public names for features.py
fit_fourier = _bic_fit
amp_phase = _amp_phase
design = _design
