"""Variable-star light-curve classifier: Streamlit app.

Run from the project root:

    .venv/Scripts/python -I -m streamlit run app/app.py

Upload a light curve (time in days, magnitude, magnitude error) and the frozen
model classifies it into one of six classes. Features come from
varstar.features.extract_features, the same function used for training and
testing, with the period found from the data.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st
from streamlit import runtime

if __name__ == "__main__" and not runtime.exists():
    # Started with plain `python app/app.py` (e.g. the VS Code Run button): relaunch under Streamlit,
    # since widgets and st.stop() do nothing without the Streamlit server.
    from streamlit.web import cli as stcli
    sys.argv = ["streamlit", "run", str(Path(__file__).resolve()), *sys.argv[1:]]
    sys.exit(stcli.main())

import altair as alt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from varstar.features import FEATURE_NAMES
from varstar.plotstyle import CAT, GRID, INK, INK_2, SURFACE, style
from varstar.predict import (NotEnoughData, classify, display_name, fold_for_display, load_model,
                             read_lightcurve_table)

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
LABEL_ORDER = ["RRab", "RRc", "DCEP", "DSCT", "EB_NC", "EB_C"]
COLOR = dict(zip(LABEL_ORDER, CAT))

st.set_page_config(page_title="Variable star classifier", layout="wide")


# ----------------------------------------------------------------------------- cached work
@st.cache_resource(show_spinner="Loading the model…")
def get_model():
    return load_model()


@st.cache_data(show_spinner=False, max_entries=32)
def run(raw: bytes, band: str):
    """Parse and classify; cached on the file's bytes so reruns are instant."""
    lc = read_lightcurve_table(raw, band=band)
    res = classify(lc.t, lc.mag, lc.err, get_model())
    return lc, res


# ----------------------------------------------------------------------------- figures
def light_curve_figure(t, mag, err, period: float, title_period: str) -> Figure:
    tc, y, e, ph = fold_for_display(t, mag, err, period)
    fig = Figure(figsize=(10, 3.6), facecolor=SURFACE, constrained_layout=True)
    ax1, ax2 = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1, 1.25]})
    for ax in (ax1, ax2):
        style(ax)
        ax.invert_yaxis()
        ax.set_ylabel("Magnitude", color=INK_2, fontsize=9)
    ms = 3 if len(tc) < 500 else 1.8
    ax1.errorbar(tc, y, yerr=e, fmt="o", ms=ms, color=CAT[0], ecolor=GRID, elinewidth=0.6, alpha=0.8)
    ax1.set_xlabel("Days since first point", color=INK_2, fontsize=9)
    ax1.set_title("Light curve", color=INK, fontsize=10, loc="left")
    for shift in (0.0, 1.0):
        ax2.errorbar(ph + shift, y, yerr=e, fmt="o", ms=ms, color=CAT[0], ecolor=GRID, elinewidth=0.6,
                     alpha=0.8 if shift == 0 else 0.35)
    ax2.set_xlim(0, 2)
    ax2.set_xlabel("Phase (two cycles; 0 = faintest)", color=INK_2, fontsize=9)
    ax2.set_title(f"Folded at {title_period}", color=INK, fontsize=10, loc="left")
    return fig


def probability_chart(probs: pd.Series) -> alt.Chart:
    df = pd.DataFrame({"label": probs.index, "p": probs.values})
    df["class"] = [display_name(l) for l in df["label"]]
    df["text"] = [f"{p:.1%}" if p >= 0.001 else "<0.1%" for p in df["p"]]
    base = alt.Chart(df).encode(
        y=alt.Y("class:N", sort="-x", title=None, axis=alt.Axis(labelLimit=260, labelFontSize=12)),
        x=alt.X("p:Q", title="Probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
    )
    bars = base.mark_bar(cornerRadiusEnd=3).encode(
        color=alt.Color("label:N", scale=alt.Scale(domain=list(COLOR), range=list(COLOR.values())), legend=None),
        tooltip=[alt.Tooltip("class:N", title="Class"), alt.Tooltip("p:Q", title="Probability", format=".3f")])
    text = base.mark_text(align="left", dx=4, fontSize=12, color=INK).encode(text="text:N")
    return (bars + text).properties(height=230)


# ----------------------------------------------------------------------------- sidebar: input
model = get_model()

st.sidebar.header("Light curve")
source = st.sidebar.radio("Source", ["Upload a file", "Example (OGLE training star)"], label_visibility="collapsed")
raw: bytes | None = None
name = ""
example_label = None
if source == "Upload a file":
    up = st.sidebar.file_uploader("Time, magnitude, error", type=["csv", "txt", "dat", "tbl", "tsv"])
    if up is not None:
        raw, name = up.getvalue(), up.name
else:
    files = sorted(EXAMPLES_DIR.glob("*.csv"), key=lambda p: LABEL_ORDER.index(p.stem.split("_OGLE")[0]))
    choice = st.sidebar.selectbox("Example", files, format_func=lambda p: f"{display_name(p.stem.split('_OGLE')[0])}: "
                                                                          f"OGLE{p.stem.split('_OGLE', 1)[1]}")
    raw, name = choice.read_bytes(), choice.name
    example_label = choice.stem.split("_OGLE")[0]
    st.sidebar.caption("Examples are OGLE I-band light curves of training stars, so the model has seen them. "
                       "They show what the app does, not how well it generalises.")
band = st.sidebar.selectbox("ZTF filter (if the file has several)", ["zr", "zg", "zi"], index=0,
                            help="Used only for ZTF tables with a filtercode column. The model was built for "
                                 "red / near-infrared data, so zr is the right choice.")
with st.sidebar.expander("File format"):
    st.markdown(
        "- Plain text or CSV, comma-, tab- or space-separated; `#` lines are ignored.\n"
        "- **No header:** the first three columns are time (days), magnitude and error.\n"
        "- **With a header:** columns named like `t`/`time`/`hjd`/`mjd`, `mag`, `err`/`magerr`.\n"
        "- ZTF light-curve tables from IRSA work as downloaded: one filter is kept and rows with "
        "`catflags` ≠ 0 are dropped.\n"
        "- Any time zero point works (HJD, MJD, BJD); times must be in days.\n"
        "- At least 20 points on 20 different nights are needed after cleaning.")

# ----------------------------------------------------------------------------- main
st.title("Variable star classifier")
st.markdown("Classifies a periodic variable-star light curve as an **RR Lyrae (RRab or RRc)**, **classical Cepheid**, "
            "**delta Scuti** star or **eclipsing binary (non-contact or contact)**. The period is found from the data; "
            "no catalog information is used.")

if raw is None:
    st.info("Upload a light curve in the sidebar, or pick one of the examples.")
    st.stop()

try:
    with st.spinner("Cleaning, searching for the period and computing features…"):
        lc, res = run(raw, band)
except NotEnoughData as exc:
    st.error(str(exc))
    st.stop()
except ValueError as exc:
    st.error(f"Could not read **{name}**: {exc}")
    st.stop()

for note in lc.notes:
    st.caption(note)

top = res.top
p_top = float(res.probabilities.iloc[0])
col_a, col_b = st.columns([1.15, 1])
with col_a:
    st.subheader(display_name(top))
    st.caption(f"Most likely class, probability {p_top:.1%}" + (f" · example star's OGLE class: "
               f"{display_name(example_label)}" if example_label else ""))
    st.altair_chart(probability_chart(res.probabilities), width="stretch")
with col_b:
    m1, m2 = st.columns(2)
    m1.metric("Period", f"{res.period:.5f} d")
    m2.metric("Before doubling", f"{res.period_base:.5f} d" if res.doubled else "not doubled")
    m3, m4 = st.columns(2)
    m3.metric("Points used", f"{res.n_points:,}")
    m4.metric("Nights", f"{res.n_nights:,}")
    if res.doubled:
        st.caption("The period search doubled its first answer, as it does for binaries with two similar minima.")

# ----------------------------------------------------------------------------- cautions
cautions = []
if p_top < 0.6:
    second = res.probabilities.index[1]
    cautions.append(f"Low confidence: the model is split between {display_name(top)} and {display_name(second)}.")
if res.outside_range:
    cautions.append("Outside the training data on " + ", ".join(f"`{f}`" for f in res.outside_range)
                    + f" (only {model.range_flag_rate:.1%} of training light curves are). The model is extrapolating.")
if res.n_nights > model.train_points_q95:
    cautions.append(f"This light curve has {res.n_nights:,} nights, more than 95% of training light curves "
                    f"({model.train_points_q95:.0f} or fewer). On the real ZTF test set, such well-sampled data were "
                    "where RRc stars and contact binaries were most often misclassified, mostly as eclipsing "
                    "binaries of the other kind.")
for c in cautions:
    st.warning(c)

test = model.test
if test is not None and top in test.get("precision", {}):
    st.caption(f"On the hand-vetted ZTF test set ({test['n_test']} stars), predictions of {display_name(top)} "
               f"were right {test['precision'][top]:.0%} of the time, and {test['recall'][top]:.0%} of true "
               f"{display_name(top)} stars were found. Probabilities are calibrated on simulated ZTF-like data; "
               "their calibration on real ZTF data has not been measured, and the test accuracy (91%) suggests "
               "they are somewhat optimistic.")

# ----------------------------------------------------------------------------- plots
fold_opts = {f"Adopted period ({res.period:.5f} d)": res.period}
if res.doubled:
    fold_opts[f"Before doubling ({res.period_base:.5f} d)"] = res.period_base
fold_opts["Custom period…"] = None
fold_choice = st.radio("Fold at", list(fold_opts), horizontal=True)
P_show = fold_opts[fold_choice]
if P_show is None:
    P_show = st.number_input("Period (days, display only; does not change the classification)",
                             min_value=0.01, max_value=1000.0, value=float(res.period), format="%.6f")
st.pyplot(light_curve_figure(lc.t, lc.mag, lc.err, P_show, f"{P_show:.5f} d"), width="stretch")

# ----------------------------------------------------------------------------- details
with st.expander("All features"):
    used = set(model.meta["features"])
    rows = []
    for f in FEATURE_NAMES:
        lo = model.ranges.loc[f, "lo"] if f in model.ranges.index else np.nan
        hi = model.ranges.loc[f, "hi"] if f in model.ranges.index else np.nan
        rows.append({"feature": f, "value": res.features[f], "used by model": "yes" if f in used else "no",
                     "training 0.1%": lo, "training 99.9%": hi,
                     "outside": "⚠" if f in res.outside_range else ""})
    feat_df = pd.DataFrame(rows)
    st.dataframe(feat_df, hide_index=True, width="stretch")
    out = pd.DataFrame([{"file": name, **res.features, **{f"p_{k}": v for k, v in res.probabilities.items()}}])
    st.download_button("Download features and probabilities (CSV)", out.to_csv(index=False).encode(),
                       file_name=f"{Path(name).stem}_classification.csv", mime="text/csv")

with st.expander("About the model"):
    meta = model.meta
    cv = meta.get("cv", {})
    lines = [
        f"- **Model:** {meta['config']} (scikit-learn HistGradientBoosting) with {meta.get('calibration_method')} "
        f"scaling, frozen, trained from git commit `{meta.get('git')}`.",
        f"- **Training:** {meta.get('n_stars', 0):,} OGLE-IV Galactic-disk stars (I band), each also as two "
        f"simulated ZTF-like copies; {len(meta['features'])} features.",
        f"- **Cross-validation** on the ZTF-like copies: macro-F1 {cv.get('ztf_macro_f1', float('nan')):.3f}.",
    ]
    if test is not None:
        lines.append(f"- **Test** on {test['n_test']} hand-vetted ZTF r-band stars from VSX (run once, "
                     f"{test['timestamp'][:10]}): macro-F1 {test['macro_f1']:.3f}, balanced accuracy "
                     f"{test['balanced_accuracy']:.3f}.")
    st.markdown("\n".join(lines))
    if test is not None:
        per_class = pd.DataFrame({"class": [display_name(l) for l in LABEL_ORDER],
                                  "ZTF test recall": [test["recall"][l] for l in LABEL_ORDER],
                                  "ZTF test precision": [test["precision"][l] for l in LABEL_ORDER]})
        st.dataframe(per_class, hide_index=True, width="stretch")
    st.caption("Only these six classes are known to the model: any other kind of variable (or a non-variable star) "
               "will still be assigned one of them.")
