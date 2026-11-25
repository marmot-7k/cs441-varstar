"""ZTF test set, step 2: download light curves and build the hand-vetting pages.

    python scripts/10_ztf_fetch.py [--n-per-class 150] [--n-jobs 4]

Takes the first ``--n-per-class`` candidates of each class (draw_rank order,
from 09_ztf_candidates.py), downloads their ZTF r-band light curves from IRSA
(cached in data/raw/ztf/lc/), and writes, under data/interim/ztf_vetting/:

    sheet.csv          one row per candidate; decision/note columns for vetting
                       (existing decisions are preserved on rerun)
    <label>.html       one vetting page per class (open in a browser)
    img/<label>/*.png  vetting plots (git-ignored, regenerated on demand)

Vetting plots show only the raw light curve and folds on the VSX period (and
twice it). They deliberately do NOT show the period found by our pipeline or
anything from the classifier: if vetting depended on our own method, the test
set would favour stars that our method already handles.

Candidates with fewer than MIN_POINTS clean points get decision
"auto-reject: <n> points" and no page entry.
"""

from __future__ import annotations

import argparse
import html
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from tqdm import tqdm

from varstar.classes import DISPLAY_NAMES, LABELS
from varstar.paths import INTERIM_DIR, RAW_DIR
from varstar.plotstyle import CAT, GRID, INK, INK_2, SURFACE, style
from varstar.ztf import ZTFQueryError, fetch_lightcurve, read_lightcurve, reference_mask

MIN_POINTS = 30
VET_DIR = INTERIM_DIR / "ztf_vetting"
LC_DIR = RAW_DIR / "ztf" / "lc"
SHEET_COLS = ["vsx_oid", "vsx_name", "label", "vsx_type", "period_vsx", "max_mag", "max_band", "source",
              "draw_rank", "ztf_oid", "n_points", "baseline_d", "decision", "note"]

CRITERIA = """
<b>Accept</b> only if the fold on the VSX period is a clean, coherent light curve of the stated class:
<ul>
<li><b>RRab</b>: sawtooth, fast rise / slow decline, P ~ 0.4-0.9 d, amplitude &gt;~ 0.4 mag in r.</li>
<li><b>RRc</b>: nearly sinusoidal (slightly skewed), P ~ 0.2-0.45 d, amplitude ~ 0.2-0.6 mag.</li>
<li><b>Classical Cepheid</b>: asymmetric pulsation, P &gt;~ 1 d (shorter only for overtone DCEPS).</li>
<li><b>Delta Scuti</b>: P &lt; ~0.3 d, pulsation shape (may be multi-periodic: fold looks noisier).</li>
<li><b>EB non-contact (EA)</b>: nearly flat out of eclipse, distinct eclipses (the 2P panel helps).</li>
<li><b>EB contact (EW)</b>: continuous variation, two nearly equal minima per period.</li>
</ul>
<b>Reject</b>: no coherent fold, wrong period, shape of another class, obvious blend/saturation/systematics.
<b>Unsure</b>: anything ambiguous (excluded from the test set, kept for the record).
Judge from the data only -- never from what a model would predict.
"""


# ----------------------------------------------------------------------------- per star
def _fold(t, P, epoch):
    ph = ((t - epoch) / P) % 1.0
    return np.r_[ph, ph + 1.0]


def vetting_plot(lc: pd.DataFrame, row: dict, out) -> None:
    t, m = lc["t"].to_numpy(), lc["mag"].to_numpy()
    P = float(row["period_vsx"])
    epoch = t[np.argmax(m)]                    # faintest point: eclipse / minimum light at phase 0
    fig, axes = plt.subplots(1, 3, figsize=(11, 2.9), facecolor=SURFACE, constrained_layout=True,
                             gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    for ax in axes:
        style(ax)
    axes[0].scatter(t - 2_400_000, m, s=4, color=CAT[0], linewidths=0)
    axes[0].set_xlabel("HJD - 2400000", color=INK_2, fontsize=8)
    for ax, mult in ((axes[1], 1), (axes[2], 2)):
        ax.scatter(_fold(t, mult * P, epoch), np.r_[m, m], s=4, color=CAT[1] if mult == 1 else CAT[2],
                   linewidths=0)
        ax.set_xlim(0, 2)
        ax.set_xlabel(f"phase at {'' if mult == 1 else '2 x '}VSX period", color=INK_2, fontsize=8)
    lo, hi = np.percentile(m, [0.5, 99.5])
    pad = 0.08 * (hi - lo + 1e-3)
    for ax in axes:
        ax.set_ylim(hi + pad, lo - pad)
    fig.suptitle(f"{row['vsx_name']}  |  VSX {row['vsx_type']}  P = {P:.6g} d  |  max {row['max_mag']} "
                 f"{row['max_band']}  |  N = {len(t)}, baseline {np.ptp(t):,.0f} d",
                 fontsize=9, color=INK)
    fig.savefig(out, dpi=72, facecolor=SURFACE)
    plt.close(fig)


def process(row: dict) -> dict:
    out = {"vsx_oid": row["vsx_oid"], "ztf_oid": None, "n_points": 0, "baseline_d": np.nan, "error": ""}
    try:
        path = fetch_lightcurve(row["ra_deg"], row["dec_deg"], LC_DIR / f"{row['vsx_oid']}.csv")
    except ZTFQueryError as e:
        out["error"] = str(e)
        return out
    lc = read_lightcurve(path)
    out["n_points"] = len(lc)
    if len(lc):
        out["ztf_oid"] = int(lc["oid"].iloc[0])
        out["baseline_d"] = float(np.ptp(lc["t"]))
    if len(lc) >= MIN_POINTS:
        img = VET_DIR / "img" / row["label"] / f"{row['vsx_oid']}.png"
        if not img.exists():
            img.parent.mkdir(parents=True, exist_ok=True)
            vetting_plot(lc, row, img)
    return out


# ----------------------------------------------------------------------------- pages
PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Vetting: {title}</title>
<style>
 body {{ font: 14px/1.4 system-ui, sans-serif; background: {surface}; color: {ink}; margin: 0 auto;
        max-width: 1200px; padding: 16px 24px 80px; }}
 h1 {{ font-size: 20px; margin: 8px 0; }}
 .criteria {{ border: 1px solid {grid}; border-radius: 8px; padding: 8px 16px; color: {ink2}; }}
 .bar {{ position: sticky; top: 0; background: {surface}; padding: 8px 0; border-bottom: 1px solid {grid};
        display: flex; gap: 16px; align-items: center; z-index: 2; }}
 .card {{ border: 1px solid {grid}; border-radius: 8px; margin: 12px 0; padding: 8px 12px; }}
 .card.accept {{ border-left: 6px solid #1baf7a; }} .card.reject {{ border-left: 6px solid #d03b3b; }}
 .card.unsure {{ border-left: 6px solid #eda100; }}
 .card img {{ width: 100%; height: auto; }}
 .ctl {{ display: flex; gap: 16px; align-items: center; flex-wrap: wrap; }}
 .ctl input[type=text] {{ flex: 1; min-width: 240px; padding: 4px; }}
 button {{ padding: 6px 12px; }}
</style></head><body>
<h1>Hand vetting: {title} ({n} candidates)</h1>
<div class="criteria">{criteria}
Decisions are kept in this browser (localStorage). <b>Export CSV</b> downloads
<code>decisions_{label}.csv</code>; put it in <code>data/interim/ztf_vetting/</code>.
Keys: <b>a</b> accept, <b>r</b> reject, <b>u</b> unsure on the card under the mouse.</div>
<div class="bar"><span id="count"></span><button onclick="exportCsv()">Export CSV</button></div>
{cards}
<script>
const LABEL = {label_js}, KEY = "vetting-" + LABEL, PRESET = {preset};
let state = JSON.parse(localStorage.getItem(KEY) || "{{}}");
for (const [k, v] of Object.entries(PRESET)) if (!(k in state)) state[k] = v;
function save() {{ localStorage.setItem(KEY, JSON.stringify(state)); render(); }}
function setDecision(oid, d) {{ state[oid] = Object.assign(state[oid] || {{}}, {{decision: d}}); save(); }}
function setNote(oid, n) {{ state[oid] = Object.assign(state[oid] || {{}}, {{note: n}}); save(); }}
function render() {{
  const c = {{accept: 0, reject: 0, unsure: 0}};
  document.querySelectorAll(".card").forEach(card => {{
    const s = state[card.dataset.oid] || {{}};
    card.className = "card " + (s.decision || "");
    card.querySelectorAll("input[type=radio]").forEach(r => r.checked = (r.value === s.decision));
    const note = card.querySelector("input[type=text]"); if (document.activeElement !== note) note.value = s.note || "";
    if (s.decision in c) c[s.decision]++;
  }});
  const n = document.querySelectorAll(".card").length;
  document.getElementById("count").textContent =
    `accepted ${{c.accept}} · rejected ${{c.reject}} · unsure ${{c.unsure}} · open ${{n - c.accept - c.reject - c.unsure}}`;
}}
function csvCell(s) {{ return '"' + String(s ?? "").replaceAll('"', '""') + '"'; }}
function exportCsv() {{
  const rows = [["vsx_oid", "label", "decision", "note"]];
  for (const [oid, s] of Object.entries(state)) if (s.decision || s.note) rows.push([oid, LABEL, s.decision || "", s.note || ""]);
  const blob = new Blob([rows.map(r => r.map(csvCell).join(",")).join("\\n") + "\\n"], {{type: "text/csv"}});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = `decisions_${{LABEL}}.csv`; a.click();
}}
let hovered = null;
document.querySelectorAll(".card").forEach(c => c.addEventListener("mouseenter", () => hovered = c));
document.addEventListener("keydown", e => {{
  if (!hovered || e.target.tagName === "INPUT" && e.target.type === "text") return;
  const d = {{a: "accept", r: "reject", u: "unsure"}}[e.key]; if (d) setDecision(hovered.dataset.oid, d);
}});
render();
</script></body></html>
"""

CARD = """<div class="card" data-oid="{oid}"><img loading="lazy" src="img/{label}/{oid}.png" alt="{name}">
<div class="ctl"><b>#{rank}</b> <span>{name}</span>
<label><input type="radio" name="d{oid}" value="accept" onchange="setDecision('{oid}', this.value)"> accept</label>
<label><input type="radio" name="d{oid}" value="reject" onchange="setDecision('{oid}', this.value)"> reject</label>
<label><input type="radio" name="d{oid}" value="unsure" onchange="setDecision('{oid}', this.value)"> unsure</label>
<input type="text" placeholder="note" onchange="setNote('{oid}', this.value)"></div></div>"""


def write_pages(sheet: pd.DataFrame) -> None:
    for label in LABELS:
        s = sheet[(sheet["label"] == label) & (sheet["n_points"] >= MIN_POINTS)].sort_values("draw_rank")
        preset = {str(r.vsx_oid): {"decision": r.decision, "note": r.note} for r in s.itertuples()
                  if r.decision in ("accept", "reject", "unsure") or r.note}
        cards = "\n".join(CARD.format(oid=r.vsx_oid, label=label, rank=r.draw_rank, name=html.escape(r.vsx_name))
                          for r in s.itertuples())
        page = PAGE.format(title=html.escape(DISPLAY_NAMES[label]), n=len(s), criteria=CRITERIA, cards=cards,
                           label=label, label_js=json.dumps(label), preset=json.dumps(preset),
                           surface=SURFACE, ink=INK, ink2=INK_2, grid=GRID)
        (VET_DIR / f"{label}.html").write_text(page, encoding="utf-8")


# ----------------------------------------------------------------------------- main
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-per-class", type=int, default=150)
    ap.add_argument("--n-jobs", type=int, default=4, help="concurrent IRSA requests (keep it polite)")
    args = ap.parse_args()

    cand = pd.read_parquet(INTERIM_DIR / "ztf_candidates.parquet")
    todo = cand[cand["draw_rank"] < args.n_per_class].sort_values(["draw_rank", "label"])
    if reference_mask(cand).loc[todo.index].any():
        raise SystemExit("--n-per-class reaches the cadence-reference stars (13_ztf_cadence_reference.py); "
                         "they must never become test stars")
    VET_DIR.mkdir(parents=True, exist_ok=True)
    rows = todo.to_dict("records")
    res = Parallel(n_jobs=args.n_jobs, prefer="threads")(
        delayed(process)(r) for r in tqdm(rows, desc="ZTF light curves"))
    res = pd.DataFrame(res)
    res["ztf_oid"] = res["ztf_oid"].astype("Int64")
    errors = res[res["error"] != ""]
    if len(errors):
        print(f"{len(errors)} downloads failed (rerun to retry); first: {errors['error'].iloc[0]}")

    sheet = todo.merge(res[res["error"] == ""].drop(columns="error"), on="vsx_oid", how="inner")
    sheet["decision"], sheet["note"] = "", ""
    sheet_path = VET_DIR / "sheet.csv"
    if sheet_path.exists():                       # keep decisions already made
        old = pd.read_csv(sheet_path, dtype={"decision": str, "note": str}, keep_default_na=False)
        old = old.set_index("vsx_oid")[["decision", "note"]]
        keep = sheet["vsx_oid"].isin(old.index)
        sheet.loc[keep, "decision"] = sheet.loc[keep, "vsx_oid"].map(old["decision"]).to_numpy()
        sheet.loc[keep, "note"] = sheet.loc[keep, "vsx_oid"].map(old["note"]).to_numpy()
    few = (sheet["n_points"] < MIN_POINTS) & (sheet["decision"] == "")
    sheet.loc[few, "decision"] = "auto-reject"
    sheet.loc[few, "note"] = sheet.loc[few, "n_points"].map(lambda n: f"{n} clean r points")
    sheet = sheet[SHEET_COLS].sort_values(["label", "draw_rank"])
    sheet.to_csv(sheet_path, index=False)
    write_pages(sheet)

    summary = sheet.groupby("label").agg(
        candidates=("vsx_oid", "size"),
        with_lc=("n_points", lambda n: int((n >= MIN_POINTS).sum())),
        median_points=("n_points", "median"),
        median_baseline_d=("baseline_d", "median"))
    print(summary.round(0).to_string())
    print(f"\nvetting pages: {VET_DIR}\\<label>.html ; sheet: {sheet_path}")


if __name__ == "__main__":
    main()
