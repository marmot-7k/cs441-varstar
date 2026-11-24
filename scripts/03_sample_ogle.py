"""Phase 1: draw the OGLE training sample.

    python scripts/03_sample_ogle.py

Per class, the catalog is shuffled with seed 441 and walked in order until
N_PER_CLASS stars with at least MIN_OBS photometric points are found (fewer if
the class runs out -- classical Cepheids have only ~1.6k). Because the
shuffle uses the same seed as scripts/02_check_periods.py, the stars used to
tune the period search are the first ones of each class here; they are kept
(flag ``period_tuning``) by decision.

Safe to rerun: photometry is cached, and the output is simply rewritten.
Output: data/interim/ogle_sample.parquet
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from varstar.classes import CLASSES, LABELS
from varstar.ogle import ensure_photometry, load_class_catalog, read_photometry
from varstar.paths import INTERIM_DIR, ROOT, SEED

N_PER_CLASS = 1600
MIN_OBS = 30
N_PERIOD_TUNING = 600     # first stars of each shuffled catalog used by 02_check_periods.py


def main() -> None:
    parts = []
    for label in LABELS:
        spec = CLASSES[label]
        cat = load_class_catalog(spec)
        order = cat.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        order["draw_rank"] = np.arange(len(order))
        chosen = []
        i = 0
        chunk = int(N_PER_CLASS * 1.15)
        while len(chosen) < N_PER_CLASS and i < len(order):
            block = order.iloc[i:i + chunk]
            i += chunk
            chunk = max(200, int((N_PER_CLASS - len(chosen)) * 1.5))
            paths = ensure_photometry(spec, block["id"])
            for r in block.itertuples():
                p = paths.get(r.id)
                if p is None:
                    continue
                n = len(read_photometry(p))
                if n >= MIN_OBS:
                    chosen.append({**r._asdict(), "n_obs": n,
                                   "phot_path": p.relative_to(ROOT).as_posix()})
                if len(chosen) == N_PER_CLASS:
                    break
        df = pd.DataFrame(chosen).drop(columns="Index")
        df["period_tuning"] = df["draw_rank"] < N_PERIOD_TUNING
        print(f"[{label}] {len(df)} stars (walked {min(i, len(order))} of {len(order)}; "
              f"{int(df['period_tuning'].sum())} also used for period tuning)", flush=True)
        parts.append(df)

    keep = ["id", "label", "subtype", "ra_deg", "dec_deg", "period_catalog", "n_obs",
            "phot_path", "draw_rank", "period_tuning"]
    out = pd.concat(parts, ignore_index=True)[keep]
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(INTERIM_DIR / "ogle_sample.parquet", index=False)
    print(f"\nwrote {len(out)} stars to {INTERIM_DIR / 'ogle_sample.parquet'}")
    print(out.groupby("label").agg(n=("id", "size"), median_obs=("n_obs", "median")).reindex(LABELS))


if __name__ == "__main__":
    main()
