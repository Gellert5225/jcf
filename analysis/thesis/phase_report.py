#!/usr/bin/env python3
"""Surrogate error by phase of stance on the held-out test split, from tools/evaluate_fmedial.py --frames-out runs.

For each run (results/fmedial_eval/<name>/frames.csv.gz) and model column (default: the seed ensemble), on the scored
frames that lie in complete right-stance runs (pct not NaN): per 10 % bin of stance and per half (early 5-45 %, late
55-95 %), the number of frames, the mean label and prediction of F_medial (BW), the bias (prediction - label) and the
MAE, pooled and per lab. Runs scored against the same labels and mask (e.g. two model families on the exact-SO labels)
are directly comparable; runs on different labels are not frame-matched.
Writes results/thesis/phase_report/<out>.csv and prints the tables.
Usage (repo root):
  python -I analysis/thesis/phase_report.py --run exact_test_hd:ensemble:hd exact_test_ex:ensemble:ex --out exact_test
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EVAL = os.path.join(REPO, "results", "fmedial_eval")
OUT = os.path.join(REPO, "results", "thesis", "phase_report")
HALVES = (("early 5-45", 5.0, 45.0), ("late 55-95", 55.0, 95.0))


def table(fr, col, tag):
    fr = fr[fr.pct.notna()].copy()
    fr["bin"] = (np.minimum(fr.pct // 10, 9) * 10).astype(int).astype(str) + "-" + \
        (np.minimum(fr.pct // 10, 9) * 10 + 10).astype(int).astype(str)
    rows = []
    for lab, g0 in [("ALL", fr)] + sorted(fr.groupby("lab")):
        parts = [(b, g) for b, g in g0.groupby("bin")]
        parts += [(h, g0[(g0.pct >= lo) & (g0.pct <= hi)]) for h, lo, hi in HALVES]
        for part, g in parts:
            if g.empty:
                continue
            e = g[f"fmed_{col}"] - g.fmed_label
            rows.append(dict(model=tag, lab=lab, part=part, frames=len(g), trials=g.trial.nunique(),
                             label=g.fmed_label.mean(), pred=g[f"fmed_{col}"].mean(), bias=e.mean(), mae=e.abs().mean()))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", nargs="+", required=True, metavar="NAME:COLUMN:TAG",
                    help="evaluate_fmedial run name, model column (e.g. ensemble, hd_s1) and a short tag")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tabs = []
    for spec in a.run:
        name, col, tag = (spec.split(":") + [None, None])[:3]
        fr = pd.read_csv(os.path.join(EVAL, name, "frames.csv.gz"))
        if f"fmed_{col}" not in fr:
            raise SystemExit(f"{name}: no column fmed_{col} (have {[c for c in fr.columns if c.startswith('fmed_')]})")
        tabs.append(table(fr, col, tag or f"{name}:{col}"))
    t = pd.concat(tabs, ignore_index=True)
    os.makedirs(OUT, exist_ok=True)
    t.to_csv(os.path.join(OUT, f"{a.out}.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 220)
    for lab in ["ALL"] + sorted(set(t.lab) - {"ALL"}):
        s = t[t.lab == lab].pivot_table(index="part", columns="model", values=["label", "pred", "bias", "mae"],
                                        aggfunc="first", sort=False)
        n = t[t.lab == lab].groupby("part", sort=False).frames.first()
        print(f"\n== {lab} (frames per part from the first run: {dict(n)})")
        print(s.round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
