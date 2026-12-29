#!/usr/bin/env python3
"""Can the disagreement of the three seeds flag out-of-distribution postures? Optimizer exports vs real gait.

For one model family (three seeds), per frame: the seed spread (standard deviation over s1-s3) of F_medial
(0.5 |F_y| + medial M_x H / 0.045, BW) and the ensemble error against a reference.
  - William's optimizer exports (results/thesis/exports/<tag>_new_<family>_s{1,2,3}.csv from
    analysis/thesis/fig_export_for_william.py; reference: OpenSim exact SO + JR, <folder>/labels.csv f_medial_bw, frames
    passing the six SO rules, so_valid). Right-knee contact periods = runs of phase right/dual that contain right single
    stance, normalised to 0-100 %.
  - Real gait: the Grand Challenge implant frames of a grand_challenge.py run (results/thesis/gc/<run>/frames.csv.gz,
    instrumented-limb stance; columns fy_<family>_s1..3, mx_..., medial-positive), reference: the implant's medial force.
Reports per source and stance half (early 5-45 %, late 55-95 %): median and 90th percentile seed spread, ensemble MAE,
the Spearman correlation of spread with |error|, and, with the real-gait 95th percentile of the spread as a flag
threshold, the share of export frames flagged and the ensemble MAE on flagged vs unflagged frames.
Writes results/thesis/exports/ood/<family>/{frames.csv.gz,summary.csv}.
Usage (repo root): python -I analysis/thesis/ood_seed_spread.py --family hd [--gc-run paper_gc_hd]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPORTS = os.path.join(REPO, "results", "thesis", "exports")
D_M = 0.045
# export tag (prefix of the prediction files), labelled folder (pipeline/label_trajectory_csv.py)
EXPORT_SETS = (("sep_23_export", "william_2026-09-23_v2"), ("nov_14_export", "william_2026-11-14"),
               ("nov_15_export", "william_2026-11-15"))
HALVES = (("early", 5.0, 45.0), ("late", 55.0, 95.0))


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def half_of(pct):
    out = np.full(len(pct), "", dtype=object)
    for name, lo, hi in HALVES:
        out[(pct >= lo) & (pct <= hi)] = name
    return out


def export_frames(family):
    rows = []
    for tag, folder in EXPORT_SETS:
        files = [os.path.join(EXPORTS, f"{tag}_new_{family}_s{s}.csv") for s in (1, 2, 3)]
        if not all(os.path.exists(f) for f in files):
            print(f"skip {tag}: no {family} predictions (run analysis/thesis/fig_export_for_william.py)")
            continue
        lab = pd.read_csv(os.path.join(REPO, "jcf", "external", folder, "labels.csv"))
        lab["key"] = lab.time.round(4)
        for s, f in zip((1, 2, 3), files):
            p = pd.read_csv(f)
            lab = lab.merge(p.assign(key=p.time.round(4))[["key", "f_medial"]].rename(columns={"f_medial": f"s{s}"}),
                            on="key", how="left")
        ph = lab.phase.to_numpy()
        contact = np.isin(ph, ("right", "dual"))
        pct = np.full(len(lab), np.nan)
        for a, b in runs(contact):
            if (ph[a:b] == "right").any() and a > 0 and b < len(lab):   # complete right contact periods only
                pct[a:b] = 100.0 * (np.arange(a, b) - a + 0.5) / (b - a)
        seeds = lab[["s1", "s2", "s3"]].to_numpy(float)
        rows.append(pd.DataFrame(dict(source=tag, time=lab.time, pct=pct, half=half_of(pct), ref=lab.f_medial_bw,
                                      valid=lab.so_valid.astype(bool), ens=seeds.mean(1), spread=seeds.std(1, ddof=0))))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def gc_frames(family, run):
    path = os.path.join(REPO, "results", "thesis", "gc", run, "frames.csv.gz")
    fr = pd.read_csv(path)
    cols = [(f"fy_{family}_s{s}", f"mx_{family}_s{s}") for s in (1, 2, 3)]
    if not all(c in fr for pair in cols for c in pair):
        raise SystemExit(f"{path} has no {family}_s1..3 columns")
    fr = fr[fr.stance].copy()
    seeds = np.column_stack([0.5 * fr[fy].abs() + fr[mx] * fr.H / D_M for fy, mx in cols])
    pct = fr.pct.to_numpy(float)
    return pd.DataFrame(dict(source="GC implants (" + fr.subject + ")", time=fr.gc_time, pct=pct, half=half_of(pct),
                             ref=fr.meas_med.to_numpy(float), valid=np.isfinite(fr.meas_med.to_numpy(float)),
                             ens=seeds.mean(1), spread=seeds.std(1, ddof=0)))


def summarize(g, thr):
    g = g[g.valid & np.isfinite(g.ens) & np.isfinite(g.ref)]
    err = (g.ens - g.ref).abs()
    flag = g.spread > thr
    return dict(frames=len(g), spread_median=g.spread.median(), spread_p90=g.spread.quantile(0.9),
                mae=err.mean(), bias=(g.ens - g.ref).mean(),
                spearman_spread_abs_err=g.spread.corr(err, method="spearman") if len(g) > 5 else np.nan,
                flagged_pct=100.0 * flag.mean() if len(g) else np.nan,
                mae_flagged=err[flag].mean() if flag.any() else np.nan,
                mae_unflagged=err[~flag].mean() if (~flag).any() else np.nan)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", default="hd", help="prediction suffix / GC label prefix of the three seeds")
    ap.add_argument("--gc-run", default="paper_gc_hd", help="grand_challenge.py run with <family>_s1..3 columns")
    a = ap.parse_args()
    ex = export_frames(a.family)
    gc = gc_frames(a.family, a.gc_run)
    thr = float(gc.spread.quantile(0.95))
    rows = []
    for src_all, frames in (("exports (all)", ex), ("GC implants (all)", gc)):
        if frames.empty:
            continue
        for half in ("", "early", "late"):
            g = frames if not half else frames[frames.half == half]
            if half == "":
                g = g[np.isfinite(g.pct)]
            rows.append(dict(source=src_all, half=half or "contact", **summarize(g, thr)))
        for src, g0 in frames.groupby("source"):
            for half in ("", "early", "late"):
                g = g0[np.isfinite(g0.pct)] if not half else g0[g0.half == half]
                rows.append(dict(source=src, half=half or "contact", **summarize(g, thr)))
    summ = pd.DataFrame(rows)
    out = os.path.join(EXPORTS, "ood", a.family)
    os.makedirs(out, exist_ok=True)
    pd.concat([ex, gc], ignore_index=True).to_csv(os.path.join(out, "frames.csv.gz"), index=False, float_format="%.5g")
    summ.to_csv(os.path.join(out, "summary.csv"), index=False, float_format="%.4f")
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(f"# Seed spread as an OOD flag ({a.family} family)\n\n"
                f"- command: `python -I analysis/thesis/ood_seed_spread.py --family {a.family} --gc-run {a.gc_run}`\n"
                f"- flag threshold = 95th percentile of the seed spread on the GC implant stance frames: {thr:.4f} BW\n"
                "- exports: reference = OpenSim exact SO + JR on frames passing the SO rules; GC: the implant's medial "
                "force. spread = SD over the three seeds of F_medial (BW).\n")
    pd.set_option("display.width", 220)
    print(f"flag threshold (GC stance 95th percentile of seed SD): {thr:.4f} BW")
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
