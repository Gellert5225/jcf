#!/usr/bin/env python3
"""One-glance figure of the exact-SO relabel + retrain (not a claim that late stance is fixed everywhere): mean F_medial over stance for the current heading-free models
(..._sojrqc_hd_e100_s1-3, "hd") and the exact-label models (..._exqc_hd_e100_s1-3, "ex"), seed-averaged, in three
settings:
  (a) held-out test split, walking, frames the exact-label QC mask keeps, reference = exact SO + JR labels
      (results/fmedial_eval/exact_test_{hd,ex}/frames.csv.gz; complete right-stance runs only, pct not NaN)
  (b) Grand Challenge implants JW + SC (DM left out: its implant timing is suspect at lag 0), instrumented-limb stance,
      reference = measured medial force; OpenSim SO+JR (old) and exact SO+JR medial force drawn too
      (results/thesis/gc/<gc-run>/frames.csv.gz)
  (c) William's three optimizer exports pooled, right-knee contact periods, reference = exact SO + JR on the frames
      passing the SO rules (results/thesis/exports/ood/{hd,ex}/frames.csv.gz from ood_seed_spread.py)
Bins of 10 % stance; the late window 55-95 % is shaded. MAE of each model over 55-95 % and over its two parts (55-70 %,
70-95 %) is printed in the legend. Writes results/thesis/exact_retrain/fig_exact_retrain_by_phase.png.
Usage (repo root): python -I analysis/thesis/fig_exact_retrain_by_phase.py [--gc-run gc_exact]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D_M = 0.045
AQUA, ORANGE, BLUE, INK, SECOND, BAND, GRID = "#1baf7a", "#eb6834", "#2a78d6", "#0b0b0b", "#52514e", "#ecebe6", "#e4e3df"
LATE = (55.0, 95.0)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": SECOND, "xtick.color": SECOND,
                     "ytick.color": SECOND, "savefig.dpi": 200, "savefig.bbox": "tight"})


def binned(pct, *cols, width=10.0):
    b = np.minimum(np.floor(pct / width), 100.0 / width - 1)
    df = pd.DataFrame({"b": b, **{f"c{i}": c for i, c in enumerate(cols)}}).dropna(subset=["b"])
    g = df.groupby("b").mean()
    return (g.index.to_numpy() + 0.5) * width, [g[f"c{i}"].to_numpy() for i in range(len(cols))]


def late_mae(pct, pred, ref, lo=LATE[0], hi=LATE[1], right_open=False):
    m = (pct >= lo) & ((pct < hi) if right_open else (pct <= hi)) & np.isfinite(pred) & np.isfinite(ref)
    return float(np.abs(pred[m] - ref[m]).mean()), int(m.sum())


def late_text(pct, pred, ref):
    a, _ = late_mae(pct, pred, ref)
    b, _ = late_mae(pct, pred, ref, 55.0, 70.0, right_open=True)
    c, _ = late_mae(pct, pred, ref, 70.0, 95.0)
    return f"late MAE {a:.2f}; 55-70 %: {b:.2f}, 70-95 %: {c:.2f}"


def test_split():
    a = pd.read_csv(os.path.join(REPO, "results", "fmedial_eval", "exact_test_hd", "frames.csv.gz"))
    b = pd.read_csv(os.path.join(REPO, "results", "fmedial_eval", "exact_test_ex", "frames.csv.gz"))
    if len(a) != len(b) or not (np.allclose(a.t, b.t) and np.allclose(a.fmed_label, b.fmed_label)):
        raise SystemExit("exact_test_hd and exact_test_ex are not frame-matched")
    m = a.pct.notna().to_numpy()
    return dict(pct=a.pct.to_numpy(float)[m], ref=a.fmed_label.to_numpy(float)[m],
                hd=a.fmed_ensemble.to_numpy(float)[m], ex=b.fmed_ensemble.to_numpy(float)[m],
                n_trials=a[m].trial.nunique(), persons=sorted(a[m].person.unique()), persons_all=a[m].person.to_numpy())


def implants(run):
    fr = pd.read_csv(os.path.join(REPO, "results", "thesis", "gc", run, "frames.csv.gz"))
    fr = fr[fr.stance & fr.meas_med.notna() & fr.subject.isin(["JW", "SC"]) & fr.pct.notna()]

    def fm(fy, mx):
        return (0.5 * fr[fy].abs() + fr[mx] * fr.H / D_M).to_numpy(float)
    ens = {f: np.mean([fm(f"fy_{f}_s{s}", f"mx_{f}_s{s}") for s in (1, 2, 3)], axis=0) for f in ("hd", "ex")}
    return dict(pct=fr.pct.to_numpy(float), ref=fr.meas_med.to_numpy(float), hd=ens["hd"], ex=ens["ex"],
                old=fm("fy_osim_sojr", "mx_osim_sojr"), exact=fm("fy_osim_exact", "mx_osim_exact"),
                n_frames=len(fr))


def exports():
    f = pd.read_csv(os.path.join(REPO, "results", "thesis", "exports", "ood", "hd", "frames.csv.gz"))
    g = pd.read_csv(os.path.join(REPO, "results", "thesis", "exports", "ood", "ex", "frames.csv.gz"))
    f, g = f[~f.source.str.startswith("GC")], g[~g.source.str.startswith("GC")]
    if len(f) != len(g) or not (f.time.to_numpy() == g.time.to_numpy()).all():
        raise SystemExit("export frames of the two families do not match")
    m = (f.pct.notna() & f.valid.astype(bool)).to_numpy()
    return dict(pct=f.pct.to_numpy(float)[m], ref=f.ref.to_numpy(float)[m], hd=f.ens.to_numpy(float)[m],
                ex=g.ens.to_numpy(float)[m])


def panel(ax, d, title, ref_label, extra=(), xlabel="% of stance"):
    ax.axvspan(*LATE, color=BAND, zorder=0, lw=0)
    x, (ref, hd, ex) = binned(d["pct"], d["ref"], d["hd"], d["ex"])
    for key, lab, col, ls in extra:
        xe, (ye,) = binned(d["pct"], d[key])
        ax.plot(xe, ye, color=col, ls=ls, lw=1.6, label=lab, zorder=2)
    ax.plot(x, ref, color=INK if ref_label.startswith("measured") else AQUA, lw=2.4, label=ref_label, zorder=3)
    mh, n = late_mae(d["pct"], d["hd"], d["ref"])
    me, _ = late_mae(d["pct"], d["ex"], d["ref"])
    ax.plot(x, hd, color=ORANGE, lw=2.0, ls=(0, (4, 2)), marker="o", ms=3.5,
            label="current heading-free (" + late_text(d["pct"], d["hd"], d["ref"]) + ")", zorder=4)
    ax.plot(x, ex, color=BLUE, lw=2.0, marker="s", ms=3.5, label="exact-label (" + late_text(d["pct"], d["ex"], d["ref"]) + ")", zorder=5)
    ax.set_title(title, loc="left", fontsize=10, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(0.0, -0.16), ncol=1)
    ax.text(75, ax.get_ylim()[0] + 0.03 * np.diff(ax.get_ylim())[0], "late stance", ha="center", va="bottom",
            fontsize=8, color=SECOND)
    return mh, me, n


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--gc-run", default="gc_exact")
    a = ap.parse_args()
    t, g, e = test_split(), implants(a.gc_run), exports()
    fig, axs = plt.subplots(1, 3, figsize=(15, 5.4), sharey=False)
    r = [panel(axs[0], t, f"(a) Held-out walking, test split ({t['n_trials']} trials)",
               "OpenSim exact SO + JR (label)"),
         panel(axs[1], g, f"(b) Implants in vivo, JW + SC ({g['n_frames']} frames)",
               "measured medial force (implant)",
               extra=(("old", "OpenSim SO+JR, old labels", AQUA, ":"), ("exact", "OpenSim exact SO + JR", AQUA, "-"))),
         panel(axs[2], e, "(c) William's 3 optimizer exports (locked knee)", "OpenSim exact SO + JR (valid frames)",
               xlabel="% of right-knee contact period")]
    for ax in axs:
        ax.set_ylim(bottom=0)
    axs[0].set_ylabel("mean F_medial (BW)")
    fig.suptitle("Current heading-free models vs models retrained on exact static-optimization labels: mean F_medial "
                 "over stance (mean of 3 seeds each; MAE in BW)", x=0.01, ha="left", fontsize=11, fontweight="bold",
                 color=INK)
    out = os.path.join(REPO, "results", "thesis", "exact_retrain", "fig_exact_retrain_by_phase.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.subplots_adjust(wspace=0.22)
    fig.savefig(out)
    for name, (mh, me, n) in zip(("test split", "implants JW+SC", "exports"), r):
        print(f"{name}: late MAE current {mh:.3f}, exact-label {me:.3f} ({n} frames)")
    print("test-split phase frames by person:", pd.Series(t["persons_all"]).value_counts().to_dict())
    print("wrote", out)


if __name__ == "__main__":
    sys.exit(main())
