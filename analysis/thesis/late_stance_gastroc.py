#!/usr/bin/env python3
"""Why is late stance over-read? Muscle forces behind SO+JR's late-stance knee load on the Grand Challenge implants.

For every instrumented-limb stance frame of results/thesis/gc/paper_gc_hd/frames.csv.gz (JW, DM right knee; SC left)
this joins
  - the implant's measured total and medial force (BW),
  - our SO+JR label (|F_y| of jcf_output_sojr, i.e. JR applying the SO muscle forces), and our SO muscle forces of
    the instrumented leg (jcf_output/BatchJCF_StaticOptimization_force.sto: gastrocnemius = gasmed + gaslat, soleus,
    vasti, hamstrings), in BW,
  - the heading-free 3-seed surrogate ensemble (|mean F_y|),
  - for SC, Kaneda et al.'s released SO (StatOp_Val_Data .../instKnee/results_forces.sto, same Rajagopal muscle names)
    and their JR compartment forces, on the frames inside their windows (GC row = 1 + round(120 tau)).
It reports per subject and stance half (early 5-45 %, late 55-95 % of stance): means of measured / SO+JR / surrogate
total force, SO+JR excess over the implant, gastrocnemius and soleus force, the correlation of the late-stance excess
with the gastrocnemius force, and the gastrocnemius share of the plantarflexor force; for SC, the same for Kaneda's SO.
Writes results/thesis/gc/late_stance/{frames.csv.gz,summary.csv,kaneda_sc.csv}.
Options (Dec 2026, exact-SO relabel): --run <grand_challenge.py --name>, --surr <label prefix of the 3-seed ensemble,
fy_<surr>_s1..s3>, --label osim_exact (labels from jcf_output_exact_sojr/, muscle forces from jcf_output_exact/; the GC run
needs --with-exact). Non-default options write to results/thesis/gc/late_stance/<run>_<surr>_<label>/.
Usage (repo root): python -I analysis/thesis/late_stance_gastroc.py
                   python -I analysis/thesis/late_stance_gastroc.py --run gc_exact --surr ex --label osim_exact
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GC_OUT = os.path.join(REPO, "results", "thesis", "gc")
# label source -> SO folder whose muscle forces it applied, SO force file names tried in that folder
SO_OF = {"osim_sojr": ("jcf_output", ("BatchJCF_StaticOptimization_force.sto",)),
         "osim_exact": ("jcf_output_exact", ("FullDuration_StaticOptimization_force.sto",
                                             "BatchJCF_StaticOptimization_force.sto"))}
STATOP = os.path.join(REPO, "jcf", "external", "grand_challenge", "StatOp_Val_Data", "3GC", "SO_JRA")
G = 9.81
STATOP_COLS = ("med_cond_joint_l_on_med_cond_l_in_med_cond_l_fy", "lat_cond_joint_l_on_lat_cond_l_in_lat_cond_l_fy")  # as grand_challenge.py
GROUPS = {"gastroc": ("gasmed", "gaslat"), "soleus": ("soleus",), "vasti": ("vasmed", "vaslat", "vasint"),
          "hamstrings": ("bflh", "semimem", "semiten"), "recfem": ("recfem",)}


def read_sto(path):
    with open(path) as f:
        for i, line in enumerate(f):
            if line.strip().lower() == "endheader":
                break
    return pd.read_csv(path, sep=r"\s+", skiprows=i + 1)


def folder_path(folder):
    hits = glob.glob(os.path.join(REPO, "jcf", "full_duration", "*", "walking", folder))
    return hits[0] if hits else None


def muscle_groups(sto, side, t_query, mass):
    """Muscle-group forces (BW) of one leg at the query times (nearest-time interpolation of the SO output)."""
    t = sto["time"].to_numpy(float)
    out = {}
    for g, names in GROUPS.items():
        cols = [f"{n}_{side}" for n in names if f"{n}_{side}" in sto]
        f = sto[cols].to_numpy(float).sum(axis=1) / (mass * G)
        out[g] = np.interp(t_query, t, f, left=np.nan, right=np.nan)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", default="paper_gc_hd", help="grand_challenge.py run name (results/thesis/gc/<run>/)")
    ap.add_argument("--surr", default="hd", help="ensemble label prefix: columns fy_<surr>_s1..s3, mx_<surr>_s1..s3")
    ap.add_argument("--label", default="osim_sojr", choices=sorted(SO_OF), help="OpenSim label source")
    ap.add_argument("--common", action="store_true",
                    help="keep only segments passing the label filter of every OpenSim source in the run (osim_sojr and "
                         "osim_exact), so the two label sources and the surrogates compare on one frame set")
    a = ap.parse_args()
    default = (a.run, a.surr, a.label, a.common) == ("paper_gc_hd", "hd", "osim_sojr", False)
    OUT = os.path.join(GC_OUT, "late_stance") if default else \
        os.path.join(GC_OUT, "late_stance", f"{a.run}_{a.surr}_{a.label}{'_common' if a.common else ''}")
    fr = pd.read_csv(os.path.join(GC_OUT, a.run, "frames.csv.gz"))
    lab, sv = a.label, [f"{a.surr}_s{i}" for i in (1, 2, 3)]
    keep = fr.stance & fr[f"{lab}_ok"].astype(bool)
    if a.common:
        for src in SO_OF:
            if f"{src}_ok" in fr:
                keep &= fr[f"{src}_ok"].astype(bool)
    fr = fr[keep].copy()
    fr["side"] = np.where(fr.subject == "SC", "l", "r")
    fr["sojr"] = fr[f"fy_{lab}"].abs()
    fr["surr"] = fr[[f"fy_{m}" for m in sv]].mean(axis=1).abs()
    # medial force, physical sign (mx columns are medial-positive): F_med = 0.5 |F_y| + M_x H / 0.045
    fr["sojr_med"] = 0.5 * fr.sojr + fr[f"mx_{lab}"] * fr.H / 0.045
    fr["surr_med"] = 0.5 * fr.surr + fr[[f"mx_{m}" for m in sv]].mean(axis=1) * fr.H / 0.045
    for g in GROUPS:
        fr[g] = np.nan
    for folder, idx in fr.groupby("folder").groups.items():
        d = folder_path(folder)
        sub, names = SO_OF[lab]
        p = next((os.path.join(d, sub, n) for n in names if os.path.exists(os.path.join(d, sub, n))), None) if d else None
        if not p:
            continue
        sub = fr.loc[idx]
        mg = muscle_groups(read_sto(p), sub.side.iloc[0], sub.t_seg.to_numpy(float), sub.mass.iloc[0])
        for g, v in mg.items():
            fr.loc[idx, g] = v
    fr["half"] = np.select([(fr.pct >= 5) & (fr.pct <= 45), (fr.pct >= 55) & (fr.pct <= 95)], ["early", "late"], "")
    fr["excess"] = fr.sojr - fr.meas_tot
    # medial excess = 0.5 x axial excess + the rest (moment term minus the implant's medial-lateral imbalance)
    fr["med_excess"] = fr.sojr_med - fr.meas_med
    fr["med_axial_part"] = 0.5 * fr.excess
    fr["surr_med_err"] = fr.surr_med - fr.meas_med
    fr["gas_share"] = fr.gastroc / (fr.gastroc + fr.soleus)
    os.makedirs(OUT, exist_ok=True)
    keep = ["subject", "folder", "gc_key", "row", "stance_id", "pct", "half", "mass", "meas_tot", "meas_med", "sojr",
            "surr", "sojr_med", "surr_med", "excess", "med_excess", "med_axial_part", "surr_med_err", *GROUPS,
            "gas_share"]
    fr[keep].to_csv(os.path.join(OUT, "frames.csv.gz"), index=False, float_format="%.5g")

    rows = []
    for (s, h), g in fr[fr.half != ""].groupby(["subject", "half"]):
        g = g.dropna(subset=["gastroc"])
        rows.append(dict(subject=s, half=h, frames=len(g), measured=g.meas_tot.mean(), sojr=g.sojr.mean(),
                         surrogate=g.surr.mean(), sojr_excess=g.excess.mean(), surr_excess=(g.surr - g.meas_tot).mean(),
                         gastroc=g.gastroc.mean(), soleus=g.soleus.mean(), vasti=g.vasti.mean(),
                         hamstrings=g.hamstrings.mean(), gas_share=g.gastroc.sum() / (g.gastroc + g.soleus).sum(),
                         r_excess_gastroc=np.corrcoef(g.excess, g.gastroc)[0, 1],
                         r_surrerr_gastroc=np.corrcoef(g.surr - g.meas_tot, g.gastroc)[0, 1],
                         meas_med=g.meas_med.mean(), sojr_med_excess=g.med_excess.mean(),
                         of_which_axial=g.med_axial_part.mean(), surr_med_err=g.surr_med_err.mean()))
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(OUT, "summary.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    print("Instrumented-limb stance frames, means in BW (excess = minus measured total force):")
    print(summ.round(3).to_string(index=False))

    # Kaneda et al.'s SO on SC, on the frames inside their windows
    sc = fr[fr.subject == "SC"]
    mass = sc.mass.iloc[0]
    krows = []
    for d in sorted(glob.glob(os.path.join(STATOP, "SC_*_stance*"))):
        pf = os.path.join(d, "instKnee", "results_forces.sto")
        pj = os.path.join(d, "instKnee", "results_JointReaction_JointRxn_ReactionLoads.sto")
        if not (os.path.exists(pf) and os.path.exists(pj)):
            continue
        tag = os.path.basename(d)
        key = re.sub(r"[^a-z0-9]", "", tag.rsplit("_stance", 1)[0].lower())
        k, j = read_sto(pf), read_sto(pj)
        tk = k["time"].to_numpy(float)
        mine = sc[(sc.gc_key == key) & ((sc.row - 1) / 120.0 >= tk[0]) & ((sc.row - 1) / 120.0 <= tk[-1])]
        if mine.empty:
            continue
        tq = (mine.row.to_numpy(float) - 1) / 120.0
        kg = muscle_groups(k, "l", tq, mass)
        jt = j["time"].to_numpy(float)
        med = np.interp(tq, jt, np.abs(j[STATOP_COLS[0]].to_numpy(float))) / (mass * G)
        lat = np.interp(tq, jt, np.abs(j[STATOP_COLS[1]].to_numpy(float))) / (mass * G)
        for i, (_, r) in enumerate(mine.iterrows()):
            krows.append(dict(window=tag, gc_key=key, row=r.row, pct=r.pct, half=r.half, meas_tot=r.meas_tot,
                              meas_med=r.meas_med, sojr=r.sojr, sojr_med=r.sojr_med, gastroc_ours=r.gastroc,
                              soleus_ours=r.soleus, vasti_ours=r.vasti, total_kaneda=med[i] + lat[i],
                              med_kaneda=med[i], **{f"{g}_kaneda": kg[g][i] for g in GROUPS}))
    kd = pd.DataFrame(krows)
    if kd.empty:
        print("\nno SC frames matched Kaneda's windows (check the gc_key mapping)")
        return
    kd.to_csv(os.path.join(OUT, "kaneda_sc.csv"), index=False, float_format="%.5g")
    print(f"\nSC, frames inside Kaneda et al.'s windows ({len(kd)} frames, {kd.window.nunique()} windows), means in BW:")
    print(kd[kd.half != ""].groupby("half")[["meas_tot", "sojr", "total_kaneda", "meas_med", "sojr_med", "med_kaneda",
                                              "gastroc_ours", "gastroc_kaneda", "soleus_ours", "soleus_kaneda",
                                              "vasti_ours", "vasti_kaneda"]].mean().round(3).to_string())


if __name__ == "__main__":
    sys.exit(main())
