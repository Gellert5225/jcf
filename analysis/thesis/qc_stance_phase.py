#!/usr/bin/env python3
"""Does the SO+JR label QC remove late stance? Kept share and label load of the training frames by stance phase.

William's hypothesis (Dec 2026): the surrogate is poor in late stance because the frames the label QC dropped (SO
failures) are concentrated there. For every training walking folder with a label mask (<trial>/jcf_output_sojr/
label_mask.npz, analysis/thesis/so_label_qc.py masks), this takes the right foot's complete stance runs (not touching
the file ends, 0.3-1.6 s long), bins each frame by percent of stance (10 bins), and reports per lab and pooled
(time-weighted):
  - stance time, the share the training mask keeps (keep_r), and the share each SO rule flags;
  - the mean SO+JR label |F_y| (BW) and SO gastrocnemius force (gasmed + gaslat, BW) of kept and of dropped frames,
    on the folders whose COP is not fixed (the fixed-COP rule drops whole trials, whatever the phase).
Writes results/thesis/labels_qc/stance_phase/{by_phase.csv,README.md}; with --exact, the same from the exact-SO
relabel (jcf_output_exact_sojr/ labels and mask, jcf_output_exact/ muscle forces; analysis/thesis/so_exact_batch.py)
into results/thesis/labels_qc/stance_phase/exact/.
Usage (repo root): python -I analysis/thesis/qc_stance_phase.py [--workers 16] [--exact]
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from analysis.thesis.gc_knee_jr import JR_FILE, OUT_SUBDIR, SO_FORCES, knee_prefix, read_sto  # noqa: E402
from analysis.thesis.so_label_qc import MASK_FILE, MASK_SO_RULES, lab_of  # noqa: E402

ROOT = os.path.join(REPO, "jcf", "full_duration", "training", "walking")
OUT = os.path.join(REPO, "results", "thesis", "labels_qc", "stance_phase")
G = 9.81
NBIN = 10
STANCE_S = (0.3, 1.6)


def runs(mask):
    e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return list(zip(e[::2], e[1::2]))


def folder_stats(d, exact=False):
    """Per-bin sums for one folder (dict of arrays), or None without a mask or complete stance runs."""
    lab_dir, so_dir = ("jcf_output_exact_sojr", "jcf_output_exact") if exact else (OUT_SUBDIR, "jcf_output")
    mp = os.path.join(d, lab_dir, MASK_FILE)
    if not os.path.exists(mp):
        return None
    m = np.load(mp)
    t = m["time"]
    if len(t) < 3:
        return None
    dt = float(np.median(np.diff(t)))
    st = m["stance_r"].astype(bool)
    pct = np.full(len(t), np.nan)
    for a, b in runs(st):
        if a == 0 or b == len(t) or not (STANCE_S[0] <= (b - a) * dt <= STANCE_S[1]):
            continue
        pct[a:b] = 100.0 * (np.arange(a, b) - a + 0.5) / (b - a)
    ok = np.isfinite(pct)
    if not ok.any():
        return None
    fixed = bool(m["fixed_cop_r"])
    keep = m["keep_r"].astype(bool)
    rule = {r: m[f"{r}_r"].astype(bool) for r in MASK_SO_RULES}
    meta = json.load(open(os.path.join(d, "metadata.json")))
    bw = float(meta["mass_kg"]) * G
    fy = gas = None
    if not fixed:
        jr = read_sto(os.path.join(d, lab_dir, JR_FILE))
        col = knee_prefix("r") + "fy"
        if col in jr:
            fy = np.interp(t, jr["time"].to_numpy(float), np.abs(jr[col].to_numpy(float))) / bw
        sp = next((os.path.join(d, so_dir, n) for n in (SO_FORCES, SO_FORCES.replace("BatchJCF_", "FullDuration_"))
                   if os.path.exists(os.path.join(d, so_dir, n))), "")
        if os.path.exists(sp):
            so = read_sto(sp)
            gc = [c for c in ("gasmed_r", "gaslat_r") if c in so]
            if gc:
                gas = np.interp(t, so["time"].to_numpy(float), so[gc].to_numpy(float).sum(1)) / bw
    b = np.minimum((pct[ok] // (100 / NBIN)).astype(int), NBIN - 1)
    out = dict(lab=lab_of(d), fixed=fixed, dt=dt)

    def bsum(x):
        return np.bincount(b, weights=x[ok].astype(float), minlength=NBIN) * dt

    out["stance_s"] = bsum(np.ones(len(t)))
    out["kept_s"] = bsum(keep)
    out["so_any_s"] = bsum(np.any([rule[r] for r in MASK_SO_RULES], axis=0))
    for r in MASK_SO_RULES:
        out[f"{r}_s"] = bsum(rule[r])
    if fy is not None and gas is not None:
        k, dr = keep, ~keep   # this branch runs only for folders without a fixed COP
        out["n_kept_s"], out["n_drop_s"] = bsum(k), bsum(dr)
        out["fy_kept"], out["fy_drop"] = bsum(np.where(k, fy, 0.0)), bsum(np.where(dr, fy, 0.0))
        out["gas_kept"], out["gas_drop"] = bsum(np.where(k, gas, 0.0)), bsum(np.where(dr, gas, 0.0))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--exact", action="store_true", help="the exact-SO labels (jcf_output_exact_sojr/)")
    a = ap.parse_args()
    out = os.path.join(OUT, "exact") if a.exact else OUT
    dirs = sorted(glob.glob(os.path.join(ROOT, "*")))
    with Pool(a.workers) as p:
        res = [r for r in p.starmap(folder_stats, [(d, a.exact) for d in dirs], chunksize=8) if r is not None]
    print(f"{len(res)} of {len(dirs)} training walking folders with a mask and complete right stance runs")
    keys = [k for k in res[0] if isinstance(res[0][k], np.ndarray)] + ["n_kept_s", "n_drop_s", "fy_kept", "fy_drop",
                                                                      "gas_kept", "gas_drop"]
    keys = list(dict.fromkeys(keys))
    rows = []
    for lab in sorted({r["lab"] for r in res}) + ["pool"]:
        sub = [r for r in res if lab == "pool" or r["lab"] == lab]
        tot = {k: sum((r[k] for r in sub if k in r), np.zeros(NBIN)) for k in keys}
        nfix = sum(r["fixed"] for r in sub)
        for i in range(NBIN):
            st = tot["stance_s"][i]
            row = dict(lab=lab, folders=len(sub), fixed_cop_folders=nfix, phase=f"{i * 10}-{i * 10 + 10}",
                       stance_s=st, kept_frac=tot["kept_s"][i] / st, so_any_frac=tot["so_any_s"][i] / st)
            for r in MASK_SO_RULES:
                row[f"{r}_frac"] = tot[f"{r}_s"][i] / st
            nk, nd = tot["n_kept_s"][i], tot["n_drop_s"][i]
            row.update(kept_frac_free_cop=nk / max(nk + nd, 1e-12),
                       fy_kept=tot["fy_kept"][i] / nk if nk else np.nan, fy_drop=tot["fy_drop"][i] / nd if nd else np.nan,
                       gas_kept=tot["gas_kept"][i] / nk if nk else np.nan,
                       gas_drop=tot["gas_drop"][i] / nd if nd else np.nan)
            rows.append(row)
    df = pd.DataFrame(rows)
    os.makedirs(out, exist_ok=True)
    df.to_csv(os.path.join(out, "by_phase.csv"), index=False, float_format="%.4f")
    pd.set_option("display.width", 250)
    cols = ["lab", "phase", "stance_s", "kept_frac", "kept_frac_free_cop", "sat_knee_frac", "sat_leg3_frac",
            "res_leg_frac", "pelvis_m_frac", "jump_frac", "coact_frac", "fy_kept", "fy_drop", "gas_kept", "gas_drop"]
    print(df[cols].round(3).to_string(index=False))
    with open(os.path.join(out, "README.md"), "w") as f:
        f.write(f"# {'Exact-SO' if a.exact else 'SO'}+JR label QC by stance phase (right knee, training walking)\n\n"
                f"- command: `python -I analysis/thesis/qc_stance_phase.py{' --exact' if a.exact else ''}`; "
                f"{len(res)} folders\n"
                "- by_phase.csv: per lab and pooled, 10 bins of percent stance (complete runs, 0.3-1.6 s). *_frac = "
                "share of stance time; kept_frac includes the fixed-COP trials (all dropped); kept_frac_free_cop, "
                "fy_* (SO+JR |F_y|, BW) and gas_* (SO gasmed + gaslat, BW) use the folders without a fixed COP; "
                "*_kept / *_drop = mean over frames the training mask keeps / drops.\n")


if __name__ == "__main__":
    sys.exit(main())
