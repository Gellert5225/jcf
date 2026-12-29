#!/usr/bin/env python3
"""Exact static optimization relabel of the walking trials: analysis/thesis/so_exact.py on every folder, in parallel.

Why (Dec 2026): the SO+JR label QC (*_sojrqc sets) drops most late-stance training frames, because OpenSim's SO
(Ipopt) stops short of its optimum there and the result shows a saturated gastrocnemius and ankle co-activation
(analysis/thesis/qc_stance_phase.py: 18-32 % of stance time kept at 50-90 % of stance vs 50-79 % at 10-40 %). The exact
optimum of the same problem (min sum a^2 + sum u^2, OpenSim's inverse dynamics as targets) removes most of those flags.

Per folder (so_exact.build): <trial>/jcf_output_exact/ (SO force and activation files at the exact optimum, problem.json,
per_frame.csv.gz) and <trial>/jcf_output_exact_sojr/ (OpenSim JointReaction with those forces,
BatchJCF_JointReaction_ReactionLoads.sto, and the label-QC frame mask label_mask.npz, the same rules as
so_label_qc.py masks). Train on them with the *_exqc_hd input set of train_mlp.py.
A folder whose outputs are complete is skipped (--redo recomputes), so an interrupted run resumes where it stopped.
Folders that fail are listed in the summary and can be retried with a second run.

Outputs (results/thesis/labels_qc/exact_relabel/, rewritten at the end of every run for every folder in scope):
    folders.csv   one row per folder: status, frames, unsolved frames, share of frames where OpenSim's SO was not at
                  its optimum (cost > 1.1x), right-knee stance frames kept by the old (jcf_output_sojr) and new mask
    by_lab.csv    the same per split and lab (kept stance shares weighted by time)
    README.md

Usage (repo root, jcf env; one OpenSim process per worker):
    conda run --no-capture-output -n jcf python -I analysis/thesis/so_exact_batch.py --workers 20             # training + testing walking
    conda run --no-capture-output -n jcf python -I analysis/thesis/so_exact_batch.py --limit 40 --workers 20  # trial run on 40 folders
    conda run --no-capture-output -n jcf python -I analysis/thesis/so_exact_batch.py --summary-only           # tables from what exists
"""
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")   # one thread per worker
import argparse
import contextlib
import datetime
import glob
import io
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import warnings

import numpy as np
import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from analysis.thesis import so_label_qc as q  # noqa: E402
from analysis.thesis.gc_knee_jr import JR_FILE  # noqa: E402
from analysis.thesis.so_exact import VERSION  # noqa: E402   (no OpenSim import at module level)

OUT_SUBDIR = "jcf_output_exact"
TASKS_PER_WORKER = 4      # each so_exact.build leaves ~20-28 MB behind (OpenSim Model / AnalyzeTool); recycling workers
                          # every 4 folders keeps 20 workers near 7 GB (50 would reach the machine's 31 GB, Dec 2026 review)
NO_RESULT_S = 3600        # no folder takes an hour; a worker killed by a signal (segfault, OOM) loses its task and the
                          # pool would otherwise wait forever
OLD_SOJR = "jcf_output_sojr"
SUMMARY = os.path.join(REPO, "results", "thesis", "labels_qc", "exact_relabel")
DEFAULT_SCOPE = (("training", "walking"), ("testing", "walking"))


def scope_dirs(scope, labs=None, exclude=None):
    """Labelled trial folders (jcf_output/ with an SO force file) under jcf/full_duration/<split>/<activity>/."""
    out = []
    for split, activity in scope:
        for d in sorted(glob.glob(os.path.join(REPO, "jcf", "full_duration", split, activity, "*"))):
            lab = q.lab_of(d)
            if (labs and lab not in labs) or (exclude and lab in exclude):
                continue
            if os.path.exists(os.path.join(d, "jcf_output", q.SO_FORCES)) and \
                    os.path.exists(os.path.join(d, "jcf_output", "_analyze_setup.xml")):
                out.append(d)
    return out


def done(d, out=OUT_SUBDIR):
    """Outputs complete and written by the current so_exact.VERSION (older outputs are redone). label_mask.npz is
    written last (temporary file + rename), so a folder interrupted mid-build is redone."""
    pj = os.path.join(d, out, "problem.json")
    if not all(os.path.exists(os.path.join(d, *p)) for p in
               ((out, "problem.json"), (out + "_sojr", JR_FILE), (out + "_sojr", q.MASK_FILE))):
        return False
    try:
        return json.load(open(pj)).get("version") == VERSION
    except (OSError, ValueError):
        return False


def relabel(job):
    """Worker: so_exact.build on one folder. Returns (folder, status, seconds, message)."""
    d, out, redo = job
    if done(d, out) and not redo:
        return d, "exists", 0.0, ""
    t0 = time.time()
    try:
        from analysis.thesis import so_exact
        so_exact.LOG_LEVEL = "critical"
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            so_exact.build(d, "jcf_output", out)
        return d, "ok", time.time() - t0, ""
    except Exception as e:   # noqa: BLE001 - one bad folder must not stop the batch; recorded in the summary
        return d, "failed", time.time() - t0, f"{type(e).__name__}: {e} | {traceback.format_exc(limit=2)[-300:]}"


def stance_kept(path):
    """(right stance frames, kept right stance frames) of a label_mask.npz, time-weighted (s); NaNs if missing."""
    if not os.path.exists(path):
        return np.nan, np.nan
    with np.load(path) as m:
        t = m["time"]
        dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.0
        st, keep = m["stance_r"].astype(bool), m["keep_r"].astype(bool)
        return float(st.sum() * dt), float((st & keep).sum() * dt)


def folder_row(d, out=OUT_SUBDIR, status=None, seconds=np.nan, message=""):
    split = os.path.basename(os.path.dirname(os.path.dirname(d)))
    row = dict(folder=os.path.basename(d), split=split, activity=os.path.basename(os.path.dirname(d)), lab=q.lab_of(d),
               status=status or ("exists" if done(d, out) else "missing"), seconds=seconds, message=message)
    pj = os.path.join(d, out, "problem.json")
    if os.path.exists(pj):
        p = json.load(open(pj))
        row.update(frames=p.get("frames"), unsolved=p.get("unsolved_frames"),
                   not_converged=p.get("not_converged_frames"), so_nonoptimal_pct=p.get("source_nonoptimal_pct"))
    m_old = q.results_file(d, OLD_SOJR, q.MASK_FILE) or os.path.join(d, OLD_SOJR, q.MASK_FILE)
    row["stance_s"], row["kept_old_s"] = stance_kept(m_old)
    _, row["kept_new_s"] = stance_kept(os.path.join(d, out + "_sojr", q.MASK_FILE))
    return row


def summarize(dirs, results, out=OUT_SUBDIR):
    os.makedirs(SUMMARY, exist_ok=True)
    rows = [folder_row(d, out, *results.get(d, (None, np.nan, ""))) for d in dirs]
    df = pd.DataFrame(rows).reindex(columns=["folder", "split", "activity", "lab", "status", "seconds", "message",
                                             "frames", "unsolved", "not_converged", "so_nonoptimal_pct", "stance_s",
                                             "kept_old_s", "kept_new_s"])
    df.to_csv(os.path.join(SUMMARY, "folders.csv"), index=False, float_format="%.4f")
    grp = []
    for (split, lab), g in df.groupby(["split", "lab"]):
        have = g.dropna(subset=["kept_new_s"])
        grp.append(dict(split=split, lab=lab, folders=len(g), relabelled=int(g.status.isin(["ok", "exists"]).sum()),
                        failed=int((g.status == "failed").sum()), frames=int(g.frames.fillna(0).sum()),
                        unsolved_frames=int(g.unsolved.fillna(0).sum()),
                        so_nonoptimal_pct=float(np.average(g.so_nonoptimal_pct.fillna(0), weights=g.frames.fillna(0)))
                        if g.frames.fillna(0).sum() else np.nan,
                        kept_stance_old=have.kept_old_s.sum() / have.stance_s.sum() if have.stance_s.sum() > 0
                        else np.nan,
                        kept_stance_new=have.kept_new_s.sum() / have.stance_s.sum() if have.stance_s.sum() > 0
                        else np.nan))
    bl = pd.DataFrame(grp)
    bl.to_csv(os.path.join(SUMMARY, "by_lab.csv"), index=False, float_format="%.4f")
    with open(os.path.join(SUMMARY, "README.md"), "w") as f:
        f.write("# Exact static optimization relabel (analysis/thesis/so_exact_batch.py)\n\n"
                f"- written {datetime.datetime.now().isoformat(timespec='seconds')}; {len(df)} folders in scope, "
                f"{int(df.status.isin(['ok', 'exists']).sum())} relabelled, {int((df.status == 'failed').sum())} failed, "
                f"{int((df.status == 'missing').sum())} not done\n"
                f"- per folder: <trial>/{out}/ (exact SO), <trial>/{out}_sojr/ (JointReaction + label_mask.npz)\n"
                "- so_nonoptimal_pct: % of frames where OpenSim's stored SO cost was > 1.1x the exact optimum\n"
                "- kept_stance_old / _new: share of right-knee stance time the training mask keeps with the OpenSim "
                f"SO labels ({OLD_SOJR}/) and with the exact SO labels; folders with both masks\n\n")
        # plain Markdown (pandas' to_markdown needs tabulate, which the jcf env lacks)
        cells = lambda r: [f"{v:.3f}" if isinstance(v, float) else str(v) for v in r]   # noqa: E731
        f.write("| " + " | ".join(bl.columns) + " |\n|" + "---|" * len(bl.columns) + "\n")
        for r in bl.itertuples(index=False):
            f.write("| " + " | ".join(cells(r)) + " |\n")
    return df, bl


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--split", nargs="+", default=None, choices=["training", "testing"])
    ap.add_argument("--activity", nargs="+", default=None, choices=["walking", "static"],
                    help="default walking (the surrogates train on walking only)")
    ap.add_argument("--labs", nargs="+", default=None, help="only these labs")
    ap.add_argument("--exclude", nargs="+", default=None, help="skip these labs")
    ap.add_argument("--limit", type=int, default=None, help="first N folders (a trial run; evenly spread over labs)")
    ap.add_argument("--redo", action="store_true", help="recompute folders whose outputs exist")
    ap.add_argument("--summary-only", action="store_true", help="write the summary tables from what exists, then exit")
    a = ap.parse_args()
    scope = [(s, act) for s in (a.split or ["training", "testing"]) for act in (a.activity or ["walking"])]
    dirs = scope_dirs(scope, a.labs, a.exclude)
    if a.limit:   # the same number per lab (fewer if a lab has fewer), evenly spaced through each lab's folders
        by_lab = {}
        for d in dirs:
            by_lab.setdefault(q.lab_of(d), []).append(d)
        per = -(-a.limit // max(len(by_lab), 1))
        dirs = sorted(d for lst in by_lab.values()
                      for d in (lst[i] for i in sorted(set(np.linspace(0, len(lst) - 1, min(per, len(lst))).astype(int)))))
    if a.summary_only:
        df, bl = summarize(dirs, {})
        print(bl.to_string(index=False))
        return 0
    jobs = sorted(dirs, key=lambda d: -os.path.getsize(os.path.join(d, "jcf_output", q.SO_FORCES)))  # big first
    todo = sum(not done(d) for d in jobs) if not a.redo else len(jobs)
    print(f"{len(jobs)} folders in scope ({', '.join(f'{s}/{act}' for s, act in scope)}), {todo} to relabel, "
          f"{a.workers} workers")
    results, t0, n_ok, n_fail, n_done = {}, time.time(), 0, 0, 0
    with mp.get_context("spawn").Pool(a.workers, maxtasksperchild=TASKS_PER_WORKER) as pool:
        it = pool.imap_unordered(relabel, [(d, OUT_SUBDIR, a.redo) for d in jobs])
        while True:
            try:
                d, status, sec, msg = it.next(timeout=NO_RESULT_S)
            except StopIteration:
                break
            except mp.TimeoutError:
                lost = [x for x in jobs if x not in results]
                n_fail += len(lost)
                for x in lost:
                    results[x] = ("failed", np.nan, f"no result within {NO_RESULT_S} s (worker killed?)")
                print(f"no result for {NO_RESULT_S / 60:.0f} min: {len(lost)} folders without a result (worker killed?); "
                      f"rerun the same command to resume: {', '.join(os.path.basename(x) for x in lost[:20])}",
                      flush=True)
                break
            results[d] = (status, sec, msg)
            if status == "exists":
                continue
            n_done += 1
            n_ok += status == "ok"
            n_fail += status == "failed"
            if status == "failed":
                print(f"FAILED {os.path.basename(d)}: {msg[:200]}", flush=True)
            if n_done % 100 == 0 or n_done == todo:
                el = time.time() - t0
                print(f"{n_done}/{todo} folders ({n_fail} failed), {el / 60:.1f} min elapsed, "
                      f"about {el / n_done * (todo - n_done) / 60:.0f} min left", flush=True)
    df, bl = summarize(scope_dirs(scope, a.labs, a.exclude) if not a.limit else dirs, results)
    print(bl.to_string(index=False))
    print(f"done: {n_ok} relabelled, {n_fail} failed, {(time.time() - t0) / 60:.1f} min -> {SUMMARY}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
