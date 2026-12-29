# Exact-SO relabel and retrain: late-stance prediction (Dec 8 2026)

William (Slack, Dec 8): the surrogate's late-stance pain predictions are poor (early stance fine), probably because the
SO-failure frames were removed from training; the QP with the sum of squared activations is fine to use. This folder
records the relabel with that QP, the retrain and the evaluation. All F_medial numbers: 0.5 |F_y| + medial M_x H / 0.045
(medial M_x = -mx at walker_knee_r), BW. "hd" = current heading-free models (`..._fpopt_w20_t100_sojrqc_hd_e100_s{1,2,3}`,
sent to William as `knee_hd_s*.pt`); "ex" = exact-label models (`..._fpopt_w20_t100_exqc_hd_e100_s{1,2,3}`). Ensemble =
mean of the three seeds. Early = 5-45 % of stance, late = 55-95 %.

Every number below was recomputed from the raw files by an independent verification pass (six agents, 131 claims;
`verification/`, kept local, not in git); the corrections it found are applied here. The gait-modification and
three-run implant numbers in section 5 were added afterwards (Dec 29) from `results/thesis/gc/gc_exact/`.

## Bottom line

1. William's hypothesis holds, and goes further: OpenSim's SO stops short of its optimum, which saturates the
   gastrocnemius in late stance, so the label QC dropped most late-stance frames, and the late-stance labels that
   survived QC were themselves off (section 4).
2. On normal walking the retrain fixes late stance against the exact labels: MAE 0.38 -> 0.22 BW, better in 134 of
   140 held-out trials; it helps even on frames whose label did not change (more late-stance training coverage).
   Early stance got slightly but systematically worse (0.30 -> 0.33).
3. In vivo (implants) the exact labels are much closer to the measured force than the old ones. The ex models are
   closer to the implants at 55-70 % of stance but further at push-off (70-95 %), where SO+JR over-reads in vivo.
4. On William's locked-knee optimizer exports, the ex models are worse in late contact (MAE 0.67 -> 0.86) and better
   everywhere else. That late-contact miss is his second point: postures outside the training data. Whether the
   exact-SO reference is valid there is itself open (no passive knee-extension stop in the model).
5. Seed disagreement no longer flags those postures (the ex seeds agree even where they are wrong).

## 1. Relabel (analysis/thesis/so_exact_batch.py, so_exact.py VERSION 2)

- 9,018 walking folders (training + testing), 0 failed, 0 not done, 314.8 min on 20 workers
  (`results/thesis/labels_qc/exact_relabel/README.md`, `run.log`).
- Per frame: min sum a^2 + sum u^2 subject to OpenSim's own joint moments, capacities C = f/a from OpenSim's stored
  solution, exact moment arms. JointReaction rerun with the exact forces -> `<trial>/jcf_output_exact_sojr/` + QC mask.
- 144 frames did not solve (Moore: 125 training, 19 testing) and keep OpenSim's stored solution; per the verification
  pass all 144 fail QC (pelvis_m rule), so none enters training.
- OpenSim's stored SO cost was > 1.1x the exact optimum on 9.2-43.9 % of solved frames per lab and split (Fregly
  9.2 / 17.0 %, Moore training 43.9 %; `by_lab.csv`).

## 2. QC by stance phase, training walking (analysis/thesis/qc_stance_phase.py [--exact])

`results/thesis/labels_qc/stance_phase/by_phase.csv` vs `.../exact/by_phase.csv`, pooled over 2,880 training folders with
complete right-stance runs (1,144 of them have a fixed COP, 1,139 Carter, and are dropped whole by that rule).

| stance | kept, free-COP folders | kept, all folders | sat_knee, free-COP folders | kept-frame \|F_y\| (free-COP) |
|---|---|---|---|---|
| 50-60 % | 0.31 -> 0.85 | 0.15 -> 0.42 | 0.34 -> 0.01 | 2.76 -> 2.36 |
| 60-70 % | 0.18 -> 0.80 | 0.09 -> 0.38 | 0.65 -> 0.02 | 3.33 -> 3.28 |
| 70-80 % | 0.21 -> 0.76 | 0.10 -> 0.37 | 0.64 -> 0.03 | 3.39 -> 4.12 |
| 80-90 % | 0.32 -> 0.59 | 0.15 -> 0.28 | 0.40 -> 0.06 | 2.57 -> 2.96 |

(old -> exact; sat_knee on free-COP folders recomputed by the verification pass, `verification/s123/phase.py`; the
by_phase.csv `sat_knee_frac` column covers all folders.) Most remaining late-stance drops are the fixed-COP rule.

## 3. Retrain (train_mlp.py, input set `..._exqc_hd`, `--flat-labels jcf_output_sojr`; logs `train_s{1,2,3}.log`)

Same command as the hd models plus `--flat-labels jcf_output_sojr`. Per seed, from the checkpoints' provenance: same
train/val people (64 / 17), trial counts (7,818) and pre-mask frame counts as the hd seed of the same number (trial lists
are not stored; identical people, discovery, flat filter and frame counts imply the same trials). Only the labels and the
mask differ. Kept training frames: s1 353,581 -> 502,838, s2 357,115 -> 529,731, s3 320,675 -> 466,061. About 7 min per
seed on the RTX 3090. The flat-trial filter is still judged on the old labels (keeps the trial sets identical).

## 4. Held-out test split vs exact SO + JR labels (tools/evaluate_fmedial.py; phase_report.py)

Runs `results/fmedial_eval/exact_test_{hd,ex}/` (exact labels, exact mask, `--label-mask-subdir jcf_output_exact_sojr`,
no flat filter): identical 64,031 frames (46.7 % of 137,231; old mask 51,347; 29 old-mask frames are not in the exact
mask). Stance-phase frames: 25,405 from ONE held-out Moore subject + 51 Han frames, 140 trials
(`results/thesis/phase_report/exact_test.csv`). 92 % of the kept late-stance (50-90 %) training stance time is Moore too
(exact by_phase.csv), so this is within-lab generalisation.

| ensemble | early bias / MAE | late bias / MAE | 70-80 % MAE | 80-90 % MAE |
|---|---|---|---|---|
| hd | -0.252 / 0.297 | -0.308 / 0.381 | 0.591 | 0.537 |
| ex | -0.297 / 0.330 | -0.056 / 0.224 | 0.246 | 0.284 |

Per seed, late MAE: hd 0.370 / 0.395 / 0.397, ex 0.225 / 0.218 / 0.251; ex better in 134 of 140 trials. Early MAE: hd
0.303 / 0.284 / 0.319, ex 0.326 / 0.256 / 0.427; ex better in only 36 of 140 trials. The early regression is systematic,
not a seed artefact.

Labels vs coverage (the ex models changed both). Late frames, ensemble MAE hd -> ex:
- frames only the exact mask keeps (6,385): 0.427 -> 0.225 (coverage);
- frames both masks keep (5,001): 0.323 -> 0.224, of which label unchanged within 0.05 BW (1,327): 0.273 -> 0.220 and
  label changed (3,674): 0.340 -> 0.225.
So both contribute, and ex is better even where the label did not change. Early frames with unchanged labels (8,754):
0.304 -> 0.337, so the early regression is a model change, not the labels; one candidate is that early-stance labels did
change in TRAINING (verification scan: 28-51 % of Moore both-kept frames at 0-40 % stance move by > 0.05 BW; not
examined further).

Old vs exact labels on the 47,615 Moore test frames both masks keep: within 0.01 BW on about three quarters of frames,
but late stance moved: 60-70 % 1.63 -> 1.76 (mean |diff| 0.54), 70-80 % 1.65 -> 2.16 (0.69), 80-90 % 1.55 -> 1.75 (0.35);
also 50-60 % 1.64 -> 1.44 (0.37) and 40-50 % 1.62 -> 1.49 (0.15). So OpenSim's late-stance labels were off even on the
frames the old QC kept. Against the OLD labels and mask (`phase_test_{hd,ex}_sojr`) ex scores worse (late 0.451 -> 0.488,
early 0.311 -> 0.350), as expected when the old labels are the ones in error.
Carter P010 (stance flag on for 1,911 of its 2,020 kept frames) moves by -1.17 BW on the 996 frames both masks keep; it has
no stance-phase frames and is in no phase statement.

## 5. Grand Challenge implants (analysis/thesis/grand_challenge.py --with-exact, run `results/thesis/gc/gc_exact/`)

Lag 0, instrumented-limb stance frames, subset "all" (each source on the frames it has; DM 24 of 50, JW 27 of 45,
SC 43 of 43 accepted segments contribute stance frames). DM's implant timing is suspect at lag 0 (see that run's README),
so DM is kept separate. "Strict" = frames where the old SO+JR labels pass the training filters (= the run's "common";
late frames DM 276, JW 114, SC 116).

- Labels: exact SO + JR is closer to the implants than the old SO + JR: frame MAE DM 0.640 -> 0.588, JW 0.649 -> 0.413
  (r 0.64 -> 0.91), SC 0.661 -> 0.487 (r 0.56 -> 0.84); late stance-peak bias JW +2.92 -> +1.05 (4 windows),
  SC +1.64 -> +0.98 (6 windows); DM late peaks not stateable (3 of 8 windows scored).
- Surrogates, frame MAE per seed ("all"): JW ex 0.403 / 0.436 / 0.409 vs hd 0.554 / 0.552 / 0.577; SC ex 0.383 / 0.406 /
  0.362 vs hd 0.502 / 0.431 / 0.435; DM ex 0.675 / 0.741 / 0.580 vs hd 0.690 / 0.621 / 0.719. On the strict subset only
  JW keeps the ex advantage (SC ensemble 0.346 hd vs 0.368 ex; DM 0.634 vs 0.638).
- Seed-averaged medial force, late MAE hd -> ex: JW 0.912 -> 0.718, SC 0.561 -> 0.480, DM 0.669 -> 0.763; strict: JW
  0.905 -> 0.808, SC 0.359 -> 0.457, DM 0.685 -> 0.756. JW + SC pooled: 0.711 -> 0.582 ("all"), 0.629 -> 0.631 (strict).
- Within late stance (JW + SC, "all"): 55-70 % 0.904 -> 0.519, but 70-95 % 0.514 -> 0.646 (strict: 0.501 -> 0.696). The ex
  models learned the push-off peak that SO+JR has and the implants do not.
- Early MAE hd -> ex: JW 0.366 -> 0.285, SC 0.411 -> 0.392, DM 0.884 -> 0.763.
- Three-run average (r, MAE) within stance: hd DM 0.56 / 0.67, JW 0.71 / 0.55, SC 0.60 / 0.45; ex DM 0.53 / 0.66,
  JW 0.71 / 0.41, SC 0.70 / 0.38. Late-peak ratio predicted / measured per seed: hd 1.3-2.3, ex 1.3-1.9.
- Gait modifications (`gait_mods.csv`, 10 directions): ex 9 / 8 / 7 of 10 right, r +0.75 / +0.82 / +0.75; hd 8 / 7 / 6,
  r +0.57 / +0.54 / +0.53; OpenSim exact SO + JR 7 (r +0.81), old SO + JR 10 (r +0.75).
- In vivo, every SO-based source over-reads late-stance medial force: exact labels +0.56 (JW) to +0.71 (SC) BW (DM
  +0.49); ex +0.44 (SC) to +0.72 (JW) (DM +0.76); hd +0.52 (SC) to +0.91 (JW). (The stored state-derived labels
  under-read.) The direction of the hd -> ex change differs by domain: more late force on the Moore test subject and DM,
  less on JW, SC and the exports.

## 6. William's optimizer exports (fig_export_for_william.py --suffix _ex; ood_seed_spread.py)

Sep 23, Nov 14, Nov 15 exports; reference = OpenSim exact SO + JR on frames passing the SO rules; "contact" = right-knee
contact period (right single support + adjacent double support) (`results/thesis/exports/fig_*_for_william_ex.png`,
`results/thesis/exports/ood/{hd,ex}/`).

| ensemble | early contact bias / MAE | late contact bias / MAE | frames outside right contact, MAE |
|---|---|---|---|
| hd | +0.405 / 0.423 | -0.218 / 0.665 | 0.916 |
| ex | -0.050 / 0.245 | -0.747 / 0.857 | 0.280 |

Late-contact MAE per export, hd -> ex: Nov 14 0.602 -> 0.901, Nov 15 0.624 -> 0.816, Sep 23 0.773 -> 0.848. "Outside
right contact" (1,153 frames) includes the quiet standing at the start and end of each export (379 double-support
frames), where hd was worst.

The ex models give a plateau of about 1.6-1.75 BW over 20-90 % of contact. The exact-SO labels rise late in contact
(pooled valid-frame bin means 2.57 at 60-70 % and 3.11 at 70-80 %; all frames 3.35 at 70-80 % and 3.11 at 80-90 %). Peaks
on valid frames: Nov 14 4.17 and 4.48 BW (73-74 % of contact), Nov 15 3.70 and 3.97 (83-84 %), Sep 23 4.44 and 6.13
(84-93 %); SO-invalid frames go higher. The rise comes from the gastrocnemius holding the near-locked knee: the model has
no passive knee-extension stop (an earlier test with a capsule actuator halved the Nov 14 peak).

Is it in the training data? A whole stance with a locked knee is not. Near-straight knees in late stance do occur but
rarely (verification scan, `verification/methodology/`: kept exact-mask training frames with knee flexion < 1 deg at
60-70 / 70-80 % stance, n = 160 / 70, mean exact F_medial 2.46 / 2.82 BW). The exports also leave the training range in
other inputs (hip extension -11 to -14 deg, ankle, COM and foot positions, contact timing), so knee angle alone does not
explain the miss. And because every SO-based source over-reads late stance in vivo (section 5), matching the exact-SO
spike on these exports would not necessarily be more correct.

Seed spread as an OOD flag (on SO-valid contact frames): the ex seeds agree far more (median SD 0.097 vs 0.283 BW; GC
implants 0.053 vs 0.092). With the GC 95th percentile as the threshold, 7.5 % of export contact frames are flagged
(hd: 72.3 %); in late stance, pooled over the exports, flagged frames have the lower error (0.54 vs 0.92; driven by
Nov 14). Seed disagreement no longer flags these postures; an input-space check is needed instead.

## 7. Figure

`fig_exact_retrain_by_phase.png` (analysis/thesis/fig_exact_retrain_by_phase.py): mean F_medial by 10 % of stance, hd vs
ex, on (a) the test split, (b) the JW + SC implants (DM left out; with DM the pooled late MAE is 0.695 -> 0.653), (c) the
exports (x = % of right-knee contact period), with the late MAE and its 55-70 % / 70-95 % parts in the legend. The 50-60
and 90-100 % points straddle the edges of the shaded 55-95 % window.

## 8. Not checked / caveats

- No uncertainty intervals: 3 seeds; one Moore test subject; GC late peaks from 4-6 windows; 66-72 late-contact frames
  per export.
- F_medial uses phi 0.5, d 45 mm throughout; the GC sweep prefers other values for some sources, and the late-stance
  ranking was not checked for phi / d sensitivity.
- No per-subject evaluation on the validation people or leave-one-subject-out run.
- The training data contain 86 byte-identical Moore trial pairs (about 1 %); pre-existing, not touched.
- `so_label_qc.resolve_so_frame` (diagnostic only) still rebuilds capacities from IK.

## 9. Files

- New: analysis/thesis/{so_exact_batch, qc_stance_phase, phase_report, ood_seed_spread, late_stance_gastroc,
  fig_exact_retrain_by_phase}.py; this folder.
- Changed: analysis/thesis/so_exact.py (VERSION 2), train_mlp.py (input set `..._exqc_hd`), inference_posture_surrogate.py
  (accepts it), tools/evaluate_fmedial.py (`--frames-out`, mask warning), analysis/thesis/{grand_challenge, gc_shape,
  gc_keep_subset}.py (`osim_exact` source), tests/test_label_subdir.py, tests/test_mx_convention.py.
- `models/william/knee_ex_hd_s{1,2,3}.pt` (local copies of the ex checkpoints) and
  `models/william/inference_posture_surrogate.py` (accepts the ex input set; otherwise identical); the bundle's hd files
  are unchanged.
- docs/INFERENCE_GUIDE_MLP.md (Dec 29): `knee_ex_hd_s{1,2,3}.pt` is the recommended set for the gait optimizer.
- Per-frame outputs (`frames.csv.gz` of the evaluations, the GC run and `results/thesis/exports/ood/`) and
  `verification/` stay local (.gitignore).
