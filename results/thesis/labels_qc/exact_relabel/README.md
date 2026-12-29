# Exact static optimization relabel (analysis/thesis/so_exact_batch.py)

- written 2026-12-08T20:37:02; 9018 folders in scope, 9018 relabelled, 0 failed, 0 not done
- per folder: <trial>/jcf_output_exact/ (exact SO), <trial>/jcf_output_exact_sojr/ (JointReaction + label_mask.npz)
- so_nonoptimal_pct: % of frames where OpenSim's stored SO cost was > 1.1x the exact optimum
- kept_stance_old / _new: share of right-knee stance time the training mask keeps with the OpenSim SO labels (jcf_output_sojr/) and with the exact SO labels; folders with both masks

| split | lab | folders | relabelled | failed | frames | unsolved_frames | so_nonoptimal_pct | kept_stance_old | kept_stance_new |
|---|---|---|---|---|---|---|---|---|---|
| testing | carter | 33 | 33 | 0 | 60550 | 0 | 41.153 | 0.059 | 0.127 |
| testing | falisse | 5 | 5 | 0 | 366 | 0 | 42.350 | 0.548 | 0.884 |
| testing | fregly | 43 | 43 | 0 | 2253 | 0 | 9.188 | 0.698 | 0.728 |
| testing | han | 10 | 10 | 0 | 3500 | 0 | 32.657 | 0.705 | 0.838 |
| testing | moore | 566 | 566 | 0 | 109986 | 19 | 21.681 | 0.522 | 0.662 |
| testing | tiziana | 19 | 19 | 0 | 1191 | 0 | 26.196 | 0.000 | 0.000 |
| training | carter | 1200 | 1200 | 0 | 2215680 | 0 | 36.831 | 0.030 | 0.050 |
| training | falisse | 26 | 26 | 0 | 2140 | 0 | 32.056 | 0.375 | 0.529 |
| training | fregly | 98 | 98 | 0 | 10136 | 0 | 16.979 | 0.746 | 0.784 |
| training | han | 253 | 253 | 0 | 192658 | 0 | 40.057 | 0.418 | 0.613 |
| training | moore | 6222 | 6222 | 0 | 1052207 | 125 | 43.885 | 0.437 | 0.698 |
| training | tiziana | 543 | 543 | 0 | 29173 | 0 | 43.300 | 0.077 | 0.118 |
