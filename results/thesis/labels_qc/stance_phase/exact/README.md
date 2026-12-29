# Exact-SO+JR label QC by stance phase (right knee, training walking)

- command: `python -I analysis/thesis/qc_stance_phase.py --exact`; 2880 folders
- by_phase.csv: per lab and pooled, 10 bins of percent stance (complete runs, 0.3-1.6 s). *_frac = share of stance time; kept_frac includes the fixed-COP trials (all dropped); kept_frac_free_cop, fy_* (SO+JR |F_y|, BW) and gas_* (SO gasmed + gaslat, BW) use the folders without a fixed COP; *_kept / *_drop = mean over frames the training mask keeps / drops.
