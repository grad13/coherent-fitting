# `Paper/Witnesses/TwoStageTanh/Validate/Dynamics/`

Layer 2b — Box-interval calculus, Phase-0 directional SNR, linear box-cone drift, Poincaré signal alignment, 2nd-order `.tanh` step-curvature affine drift, and `(A1)`–`(A4)` standing record assembly (`5` files, one-way DAG `CorridorBoxBounds → ConeAndPhase0Drift / PoincareSignal → MarginAndNoisyDrift → StandingRecords`).

| File | Lines | Responsibility |
|---|---|---|
| [`CorridorBoxBounds.lean`](CorridorBoxBounds.lean) | 308 | Tight `Real.exp` / `Real.tanh` helpers (`ts_dyn_exp_lb10`, `ts_dyn_exp_ub6`, `ts_dyn_exp_ub16`, `ts_dyn_tanh_bounds_of_z_iv`), `ts_tanh_second_order_half_sq`, initial margins `ts_theta0_margins`, stage entry margin floor `ts_hm_entry`, and pre-saturation `tsProtoH0` / `tsProtoS0` bounds `ts_sat_h01_s01_bounds` |
| [`ConeAndPhase0Drift.lean`](ConeAndPhase0Drift.lean) | 539 | Phase-0 directional SNR (`a_min = 106 / 125`, `ξ_bar = 207 / 10000`), 54-wall linear box-cone drift (`G_cone = 1`, `Δ_cone_eff = 1 / 112`), and cone step/affine lower bounds (`ts_hcone_init`, `ts_hcone_step_bd`, `ts_hcone_affine_lb`, `ts_cone_budget_136`) |
| [`PoincareSignal.lean`](PoincareSignal.lean) | 510 | Normalized Poincaré dual direction (`tsUDir`, `ts_uDir_norm_le`), pre-saturation margin-gradient norm bounds (`ts_sat_marginGrad_norm_le`), correlated margin drift lower bounds (`ts_corr_margin_drift_lb`), and coherent signal (`ts_hcoh_sig`) |
| [`MarginAndNoisyDrift.lean`](MarginAndNoisyDrift.lean) | 477 | 2nd-order `.tanh` step-curvature clean progress/retention bounds (`ts_hm_dir_affine_lb`, `ts_hm_self_affine_lb`, `M_buf = 39 / 40`, `μ_ret = [399 / 100, 4]`) and noisy-drift affine upper bound (`ts_hnoisy_affine_ub`, `noisy_support = tsNoisySupport` of card `3`) |
| [`StandingRecords.lean`](StandingRecords.lean) | 367 | Assembles `(A1)`–`(A4)` standing records (`tsA2`, `tsA1`, `tsA3`, `ts_poincareSpec`, `tsDG`, `tsA4`) and horizon bounds (`N_stage ≤ 68`, `T_total ≤ 136`, `T_warm_max ≤ 144`) |
