# `Paper/Witnesses/TwoClassTanh/Validate/Dynamics/`

Layer 2b — Box-interval calculus, Phase-0 directional SNR, linear box-cone drift, Poincaré signal alignment, 2nd-order `.tanh` step-curvature affine drift, and `(A1)`–`(A4)` standing record assembly (`5` files, one-way DAG `CorridorBoxBounds → ConeAndPhase0Drift → PoincareSignal → MarginAndNoisyDrift → StandingRecords`).

| File | Lines | Responsibility |
|---|---|---|
| [`CorridorBoxBounds.lean`](CorridorBoxBounds.lean) | 392 | `tanh_exp_div8_bounds`, `tanh_second_order_half_sq`, tight `TanhBoxBounds` prototype intervals (`tanh_box_protoH0_bounds`, `tanh_box_protoS0_bounds`, `tanh_box_protoMargin_tight`, `tanh_box_protoQ_bounds`), initial observables (`tanh_theta0_margins_and_norms`), and tube product bound `tanh_tube_readout_diff_prod_le`. |
| [`ConeAndPhase0Drift.lean`](ConeAndPhase0Drift.lean) | 364 | Pre-saturation `tanh_sat_proto_bounds` (`stageMarginObs 0 θ < 1/2`), `Phase0SNR` bounds (`a_min = 36/125`, `ξ_bar = 229/40000`, `‖b_coh‖ = 1`), and 25-wall linear box-cone bounds via `LinearConeDrift` (`G_cone = 1`, `tanhConeDrift`, `tanhConeDelta`, `tanh_hcone_init`, `tanh_hcone_drift_budget`, `tanh_hcone_step_bd`, `tanh_hcone_affine_lb`). |
| [`PoincareSignal.lean`](PoincareSignal.lean) | 271 | Stage entry floor `tanh_hm_entry` (`66118553/500000000`), 2-way readout-norm-scaled dual direction `tanhUDir` (`‖tanhUDir s θ‖ ≤ 1`), `tanh_gradM_norm_sat_le`, `tanh_gradM_pool_inner_lb`, and `tanh_hcoh_sig` (`β_s = 1559/1250`). |
| [`MarginAndNoisyDrift.lean`](MarginAndNoisyDrift.lean) | 364 | Explicit 2nd-order `.tanh` step curvature (`c_curv_clean = η * (14/100)`, `c_curv_noisy = 127/1000`), clean progress/retention bounds `tanh_hm_dir_affine_lb` and `tanh_hm_self_affine_lb` (`μ_ret = 36/25`, `M_buf = 1/2`), and `tanh_hnoisy_affine_ub` (`noisy_support = tanhNoisyPool = {255}`). |
| [`StandingRecords.lean`](StandingRecords.lean) | 322 | Assembles `tanhWitnessA2`, `tanhWitnessA1`, `tanhWitnessA3` (`WitnessAssumptionBuilders`), complete-graph Poincaré `tanh_poincareSpec` (`CompleteGraphPoincare`), horizon bounds (`T_total ≤ 118`, `T_warm_max ≤ 82`), and `tanhWitnessA4 : StandingAssumption4_DataLaplacian`. |
