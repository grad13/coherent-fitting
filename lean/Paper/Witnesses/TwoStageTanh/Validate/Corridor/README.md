# `Paper/Witnesses/TwoStageTanh/Validate/Corridor/`

Layer 2a — Concrete `VanillaStageArchitecture` construction, closed-form backprop unpacking, segment smoothness, transverse/Poincaré bounds, and tight corridor supremum bounds for `TwoStageTanh`.

| File | Lines | Responsibility |
|---|---|---|
| [`StageArchitecture.lean`](StageArchitecture.lean) | 481 | Concrete 2-stage `tsArch`, `tsParamToFeat`, `tsChain`, `ts_R_x_le`, `ts_U_strict_chain`, `TsBoxBounds`, `ts_inParamBall_of_inBoxCone`, `ts_theta0_norms`, and initial corridor residence (`ts_hθ0_corridor`) |
| [`BackpropUnpacking.lean`](BackpropUnpacking.lean) | 519 | Prototype cluster sums (`Fin 1024 → Fin 4`), closed-form `.tanh` forward pass, `tsArch.stageMarginObs` / `tsArch.m_noisy_of`, and 27-coordinate sample & margin gradients |
| [`CorridorAnalyticBounds.lean`](CorridorAnalyticBounds.lean) | 549 | Stage-level analytic corridor bounds (certified `tanh`/`sech²`, `tsProtoLogit`, `tsProtoMargin`, `TsBoxProbs`, `ts_box_sampleGrad_norm_le`, `TsSegBoxBounds`, `ts_hseg_smooth`) |
| [`TransversePoincareBounds.lean`](TransversePoincareBounds.lean) | 495 | Transverse projection Lipschitz bounds (`ts_orthCompl_grad_mul_bound`, `ts_hL_trans_bdd`, `ts_L_trans_sup_0_le`, `ts_L_trans_sup_1_le`, `ts_L_trans_sup_le`) and complete-graph Poincaré double-suppression caps (`ts_M_frob_sq_sup_le`, `ts_double_supp_cap`) |
| [`SupremumBounds.lean`](SupremumBounds.lean) | 444 | Tight corridor supremum bounds (`ts_G_corridor_sup_le`, `ts_G_Delta_sup_0_le`, `ts_kappa_pre_sup_le`, `ts_kappa_hit_sup_le`, `ts_L_noisy_sup_le`) |
