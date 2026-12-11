# `Paper/Chapters/` — Layer 3 Chapter Theorems

Proves the per-chapter theorems (`Ch1`–`Ch4`) from the general Standing Assumptions (`A1`–`A4`) and
the unified single-trajectory multistage CE condensation theorem (`Ch5_CoherentFittingV2`) from
Layers 0–2.

| File | Theorem(s) / Contents | Scope |
|---|---|---|
| `Ch1_KroneckerAndAlignment.lean` | `ch1_phase0_cone_alignment_and_pinch` | Concrete `VanillaSetting` `(C1)` laws, small-init unpinched `t = 0`, Phase-0 cone alignment, and Phase-1 `τ_k` pinch `(C2)` via `CommutatorTaylor` (`A1.R_taylor`) |
| `Ch2_SingularValley.lean` | `ch2_stableRank_confinement_on_param_ball`, `ch2_stableRank_confinement_on_param_ball_tanh` | Width-independent Cross-Hessian `stableRank` confinement on `InParamBall` via `derived_hv_M_lip_and_sym_inv` |
| `Ch3_HolonomyCommutator.lean` | `ch3_subspace_tube_holonomy_and_subEoS_compression`, `ch3_noncircular_subEoS_of_pairSmooth` | Additive-remainder dichotomy subspace-tube `orthComplProj` holonomy pinch & non-circular Sub-EoS compression via `CommutatorTaylor` (`A1.R_taylor`, `A1.D_max`, `derivedGradLip`) |
| `Ch4_DataPoincare.lean` | `ch4_data_graph_poincare_and_double_suppression_snr` | Finite-pool batch normalization, discrete graph Poincaré variance compression & double-suppression SNR expected margin drift |
| `Ch5_CoherentFittingV2.lean` | `twoStageClusterSpec_derived_primitives`, `unified_single_trajectory_multistage_ce_condensation`, `jointMultistageGoodEvent_realizes_vertical_chain`, `unified_single_trajectory_with_am_gm_retention` | Unified single-trajectory multistage CE condensation (single-trajectory multistage condensation) + readout-heavy active imbalance recovery + AM-GM barrier retention |
| `Ch5_CoherentFitting.lean` | `ch5_general_four_assumptions_stage_relaxation_and_snr`, `unified_single_trajectory_multistage_condensation`, `ch5_interlocking_three_limit_collapse_and_passive_tube_trilemma` | Unified Chapter 5 master export combining general `(A1)–(A4)` stage relaxation & SNR, Theorem 5.1 Kron/CE margin notch, multiclass CE `e^{-γ₀}` release & MSE failure counterexample, AM-GM barrier retention, Theorem II.1 single-trajectory condensation, and the interlocking three-limit collapse & passive-tube trilemma |
