# `Paper/Chapters/` — Layer 3 Chapter & Master Coherent Fitting Theorems

Proves the per-chapter theorems (`Ch1`–`Ch4`) and assembles the end-to-end Coherent Fitting master
theorems in `Ch5_CoherentFitting.lean` from Layers 0–2.

## Files (5 + `Ch5/`)

| File / Dir | Theorem(s) / Contents | Scope |
|---|---|---|
| `Ch1_KroneckerAndAlignment.lean` | `ch1_phase0_cone_alignment_and_pinch` | Concrete `VanillaSetting` `(C1)` laws, small-init unpinched `t = 0`, Phase-0 cone alignment (`A4.G_corridor` / `arch.R_par`), Phase-1 `τ_k` pinch `(C2)` via `CommutatorTaylor` (`A1.R_taylor`) |
| `Ch2_SingularValley.lean` | `ch2_stableRank_confinement_on_param_ball`, `ch2_stableRank_confinement_on_param_ball_tanh` | Width-independent Cross-Hessian `stableRank` confinement on `InParamBall` `(C5)` via `derived_hv_M_lip_and_sym_inv` |
| `Ch3_HolonomyCommutator.lean` | `ch3_subspace_tube_holonomy_and_subEoS_compression`, `ch3_noncircular_subEoS_of_pairSmooth` | Additive-remainder dichotomy subspace-tube `orthComplProj` holonomy pinch & non-circular Sub-EoS compression `(C3)` via `CommutatorTaylor` (`A1.R_taylor`, `A1.D_max`, `derivedGradLip`) |
| `Ch4_DataPoincare.lean` | `ch4_data_graph_poincare_and_double_suppression_snr` | Finite-pool batch normalization, graph Poincaré variance compression & double-suppression SNR `(C5)` |
| [`Ch5/`](Ch5/README.md) | `ch5_cross_stage_retention_and_multiclass`, `ch5_trajectory_hitting_dilution_and_handoff`, `ch5_phase0_on_prefixStochTraj`, `InActiveCorridor`, `prefixStochTraj_inActiveCorridor` | Extracted Ch5 cross-stage retention, hitting/dilution, union bound, Pythagorean handoff, Phase-0 stochastic trajectory bridge, and phase-indexed active corridor residence lemmas |
| `Ch5_CoherentFitting.lean` | `vanillaTrajAndActivationLaws`, `CoherentFittingTheoremResult`, `vanilla_coherent_fitting_four_assumptions`, `vanilla_coherent_fitting_with_active_subEoS`, `vanilla_coherent_fitting_unified_stochastic_trajectory`, `vanilla_coherent_fitting_population_generalization` | Standalone Layer-0 `(C1)` laws; 16-field `Prop` result structure; flagship 4-assumption master theorem, active-`SubEoS` trajectory corollary, unified Phase-0 + Phase-1–K single-trajectory theorem, and width-independent tube population generalization corollary |
