# `Paper/Derived/` — Layer 2 Chapter-Spanning Derived Lemmas & Trajectory Specifications

Derives Fréchet differentiability & arbitrary-depth backprop Lipschitz bounds, equivariant
transverse tube bounds, second-order commutator Taylor remainders, point-local slice & Sub-EoS
pinch bridges, Part I structural bridges, Azuma–Hoeffding tails, stage drift & AM-GM barrier
retention, population generalization, and the 2-stage cluster-valley trajectory specification
strictly from Layer 0 (`Paper/Vanilla/`, `Paper/Math/`) and Layer 1 (`Paper/Assumptions/`).

| File | Key Declarations | Role |
|---|---|---|
| `ModelRegularity.lean` | `hasFDerivAt_vanillaLogits`, `hasFDerivAt_vanillaSubsetMargin`, `hasFDerivAt_stageMarginObsRaw` | Exact `HasFDerivAt` & gradients for logits, subset margins, and stage margin observables |
| `BackpropLipschitz.lean` | `VanillaPairSmooth`, `derivedSampleGradBound`, `derivedLogitJacobianLip`, `derivedGradLip` | Arbitrary-depth backprop Lipschitz engine & closed-form regularity constants |
| `JacobianOrthogonal.lean` | `v_M_orth_le_of_lip_and_subspace_inv` | Orthogonal-complement Jacobian drift bound from Lipschitzness and subspace invariance |
| `EquivariantTube.lean` | `derived_orthComplProj_grad_le`, `derived_homogeneous_tube_stay_induction`, `derived_hv_M_lip_and_sym_inv` | Assumption-free equivariant transverse gradient & homogeneous Grönwall tube bounds |
| `CorridorSupBounds.lean` | `{G_corridor_sup, G_stage_sup, M_frob_sq_sup, G_Δ_sup, L_trans_sup, κ_pre_sup, L_noisy_sup}_*` | Nonnegativity, `BddAbove`, and tight `sSup` bounds |
| `CommutatorTaylor.lean` | `sgdComm_taylor_remainder_bound`, `derived_subspace_tube_holonomy_pinch`, `derived_noncircular_subEoS_compression` | Second-order SGD commutator Taylor remainder and additive-remainder dichotomy holonomy pinch |
| `PointLocalSlices.lean` | `vanilla_prefixStochTraj_bridge`, `point_local_symmetric_split_step_bound`, `uniform_graph_poincare_variance_and_centered_fluctuation` | Core point-local 1-step slice and graph-Poincaré bounds |
| `PointLocal.lean` | `A2_E_min_pos`, `A1_D_max_nn`, `derived_subspace_tube_pinch_of_R_taylor`, `derived_noncircular_subEoS_of_R_taylor` | Point-local Layer-1 consequences, Taylor-remainder subspace/Sub-EoS pinches, leakage & margin caps |
| `TwoStageClusterSpec.lean` | `SampleFollowsHierarchy`, `rhoCrit`, `InReadoutHeavyCone`, `TwoStageClusterValleySpec` | 4-field 2-stage cluster-valley concrete trajectory specification `(hStepSize, hMiniBatch, hInitCone, hDataHierarchy)` |
| `ConservationBreaking.lean` | `unitImbalance`, `relu_readout_heavy_uniform_recovery`, `relu_readout_heavy_strict_recovery` | Finite-step ReLU imbalance relaxation, readout-heavy Cauchy–Schwarz recovery, zero-mean curl & CC-fiber IGR descent |
| `FrameSensitivityBridge.lean` | Frame sensitivity & singular-valley Jacobian rank bridges | Part I frame-sensitivity bridge |
| `QuotientValleyDichotomy.lean` | Quotient-valley dichotomy theorems | CNN vs. MLP quotient-valley holonomy dichotomy |
| `OriginSoftmaxExpansion.lean` | `ce_coarse_saturation_tail_superclass`, `ce_unsplit_sibling_residual_ge` | Origin Softmax expansion, CE coarse saturation release & sibling residual lower bounds |
| `PoolMeanExpectation.lean` | `expect_finitePool_batch_avg`, `expect_vanillaEuclidMiniBatchCEGrad_eq_pool`, `expect_firstLayerUnitGrad_eq_pool` | Exact finite-pool uniform mini-batch expectation identities |
| `NoisyDilution.lean` | `noisy_exp_dilution_of_nonresonance`, `noisy_exp_dilution_singleton_batch1` | `1 / n` noisy-margin expectation dilution |
| `RetentionAzuma.lean` | `last_crossing_retention_azuma_tail` | Last-crossing stopped Azuma–Hoeffding tail |
| `CorridorAzuma.lean` | `first_exit_scalar_azuma_tail`, `first_exit_cone_azuma_tail`, `phase0_positive_drift_azuma_tail` | Stopped first-exit Azuma–Hoeffding tails |
| `MinibatchCorridorAzuma.lean` | `first_exit_scalar_minibatch_azuma_tail`, `first_exit_cone_minibatch_azuma_tail` | Mini-batch stopped first-exit Azuma–Hoeffding tails |
| `StageDriftDerivation.lean` | `phase0_coarse_drift_pos`, `stage_am_gm_barrier_retention` | Structural Phase-0/Stage-1 drift derivations and AM-GM barrier retention |
| `TubeGeneralization.lean` | `tube_effective_dim_population_margin_generalization` | Width-independent Kronecker tube population margin generalization |
| `InterlockingLimitCollapse.lean` | `eta_zero_cc_fiber_escape_to_progress_ratio_and_blowup`, `infinite_width_k_movement_holonomy_or_catapult_collapse`, `unmemorized_softmax_residual_floor_and_finite_step_cap`, `passive_gronwall_scale_cancellation_and_uniform_drift_trilemma`, `interlocking_three_limit_collapse_and_passive_tube_trilemma` | Interlocking three-limit collapse (`η → 0`, `k → ∞`, `T → ∞`) and passive-Grönwall scale-cancellation / uniform-drift saddle trilemma |
