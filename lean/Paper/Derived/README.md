# `Paper/Derived/` — Layer 2 Chapter-Spanning Derived Lemmas

Derives all multi-step invariants, 1-step retention bounds, Fréchet differentiability & arbitrary-depth
backprop Lipschitz bounds, equivariant transverse Grönwall tube bounds, second-order commutator
Taylor remainders, Azuma–Hoeffding hitting tails, and coordinate-slice product-measure lifts strictly
from Layer 0 ([`../Vanilla/`](../Vanilla/README.md), [`../Math/`](../Math/README.md)) and Layer 1
([`../Assumptions/`](../Assumptions/README.md)).

## Modules (20)

| File | Layer | Key Declarations | Role |
|---|---|---|---|
| `PoolMeanExpectation.lean` | 2a.0e | `expect_finitePool_batch_avg`, `expect_vanillaEuclidMiniBatchCEGrad_eq_pool`, `expect_inner_neg_miniBatchGrad_eq_pool`, `expect_firstLayerUnitGrad_eq_pool` | Exact finite-pool uniform mini-batch expectation identities matching full-pool gradients |
| `CorridorSupBounds.lean` | 2a.0f | `{G_corridor_sup, G_stage_sup, M_frob_sq_sup, G_Δ_sup, L_trans_sup, κ_pre_sup, L_noisy_sup}_{nonneg, le_..., ..._le}` | Nonnegativity, `BddAbove`, and tight `le_csSup`/`csSup_le` bounds for the 7 corridor supremum constants |
|---|---|---|---|
| `ModelRegularity.lean` | 2a.0a | `euclidBasis`, `hasFDerivAt_innerSL_of_differentiableAt_and_coord_deriv`, `hasFDerivAt_vanillaLogits`, `hasFDerivAt_vanillaSubsetMargin`, `hasFDerivAt_symmetricSplitCoarsePerturb`, `hasFDerivAt_stageMarginObsRaw` | Coordinate-to-Fréchet lift and exact `HasFDerivAt` & gradients for logits, subset margins, symmetric-split coarse perturbations, and `stageMarginObsRaw` |
| `BackpropLipschitz.lean` | 2a.0b | `VanillaPairSmooth`, `vanillaPairSmooth_of_segment_smooth`, `vanillaSoftmax_l2_lip`, `vanillaBackpropGrad_lip_on_ball`, `derivedSampleGradBound`, `derivedLogitJacobianLip`, `derivedGradLip`, `derivedMarginGradLip`, `derivedStageMarginGradLip`, `continuousOn_vanillaEuclidMiniBatchCEGrad` | Arbitrary-depth activation-derivative, softmax, and backprop Lipschitz engine, closed-form regularity constants, ball Lipschitzness, and continuity corollaries |
| `EquivariantTube.lean` | 2a.0c | `derived_orthComplProj_grad_le`, `derived_homogeneous_tube_one_step`, `derived_homogeneous_tube_stay_induction`, `derived_hv_M_lip_and_sym_inv` | Assumption-free equivariant transverse gradient bound, 1-step & multi-step homogeneous Grönwall tube-stay/seed-survival bounds (no `μ > 0`), and orthogonal logit-Jacobian drift bound |
| `CommutatorTaylor.lean` | 2a.0d | `directional_step_taylor_remainder_on_segment`, `sgdComm_taylor_remainder_bound`, `sgdComm_orthComplProj_taylor_remainder_bound`, `derived_subspace_tube_holonomy_pinch`, `derived_noncircular_subEoS_compression` | Second-order `C^{2,1}` SGD commutator Taylor remainder and additive-remainder dichotomy holonomy pinch (eliminating multiplicative `a_j = 1/k` degeneracy) |
| `OneStepDynamics.lean` | 2a.0 | `descent_lemma_abs_err`, `A4_derived_hm_dir_step_loc`, `A4_derived_hm_self_step_loc`, `A4_derived_hm_pre_step_loc`, `A4_derived_hs_surv_loc`, `A4_derived_htube_step_loc`, `A4_derived_hL_noisy_ball_bd`, `A4_derived_hnoisy_clean_nonres` | Derives the 1D FTC Euclidean $C^{1,1}$ Descent Lemma (`intervalIntegral`) and proves all 7 point-local 1-step `vanillaCESGDStep` / `noisyMarginStepDiff` inequalities from Layer-1 smoothness |
| `PointLocalSlices.lean` | 2a.1 | `vanilla_prefixStochTraj_bridge`, `point_local_symmetric_split_step_bound`, `uniform_graph_poincare_variance_and_centered_fluctuation`, `VanillaStageArchitecture.{hw_unit_step, hΔw_bd_loc, ha_cc, ...}` | Core point-local 1-step slice and graph-Poincaré bounds |
| `PointLocal.lean` | 2a.2 | `A2_E_min_pos`, `A2_E_min_le`, `A1_D_max_nn`, `A4_G_Δ_nn`, `A4_hβ_noisy_pos`, `VanillaStageArchitecture.{derived_subspace_tube_pinch_of_R_taylor, derived_noncircular_subEoS_of_R_taylor, htube_leak_loc, hm_obs_ub}` | Derived Layer-1 consequences, Taylor-remainder subspace/sub-EoS pinches, leakage & step retention |
| `JacobianOrthogonal.lean` | 2a.3 | `v_M_orth_le_of_lip_and_subspace_inv` | Derives orthogonal-complement drift bound `hv_M_lip` from parameter Lipschitzness and subspace invariance |
| `TubeStay.lean` | 2b.1 | `A4_hN_drift`, `A4_hN_conf`, `cumSteps_properties`, `prefixStochTraj_inStageActive`, `detTraj_inHorizonBall_of_budget` | Cumulative stage horizons and first-exit ball/tube invariance (`A4.TubeStayInv`) |
| `CorridorAzuma.lean` | 2b.2a | `first_exit_scalar_azuma_tail`, `first_exit_cone_azuma_tail`, `phase0_positive_drift_azuma_tail` | Generic stopped-first-exit Azuma–Hoeffding tails for scalar corridor drift, cone corridor drift, and Phase-0 directional warm-up |
| `NoisyAzumaTail.lean` | 2b.2 | `noisy_azuma_hoeffding_fail_prob_le` | Stopped Azuma–Hoeffding upper tail for noisy-channel non-memorization |
| `NoisyDilution.lean` | 2b.2b | `noisy_exp_dilution_of_nonresonance`, `noisy_exp_dilution_singleton_batch1` | Derives `1 / n` noisy-margin expectation dilution from uniform finite-pool mini-batch sampling |
| `MinibatchCorridorAzuma.lean` | 2b.2c | `first_exit_scalar_minibatch_azuma_tail`, `first_exit_cone_minibatch_azuma_tail` | Uniform finite-pool mini-batch Azuma–Hoeffding corridor hitting & residence tails for arbitrary `batchSize ≥ 1` |
| `RetentionAzuma.lean` | 2b.2d | `last_crossing_retention_azuma_tail` | Last-crossing stopped Azuma–Hoeffding tail for post-hit stage margin notch retention |
| `StageUnionLift.lean` | 2b.3a | `finite_prob_joint_union_bound`, `trajectory_tube_residence_and_joint_union_bound`, `stage_noHit_lift_prob_le` | Product-measure coordinate-slice lifts and joint union bound |
| `StageHittingUnion.lean` | 2b.3b | `stage_noHit_inCorridor_of_prefix`, `stage_noHit_inCorridor_prob_le`, `stage_retention_fail_prob_le` | Per-stage stopped Azuma–Hoeffding hitting and post-hit notch retention conditioned on active corridor prefix |
| `TubeGeneralization.lean` | 2b.4 | `tube_effective_dim_population_margin_generalization` | Derives width-independent population margin generalization bound from Kronecker tube confinement, `explicitEuclideanGridNet`, and `vanillaLogits_lip_on_ball` |
| `Trajectory.lean` | 2b | — | Umbrella re-exporting `OneStepDynamics`, `TubeStay`, `NoisyAzumaTail`, `NoisyDilution`, `JacobianOrthogonal`, `StageHittingUnion`, and `TubeGeneralization` |
