# `Paper/Math/Splitting/` — Chapter 5 Stage Splitting, Notch Retention & Interference

Formalizes CE notch retention, double-suppression timescale separation, `K`-stage dynamic splitting,
multiclass softmax Hessian attenuation, and concrete `ReLU`/`tanh` cross-stage interference (`κ_ret`).

## Files (17 — all in `Ch5` transitive core)

| File(s) | Key Results & Role |
|---|---|
| `KronDoubleSuppression.lean`, `TimescaleSeparation.lean`, `TimescaleAndMainTheorem.lean` | `ceProb`, `ceFisherWeight`, `HierarchicalBlockLaplacian`, `colLinMap`, `stableRank`, `theorem_5_3`/`5_4` |
| `TubularAlignmentAndHolonomy.lean`, `TubularClosure.lean`, `MinibatchDoubleSuppression.lean` | `pushforwardPoincareGap`, `theorem_5_5_tubular_e2e_coherent_fitting`, `finitePoolBatchProb`, `stochastic_finite_pool_minibatch_double_suppression` |
| `SplittingPrimitives.lean`, `TwoStageSplitting.lean`, `CapacityReleaseCore.lean`, `CapacityRelease.lean` | `ce_saturation_releases_tau_ceiling`, `two_stage_dynamic_splitting`, `k_stage_coherent_fitting_and_noisy_separation`, `theorem_5C_subEoS_first_principles_coherent_fitting` |
| `DiscreteSubEoSClosure.lean`, `DiscreteKStageSplitting.lean`, `DiscreteClosureAndMulticlass.lean` | `transverse_seed_survival_from_t0`, `discreteStageStepCount`, `theorem_5C_discrete_subEoS_coherent_fitting_from_t0`, `coarse_superclass_softmax_hessian_attenuation_and_fine_drive` |
| `TanhCoarseInterference.lean`, `CrossStageInterference.lean`, `MicroscopicDischarges.lean`, `SoftmaxLipschitzSignal.lean` | `tanh`/`relu_symmetric_split_coarse_interference_bound`, `concreteCrossStageKappaRet`, `ce_notch_retention_uniform`, `softmax_near_zero_lipschitz_bound` |
