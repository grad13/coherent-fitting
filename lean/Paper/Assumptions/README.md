# `Paper/Assumptions/` — Layer 1: Centralized Standing Assumptions (A1–A4)

This directory is the **single centralized source of assumptions** across all chapters (`Ch1`–`Ch5`)
of Paper 00. It contains **zero proofs** — only minimal assumption structures and pure `def`s.

## Strict Acyclic Dependency DAG (`A2 → A1 → A3 → A4`)

| Main Entrypoint | Sub-Directory | Fields | Pure `def`s | Summary |
|---|---|---:|---|---|
| `A2/DistinctMiniBatch.lean` | `A2/` ([README](A2/README.md)) | 7 | `E_min` | Distinct holonomy-active mini-batch pairs & positive block holonomy `E₀ > 0` |
| `A1/StepSize.lean` | `A1/` ([README](A1/README.md)) | 12 | `D_max` | Non-catapult step size `0 < η < η_cat` (`η_cat * lam_w ≤ 2`, additive Taylor dominance `hhol_dom`) + minimal Sub-EoS region (`A1/LocalSmoothness.lean`: 7 fields; `A1/StepSize.lean`: 5 fields) |
| `A3/SmallFullRankInit.lean` | `A3/` ([README](A3/README.md)) | 22 | `C_S`, `S_loc` | `t = 0` small full-rank init below `r_EoS`, unpinched scales, transverse seeds & initial `StageCorridor` residence (`SmallInitEnvelope.lean`: 17 fields; `StageSeeds.lean`: 5 fields) |
| `A4/DataLaplacian.lean` | `A4/` ([README](A4/README.md)) | 56 | `poolAGainLoc`, `poolXiLoc`, `G_stage`, `G_Δ`, `L_trans`, `κ_pre`, `G_corridor`, `L_noisy_ball`, `κ_hit`, `N_stage`, `cumSteps`, `totalSteps`, `TubeStayInv`, `β_noisy`, `δ_noisy`, `δ_corridor`, `δ_ret`, `concreteKappaRet`, `localMarginIncrement`, `stepSubGaussianRadius`, `stageEntryFloor` | **Zero `HasFDerivAt`**, **zero `grad_m*`/`L_m*`**, **zero `hv_M_sym_inv`/`hΔg_trans_bd`**, **zero fake `μ_trans`/`G_trans`**: pool-mean Phase-0 SNR on `InAllCorridors` (`Phase0SNR.lean`: 6), data-graph Poincaré with `M_frob_sq_sup` (`DataGraphPoincare.lean`: 11), barrier retention & `sSup` transverse rates (`CrossStageRetention.lean`: 8), segment smoothness, transverse boundedness, first-exit cone & affine sample-average drift bounds (`CorridorAlignment.lean`: 20), and macro horizon / homogeneous Grönwall thin-tube / cone-drift / affine noisy-dilution budgets (`DataLaplacian.lean`: 11) |

**Total Layer 1**: **97 fields** across A1–A4 (`7 + 12 + 22 + 56`). All Fréchet derivatives
(`HasFDerivAt`), margin/Jacobian Lipschitz constants, permutation-equivariant subspace invariance
(`arch_hv_M_sym_inv`, `arch_orthComplProj_grad_proj_eq_zero`), tight corridor `sSup` bounds
(`CorridorSupBounds.lean`), and the 2-step holonomy commutator Taylor pinch are derived strictly
in Layer 0 (`SubspaceGeometry.lean`, `CorridorSupDefs.lean`) and Layer 2 (`ModelRegularity.lean`,
`CommutatorTaylor.lean`, `CorridorSupBounds.lean`).

## Architectural Contract

- **Layer 0 (`Paper/Vanilla/`, `Paper/Math/`)**: pure MLP/CE/SGD definitions & assumption-free
  mathematics (including `VanillaStageArchitecture`, `StagePartitionChain`, `StageCorridor`,
  `InAllCorridors`, tight `sSup` definitions in `CorridorSupDefs.lean`, and unconditional
  permutation-equivariance lemmas in `Paper/Math/VanillaBounds/SubspaceGeometry.lean`).
- **Layer 1 (`Paper/Assumptions/`)**: **this directory** (A1–A4 + pure `def`s only, 0 proofs,
  never imports `Paper.Derived.*`).
- **Layer 2 (`Paper/Derived/`)**: MLP Fréchet differentiability & ball Lipschitz bounds
  (`ModelRegularity.lean`), additive-remainder commutator Taylor pinch (`CommutatorTaylor.lean`),
  1D-FTC 1-step dynamics (`OneStepDynamics.lean`), orthogonal Jacobian projection
  (`JacobianOrthogonal.lean`), homogeneous Grönwall thin-tube stay (`TubeStay.lean`),
  `1/n_samples` noisy dilution (`NoisyAzumaTail.lean` via `NoisyDilution.lean`), and
  Azuma–Hoeffding hitting / first-exit / barrier-retention lemmas.
- **Layer 3 (`Paper/Chapters/Ch1..Ch5`)**: chapter theorems proved from Layers 0–2.
- **Layer 4 (`Paper/Witnesses/`)**: macro non-degenerate constructive witnesses verifying all
  fields on concrete `.relu` and `.tanh` networks with `0 sorry`.
