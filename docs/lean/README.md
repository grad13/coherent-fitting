# Standalone Lean 4 Formalization (`Paper`)

Machine-checked Lean 4 formalization for:

> **Why Does Deep Learning Generalize? Coherent Fitting**
> Takuo Hamaguchi (2026)

- **Toolchain**: `leanprover/lean4:v4.35.0`
- **Dependencies**: `Mathlib` `v4.35.0` **only** (zero external local dependencies)
- **Verification Status**: **0 `sorry`**, **0 `admit`**, standard foundational axioms only (`propext`, `Classical.choice`, `Quot.sound`)
- **Architecture**: **151 modular `.lean` files** organized in a strict 5-layer one-way DAG (`Paper.lean`, Layer 0 `Paper/Vanilla/` & `Paper/Math/`, Layer 1 `Paper/Assumptions/`, Layer 2 `Paper/Derived/`, Layer 3 `Paper/Chapters/`, Layer 4 `Paper/Witnesses/`)
- **End-to-End Master Theorem & Non-Vacuity Witnesses**: `Paper.CoherentFitting.vanilla_coherent_fitting_strict_four_assumptions` (`Paper/Chapters/Ch5_CoherentFitting.lean`, assembled from `Ch1_KroneckerAndAlignment.lean`–`Ch4_DataPoincare.lean` over the acyclic assumption DAG `A2/DistinctMiniBatch.lean` → `A1/{LocalSmoothness,StepSize}.lean` → `A3/{SmallInitEnvelope,StageSeeds,SmallFullRankInit}.lean` → `A4/{Phase0SNR,DataGraphPoincare,CrossStageRetention,LocalStepDynamics,DataLaplacian}.lean` (93 minimal fields) and pure static 46-field `VanillaStageArchitecture` in `Paper/Math/VanillaBounds/SubspaceGeometry.lean`) and two independent constructive 2-layer ReLU non-vacuity witnesses (`four_assumptions_nonvacuous_witness` in `Paper/Witnesses/Witness1/Instance.lean` and the non-uniform tension $\Delta\tau_2 > 0$ + mixed/noisy-label `four_assumptions_richer_nonvacuous_witness` in `Paper/Witnesses/Witness2/Instance.lean`, sharing `Paper/Witnesses/Common/Helpers.lean`). The theorem combines the four standing assumptions (`StandingAssumption1_StepSize`–`StandingAssumption4_DataLaplacian`) with the point-local static interface `VanillaStageArchitecture` over `Paper/Vanilla/`, using derived arbitrary-depth ball step-gradient caps (`vanillaBallGradBound`) and ball logit-Lipschitz bounds (`vanillaLogitLipBound` in `Paper/Math/VanillaBounds/LipschitzBounds.lean`), concrete `VanillaParams` slices and microscopic observables (`w_unit`, `Δw_of`, `m_self_of`, `m_noisy_of`, `vanillaWeightSubFrobNorm`, `vanillaCCAlloc`, `vanillaCommPerp`, `vanillaLogitJacobianCol`), `orthComplProj` subspace-tube holonomy pinch, non-collapsing first-exit tube propagation (`totalSteps + 2 ≤ τ_exit`), stochastic batch-expectation `1 / n_samples` dilution, and joint union bound `≥ 1 - (K * δ_stage + δ_noisy)`.

## Quick Build Instructions

```bash
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

## Modular Package Layout (151 `.lean` Files, Strict 5-Layer One-Way DAG)

| Layer / Directory | Modules | Scope |
|---|---:|---|
| `Paper.lean` | 1 | Top-level library entrypoint importing all 5 layers |
| Layer 0: `Paper/Vanilla/` | 4 | Canonical `ReLU`/`tanh` MLP (`Activation.lean`, `Model.lean`), finite pool & Softmax cross-entropy (`Loss.lean`), and finite-step mini-batch SGD (`Optimizer.lean`) |
| Layer 0: `Paper/Math/Core/` & `Paper/Math/VanillaBounds/` | 8 | Pure primitives & base umbrella (`Core/Primitives.lean`, `Core/Base.lean`), ball gradient & logit-Lipschitz bounds (`BallGradBounds.lean`, `LipschitzBounds.lean`), subset margins & slices (`SubsetMarginAndSlices.lean`), CC allocation & commutators (`CCAllocAndCommPerp.lean`), permutation equivariance (`PermEquivariance.lean`), and static 46-field `VanillaStageArchitecture` (`SubspaceGeometry.lean`) |
| Layer 0: `Paper/Math/{Kronecker,Spectral,Commutator,Poincare}/` | 25 | Section 2.1 Kronecker transport, Parseval, rational rates & Phase-0 cone alignment (13), Section 2.2 Schur & Moore–Penrose spectral bounds (2), Section 2.3 finite-step SGD commutators & $C^3$/weight-decay bounds (6), Section 2.4 graph Dirichlet & box Poincaré inequalities (4) |
| Layer 0: `Paper/Math/{DynamicEoS,Bootstrap,Splitting,Ratchet}/` | 23 | Section 2.5 Sub-EoS & `orthComplProj` holonomy (6), multilayer bootstrap & Bernstein bounds (5), multiclass CE release & cross-stage interference (8), Azuma–Hoeffding concentration, Pythagorean handoff & ratchet closures (4) |
| Layer 1: `Paper/Assumptions.lean` & `Paper/Assumptions/{A2,A1,A3,A4}/` | 12 | Thin entrypoint + acyclic 4-assumption directory DAG (`A2/DistinctMiniBatch`, `A1/{LocalSmoothness,StepSize}`, `A3/{SmallInitEnvelope,StageSeeds,SmallFullRankInit}`, `A4/{Phase0SNR,DataGraphPoincare,CrossStageRetention,LocalStepDynamics,DataLaplacian}`; 93 minimal fields, zero proofs, 5 `README.md`s) |
| Layer 2: `Paper/Derived/` | 5 | Point-local & 1-step derivations (`PointLocal.lean`), cumulative/first-exit tube stay (`TubeStay.lean`), stopped noisy Azuma tail (`NoisyAzumaTail.lean`), stage hitting & joint union (`StageHittingUnion.lean`), and umbrella (`Trajectory.lean`) |
| Layer 3: `Paper/Chapters/` | 5 | Chapter theorems (`Ch1_KroneckerAndAlignment.lean`–`Ch4_DataPoincare.lean`) and end-to-end master theorem `vanilla_coherent_fitting_strict_four_assumptions` (`Ch5_CoherentFitting.lean`) |
| Layer 4: `Paper/Witnesses/` | 15 | Shared witness helpers (`Common/Helpers.lean`, 1), minimal $K = 1$ 2-layer ReLU witness (`Witness1/*`, 6), and richer non-uniform $\Delta\tau_2 > 0$ + noisy-label witness (`Witness2/*`, 8) |
