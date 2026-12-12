# Standalone Lean 4 Formalization (`Paper`)

Machine-checked Lean 4 formalization for:

> **Why Does Deep Learning Generalize? Coherent Fitting**
> Takuo Hamaguchi (2026)

- **Toolchain**: `leanprover/lean4:v4.35.0`
- **Dependencies**: `Mathlib` `v4.35.0` **only** (zero external local dependencies)
- **Verification Status**: Entire `Paper` root cone (all Layer-0 through Layer-4 modules wired into `Paper.lean`) has **0 `sorry`**, **0 `admit`**, `0` warnings, and standard foundational axioms only (`propext`, `Classical.choice`, `Quot.sound`; **2,719** audited declarations).
- **Architecture**: `172` `.lean` files on disk (`Paper.lean` + `171` files under `Paper/`, every file `≤ 550` lines, uniform `README.md` in every directory under `Paper/`) organized in a strict 5-layer one-way DAG (`Paper.lean`, Layer 0 `Paper/Vanilla/` & `Paper/Math/`, Layer 1 `Paper/Assumptions/`, Layer 2 `Paper/Derived/`, Layer 3 `Paper/Chapters/`, Layer 4 `Paper/Witnesses/`).
- **Master Theorems, No-Go Trilemma & Non-Degenerate Witnesses**:
  - General 4-assumption `(A1)–(A4)` stage relaxation & double-suppression SNR (`ch5_general_four_assumptions_stage_relaxation_and_snr` in `Paper/Chapters/Ch5_CoherentFitting.lean`), single-trajectory multistage CE condensation (`unified_single_trajectory_multistage_ce_condensation` in `Paper/Chapters/Ch5_CoherentFittingV2.lean`), and width-independent Kronecker-tube population generalization (`tube_effective_dim_population_margin_generalization` in `Paper/Derived/TubeGeneralization.lean`).
  - Interlocking three-limit collapse (`η → 0`, `k → ∞`, `T → ∞`) and passive-Grönwall / uniform-drift scale-cancellation trilemma (`interlocking_three_limit_collapse_and_passive_tube_trilemma` in `Paper/Derived/InterlockingLimitCollapse.lean`).
  - Constructive non-vacuity witnesses at `n_samples = 256, batchSize = 64, η = 1 / 200`: balanced `84:84:84 + 4` full-rank (`span = ℝ⁴`) two-stage ReLU witness (`flagship_relu_balanced_nonvacuous_witness` in `Paper/Witnesses/FlagshipTwoStageReLU/Main.lean`) and balanced `126:126 + 4` stationary CC-fiber `.tanh` witness (`fiber_tangent_dissipation`, `witness_gate_v2` in `Paper/Witnesses/TanhInterpolationFiber/Main.lean`).

## Quick Build Instructions

In the private development workspace, `lakefile.toml` points `packagesDir` to a local Mathlib cache. For standalone public builds (and the `grad13/coherent-fitting` release), use `lakefile.public.toml` (which fetches standard `mathlib` `v4.35.0` from `leanprover-community`):

```bash
cp lakefile.public.toml lakefile.toml   # required when cloning the private workspace
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

## Modular Package Layout (Strict 5-Layer One-Way DAG)

| Layer / Directory | Scope |
|---|---|
| `Paper.lean` (1 file) | Root umbrella importing the 5-layer theorem cone (`Vanilla`, `Math`, `Assumptions`, `Derived`, `Chapters`, `Witnesses`) |
| Layer 0: `Paper/Vanilla/` (4 files) | Canonical arbitrary-depth `ReLU`/`tanh` MLP (`Activation.lean`, `Model.lean`), finite pool & Softmax cross-entropy (`Loss.lean`), and finite-step mini-batch SGD (`Optimizer.lean`) |
| Layer 0: `Paper/Math/` (101 files) | Assumption-free math foundations: `Core/` (2), `VanillaBounds/` (11, incl. `BackpropCorrectness.lean`, `DiscreteSecant.lean`, `StagePartition.lean`, & `VanillaStageArchitecture` in `SubspaceGeometry.lean`), `Kronecker/` (21), `Spectral/` (3), `Commutator/` (9), `Poincare/` (5), `DynamicEoS/` (11), `Bootstrap/` (11), `Splitting/` (17), `Ratchet/` (11, incl. `VarianceMinibatchMGF` for variance-aware finite-pool minibatch MGF and pair-symmetrized softmax self-damping) |
| Layer 1: `Paper/Assumptions.lean` & `Paper/Assumptions/{A2,A1,A3,A4}/` (10 files) | Thin entrypoint + acyclic 4-assumption DAG (`A2/DistinctMiniBatch` [7], `A1/{LocalSmoothness,StepSize}` [12], `A3/{SmallInitEnvelope,StageSeeds,SmallFullRankInit}` [22], `A4/{Phase0SNR,DataGraphPoincare,DataLaplacian}` [18]; **59 general `VanillaSetting` fields**, **0 proofs**, **0 trajectory/corridor/Grönwall stuffing**, **0 `vanillaCESGDStep` calls**) |
| Layer 2: `Paper/Derived/` (30 files) | Derived Fréchet regularity (`ModelRegularity`, `BackpropLipschitz`), equivariant tube bounds (`EquivariantTube`), commutator Taylor pinch (`CommutatorTaylor`), finite-step tension relaxation & CC-fiber descent (`ConservationBreaking`), Jacobian-frame sensitivity bridge (`FrameSensitivityBridge`), CNN-vs.-MLP quotient-valley dichotomy (`QuotientValleyDichotomy`), relative `(L-1) ↪ L` width–depth bifibration (`RelativeDepthOperator`), `ReLU`/`tanh` Dinh conjugacy & two-sided `tanh` nonlinearity window (`DinhLayerwiseConjugacy`, `TanhDinhConjugacy`, `TanhNonlinearityWindow`), `L ≥ 3` stage sharpening & Shared-Trunk Relay (`MultilayerStageSharpening`, `MultilayerTrunkRelay`), memorization barriers & trichotomy (`StageTubeMemorizationBarrier`, `MemorizationTrichotomy`), origin Softmax expansion (`OriginSoftmaxExpansion`), stage drift & AM-GM barrier retention (`StageDriftDerivation`), `1/n` noisy dilution (`NoisyDilution`), stopped Azuma–Hoeffding tails, population generalization (`TubeGeneralization`), single-trajectory anisotropic valley-to-test margin transfer and memorization non-transfer (`AnisotropicTestTransfer`), and interlocking three-limit no-go trilemma (`InterlockingLimitCollapse`) |
| Layer 3: `Paper/Chapters/` (6 files) | Chapter theorems (`Ch1_KroneckerAndAlignment.lean`–`Ch4_DataPoincare.lean`) and Chapter 5 unified master theorems (`Ch5_CoherentFitting.lean`, `Ch5_CoherentFittingV2.lean`) |
| Layer 4: `Paper/Witnesses/` (20 files) | Shared witness gate & label-free Euclidean valley-graph Poincaré builders (`Common/`, 4 files, incl. `ValleyGraphPoincare`), dual full-rank overparameterized shared-hidden-layer ReLU witnesses with shared-layer single-trajectory Stage Ratchet closure (`SharedStageReLU/`, 12 files: `Model/{SharedStageModel,SharedStageEnvelope,SharedStageCoordinates}`, `Validate/{BoxLogitBounds,BoxSignalBounds,StandingInstantiation}`, `Verifier/{SharedStageVerifier,SharedStageReadout,SharedStageSampleDrift,SharedStageRatchet}`, `WitnessA`, `WitnessB`), balanced full-rank two-stage ReLU with Euclidean valley Dirichlet separation (`FlagshipTwoStageReLU/`, 3 files, incl. `ValleyDirichletSeparation`, `Main.lean`), and stationary CC-fiber tanh (`TanhInterpolationFiber/Main.lean`, 1 file) witnesses |
