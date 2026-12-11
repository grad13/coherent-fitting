# `Paper/` — 5-Layer Lean 4 Architecture (`0 sorry`, Standard Axioms Only)

`Paper/` formalizes *Why Does Deep Learning Generalize? Coherent Fitting* in a strict **one-way 5-layer DAG**
with zero cyclic imports, zero `sorry`/`admit`, and every `.lean` module verified under `[propext, Classical.choice, Quot.sound]`.

## Layer Map

| Layer | Directory | Role |
|---|---|---|
| **0 (Definitions)** | [`Vanilla/`](Vanilla/README.md) | Strictly 4 files defining `VanillaActivation` (`.relu`/`.tanh`), `VanillaParams`, softmax CE loss, and `VanillaSetting` SGD |
| **0 (Math)** | [`Math/`](Math/README.md) | 100 assumption-free math modules (incl. 32-field static `VanillaStageArchitecture`, `StagePartition`, `BackpropCorrectness`, `DiscreteSecant`, `CorridorSupDefs`, `NonDegenerateWitnessGate`, and standalone chapter-section theorems) |
| **1 (Assumptions)** | [`Assumptions/`](Assumptions/README.md) | Single centralized source of assumptions (`A2 → A1 → A3 → A4`, **97** point-`θ` fields + pure `def`s, **0 proofs**, **0 `HasFDerivAt`**, **0 `vanillaCESGDStep` / `noisyMarginStepDiff`**, **0 free `g_pool` / `s_pos_of` oracles**) |
| **2 (Derived)** | [`Derived/`](Derived/README.md) | 20 modules deriving `ModelRegularity`, `BackpropLipschitz`, `EquivariantTube`, `CommutatorTaylor`, `CorridorSupBounds`, `PoolMeanExpectation`, `OneStepDynamics`, `NoisyDilution`, `TubeStay`, `CorridorAzuma`, `MinibatchCorridorAzuma`, `RetentionAzuma`, `NoisyAzumaTail`, `StageHittingUnion`, and `TubeGeneralization` strictly from Layers 0–1 |
| **3 (Chapters)** | [`Chapters/`](Chapters/README.md) | 9 modules: `Ch1`–`Ch5` (`CrossStageRetention`, `TrajectoryUnion`, `Phase0StochBridge`, `ActiveCorridor`) and flagship master theorems (`vanilla_coherent_fitting_four_assumptions`, `vanilla_coherent_fitting_with_active_subEoS`, `vanilla_coherent_fitting_unified_stochastic_trajectory`, `vanilla_coherent_fitting_population_generalization`) |
| **4 (Witnesses)** | [`Witnesses/`](Witnesses/README.md) | Shared toolkit `Common/{Algebra,TwoLayer,Smoothness,Holonomy}/` (14 files) and 4 constructive `.relu`/`.tanh` macro non-vacuity witnesses (`n_samples = 256`, `batchSize = 64`, `η = 1 / 200`: `TwoClassReLU`, `ThreeClassNoisyReLU`, `TwoClassTanh`, and `K = 2, d_in = 2` `TwoStageTanh`) sharing pure `Setting/` + `Validate/` + `Main.lean` and satisfying all 97 Layer-1 fields |

## Top-Level Entrypoint

- `../Paper.lean` re-exports `Math/Core/Base`, `Assumptions`, `Derived/{PointLocal,Trajectory}`, `Chapters/Ch1..Ch5`, `Ch5/ActiveCorridor`, `Witnesses/{Common/Algebra/EuclideanNorms,TwoClassReLU/Main,ThreeClassNoisyReLU/Main,TwoClassTanh/Main,TwoStageTanh/Main}`, and the standalone `Paper.Math.*` chapter-section modules (`README.md` in every `Paper/` directory).
