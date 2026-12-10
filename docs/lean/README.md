# Standalone Lean 4 Formalization (`Paper`)

Machine-checked Lean 4 formalization for:

> **Why Does Deep Learning Generalize? Coherent Fitting**
> Takuo Hamaguchi (2026)

- **Toolchain**: `leanprover/lean4:v4.35.0`
- **Dependencies**: `Mathlib` `v4.35.0` **only** (zero external local dependencies)
- **Verification Status**: **0 `sorry`**, **0 `admit`**, standard foundational axioms only (`propext`, `Classical.choice`, `Quot.sound`)
- **Architecture**: **162 modular `.lean` files** (every file `≤ 600` lines, uniform `README.md` in every directory under `Paper/`) organized in a strict 5-layer one-way DAG (`Paper.lean`, Layer 0 `Paper/Vanilla/` & `Paper/Math/`, Layer 1 `Paper/Assumptions/`, Layer 2 `Paper/Derived/`, Layer 3 `Paper/Chapters/`, Layer 4 `Paper/Witnesses/`)
- **Master Theorem & Witnesses**: `Paper.CoherentFitting.vanilla_coherent_fitting_strict_four_assumptions` (and trajectory-connected `vanilla_coherent_fitting_with_active_subEoS`) in `Paper/Chapters/Ch5_CoherentFitting.lean` (returning the named structure `CoherentFittingTheoremResult`), plus **three** constructive 2-layer logical non-vacuity witnesses covering both `.relu` and `.tanh`: `four_assumptions_nonvacuous_witness` (`Paper/Witnesses/TwoClassReLU/Instance.lean`), `four_assumptions_richer_nonvacuous_witness` (`Paper/Witnesses/ThreeClassNoisyReLU/Instance.lean`), and `four_assumptions_tanh_nonvacuous_witness` (`Paper/Witnesses/TwoClassTanh/Instance.lean`), sharing `Paper/Witnesses/Common/`.

## Quick Build Instructions

In the private development workspace, `lakefile.toml` points `packagesDir` to a local Orbit Mathlib cache. For standalone public builds (and the `grad13/coherent-fitting` release), use `lakefile.public.toml` (which fetches standard `mathlib` `v4.35.0` from `leanprover-community`):

```bash
cp lakefile.public.toml lakefile.toml   # required when cloning the private workspace
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

## Modular Package Layout (162 `.lean` Files, Strict 5-Layer One-Way DAG)

| Layer / Directory | `.lean` Files | Scope |
|---|---:|---|
| `Paper.lean` | 1 | Root umbrella importing the 5-layer master theorem cone (`Assumptions`, `Derived`, `Chapters`, `Witnesses`) plus standalone chapter-section modules |
| Layer 0: `Paper/Vanilla/` | 4 | Canonical arbitrary-depth `ReLU`/`tanh` MLP (`Activation.lean`, `Model.lean`), finite pool & Softmax cross-entropy (`Loss.lean`), and finite-step mini-batch SGD (`Optimizer.lean`) |
| Layer 0: `Paper/Math/` (Ch5 transitive core) | 62 | `Core/` (2), `VanillaBounds/` (7, incl. static 46-field `VanillaStageArchitecture` in `SubspaceGeometry.lean` & `LipschitzBounds.lean`), `Kronecker/` (21), `Commutator/ExactCommutator.lean` (1), `Poincare/GraphDirichletPoincare.lean` (1), `DynamicEoS/` (6 core), `Splitting/` (17), `Ratchet/` (7) |
| Layer 0: `Paper/Math/` (standalone chapter sections) | 31 | Imported directly by `Paper.lean` for accompanying paper sections, **not** required by `vanilla_coherent_fitting_strict_four_assumptions`: `Spectral/` (3), `Commutator/` (8), `Poincare/` (4), `DynamicEoS/` (5), `Bootstrap/` (11) |
| Layer 1: `Paper/Assumptions.lean` & `Paper/Assumptions/{A2,A1,A3,A4}/` | 12 | Thin entrypoint + acyclic 4-assumption directory DAG (`A2/DistinctMiniBatch`, `A1/{LocalSmoothness,StepSize}`, `A3/{SmallInitEnvelope,StageSeeds,SmallFullRankInit}`, `A4/{Phase0SNR,DataGraphPoincare,CrossStageRetention,LocalStepDynamics,DataLaplacian}`; **93 minimal fields**, 0 proofs, 5 `README.md`s) |
| Layer 2: `Paper/Derived/` | 7 | Point-local slices & bounds (`PointLocalSlices.lean`, `PointLocal.lean`), trajectory stay (`TubeStay.lean`), stopped noisy Azuma tail (`NoisyAzumaTail.lean`), stage hitting & coordinate-slice union lifts (`StageUnionLift.lean`, `StageHittingUnion.lean`), and umbrella (`Trajectory.lean`) |
| Layer 3: `Paper/Chapters/` | 7 | Chapter theorems (`Ch1_KroneckerAndAlignment.lean`–`Ch4_DataPoincare.lean`), Ch5 helpers (`Ch5/CrossStageRetention.lean`, `Ch5/TrajectoryUnion.lean`), and end-to-end master theorem (`Ch5_CoherentFitting.lean`, returning `CoherentFittingTheoremResult`) |
| Layer 4: `Paper/Witnesses/` | 38 | Shared helpers (`Common/`, 4), minimal $K = 1$ 2-layer `.relu` witness (`TwoClassReLU/`, 10), 3-class noisy-label `.relu` witness (`ThreeClassNoisyReLU/`, 12), and 2-class `.tanh` witness (`TwoClassTanh/`, 12) |
| **Total** | **162** | `1 + 4 + (62 + 31) + 12 + 7 + 7 + 38 = 162` |

## Honest Scope, Assumptions & Limitations

1. **Interface Size and Dynamical Assumptions (`93 + 46 = 139` fields)**:
   - Layer 0 `VanillaStageArchitecture` (`Paper/Math/VanillaBounds/SubspaceGeometry.lean`) bundles **46 pure static fields** (nested Kronecker subspaces `U 0 ≤ ... ≤ U K`, `k_copy ≥ 2`, ball `B(θ_ref, R_horizon)`, tube radii `δ_tube`, thresholds `γ₀, γ_mem`, concrete slice indices, `cleanPool` / `noisyPool`, and input norm bound `R_x`), containing zero dynamics inequalities.
   - Layer 1 (`A2` 7 + `A1` 15 + `A3` 22 + `A4` 49 = **93 fields**; see [Paper/Assumptions/README.md](Paper/Assumptions/README.md)) supplies the standing assumptions. Crucially, several difficult analytical steps are factored into **point-local 1-step dynamical interfaces** and **horizon/dilution budgets**:
     - `Paper/Assumptions/A1/LocalSmoothness.lean`: `InSubEoSRegion`, 1-step displacement `hsubEoS_disp`, `2/η`-segment Lipschitzness `hsubEoS_seg_lip`, dynamic EoS ceiling `hsubEoS_dyn_eos`, and 2nd-order holonomy Taylor approximation `hsubEoS_taylor`.
     - `Paper/Assumptions/A4/LocalStepDynamics.lean`: 5 point-local 1-step equations (`hm_dir_step_loc`, `hm_self_step_loc`, `hm_pre_step_loc`, `hs_surv_loc`, `hv_M_lip`).
     - `Paper/Assumptions/A4/DataLaplacian.lean`: explicit worst-case ball and tube horizon budgets (`hTwarm_ball_budget`, `hball_horizon_budget`, `htube_horizon_budget`), `1 / n_samples` noisy-margin dilution (`hnoisy_exp_dilution`), and pool capacity (`hpool_capacity`).
   - Conditional on these 1-step and budget interfaces, `Paper/Derived/` and `Paper/Chapters/Ch5_CoherentFitting.lean` formally prove the multi-step consequences (ball/tube residence, Phase-0 cone alignment, subspace-tube holonomy pinch, Azuma–Hoeffding clean hitting and noisy non-memorization, joint union bound `≥ 1 - (K * δ_stage + δ_noisy)`, Pythagorean stage handoff, and `stableRank` confinement) in `CoherentFittingTheoremResult`.
2. **Scope of the Non-Vacuity Witnesses (`TwoClassReLU`, `ThreeClassNoisyReLU`, `TwoClassTanh`)**:
   - `four_assumptions_nonvacuous_witness` (`Paper/Witnesses/TwoClassReLU/Instance.lean`), `four_assumptions_richer_nonvacuous_witness` (`Paper/Witnesses/ThreeClassNoisyReLU/Instance.lean`), and `four_assumptions_tanh_nonvacuous_witness` (`Paper/Witnesses/TwoClassTanh/Instance.lean`) are **constructive logical non-vacuity witnesses** (covering both `.relu` and `.tanh`) establishing that all Layer-1 fields and 46 static `VanillaStageArchitecture` fields are simultaneously satisfiable (`0 sorry`).
   - Both witnesses are restricted to a single stage (`K = 1`), a fixed active ReLU sign region (all hidden pre-activations remain strictly positive across the horizon ball, avoiding ReLU kink crossings), and small step sizes / small margin increments over `θ₀`; they certify logical consistency of the interface rather than serving as generic multi-stage (`K ≥ 2`) nonlinear training trajectories.
3. **Finite-Pool Separation vs. Population Generalization**:
   - `vanilla_coherent_fitting_strict_four_assumptions` establishes **finite-pool clean-vs-noisy margin separation**: high-probability hitting and retention of `arch.cleanPool s` margins simultaneously with sub-threshold noisy margins (`arch.m_noisy_of θ < arch.γ_mem`) on `arch.noisyPool` under `1 / setting.data.n_samples` batch-expectation dilution. It does **not** formalize an out-of-sample population-risk generalization bound over an unseen test distribution.
