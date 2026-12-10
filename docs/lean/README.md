# Standalone Lean 4 Formalization (`Paper`)

Machine-checked Lean 4 formalization for:

> **Why Does Deep Learning Generalize? Coherent Fitting**
> Takuo Hamaguchi (2026)

- **Toolchain**: `leanprover/lean4:v4.35.0`
- **Dependencies**: `Mathlib` `v4.35.0` **only** (zero external local dependencies)
- **Verification Status**: **0 `sorry`**, **0 `admit`**, standard foundational axioms only (`propext`, `Classical.choice`, `Quot.sound`)
- **Architecture**: **168 modular `.lean` files** (every file `≤ 600` lines, uniform `README.md` in every directory under `Paper/`) organized in a strict 5-layer one-way DAG (`Paper.lean`, Layer 0 `Paper/Vanilla/` & `Paper/Math/`, Layer 1 `Paper/Assumptions/`, Layer 2 `Paper/Derived/`, Layer 3 `Paper/Chapters/`, Layer 4 `Paper/Witnesses/`)
- **Master Theorem & Witnesses**: `Paper.CoherentFitting.vanilla_coherent_fitting_strict_four_assumptions`, `vanilla_coherent_fitting_with_active_subEoS`, and `vanilla_coherent_fitting_unified_stochastic_trajectory` (unifying Phase 0 and Phase 1–K on the single stochastic trajectory `prefixStochTraj`) in `Paper/Chapters/Ch5_CoherentFitting.lean` (returning the named structure `CoherentFittingTheoremResult`), plus **three** constructive 2-layer logical non-vacuity witnesses covering both `.relu` and `.tanh`: `four_assumptions_nonvacuous_witness` (`Paper/Witnesses/TwoClassReLU/Instance.lean`), `four_assumptions_richer_nonvacuous_witness` (`Paper/Witnesses/ThreeClassNoisyReLU/Instance.lean`), and `four_assumptions_tanh_nonvacuous_witness` / `tanh_witness_unified_stochastic_trajectory` (`Paper/Witnesses/TwoClassTanh/Instance.lean`), sharing `Paper/Witnesses/Common/`.

## Quick Build Instructions

In the private development workspace, `lakefile.toml` points `packagesDir` to a local Orbit Mathlib cache. For standalone public builds (and the `grad13/coherent-fitting` release), use `lakefile.public.toml` (which fetches standard `mathlib` `v4.35.0` from `leanprover-community`):

```bash
cp lakefile.public.toml lakefile.toml   # required when cloning the private workspace
lake exe cache get
LEAN_NUM_THREADS=1 lake --fail-fast build Paper
```

## Modular Package Layout (168 `.lean` Files, Strict 5-Layer One-Way DAG)

| Layer / Directory | `.lean` Files | Scope |
|---|---:|---|
| `Paper.lean` | 1 | Root umbrella importing the 5-layer master theorem cone (`Assumptions`, `Derived`, `Chapters`, `Witnesses`) plus standalone chapter-section modules |
| Layer 0: `Paper/Vanilla/` | 4 | Canonical arbitrary-depth `ReLU`/`tanh` MLP (`Activation.lean`, `Model.lean`), finite pool & Softmax cross-entropy (`Loss.lean`), and finite-step mini-batch SGD (`Optimizer.lean`) |
| Layer 0: `Paper/Math/` (Ch5 transitive core) | 71 | `Core/` (2), `VanillaBounds/` (9, incl. `BackpropCorrectness.lean`, `LipschitzBounds.lean`, `DiscreteSecant.lean`, & static 46-field `VanillaStageArchitecture` in `SubspaceGeometry.lean`), `Kronecker/` (21), `Commutator/ExactCommutator.lean` (1), `Poincare/GraphDirichletPoincare.lean` (1), `DynamicEoS/` (6 core), `Bootstrap/` (7 pulled in by `TubeGeneralization`), `Splitting/` (17), `Ratchet/` (7) |
| Layer 0: `Paper/Math/` (standalone chapter sections) | 24 | Imported directly by `Paper.lean` for accompanying paper sections, **not** required by `vanilla_coherent_fitting_strict_four_assumptions`: `Spectral/` (3), `Commutator/` (8), `Poincare/` (4), `DynamicEoS/` (5), `Bootstrap/` (4) |
| Layer 1: `Paper/Assumptions.lean` & `Paper/Assumptions/{A2,A1,A3,A4}/` | 12 | Thin entrypoint + acyclic 4-assumption directory DAG (`A2/DistinctMiniBatch`, `A1/{LocalSmoothness,StepSize}`, `A3/{SmallInitEnvelope,StageSeeds,SmallFullRankInit}`, `A4/{Phase0SNR,DataGraphPoincare,CrossStageRetention,LocalStepDynamics,DataLaplacian}`; **106 structured fields**, 0 proofs, 5 `README.md`s) |
| Layer 2: `Paper/Derived/` | 10 | Point-local slices & bounds (`PointLocalSlices.lean`, `PointLocal.lean`), orthogonal Jacobian bound (`JacobianOrthogonal.lean`), trajectory stay (`TubeStay.lean`), stopped noisy Azuma tail (`NoisyAzumaTail.lean`), uniform-batch dilution (`NoisyDilution.lean`), stage hitting & coordinate-slice union lifts (`StageUnionLift.lean`, `StageHittingUnion.lean`), tube generalization (`TubeGeneralization.lean`), and umbrella (`Trajectory.lean`) |
| Layer 3: `Paper/Chapters/` | 8 | Chapter theorems (`Ch1_KroneckerAndAlignment.lean`–`Ch4_DataPoincare.lean`), Ch5 helpers (`Ch5/CrossStageRetention.lean`, `Ch5/TrajectoryUnion.lean`, `Ch5/Phase0StochBridge.lean`), and end-to-end master theorems (`Ch5_CoherentFitting.lean`, returning `CoherentFittingTheoremResult`) |
| Layer 4: `Paper/Witnesses/` | 38 | Shared helpers (`Common/`, 4), minimal $K = 1$ 2-layer `.relu` witness (`TwoClassReLU/`, 10), 3-class noisy-label `.relu` witness (`ThreeClassNoisyReLU/`, 12), and 2-class `.tanh` witness (`TwoClassTanh/`, 12) |
| **Total** | **168** | `1 + 4 + (71 + 24) + 12 + 10 + 8 + 38 = 168` |

## Honest Scope, Assumptions & Limitations

1. **Interface Size and Dynamical Assumptions (`106 + 46 = 152` fields)**:
   - Layer 0 `VanillaStageArchitecture` (`Paper/Math/VanillaBounds/SubspaceGeometry.lean`) bundles **46 pure static fields** (nested Kronecker subspaces `U 0 ≤ ... ≤ U K`, `k_copy ≥ 2`, ball `B(θ_ref, R_horizon)`, tube radii `δ_tube`, thresholds `γ₀, γ_mem`, concrete slice indices, `cleanPool` / `noisyPool`, and input norm bound `R_x`), containing zero dynamics inequalities.
   - Layer 0 TCB & discrete secant closure: `Paper/Math/VanillaBounds/BackpropCorrectness.lean` formally proves via `HasDerivAt` that `vanillaBackpropGrad` / `vanillaEuclidMiniBatchCEGrad` equals the exact coordinate partial derivative of Softmax cross-entropy (`vanillaSampleCEGrad_eq_coord_deriv`, `vanillaMiniBatchCEGrad_eq_coord_deriv`) for `.tanh` unconditionally and for `.relu` off kink hyperplanes, while `Paper/Math/VanillaBounds/DiscreteSecant.lean` provides limit-free exact discrete secant identities (`vanillaAct_sub_eq_secant_mul`, `vanillaActSecant_mem_Icc`) and kink-crossing ReLU convexity (`relu_sub_ge_subgrad_mul`).
   - Layer 1 (`A2` 7 + `A1` 18 + `A3` 22 + `A4` 59 = **106 fields**; see [Paper/Assumptions/README.md](Paper/Assumptions/README.md)) supplies the standing assumptions as a **4-group structured 1-step local dynamical interface**. Crucially, several analytical steps are factored into **point-local 1-step dynamical interfaces** and **horizon/dilution budgets** (with `NoisyDilution.lean` and `JacobianOrthogonal.lean` deriving concrete special cases of `hnoisy_exp_dilution` and `hv_M_lip`):
     - `Paper/Assumptions/A1/LocalSmoothness.lean` & `StepSize.lean`: `InSubEoSRegion`, 1-step displacement `hsubEoS_disp`, explicit local Lipschitz constant `L_seg` (`hsubEoS_seg_lip`, with `hcat_L_seg : η_cat * L_seg s ≤ 2` giving the `η²`-cancelling curvature-vs-holonomy condition `hhol_dom : 16 * k_copy² * (L_seg s * D_max s)² < (1 - 1 / k_copy) * (η² * E_min s)`), dynamic EoS ceiling `hsubEoS_dyn_eos`, and 2nd-order holonomy Taylor approximation `hsubEoS_taylor`.
     - `Paper/Assumptions/A4/LocalStepDynamics.lean`: 5 point-local 1-step equations (`hm_dir_step_loc`, `hm_self_step_loc`, `hm_pre_step_loc`, `hs_surv_loc`, `hv_M_lip`).
     - `Paper/Assumptions/A4/DataLaplacian.lean`: explicit worst-case ball and tube horizon budgets (`hTwarm_ball_budget`, `hball_horizon_budget`, `htube_horizon_budget`), `1 / n_samples` noisy-margin dilution (`hnoisy_exp_dilution`), and pool capacity (`hpool_capacity`).
   - Conditional on these 1-step and budget interfaces, `Paper/Derived/` and `Paper/Chapters/Ch5_CoherentFitting.lean` formally prove the multi-step consequences (ball/tube residence, Phase-0 cone alignment, subspace-tube holonomy pinch, Azuma–Hoeffding clean hitting and noisy non-memorization, joint union bound `≥ 1 - (K * δ_stage + δ_noisy)`, Pythagorean stage handoff, `stableRank` confinement, and single-trajectory Phase-0 + Phase-1–K unification in `vanilla_coherent_fitting_unified_stochastic_trajectory`).
2. **Scope of the Non-Vacuity Witnesses (`TwoClassReLU`, `ThreeClassNoisyReLU`, `TwoClassTanh`)**:
   - `four_assumptions_nonvacuous_witness` (`Paper/Witnesses/TwoClassReLU/Instance.lean`), `four_assumptions_richer_nonvacuous_witness` (`Paper/Witnesses/ThreeClassNoisyReLU/Instance.lean`), and `four_assumptions_tanh_nonvacuous_witness` (`Paper/Witnesses/TwoClassTanh/Instance.lean`) are **constructive logical non-vacuity witnesses** (covering both `.relu` and `.tanh`) establishing that all 106 Layer-1 fields and 46 static `VanillaStageArchitecture` fields are simultaneously satisfiable (`0 sorry`). Moreover, `TwoClassTanh` constructively instantiates `vanilla_coherent_fitting_unified_stochastic_trajectory` (`tanh_witness_unified_stochastic_trajectory`) with `InSubEoSRegion := tanhWitnessArch.InHorizonBall` (`InStageActive ⊆ InSubEoSRegion`).
   - All three witnesses are restricted to a single stage (`K = 1`), small step sizes, and small margin increments over `θ₀` (`TwoClassReLU` and `ThreeClassNoisyReLU` remain in a fixed active ReLU sign region avoiding kink crossings, while `TwoClassTanh` uses smooth `.tanh`); they certify logical consistency of the interface rather than serving as generic multi-stage (`K ≥ 2`) nonlinear training trajectories.
3. **Finite-Pool Separation vs. Population Generalization**:
   - `vanilla_coherent_fitting_strict_four_assumptions` establishes **finite-pool clean-vs-noisy margin separation**: high-probability hitting and retention of `arch.cleanPool s` margins simultaneously with sub-threshold noisy margins (`arch.m_noisy_of θ < arch.γ_mem`) on `arch.noisyPool` under `1 / setting.data.n_samples` batch-expectation dilution.
   - `Paper/Derived/TubeGeneralization.lean` (`tube_effective_dim_population_margin_generalization`) complements this by deriving an explicit width-independent population-margin generalization bound `R_pop θ ≤ R_emp θ + ε_conc + 2 * L_risk * L_lip * (δ_tube + ε_net)` from Kronecker tube confinement (`δ_tube`), `explicitEuclideanGridNet`, and `vanillaLogits_lip_on_ball`, taking uniform empirical concentration `hnet_conc` on the finite tube grid net as an explicit hypothesis.
