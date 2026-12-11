# `Paper/Witnesses/` — Layer 4: Constructive Non-Vacuity Witnesses

Constructive Lean 4 witnesses proving that the purified Layer 0 (`VanillaStageArchitecture`, 32 static fields) and Layer 1 (`A1`–`A4`, 97 point-`θ` assumption fields; **zero** `vanillaCESGDStep` calls, **zero** `HasFDerivAt` fields, and **zero** free `g_pool` / `s_pos_of` oracles) are jointly satisfiable on concrete macro `VanillaSetting` instances (`n_samples = 256`, `batchSize = 64`, `η = 1 / 200`, `NonDegenerateWitnessGate`) with **0 `sorry`**, **0 warnings**, and standard foundational axioms only.

## Strict 4-Layer Witness DAG Contract (Mechanically Enforced)

Every witness directory obeys the strict one-way DAG:

```text
Layer 0: Common/{Algebra, TwoLayer, Smoothness, Holonomy}/
           │  (generic shared toolkit only; 0 witness-specific code; never imports any witness)
           ▼
Layer 1: <Witness>/Setting/{Model, Dataset, InitialWeights}.lean
           │  (pure def/abbrev definitions ONLY; 0 lemmas/theorems; never imports Validate/ or Main)
           ▼
Layer 2: <Witness>/Validate/{Corridor → Dynamics  |  Base → (Margin ∥ Commutator) → Records}/
           │  (single-responsibility validation modules; 0 generic lemmas; never imports Main or sibling witnesses)
           ▼
Layer 3: <Witness>/Main.lean
              (final non-vacuity & unified trajectory theorems instantiating Ch5_CoherentFitting)
```

## Directory Structure

| Sub-Directory | Layout / Files | Summary |
|---|---|---|
| [`Common/`](Common/README.md) | `14` files (`Algebra/`, `TwoLayer/`, `Smoothness/`, `Holonomy/`) | Shared witness toolkit (`AzumaHorizonBounds`, `ClusterPoolSums`, `WitnessAssumptionBuilders`, etc.; 0 witness-specific definitions) |
| [`TwoClassReLU/`](TwoClassReLU/README.md) | `Setting/` (3) + `Validate/` (6) + `Main.lean` (`10` files) | `1 → 2 → 2` `.relu` macro witness (`n_samples = 256`, `batchSize = 64`, `K = 1`, `η = 1 / 200`, nonempty noisy pool); proves `NonDegenerateWitnessGate`, `four_assumptions_nonvacuous_witness`, and `twoClassReLU_unified_stochastic_trajectory` |
| [`ThreeClassNoisyReLU/`](ThreeClassNoisyReLU/README.md) | `Setting/` (3) + `Validate/` (8) + `Main.lean` (`12` files) | `1 → 2 → 3` `.relu` macro witness with label noise (`n_samples = 256`, `batchSize = 64`, `K = 1`, `η = 1 / 200`, nonempty noisy pool); proves `NonDegenerateWitnessGate`, `threeClassNoisyReLU_nonvacuous_witness` (`four_assumptions_richer_nonvacuous_witness`), and `threeClassNoisyReLU_unified_stochastic_trajectory` |
| [`TwoClassTanh/`](TwoClassTanh/README.md) | `Setting/` (3) + `Validate/` (10) + `Main.lean` (`14` files) | `2 → 2 → 2` smooth `.tanh` 3-cluster macro witness (`n_samples = 256`, `batchSize = 64`, `K = 1`, `η = 1 / 200`, `ξ_bar = 229 / 40000 > 0`, nonempty noisy pool); proves `NonDegenerateWitnessGate`, `twoClassTanh_nonvacuous_witness`, and `twoClassTanh_unified_stochastic_trajectory` |
| [`TwoStageTanh/`](TwoStageTanh/README.md) | `Setting/` (3) + `Validate/` (10) + `Main.lean` (`14` files) | Non-degenerate 2-stage `.tanh` macro witness (`K = 2`, `d_in = 2`, `n_samples = 1024`, `batchSize = 512`, `η = 1 / 200`, `ξ_bar = 207 / 10000 > 0`); proves `NonDegenerateWitnessGate`, `two_stage_dim2_tanh_nonvacuous_witness`, and `ts_unified_stochastic_trajectory` |
