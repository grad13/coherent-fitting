# `Paper/Witnesses/` — Layer 4: Constructive Non-Degenerate Witnesses

Constructive Lean 4 witnesses proving that the four general standing assumptions (`(A1)–(A4)`) and concrete multistage condensation / stationary CC-fiber dissipation conditions are jointly satisfiable on balanced macro instances (`n_samples = 256`, `batchSize = 64`, `η = 1 / 200`, `NonDegenerateWitnessGate_v2`) with genuinely full-rank initialization, distinct mini-batches (`B₁ ≠ B₂`), positive data-graph Poincaré gap `lam_in = 256²`, **0 `sorry`**, **0 warnings**, and standard foundational axioms only.

## Directory Structure

| Sub-Directory | Files | Summary |
|---|---|---|
| [`Common/`](Common/README.md) | `3` files (`NonDegenerateWitnessGateV2.lean`, `Algebra/ClusterPoolSums.lean`, `TwoLayer/CompleteGraphPoincare.lean`) | Quantitative macro non-degeneracy gate, prototype-cluster sums, and complete-graph `DataGraphPoincare` spectral-gap builder |
| [`FlagshipTwoStageReLU/`](FlagshipTwoStageReLU/README.md) | `Main.lean` | Balanced `84:84:84 + 4` noisy 3-class two-stage `.relu` witness with full-rank initial hidden weights (`flagshipW0_four_linearIndependent`, `flagshipW0_span_eq_top` in `ℝ⁴`), distinct mini-batches & CE gradients, `lam_in = 256²`, and joint single-trajectory condensation probability `≥ 0.8971` (`flagship_relu_balanced_nonvacuous_witness`) |
| [`TanhInterpolationFiber/`](TanhInterpolationFiber/README.md) | `Main.lean` | Balanced `126:126 + 4` noisy stationary CC-fiber `.tanh` witness proving strict tangent implicit gradient regularization dissipation (`fiber_tangent_dissipation`) and `NonDegenerateWitnessGate_v2` (`witness_gate_v2`) |
