# `Paper/Witnesses/ThreeClassNoisyReLU/`

`1 → 2 → 3` `.relu` witness with label noise (`n_samples = 256`, `batchSize = 64`, `K = 1`, `k_copy = 2`, `η = 1 / 200`, `R_par = 12`, `γ₀ = 3 / 4`, `δ_stage = 1 / 16`) (`12` `.lean` files total; proves `witness2_tails_le_half`, `witness2_nonDegenerateGate`, `threeClassNoisyReLU_nonvacuous_witness` / `four_assumptions_richer_nonvacuous_witness`, and `threeClassNoisyReLU_unified_stochastic_trajectory`).

## Strict 4-Layer Witness DAG

`Common/` → [`Setting/`](Setting/README.md) (`Model.lean`, `Dataset.lean`, `InitialWeights.lean` — pure definitions, **0** lemmas) → [`Validate/`](Validate/README.md) ([`Corridor/`](Validate/Corridor/README.md) → [`Dynamics/`](Validate/Dynamics/README.md)) → [`Main.lean`](Main.lean).
