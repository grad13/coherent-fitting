# `Paper/Witnesses/TwoClassReLU/`

`1 → 2 → 2` `.relu` witness (`n_samples = 256`, `batchSize = 64`, `K = 1`, `k_copy = 2`, `η = 1 / 200`, `R_par = 10`) (`10` `.lean` files total; proves `nonvacuousWitness_tails_le_half`, `nonvacuousWitness_nonDegenerateGate`, `four_assumptions_nonvacuous_witness`, and `twoClassReLU_unified_stochastic_trajectory`).

## Strict 4-Layer Witness DAG

`Common/` → [`Setting/`](Setting/README.md) (`Model.lean`, `Dataset.lean`, `InitialWeights.lean` — pure definitions, **0** lemmas) → [`Validate/`](Validate/README.md) ([`Corridor/`](Validate/Corridor/README.md) → [`Dynamics/`](Validate/Dynamics/README.md)) → [`Main.lean`](Main.lean).
