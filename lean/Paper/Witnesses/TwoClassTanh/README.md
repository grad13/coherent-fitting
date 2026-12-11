# `Paper/Witnesses/TwoClassTanh/`

Macro `2 → 2 → 2` `.tanh` witness (`n_samples = 256`, `batchSize = 64`, `K = 1`, `η = 1 / 200`, `ξ_bar = 229 / 40000 > 0`, `1` noisy sample `{255}`) (`14` `.lean` files total; proves `tanhWitness_tails_le_half`, `tanhWitness_nonDegenerateGate`, `twoClassTanh_nonvacuous_witness`, and `twoClassTanh_unified_stochastic_trajectory`).

## Strict 4-Layer Witness DAG

`Common/` → [`Setting/`](Setting/README.md) (`Model.lean`, `Dataset.lean`, `InitialWeights.lean` — pure definitions, **0** lemmas) → [`Validate/`](Validate/README.md) ([`Corridor/`](Validate/Corridor/README.md) → [`Dynamics/`](Validate/Dynamics/README.md)) → [`Main.lean`](Main.lean).
