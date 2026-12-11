# `Paper/Witnesses/TwoStageTanh/`

Macro `2 → 4 → 3` 2-stage 3-class `.tanh` witness (`n_samples = 1024`, `batchSize = 512`, `K = 2`, `η = 1 / 200`, `R_par = 24`, `δ_tube = ![1/100, 1/100, 1/50]`, `ξ_bar = 207 / 10000 > 0`, noisy support `{1021, 1022, 1023}` with `tsNoisyPool = {1023}`, `T_total ≤ 136`, `tails ≤ 1 / 2`; proves `tsWitness_tails_le_half`, `tsWitness_nonDegenerateGate`, `ts_master_result`, `two_stage_dim2_tanh_nonvacuous_witness`, and `ts_unified_stochastic_trajectory`).

## Strict 4-Layer Witness DAG

`Common/` → [`Setting/`](Setting/README.md) (`Model.lean`, `Dataset.lean`, `InitialWeights.lean` — pure definitions, **0** lemmas) → [`Validate/`](Validate/README.md) ([`Corridor/`](Validate/Corridor/README.md) → [`Dynamics/`](Validate/Dynamics/README.md)) → [`Main.lean`](Main.lean).
