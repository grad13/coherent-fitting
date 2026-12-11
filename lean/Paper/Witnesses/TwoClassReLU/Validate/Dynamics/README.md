# `Paper/Witnesses/TwoClassReLU/Validate/Dynamics/`

Layer 2b — Phase-0 alignment, complete-graph Poincaré signal, box-cone and margin drift bounds, and concrete standing assumptions `(A1)`–`(A4)` for `TwoClassReLU`.

| File | Lines | Responsibility |
|---|---|---|
| [`ConeAndPhase0Drift.lean`](ConeAndPhase0Drift.lean) | 515 | Corridor exponential/softmax bounds, `Phase0SNR` (`a_min = 3/25`, `ξ_bar = 0`), unit dual direction `witnessUDir` & `hcoh_sig` (`β_s = 41/50`), and linear box-cone step/affine drift (`G_cone = 1`, `Δ_cone_eff = 1/50`) |
| [`MarginAndNoisyDrift.lean`](MarginAndNoisyDrift.lean) | 258 | Clean entry margin floor (`m_entry = 253/500`), explicit bilinear 1-step affine stage/retention lower bounds (`M_buf = 71/100`, `μ_ret = 1`), and `1 / n_samples` noisy-margin affine dilution (`noisy_support = {255}`) |
| [`StandingRecords.lean`](StandingRecords.lean) | 325 | Concrete `nonvacuousWitnessA2`, `nonvacuousWitnessA1`, `nonvacuousWitnessA3`, horizon/tube budgets (`totalSteps ≤ 100`, `T_warm ≤ 668`, `R_par = 10`), and `nonvacuousWitnessA4` |
