# `Paper/Witnesses/ThreeClassNoisyReLU/Validate/Dynamics/`

Layer 2b — Phase-0 alignment, complete-graph Poincaré signal, box-cone and margin drift bounds, and concrete standing assumptions `(A1)`–`(A4)` for `ThreeClassNoisyReLU`.

| File | Responsibility |
|---|---|
| [`CorridorProbBounds.lean`](CorridorProbBounds.lean) | Quarter-angle `Real.exp` Taylor bounds, corridor softmax probability bounds, `Phase0SNR` (`a_min = 1543/10000`, `ξ_bar = 0`), unit dual direction `witness2UDir`, and `witness2_hcoh_sig` (`β_s = 1269/1000`) |
| [`ConeAndPhase0Drift.lean`](ConeAndPhase0Drift.lean) | Re-exports `CorridorProbBounds` and proves 26-face linear box-cone step/affine drift (`witness2ConeDrift`, `witness2ConeDelta`, `G_cone = 1`, `Δ_cone_eff = 827/50000`, `T ≤ 58`) |
| [`MarginAndNoisyDrift.lean`](MarginAndNoisyDrift.lean) | Clean entry margin floor (`m_entry = 5663/10000`), explicit bilinear 1-step affine stage/retention lower bounds (`M_buf = 3/4`, `μ_ret = 1269/1000`), and `1 / n_samples` noisy-margin affine dilution (`noisy_support = {255}`, `c_curv_noisy = 51/10000`) |
| [`StandingRecords.lean`](StandingRecords.lean) | Concrete `witness2A2`, `witness2A1`, `witness2A3`, horizon/tube budgets (`totalSteps ≤ 58`, `T_warm ≤ 918`, `R_par = 12`, `δ_stage = 1/16`), and `witness2A4` |
