# `Paper/Witnesses/TwoClassReLU/Validate/` — Layer 2: Condition Validation

Validates the standing conditions on `Setting/` for `TwoClassReLU` following the strict one-way DAG `Corridor/ → Dynamics/` (zero generic lemmas; zero imports of `Main.lean` or sibling witnesses).

| Sub-Directory | Files | Responsibility |
|---|---|---|
| [`Corridor/`](Corridor/README.md) | 3 | Layer 2a — Concrete `VanillaStageArchitecture` (`nonvacuousWitnessArch`, `R_par = 10`, `δ_tube = 1/100`), closed-form backprop unpacking & segment smoothness (`witness_hseg_smooth`), and tight corridor supremum bounds (`G_corridor_sup`, `κ_hit_sup`, `κ_pre_sup`, `L_noisy_sup`, `L_trans_sup`, `M_frob_sq_sup`). |
| [`Dynamics/`](Dynamics/README.md) | 3 | Layer 2b — Phase-0 SNR, Poincaré `hcoh_sig`, box-cone/stage/noisy affine drift bounds, horizon/tube stay budgets (`totalSteps ≤ 100`), and standing-assumption records `nonvacuousWitnessA1`–`nonvacuousWitnessA4`. |
