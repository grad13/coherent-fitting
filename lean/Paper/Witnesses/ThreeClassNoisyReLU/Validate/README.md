# `Paper/Witnesses/ThreeClassNoisyReLU/Validate/` — Layer 2: Condition Validation

Validates the standing conditions on `Setting/` for `ThreeClassNoisyReLU` following the strict one-way DAG `Corridor/ → Dynamics/` (zero generic lemmas; zero imports of `Main.lean` or sibling witnesses).

| Sub-Directory | Files | Responsibility |
|---|---|---|
| `Corridor/` | 3 | Layer 2a — Concrete `VanillaStageArchitecture` (`witness2Arch`, `R_par = 12`, `δ_tube = 1/100`, `γ₀ = 3/4`), closed-form 3-class backprop unpacking & segment smoothness (`witness2_hseg_smooth`), and tight corridor supremum bounds (`G_corridor_sup ≤ 871/500`, `κ_hit_sup 0 ≤ 2339/1000`, `κ_pre_sup 0 ≤ 2633/1000`, `L_noisy_sup ≤ 3559/1000`, `L_trans_sup 0 ≤ 1463/250`, `M_frob_sq_sup`). |
| [`Dynamics/`](Dynamics/README.md) | 3 | Layer 2b — Phase-0 SNR, Poincaré `witness2_hcoh_sig`, box-cone/stage/noisy affine drift bounds, horizon/tube stay budgets (`totalSteps ≤ 58`), and standing-assumption records `witness2A1`–`witness2A4`. |
