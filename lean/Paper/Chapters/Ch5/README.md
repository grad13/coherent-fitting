# `Paper/Chapters/Ch5/` — Chapter 5 Modular Proof Components

Splits the modular Chapter 5 proof components out of [`../Ch5_CoherentFitting.lean`](../README.md) so
every file remains strictly `≤ 600` lines while preserving clean single-responsibility boundaries.

## Files (4)

| File | Lemma | Role |
|---|---|---|
| `CrossStageRetention.lean` | `ch5_cross_stage_retention_and_multiclass` | Derives `0 ≤ A4.G_Δ s` at `θ₀` (via `A4_G_Δ_nn` / `A3.hθ0_corridor`), proves `VanillaActivation` cross-stage notch retention and multiclass Softmax Hessian attenuation `(C4)` |
| `TrajectoryUnion.lean` | `ch5_trajectory_hitting_dilution_and_handoff` | Combines `stage_hitting_and_retention_of_prefix`, `noisy_azuma_hoeffding_fail_prob_le` (`A4.L_noisy_ball`), `stage_noHit_lift_prob_le`, `prefixStochTraj_inStageActive` (`A4.TubeStayInv`), and `pythagorean_stage_handoff_strict_contraction` into `(C5)` |
| `Phase0StochBridge.lean` | `ch5_phase0_on_prefixStochTraj` | Bridges Phase-0 Sub-EoS envelope invariance and cone alignment directly onto the single stochastic trajectory `prefixStochTraj` |
| `ActiveCorridor.lean` | `InActiveCorridor`, `prefixStochTraj_inActiveCorridor` | Formalizes phase-indexed active corridor residence (`InStageActive ∧ InSubEoSRegion ∧ 0 < arch.s_pos_of ∧` forward cone alignment) along `prefixStochTraj` for `T_warm ≤ t ≤ A4.totalSteps + 2`, excluding the origin saddle and reversed-sign quadrants |
