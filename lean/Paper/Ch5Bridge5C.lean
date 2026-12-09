module

public import Paper.Ch5.StageSplitting.TwoStageSplitting
public import Paper.Ch5.StageSplitting.CapacityRelease
public import Paper.Ch5.StageSplitting.DiscreteClosureAndMulticlass
public import Paper.Ch5.StageSplitting.CrossStageInterference

/-!
# Chapter 5 Bridge 5C — Dynamic Stage-Splitting (`F_{π_k} → F_{π_{k+1}}`) and Dynamic `τ_k` Capacity Release

Standalone Lean 4 formalisation (importing only `Paper.Shared` and Mathlib) of:
1. Dynamic stage-splitting across nested Kronecker strata:
   - `trajectory_trapped_in_stratum_of_zero_seed`: exact symmetry obstruction when `ε₀ = 0`
   - `relu_transverse_eigenmode_update`: exact 2-way ReLU transverse eigenmode update with zero remainder
   - `ce_notch_retention_uniform` & `ce_post_saturation_gradient_dominance`
   - `ampSteps`, `ampSteps_spec`, `ampSteps_le`
   - `two_stage_dynamic_splitting` & `k_stage_dynamic_splitting_chain`
   - `squared_loss_splitting_converse`: sharp squared-loss converse
2. Cross-Entropy Fisher-Envelope Bounds & Dynamic `τ_k` Capacity Release
   (`ce_fisher_weight_le_exp_neg`, `ce_fisher_weight_le_four_exp_neg_mul_at_zero`,
   `ce_saturation_releases_tau_ceiling`):
   Because `p(0)(1 - p(0)) = 1/4` at `γ = 0`, `p(γ)(1 - p(γ)) ≤ exp(-|γ|)` bounds Fisher
   curvature relative to the unattenuated (`p(1 - p) ↦ 1`) Jacobian reference envelopes `\bar{λ}_w`
   and `\bar{E}_0` (equivalently `p(γ)(1 - p(γ)) ≤ 4 * exp(-|γ|) * p(0)(1 - p(0))` relative to
   `γ = 0`). Margin saturation `γ ≥ γ₀ > 0` attenuates `\bar{λ}_w` to `λ_w(t) ≤ exp(-γ₀) * \bar{λ}_w`
   and `\bar{E}_0` to `E₀(t) ≤ exp(-2 * γ₀) * \bar{E}_0`, releasing the EoS ceiling by at least
   `exp(γ₀) > 1` and the discrete-holonomy `τ_k` ceiling by at least `exp(2 * γ₀ / 3) > 1`.
3. Inductive `K`-Stage Coherent Fitting & Noisy-Label Hitting-Time Separation
   (`k_stage_coherent_fitting_and_noisy_separation`,
   `k_stage_coherent_fitting_canonical_window`):
   Operating within the non-catapult local tubular stability step-size envelope `0 < η < η_cat`
   (so finite-step EoS–holonomy tightening holds on `(η_cross, η_cat)` rather than `η → ∞`),
   proves by induction on `s ≤ K` (without smuggled crossing-time hypotheses or unused parameters)
   that each stage `s < K` reaches `γ_s ≥ γ₀` at `T_{s+1} = ∑_{j ≤ s} ΔT_j`, releases its CE
   Fisher weight `≤ exp(-γ₀)` to expand stage `(s + 1)`'s `τ_k` ceiling, and—whenever
   `∑_{s < K} (γ₀ / α_s) < (γ_mem - γ_noisy(0)) / β_noisy`—opens a non-empty generalization window
   `[T_K, T_mem)` on which all `K` coherent stages are fitted while noisy labels remain unmemorized.
-/
