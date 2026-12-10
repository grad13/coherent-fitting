module

public import Paper.Assumptions.A3.SmallFullRankInit

/-!
# Paper.Assumptions.A4.Phase0SNR — Phase-0 Directional Alignment SNR Sub-Assumption (A4a)

Directional gain lower bound `a_min` and orthogonal residual cap `ξ_bar` on `arch.InHorizonBall`
(`Phase0SNR`, 6 fields; `0 ≤ ξ_bar` is derived in Layer 2 from `hξ_ub` at `θ₀`).
Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A4a: Phase-0 Directional Alignment Signal-to-Noise (`Phase0SNR`)**. -/
structure Phase0SNR
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    (A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀) where
  a_min : ℝ
  ξ_bar : ℝ
  ha_min_pos : 0 < a_min
  hphase0_snr : ξ_bar < A3.γ_target * a_min * ‖arch.b_coh‖
  ha_gain_lb : ∀ (j : Fin arch.k_copy) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ → a_min ≤ arch.a_gain_loc j θ B
  hξ_ub : ∀ (j : Fin arch.k_copy) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InHorizonBall θ → ‖arch.ξ_loc j θ B‖ ≤ ξ_bar

end
end
end Paper.CoherentFitting
