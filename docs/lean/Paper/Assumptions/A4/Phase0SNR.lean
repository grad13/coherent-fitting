module

public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Math.VanillaBounds.CorridorSupDefs

/-!
# Paper.Assumptions.A4.Phase0SNR — Phase-0 Directional Alignment SNR Sub-Assumption (A4a)

Directional gain lower bound `a_min` and orthogonal residual cap `ξ_bar` on the **full-pool**
first-layer unit gradient (`vanillaFirstLayerUnitPoolGrad`, via `poolAGainLoc` / `poolXiLoc`) across
`arch.InAllCorridors θ` (`Phase0SNR`, 6 fields; `0 ≤ ξ_bar` is derived in Layer 2 from `hξ_ub` at
`θ₀`, and `PoolMeanExpectation.expect_firstLayerUnitGrad_eq_pool` connects it to `𝔼_B`).
Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- Pool-mean orthogonal-projection scalar coherent gain `poolAGainLoc` using
`-vanillaFirstLayerUnitPoolGrad`. -/
def poolAGainLoc (setting : VanillaSetting) {k_copy : ℕ}
    (copy0 : Fin k_copy → Fin (setting.model.widths 1))
    (b_coh : EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (j : Fin k_copy) (θ : VanillaParams setting.model) : ℝ :=
  inner ℝ (-vanillaFirstLayerUnitPoolGrad setting (copy0 j) θ) b_coh / ‖b_coh‖ ^ 2

/-- Pool-mean orthogonal-projection drift residual `poolXiLoc` using
`-vanillaFirstLayerUnitPoolGrad`. -/
def poolXiLoc (setting : VanillaSetting) {k_copy : ℕ}
    (copy0 : Fin k_copy → Fin (setting.model.widths 1))
    (b_coh : EuclideanSpace ℝ (Fin (setting.model.widths 0)))
    (j : Fin k_copy) (θ : VanillaParams setting.model) :
    EuclideanSpace ℝ (Fin (setting.model.widths 0)) :=
  -vanillaFirstLayerUnitPoolGrad setting (copy0 j) θ -
    poolAGainLoc setting copy0 b_coh j θ • b_coh

/-- **A4a: Phase-0 Directional Alignment Signal-to-Noise (`Phase0SNR`, 6 fields)**. -/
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
  ha_gain_lb : ∀ (j : Fin arch.k_copy) (θ : VanillaParams setting.model),
    arch.InAllCorridors θ →
    (∀ s : Fin K, arch.stageMarginObs s θ < arch.γ₀) →
    a_min ≤ poolAGainLoc setting arch.unitIdx arch.b_coh j θ
  hξ_ub : ∀ (j : Fin arch.k_copy) (θ : VanillaParams setting.model),
    arch.InAllCorridors θ → ‖poolXiLoc setting arch.unitIdx arch.b_coh j θ‖ ≤ ξ_bar

end
end
end Paper.CoherentFitting
