module

public import Paper.Assumptions.A1.LocalSmoothness

/-!
# Paper.Assumptions.A1.StepSize — Standing Assumption (A1)

Non-catapult step size (`0 < η < η_cat`, `η_cat * lam_w ≤ 2`, additive Taylor dominance
`hhol_dom`) extending `Paper.Assumptions.A1.LocalSmoothness` (7 + 5 = 12 fields total).
`D_max` is derived as a pure `def` (`setting.opt.η * arch.derivedStepGradCap`).
Depends only on Layer 0 + `A2`. Contains **zero** proofs. See `Paper/Assumptions/A1/README.md`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Standing Assumption (A1): Non-Catapult Step Size (`0 < η < η_cat`) & Sub-EoS Regularity**:
Extends `LocalSmoothness` (7 fields) with 5 step-size and additive Taylor dominance fields
(12 fields total). -/
structure StandingAssumption1_StepSize
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    extends LocalSmoothness setting arch A2 where
  η_cat : ℝ
  hη_pos : 0 < setting.opt.η
  hη_lt_cat : setting.opt.η < η_cat
  hcat_subEoS : ∀ s : Fin K, η_cat * lam_w s ≤ 2
  hhol_dom : ∀ s : Fin K,
    (2 * (arch.k_copy : ℝ) * R_taylor s / Real.sqrt (A2.E_min s)) ^ 2 <
      1 - 1 / (arch.k_copy : ℝ)

/-- Derived 1-step Euclidean displacement ceiling `D_max = η * arch.derivedStepGradCap` on
`InParamBall` (pure `def`). -/
def StandingAssumption1_StepSize.D_max
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (_A1 : StandingAssumption1_StepSize setting arch A2) : ℝ :=
  setting.opt.η * arch.derivedStepGradCap

end
end
end Paper.CoherentFitting
