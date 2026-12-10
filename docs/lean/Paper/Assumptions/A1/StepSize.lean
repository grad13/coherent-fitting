module

public import Paper.Assumptions.A1.LocalSmoothness

/-!
# Paper.Assumptions.A1.StepSize — Standing Assumption (A1)

Non-catapult step size (`0 < η < η_cat`, `η_cat * lam_w ≤ 2`, holonomy dominance `hhol_dom`)
extending `Paper.Assumptions.A1.LocalSmoothness`. Depends only on Layer 0 + `A2`.
Contains **zero** proofs. See `Paper/Assumptions/A1/README.md`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Standing Assumption (A1): Non-Catapult Step Size (`0 < η < η_cat`) & Sub-EoS Regularity**:
Extends `LocalSmoothness` with the step-size threshold `0 < η < η_cat`, Sub-EoS curvature cutoff
`η_cat * lam_w s ≤ 2`, and holonomy dominance over Sub-EoS step displacement (`hhol_dom`). -/
structure StandingAssumption1_StepSize
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    extends LocalSmoothness setting arch A2 where
  η_cat : ℝ
  hη_pos : 0 < setting.opt.η
  hη_lt_cat : setting.opt.η < η_cat
  hcat_subEoS : ∀ s : Fin K, η_cat * lam_w s ≤ 2
  hcat_L_seg : ∀ s : Fin K, η_cat * L_seg s ≤ 2
  hhol_dom : ∀ s : Fin K,
    16 * (arch.k_copy : ℝ) ^ 2 * (L_seg s * D_max s) ^ 2 <
      (1 - 1 / (arch.k_copy : ℝ)) * (setting.opt.η ^ 2 * A2.E_min s)

end
end
end Paper.CoherentFitting
