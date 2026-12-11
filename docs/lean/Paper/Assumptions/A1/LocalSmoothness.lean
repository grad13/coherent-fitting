module

public import Paper.Assumptions.A2.DistinctMiniBatch

/-!
# Paper.Assumptions.A1.LocalSmoothness — Sub-EoS Region & Additive Taylor Cap (A1a)

Slimmed local regularity interface for Standing Assumption (A1): `InSubEoSRegion` (for `.relu`
kink-avoidance or `arch.StageCorridor`), local curvature scale `lam_w > 0`, overshoot buffer
`C_ov ≥ 0`, and additive commutator Taylor remainder cap `R_taylor ≥ 0` (from §3.1 of the
redesign guideline).

All derivative, Lipschitz, displacement, and 2nd-order commutator Taylor expansion bounds are
derived as Layer-0 / Layer-2 theorems (`ModelRegularity`, `CommutatorTaylor`).
Contains **zero** proofs. See `Paper/Assumptions/A1/README.md`.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A1a: Sub-EoS Region & Additive Taylor Remainder Scale (`LocalSmoothness`, 7 fields)**:
Records only the minimal local Sub-EoS domain `InSubEoSRegion`, curvature scale `lam_w > 0`,
overshoot ceiling `C_ov ≥ 0`, and additive Taylor remainder scale `R_taylor ≥ 0`. -/
structure LocalSmoothness
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (_A2 : StandingAssumption2_DistinctMiniBatch setting arch) where
  InSubEoSRegion : Fin K → VanillaParams setting.model → Prop
  lam_w : Fin K → ℝ
  hlam_w_pos : ∀ s : Fin K, 0 < lam_w s
  C_ov : ℝ
  hC_ov_nn : 0 ≤ C_ov
  R_taylor : Fin K → ℝ
  hR_taylor_nn : ∀ s : Fin K, 0 ≤ R_taylor s

end
end
end Paper.CoherentFitting
