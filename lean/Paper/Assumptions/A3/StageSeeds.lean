module

public import Paper.Math.VanillaBounds.SubspaceGeometry

/-!
# Paper.Assumptions.A3.StageSeeds — `t = 0` Transverse Seeds & Unmemorized Margin (A3b)

Unmemorized `t = 0` noisy margin (`arch.m_noisy_of θ₀ < arch.γ_mem`) and positive transverse
symmetry-breaking seeds `0 < δ_init s ≤ s_pos_of s θ₀`. Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A3b: `t = 0` Unmemorized Noisy Margin & Transverse Seeds (`StageSeeds`)**. -/
structure StageSeeds
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ₀ : VanillaParams setting.model) where
  hm_noisy0_lt : arch.m_noisy_of θ₀ < arch.γ_mem
  δ_init : Fin K → ℝ
  hδ_init_pos : ∀ s : Fin K, 0 < δ_init s
  s_pos_of : Fin K → VanillaParams setting.model → ℝ
  hseed0 : ∀ s : Fin K, δ_init s ≤ s_pos_of s θ₀

end
end
end Paper.CoherentFitting
