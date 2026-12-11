module

public import Paper.Math.VanillaBounds.SubspaceGeometry

/-!
# Paper.Assumptions.A3.StageSeeds — `t = 0` Transverse Seeds, Corridor Entry & Unmemorized Margin (A3b)

Unmemorized `t = 0` noisy margin (`arch.m_noisy_of θ₀ < arch.γ_mem`), positive transverse
symmetry-breaking seeds `0 < δ_init s ≤ s_pos_of s θ₀`, and initial corridor residence
`arch.StageCorridor s θ₀` (`StageSeeds`, 5 fields). Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A3b: `t = 0` Unmemorized Noisy Margin, Transverse Seeds & Corridor Entry (`StageSeeds`, 5 fields)**. -/
structure StageSeeds
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ₀ : VanillaParams setting.model) where
  hm_noisy0_lt : arch.m_noisy_of θ₀ < arch.γ_mem
  δ_init : Fin K → ℝ
  hδ_init_pos : ∀ s : Fin K, 0 < δ_init s
  hseed0 : ∀ s : Fin K, δ_init s ≤ arch.s_pos_of s θ₀
  hθ0_corridor : ∀ s : Fin K, arch.StageCorridor s θ₀

end
end
end Paper.CoherentFitting
