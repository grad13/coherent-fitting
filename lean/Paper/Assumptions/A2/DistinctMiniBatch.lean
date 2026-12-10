module

public import Paper.Math.VanillaBounds.SubspaceGeometry

/-!
# Paper.Assumptions.A2.DistinctMiniBatch — Standing Assumption (A2)

Distinct mini-batch holonomy & uniform finite-pool sampling (`StandingAssumption2_DistinctMiniBatch`,
7 fields). `E_min` is derived as a pure `def` via `Finset.univ.inf'` over `Fin arch.p_blk`.
Depends only on Layer 0. Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **Standing Assumption (A2): Distinct Mini-Batch Holonomy & Uniform Finite-Pool Sampling**:
`2 ≤ setting.data.n_samples` and `1 ≤ setting.opt.batchSize` (from `setting.data` / `setting.opt`),
distinct holonomy-active mini-batch pairs `b₁ s ≠ b₂ s`, and positive per-block holonomy scale
`0 < E₀ s r`. -/
structure StandingAssumption2_DistinctMiniBatch
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K) where
  E₀ : Fin K → Fin arch.p_blk → ℝ
  hE₀_pos : ∀ (s : Fin K) (r : Fin arch.p_blk), 0 < E₀ s r
  ActiveHolonomyPair : Fin K →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) →
    (Fin setting.opt.batchSize → Fin setting.data.n_samples) → Prop
  b₁ : Fin K → (Fin setting.opt.batchSize → Fin setting.data.n_samples)
  b₂ : Fin K → (Fin setting.opt.batchSize → Fin setting.data.n_samples)
  hb_distinct : ∀ s : Fin K, b₁ s ≠ b₂ s
  hb_active : ∀ s : Fin K, ActiveHolonomyPair s (b₁ s) (b₂ s)

/-- Derived per-stage block holonomy floor `E_min s = min_{r : Fin p_blk} E₀ s r`. -/
def StandingAssumption2_DistinctMiniBatch.E_min
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch) (s : Fin K) : ℝ :=
  Finset.univ.inf' ⟨⟨0, arch.hp_blk⟩, Finset.mem_univ _⟩ (A2.E₀ s)

end
end
end Paper.CoherentFitting
