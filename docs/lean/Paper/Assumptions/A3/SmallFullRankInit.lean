module

public import Paper.Assumptions.A3.SmallInitEnvelope
public import Paper.Assumptions.A3.StageSeeds

/-!
# Paper.Assumptions.A3.SmallFullRankInit — Standing Assumption (A3)

Thin bundle combining `SmallInitEnvelope` (A3a) and `StageSeeds` (A3b), together with the
first-layer full-rank span predicate `FullRankFirstLayer` for witness verification.
Depends only on Layer 0 + `A1` (+ `A2`). Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- First-layer full-rank initialization predicate (`FullRankFirstLayer`):
the rows of `(θ₀ 0).W` span the ambient input space `VanillaInputEuclid setting`
(`rank(W₁(0)) = d_in` when `d_in ≤ widths 1`). -/
def FullRankFirstLayer (setting : VanillaSetting) (θ₀ : VanillaParams setting.model) : Prop :=
  Submodule.span ℝ
    (Set.range fun r : Fin (setting.model.widths 1) =>
      vanillaFirstLayerUnitWeight setting r θ₀) = ⊤

/-- **Standing Assumption (A3): Small Full-Rank Initialization (`t = 0`)**:
Combines `SmallInitEnvelope` (small initial radius below the Sub-EoS wall `r_EoS` and unpinched
`t = 0` sharpness/holonomy envelopes) with `StageSeeds` (unmemorized `t = 0` noisy margin and
positive transverse symmetry-breaking seeds `δ_init s > 0`). -/
structure StandingAssumption3_SmallFullRankInit
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (θ₀ : VanillaParams setting.model)
    extends SmallInitEnvelope setting arch A1 θ₀, StageSeeds setting arch θ₀

end
end
end Paper.CoherentFitting
