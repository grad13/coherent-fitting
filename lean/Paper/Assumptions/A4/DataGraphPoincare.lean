module

public import Paper.Math.VanillaBounds.CorridorSupDefs
public import Paper.Math.Poincare.GraphDirichletPoincare

/-!
# Paper.Assumptions.A4.DataGraphPoincare — Data-Graph Laplacian & Double-Suppression SNR (A4b)

Discrete data-graph affinity matrix `W_graph` with positive Laplacian spectral gap `lam_in`,
state-dependent unit-normalized dual direction `‖u_dir s θ‖ ≤ 1`, and coherent signal-to-noise
dominance `hdouble_supp_snr` using the tight Layer-0 supremum `arch.M_frob_sq_sup W_graph s` on
`arch.StageCorridor` (`DataGraphPoincare`, 11 fields; `G_stage s := max 1 (arch.G_stage_sup s)` is
exposed as a pure `def`). Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A4b: Data-Graph Laplacian Poincaré & Double-Suppression SNR (`DataGraphPoincare`, 11 fields)**. -/
structure DataGraphPoincare
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K) where
  W_graph : Matrix (Fin setting.data.n_samples) (Fin setting.data.n_samples) ℝ
  hW_sym : W_graphᵀ = W_graph
  lam_in : ℝ
  hlam_in_pos : 0 < lam_in
  hpoincare_gap :
    Paper.Ch4.MeanZeroSpectralGap
      (uniformPoolProb setting.data.n_samples)
      (Paper.Ch4.reversibleLaplacianLin (uniformPoolProb setting.data.n_samples) W_graph)
      lam_in
  u_dir : Fin K → VanillaParams setting.model → EuclideanSpace ℝ (Fin arch.d_feat)
  hu_dir_bd : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.StageCorridor s θ → ‖u_dir s θ‖ ≤ 1
  β_s : Fin K → ℝ
  hβ_s_pos : ∀ s : Fin K, 0 < β_s s
  hcoh_sig : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.StageCorridor s θ →
    0 < arch.s_pos_of s θ →
    arch.stageMarginObs s θ < arch.γ₀ →
    β_s s ≤
      inner ℝ (u_dir s θ)
        (vecMean (uniformPoolProb setting.data.n_samples) (arch.g_pool_of s θ))
  hdouble_supp_snr : ∀ s : Fin K,
    2 * Real.sqrt
        (arch.M_frob_sq_sup W_graph s / (lam_in * (setting.opt.batchSize : ℝ))) ≤
      β_s s

/-- Clamped stage-`s` gradient feature norm supremum `max 1 (arch.G_stage_sup s)` (pure `def`,
always `≥ 1 > 0`). -/
def DataGraphPoincare.G_stage
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (_dg : DataGraphPoincare setting arch) (s : Fin K) : ℝ :=
  max 1 (arch.G_stage_sup s)

end
end
end Paper.CoherentFitting
