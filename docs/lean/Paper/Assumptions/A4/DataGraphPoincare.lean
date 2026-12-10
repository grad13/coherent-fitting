module

public import Paper.Math.VanillaBounds.SubspaceGeometry
public import Paper.Math.Poincare.GraphDirichletPoincare

/-!
# Paper.Assumptions.A4.DataGraphPoincare — Data-Graph Laplacian & Double-Suppression SNR (A4b)

Discrete data-graph affinity matrix `W_graph` with positive Laplacian spectral gap `lam_in`,
unit-normalized dual direction `‖u_dir s‖ ≤ 1`, per-sample gradient field `g_pool`, and coherent
signal-to-noise dominance `hdouble_supp_snr` (`DataGraphPoincare`, 17 fields; the 1-step margin
equation `hm_dir_step_loc` lives in `Paper.Assumptions.A4.LocalStepDynamics`).
Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A4b: Data-Graph Laplacian Poincaré & Double-Suppression SNR (`DataGraphPoincare`)**. -/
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
  M_frob_sq : Fin K → ℝ
  u_dir : Fin K → EuclideanSpace ℝ (Fin arch.d_feat)
  hu_dir_bd : ∀ s : Fin K, ‖u_dir s‖ ≤ 1
  G_stage : Fin K → ℝ
  hG_stage_pos : ∀ s : Fin K, 0 < G_stage s
  g_pool : Fin K → VanillaParams setting.model →
    Fin setting.data.n_samples → EuclideanSpace ℝ (Fin arch.d_feat)
  hg_pool_bd : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (u : Fin setting.data.n_samples),
    arch.InStageActive s θ → ‖g_pool s θ u‖ ≤ G_stage s
  hdirichlet_frob : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.InStageActive s θ →
    Paper.Ch4.weightedVecDirichlet W_graph (g_pool s θ) ≤ M_frob_sq s
  β_s : Fin K → ℝ
  hβ_s_pos : ∀ s : Fin K, 0 < β_s s
  hcoh_sig : ∀ (s : Fin K) (θ : VanillaParams setting.model),
    arch.InStageActive s θ →
    arch.stageMarginObs s θ < arch.γ₀ →
    β_s s ≤
      inner ℝ (u_dir s)
        (vecMean (uniformPoolProb setting.data.n_samples) (g_pool s θ))
  hdouble_supp_snr : ∀ s : Fin K,
    2 * Real.sqrt (M_frob_sq s / (lam_in * (setting.opt.batchSize : ℝ))) ≤ β_s s

end
end
end Paper.CoherentFitting
