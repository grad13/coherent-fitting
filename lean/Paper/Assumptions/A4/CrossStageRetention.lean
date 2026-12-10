module

public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Math.Splitting.DiscreteClosureAndMulticlass
public import Paper.Math.Splitting.CrossStageInterference

/-!
# Paper.Assumptions.A4.CrossStageRetention — Cross-Stage Self-Repair & Transverse Rates (A4c)

Symmetric-split gradient bound `G_Δ`, self-repair dominance `hrepair`, pre-stage drift cap `κ_pre`,
transverse contraction rate `L_trans`, and Jacobian Lipschitz constant `L_M` (`CrossStageRetention`,
14 fields; the 1-step coupling equations `hm_self_step_loc`, `hm_pre_step_loc`, `hs_surv_loc`,
`hv_M_lip` live in `Paper.Assumptions.A4.LocalStepDynamics`). Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A4c: Cross-Stage Self-Repair & Transverse Rate Parameters (`CrossStageRetention`)**. -/
structure CrossStageRetention
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (_A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀) where
  G_Δ : Fin K → ℝ
  g_self : Fin K → ℝ
  hg_self_pos : ∀ s : Fin K, 0 < g_self s
  M_buf : Fin K → ℝ
  hM_buf_pos : ∀ s : Fin K, 0 < M_buf s
  hM_buf_le : ∀ s : Fin K, M_buf s ≤ arch.γ₀
  hcat_buf : ∀ s : Fin K,
    A1.η_cat *
      Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet setting.model.activation
        (arch.w_bar s) (vanillaDatasetInputEuclid setting)
        (inner ℝ (arch.u_coarse s) (arch.v₀ s))
        (arch.r_split s) (G_Δ s) arch.R_x ≤ M_buf s
  κ_pre : Fin K → ℝ
  hg_Δw_bd_loc : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    arch.InStageActive s θ →
    ‖arch.g_Δw_of s θ B‖ ≤ G_Δ s
  hrepair : ∀ s : Fin K,
    Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet setting.model.activation
      (arch.w_bar s) (vanillaDatasetInputEuclid setting)
      (inner ℝ (arch.u_coarse s) (arch.v₀ s))
      (arch.r_split s) (G_Δ s) arch.R_x ≤
      g_self s * (1 - Paper.Math.Splitting.Multistage.ceProb (M_buf s))
  L_trans : Fin K → ℝ
  hL_trans_nn : ∀ s : Fin K, 0 ≤ L_trans s
  hcat_trans : ∀ s : Fin K, A1.η_cat * L_trans s ≤ 1
  L_M : ℝ

end
end
end Paper.CoherentFitting
