module

public import Paper.Assumptions.A3.SmallFullRankInit
public import Paper.Math.VanillaBounds.CorridorSupDefs
public import Paper.Math.Splitting.CrossStageInterference

/-!
# Paper.Assumptions.A4.CrossStageRetention — Cross-Stage Barrier Retention & Transverse Rates (A4c)

Barrier retention buffer `M_buf`, expected retention drift `μ_ret > 0`, quarter-step Azuma
stability `hstep_quarter`, transverse non-catapult bound `hcat_trans`, and cross-stage buffer
domination `hcat_buf` (`CrossStageRetention`, 8 fields). `G_Δ`, `L_trans`, and `κ_pre` are exposed
as pure `def`s from Layer-0 `sSup` constants. Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A4c: Cross-Stage Barrier Retention & Transverse Rate Parameters (`CrossStageRetention`, 8 fields)**. -/
structure CrossStageRetention
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    {θ₀ : VanillaParams setting.model}
    (_A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀) where
  M_buf : Fin K → ℝ
  hM_buf_pos : ∀ s : Fin K, 0 < M_buf s
  hM_buf_le : ∀ s : Fin K, M_buf s ≤ arch.γ₀
  μ_ret : Fin K → ℝ
  hμ_ret_pos : ∀ s : Fin K, 0 < μ_ret s
  hstep_quarter : ∀ s : Fin K,
    setting.opt.η * max 1 (arch.κ_pre_sup s) ≤ M_buf s / 4
  hcat_trans : ∀ s : Fin K, A1.η_cat * arch.L_trans_sup s ≤ 1
  hcat_buf : ∀ s : Fin K,
    A1.η_cat *
      Paper.Math.Splitting.Multistage.concreteCrossStageKappaRet setting.model.activation
        (arch.w_bar s) (vanillaDatasetInputEuclid setting)
        (inner ℝ (arch.u_coarse s) (arch.v₀ s))
        (arch.r_split s) (arch.G_Δ_sup s) arch.R_x ≤ M_buf s

/-- Tight stage-`s` split-pair half-difference gradient norm supremum (pure `def`). -/
def CrossStageRetention.G_Δ
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (_csr : CrossStageRetention setting arch A1 A3) (s : Fin K) : ℝ :=
  arch.G_Δ_sup s

/-- Tight stage-`s` transverse gradient ratio supremum (pure `def`). -/
def CrossStageRetention.L_trans
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (_csr : CrossStageRetention setting arch A1 A3) (s : Fin K) : ℝ :=
  arch.L_trans_sup s

/-- Clamped stage-`s` segment pre-drift supremum `max 1 (arch.κ_pre_sup s)` (pure `def`). -/
def CrossStageRetention.κ_pre
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (_csr : CrossStageRetention setting arch A1 A3) (s : Fin K) : ℝ :=
  max 1 (arch.κ_pre_sup s)

end
end
end Paper.CoherentFitting
