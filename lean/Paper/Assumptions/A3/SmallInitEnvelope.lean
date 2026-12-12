module

public import Paper.Assumptions.A1.StepSize

/-!
# Paper.Assumptions.A3.SmallInitEnvelope — Phase-0 Small-Init Envelope Sub-Assumption (A3a)

Small initial radius below the Sub-EoS wall `r_EoS`, `t = 0` Sub-EoS residence, `t = 0`
unpinched sharpness scale, and Dinh-invariant initial output margin scale `κ₀`
(`SmallInitEnvelope`, 18 fields).
`C_S` and `S_loc` are derived as pure `def`s from `r_EoS` and `setting.opt.η`.
Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A3a: Small-Init Sub-EoS, Unpinched Initial Scale & Initial Output Margin (`SmallInitEnvelope`)**. -/
structure SmallInitEnvelope
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (θ₀ : VanillaParams setting.model) where
  r_EoS : ℝ
  hr0_lt_EoS : arch.r_loc θ₀ < r_EoS
  hθ0_subEoS : ∀ s : Fin K, A1.InSubEoSRegion s θ₀
  /-- `t = 0` unpinched sharpness scale and Phase-0 activation/alignment targets. -/
  lam_w0 : ℝ
  M_unpinched : ℝ
  r_act : ℝ
  γ_target : ℝ
  γ_warm : ℝ
  hM_unpinched_nn : 0 ≤ M_unpinched
  hr_act_pos : 0 < r_act
  hγ_target_pos : 0 < γ_target
  hγ_target_lt1 : γ_target < 1
  hlam0_pos : 0 < lam_w0
  hsmall_eos :
    setting.opt.η * lam_w0 * (M_unpinched + 1 / (arch.k_copy : ℝ)) < 2
  /-- Dinh-invariant initial output margin scale `κ₀` (`0 ≤ κ₀ < arch.γ₀`). -/
  κ₀ : ℝ
  hκ0_nn : 0 ≤ κ₀
  hκ0_lt_γ0 : κ₀ < arch.γ₀
  hinit_output_scale :
    ∀ (u : Fin setting.data.n_samples)
      (c c' : Fin (setting.model.widths (Fin.last (setting.model.depth + 1)))),
      |vanillaLogits setting.model θ₀ (setting.data.X u) c -
        vanillaLogits setting.model θ₀ (setting.data.X u) c'| ≤ κ₀

/-- Derived EoS-wall scaling coefficient `C_S = (2 / η) / r_EoS ^ (2 * depth)`. -/
def SmallInitEnvelope.C_S
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    (env : SmallInitEnvelope setting arch A1 θ₀) : ℝ :=
  (2 / setting.opt.η) / env.r_EoS ^ (2 * setting.model.depth)

/-- Derived point-local sharpness envelope `S_loc θ = C_S * (r_loc θ) ^ (2 * depth)`. -/
def SmallInitEnvelope.S_loc
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    (env : SmallInitEnvelope setting arch A1 θ₀)
    (θ : VanillaParams setting.model) : ℝ :=
  env.C_S * (arch.r_loc θ) ^ (2 * setting.model.depth)

end
end
end Paper.CoherentFitting
