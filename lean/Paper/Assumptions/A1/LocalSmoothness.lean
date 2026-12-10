module

public import Paper.Assumptions.A2.DistinctMiniBatch
public import Paper.Math.Kronecker.TensionEoS

/-!
# Paper.Assumptions.A1.LocalSmoothness — 1-Step Sub-EoS Smoothness & Taylor Regularity (A1)

Isolates the local 1-step regularity equations formalizing the non-catapult / Sub-EoS regime of
Standing Assumption (A1): `InSubEoSRegion`, step displacement (`hsubEoS_disp`), `2/η`-segment
Lipschitzness (`hsubEoS_seg_lip`), dynamic EoS ceiling (`hsubEoS_dyn_eos`), and 2nd-order holonomy
Taylor remainder (`hsubEoS_taylor`). See `Paper/Assumptions/A1/README.md`. Contains **zero** proofs.
-/

namespace Paper.CoherentFitting

open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

/-- **A1 Local 1-Step Smoothness & Taylor Regularity (`LocalSmoothness`)**:
Formalizes the exact 1-step `C^{1,1}` / `C^3` regularity conditions on `InSubEoSRegion` required
by Standing Assumption (A1). For `tanh` or softplus (`β⁻¹ log(1 + exp(β z))`) activations these are
standard compact-ball smoothness bounds; for exact `.relu` they encode staying off kink hyperplanes
along 1-step segments. -/
structure LocalSmoothness
    (setting : VanillaSetting) {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch) where
  InSubEoSRegion : Fin K → VanillaParams setting.model → Prop
  lam_w : Fin K → ℝ
  hlam_w_pos : ∀ s : Fin K, 0 < lam_w s
  L_seg : Fin K → ℝ
  hL_seg_nn : ∀ s : Fin K, 0 ≤ L_seg s
  D_max : Fin K → ℝ
  C_ov : ℝ
  hC_ov_nn : 0 ≤ C_ov
  hsubEoS_disp : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    InSubEoSRegion s θ →
    setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤ D_max s
  hsubEoS_seg_lip : ∀ (s : Fin K) (θ : VanillaParams setting.model)
      (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples),
    InSubEoSRegion s θ →
    let g₁ := vanillaEuclidMiniBatchCEGrad setting B₁
    let g₂ := vanillaEuclidMiniBatchCEGrad setting B₂
    let θ_E := vanillaParamsToEuclid θ
    ‖g₁ (θ_E - setting.opt.η • g₂ θ_E) - g₁ θ_E‖ ≤
      L_seg s * ‖setting.opt.η • g₂ θ_E‖
  hsubEoS_dyn_eos : ∀ (s : Fin K) (θ : VanillaParams setting.model) (r : Fin arch.p_blk),
    InSubEoSRegion s θ →
    Paper.Ch1.cancellationTension (vanillaCCAlloc setting arch.layout s θ r) * lam_w s ≤
      2 / setting.opt.η + C_ov
  hsubEoS_taylor : ∀ (s : Fin K) (θ : VanillaParams setting.model) (r : Fin arch.p_blk),
    InSubEoSRegion s θ →
    ∃ u_hol : VanillaInputEuclid setting,
      ‖u_hol‖ = Real.sqrt (A2.E₀ s r) ∧
      ∀ (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples),
        A2.ActiveHolonomyPair s B₁ B₂ →
        let a := vanillaCCAlloc setting arch.layout s θ r
        let err_taylor : Fin arch.k_copy → VanillaInputEuclid setting := fun j =>
          arch.comm_perp_of s θ B₁ B₂ r j -
            (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
              (a j - (1 / (arch.k_copy : ℝ)))) • u_hol
        Real.sqrt (∑ j : Fin arch.k_copy, ‖err_taylor j‖ ^ 2) ≤
          (1 / 2 : ℝ) * setting.opt.η ^ 2 * Paper.Ch1.cancellationTension a *
            Real.sqrt (Paper.Ch1.cancellationTension a - 1 / (arch.k_copy : ℝ)) *
            Real.sqrt (A2.E₀ s r)

end
end
end Paper.CoherentFitting
