module

public import Paper.Derived.PointLocalSlices
public import Paper.Derived.OneStepDynamics
public import Paper.Derived.CommutatorTaylor
public import Paper.Derived.BackpropLipschitz
public import Paper.Derived.CorridorSupBounds
import Mathlib.Tactic

/-!
# Paper.Derived.PointLocal — Layer 2a.2: Sub-EoS Holonomy, Leakage & Step-Retention Bounds

Point-local Layer-1 positivity consequences, non-circular Sub-EoS holonomy compression via
`CommutatorTaylor` + `A1.R_taylor`, parameter-ball leakage bounds, stage margin upper bounds,
and cross-stage step-retention lemmas built on `PointLocalSlices` and `OneStepDynamics`.
-/

namespace Paper.CoherentFitting

open Matrix
open Paper.Vanilla
open scoped BigOperators

@[expose] public section
noncomputable section
set_option autoImplicit false

lemma A2_E_min_pos
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (s : Fin K) :
    0 < A2.E_min s := by
  unfold StandingAssumption2_DistinctMiniBatch.E_min
  exact (Finset.lt_inf'_iff _).mpr fun r _ => A2.hE₀_pos s r

lemma A2_E_min_le
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (s : Fin K) (r : Fin arch.p_blk) :
    A2.E_min s ≤ A2.E₀ s r :=
  Finset.inf'_le (A2.E₀ s) (Finset.mem_univ r)

lemma A1_D_max_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2) :
    0 ≤ A1.D_max :=
  mul_nonneg A1.hη_pos.le arch.derivedStepGradCap_nn

lemma A1_hhol_dom_block
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (s : Fin K) (r : Fin arch.p_blk) :
    (2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2 <
      1 - 1 / (arch.k_copy : ℝ) := by
  have hE_min_pos : 0 < A2.E_min s := A2_E_min_pos A2 s
  have hE_le : A2.E_min s ≤ A2.E₀ s r := A2_E_min_le A2 s r
  have hsqrt_pos : 0 < Real.sqrt (A2.E_min s) := Real.sqrt_pos.mpr hE_min_pos
  have hsqrt_le : Real.sqrt (A2.E_min s) ≤ Real.sqrt (A2.E₀ s r) := Real.sqrt_le_sqrt hE_le
  have hnum_nn : 0 ≤ 2 * (arch.k_copy : ℝ) * A1.R_taylor s := by
    have := A1.hR_taylor_nn s
    positivity
  have hdiv_le :
      2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r) ≤
        2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E_min s) :=
    div_le_div_of_nonneg_left hnum_nn hsqrt_pos hsqrt_le
  have hdiv_nn : 0 ≤ 2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r) :=
    div_nonneg hnum_nn (Real.sqrt_nonneg _)
  exact (pow_le_pow_left₀ hdiv_nn hdiv_le 2).trans_lt (A1.hhol_dom s)

lemma A4_G_corridor_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 ≤ A4.G_corridor :=
  arch.G_corridor_sup_nonneg

lemma A4_G_Δ_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    0 ≤ A4.G_Δ s :=
  arch.G_Δ_sup_nonneg s

lemma A4_L_noisy_ball_pos
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (_A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 < _A4.L_noisy_ball :=
  lt_of_lt_of_le zero_lt_one (le_max_left 1 _)

lemma A4_G_stage_pos
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (_A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    0 < _A4.G_stage s :=
  lt_of_lt_of_le zero_lt_one (le_max_left 1 _)

lemma A4_L_trans_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (_A4 : StandingAssumption4_DataLaplacian setting arch A1 A3)
    (s : Fin K) :
    0 ≤ _A4.L_trans s :=
  arch.L_trans_sup_nonneg s

lemma A4_hβ_noisy_pos
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 < A4.β_noisy := by
  have hn_pos : (0 : ℝ) < (setting.data.n_samples : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples)
  have hfac_pos : (0 : ℝ) < max 1 (A4.noisy_support.card : ℝ) :=
    lt_of_lt_of_le zero_lt_one (le_max_left _ _)
  exact add_pos_of_pos_of_nonneg
    (div_pos (mul_pos hfac_pos (A4_L_noisy_ball_pos A4)) hn_pos)
    A4.hc_curv_noisy_nn

lemma A4_hnoisy_dilution
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    A4.β_noisy ≤
      (max 1 (A4.noisy_support.card : ℝ)) * A4.L_noisy_ball / (setting.data.n_samples : ℝ) +
        A4.c_curv_noisy :=
  le_rfl

lemma A4_hδ_noisy_nn
    {setting : VanillaSetting} {K : ℕ}
    {arch : VanillaStageArchitecture setting K}
    {A2 : StandingAssumption2_DistinctMiniBatch setting arch}
    {A1 : StandingAssumption1_StepSize setting arch A2}
    {θ₀ : VanillaParams setting.model}
    {A3 : StandingAssumption3_SmallFullRankInit setting arch A1 θ₀}
    (A4 : StandingAssumption4_DataLaplacian setting arch A1 A3) :
    0 ≤ A4.δ_noisy := by
  dsimp [StandingAssumption4_DataLaplacian.δ_noisy]
  split_ifs
  · exact le_rfl
  · exact (Real.exp_pos _).le

/-- Concrete arbitrary-depth 1-step Euclidean CE gradient bound on `InParamBall`,
discharged directly from `vanillaEuclidMiniBatchCEGrad_norm_le_on_ball`. -/
lemma VanillaStageArchitecture.arch_step_euclid_bd
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : arch.InParamBall θ) :
    ‖vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ ≤
      arch.derivedStepGradCap :=
  vanillaEuclidMiniBatchCEGrad_norm_le_on_ball setting (euclidToVanillaParams 0)
    setting.dataset_input_norm_le_R_x θ B (by rwa [toEuclid_ofEuclid, sub_zero])

/-- Additive-remainder dichotomy subspace-tube holonomy pinch specialized to `VanillaStageArchitecture`
and `A1.R_taylor s` via `derived_subspace_tube_holonomy_pinch`. -/
lemma VanillaStageArchitecture.derived_subspace_tube_pinch_of_R_taylor
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (r : Fin arch.p_blk)
    (hsub : A1.InSubEoSRegion s θ)
    (u_hol : VanillaInputEuclid setting)
    (hu_hol : ‖u_hol‖ = Real.sqrt (A2.E₀ s r))
    {C_max : ℝ} (hC_nn : 0 ≤ C_max)
    (hcomm_ub : ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j‖ ^ 2 ≤ C_max)
    (htaylor :
      Real.sqrt (∑ j : Fin arch.k_copy,
          ‖arch.comm_perp_of s θ B₁ B₂ r j -
            (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) *
              (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
        setting.opt.η ^ 2 * A1.R_taylor s) :
    0 ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ∧
    (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 6)
        (4 * C_max / (setting.opt.η ^ 4 * A2.E₀ s r)) ∧
    Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
        ((4 * C_max / (setting.opt.η ^ 4 * A2.E₀ s r)) ^ ((1 : ℝ) / 3)) ∧
    Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
        (4 * (arch.k_copy : ℝ) ^ 2 * C_max / (setting.opt.η ^ 4 * A2.E₀ s r)) :=
  derived_subspace_tube_holonomy_pinch arch.hk_copy (arch.ha_cc s θ r hsub)
    A1.hη_pos (A2.hE₀_pos s r) (A1.hR_taylor_nn s) hC_nn u_hol hu_hol
    (arch.comm_perp_of s θ B₁ B₂ r) hcomm_ub htaylor

/-- Non-circular Sub-EoS tension compression on `InParamBall` using `A1.D_max`, `A1.R_taylor`,
and `A1.hhol_dom` via `derived_noncircular_subEoS_compression`. -/
lemma VanillaStageArchitecture.derived_noncircular_subEoS_of_R_taylor
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (A2 : StandingAssumption2_DistinctMiniBatch setting arch)
    (A1 : StandingAssumption1_StepSize setting arch A2)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B₁ B₂ : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (r : Fin arch.p_blk)
    (hball : arch.InParamBall θ)
    (hsub : A1.InSubEoSRegion s θ)
    {L_seg : ℝ} (hL_seg : 0 ≤ L_seg)
    (hlip₁ :
      ‖vanillaEuclidMiniBatchCEGrad setting B₁
          (vanillaParamsToEuclid θ -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ ≤
        L_seg * ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖)
    (hlip₂ :
      ‖vanillaEuclidMiniBatchCEGrad setting B₂
          (vanillaParamsToEuclid θ -
            setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)) -
        vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ ≤
        L_seg * ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖)
    (u_hol : VanillaInputEuclid setting)
    (hu_hol : ‖u_hol‖ = Real.sqrt (A2.E₀ s r))
    (htaylor :
      Real.sqrt (∑ j : Fin arch.k_copy,
          ‖arch.comm_perp_of s θ B₁ B₂ r j -
            (setting.opt.η ^ 2 * Paper.Ch1.cancellationTension (arch.a_of s θ r) *
              (arch.a_of s θ r j - 1 / (arch.k_copy : ℝ))) • u_hol‖ ^ 2) ≤
        setting.opt.η ^ 2 * A1.R_taylor s) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
        (sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
          (vanillaEuclidMiniBatchCEGrad setting B₂) setting.opt.η (vanillaParamsToEuclid θ))‖ ^ 2 ≤
      (2 * setting.opt.η * L_seg * A1.D_max) ^ 2 ∧
    (Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ)) ^ 3 ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 6)
        (16 * L_seg ^ 2 * A1.D_max ^ 2 / (setting.opt.η ^ 2 * A2.E₀ s r)) ∧
    Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
        ((16 * L_seg ^ 2 * A1.D_max ^ 2 / (setting.opt.η ^ 2 * A2.E₀ s r)) ^ ((1 : ℝ) / 3)) ∧
    Paper.Ch1.cancellationTension (arch.a_of s θ r) - 1 / (arch.k_copy : ℝ) ≤
      max ((2 * (arch.k_copy : ℝ) * A1.R_taylor s / Real.sqrt (A2.E₀ s r)) ^ 2)
        (16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 / (setting.opt.η ^ 2 * A2.E₀ s r)) ∧
    (16 * (arch.k_copy : ℝ) ^ 2 * L_seg ^ 2 * A1.D_max ^ 2 <
        (1 - 1 / (arch.k_copy : ℝ)) * (setting.opt.η ^ 2 * A2.E₀ s r) →
      1 / (arch.k_copy : ℝ) ≤ Paper.Ch1.cancellationTension (arch.a_of s θ r) ∧
        Paper.Ch1.cancellationTension (arch.a_of s θ r) < 1) := by
  have hdisp₁ :
      setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B₁ (vanillaParamsToEuclid θ)‖ ≤
        A1.D_max :=
    mul_le_mul_of_nonneg_left (arch.arch_step_euclid_bd θ B₁ hball) A1.hη_pos.le
  have hdisp₂ :
      setting.opt.η * ‖vanillaEuclidMiniBatchCEGrad setting B₂ (vanillaParamsToEuclid θ)‖ ≤
        A1.D_max :=
    mul_le_mul_of_nonneg_left (arch.arch_step_euclid_bd θ B₂ hball) A1.hη_pos.le
  have hblock_proj :
      ∑ j : Fin arch.k_copy, ‖arch.comm_perp_of s θ B₁ B₂ r j‖ ^ 2 ≤
        ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
          (sgdComm (vanillaEuclidMiniBatchCEGrad setting B₁)
            (vanillaEuclidMiniBatchCEGrad setting B₂) setting.opt.η (vanillaParamsToEuclid θ))‖ ^ 2 :=
    vanillaCommPerp_sq_sum_le_starProj setting (arch.layout.layer0CopyIdx arch.hlayout_ℓ0)
      (fun s' r' j₁ j₂ hj =>
        (Prod.mk.inj (arch.layout.layer0CopyIdx_inj arch.hlayout_ℓ0 s' hj)).2)
      (arch.U s.castSucc) s r (fun v hv j₁ j₂ => arch.hlayout_U_sym s v hv r j₁ j₂) θ B₁ B₂
  have hcomp := derived_noncircular_subEoS_compression (arch.U s.castSucc) arch.hk_copy
    (arch.ha_cc s θ r hsub)
    (vanillaEuclidMiniBatchCEGrad setting B₁) (vanillaEuclidMiniBatchCEGrad setting B₂)
    (vanillaParamsToEuclid θ) u_hol (arch.comm_perp_of s θ B₁ B₂ r)
    A1.hη_pos hL_seg (A1_D_max_nn A1) (A2.hE₀_pos s r) (A1.hR_taylor_nn s)
    hdisp₁ hdisp₂ hlip₁ hlip₂ hu_hol hblock_proj htaylor
  exact ⟨hcomp.1, hcomp.2.1, hcomp.2.2.1, hcomp.2.2.2.1,
    fun hseg_lt => hcomp.2.2.2.2 (A1_hhol_dom_block A1 s r) hseg_lt⟩

lemma VanillaStageArchitecture.hleak_trans_nn
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    0 ≤ arch.leak_trans s :=
  arch.derivedStepGradCap_nn

/-- Derived 1-step transverse leakage bound on `InParamBall`, proved unconditionally from
`orthComplProj_properties` and `arch_step_euclid_bd`. -/
lemma VanillaStageArchitecture.htube_leak_loc
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (hη : 0 ≤ setting.opt.η)
    (s : Fin K) (θ : VanillaParams setting.model)
    (B : Fin setting.opt.batchSize → Fin setting.data.n_samples)
    (hball : arch.InParamBall θ)
    (_ : arch.InStageTube s θ) :
    ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
      (vanillaParamsToEuclid (vanillaCESGDStep setting B θ))‖ ≤
      ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
        setting.opt.η * arch.leak_trans s := by
  have hstep_eq :
      vanillaParamsToEuclid (vanillaCESGDStep setting B θ) =
        vanillaParamsToEuclid θ -
          setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ) := by
    ext ⟨i, idx⟩; cases idx <;> rfl
  have hg_bd := arch.arch_step_euclid_bd θ B hball
  have hprop := Paper.Math.DynamicEoS.orthComplProj_properties (arch.U s.castSucc)
  rw [hstep_eq, hprop.1]
  calc ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ) -
          Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖
      ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
          ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc)
            (setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ))‖ :=
        norm_sub_le _ _
    _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
          ‖setting.opt.η • vanillaEuclidMiniBatchCEGrad setting B (vanillaParamsToEuclid θ)‖ :=
        add_le_add le_rfl (hprop.2.2 _)
    _ ≤ ‖Paper.Math.DynamicEoS.orthComplProj (arch.U s.castSucc) (vanillaParamsToEuclid θ)‖ +
          setting.opt.η * arch.leak_trans s := by
        rw [norm_smul, Real.norm_eq_abs, abs_of_nonneg hη]
        exact add_le_add le_rfl (mul_le_mul_of_nonneg_left hg_bd hη)

lemma VanillaStageArchitecture.hM_obs_max_ge
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K) (s : Fin K) :
    arch.γ₀ ≤ arch.M_obs_max s :=
  le_max_left _ _

/-- Derived stage-margin upper bound on `InParamBall` and `InStageTube`. -/
lemma VanillaStageArchitecture.hm_obs_ub
    {setting : VanillaSetting} {K : ℕ}
    (arch : VanillaStageArchitecture setting K)
    (s : Fin K) (θ : VanillaParams setting.model)
    (hball : arch.InParamBall θ)
    (htube : arch.InStageTube s θ) :
    arch.stageMarginObs s θ ≤ arch.M_obs_max s := by
  have hball0 :
      ‖vanillaParamsToEuclid θ - vanillaParamsToEuclid (euclidToVanillaParams 0)‖ ≤
        arch.R_par := by
    rwa [toEuclid_ofEuclid, sub_zero]
  have hself : arch.m_self_of s θ ≤
      2 * Real.sqrt (vanillaFwdSqBound arch.R_par setting.R_x (setting.model.depth + 1)) := by
    have hself_raw := (le_abs_self _).trans
      (vanillaSubsetMargin_abs_le_on_ball setting (arch.cleanPool s) (arch.posClass s)
        (arch.negClass s) (euclidToVanillaParams 0) setting.dataset_input_norm_le_R_x θ hball0)
    rwa [toEuclid_ofEuclid, norm_zero, zero_add] at hself_raw
  have hdw : ‖arch.Δw_of s θ‖ ≤ arch.r_split s := arch.hΔw_bd_loc s θ htube
  have hn_pos : (0 : ℝ) < (setting.data.n_samples : ℝ) := by
    exact_mod_cast (lt_of_lt_of_le (by decide : 0 < 2) setting.data.hn_samples)
  have hcoarse :
      (∑ u : Fin setting.data.n_samples,
        symmetricSplitCoarsePerturb setting.model.activation (arch.w_bar s)
          (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
          (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)) /
      (setting.data.n_samples : ℝ) ≤
      match setting.model.activation with
      | .tanh => (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2
      | .relu => (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x := by
    rw [div_le_iff₀ hn_pos]
    cases hact : setting.model.activation with
    | tanh =>
      have hpt : ∀ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb .tanh (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
            (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u) ≤
            (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2 := by
        intro u
        have hb := (Paper.Math.Splitting.Multistage.tanh_symmetric_split_coarse_interference_bound
          (arch.w_bar s) (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)
          (arch.u_coarse s) (arch.v₀ s) (arch.Δv s) (arch.horth_split s)).1.1
        have h1 : ‖arch.Δw_of s θ‖ ^ 2 ≤ (arch.r_split s) ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) hdw 2
        have h2 : ‖vanillaDatasetInputEuclid setting u‖ ^ 2 ≤ arch.R_x ^ 2 :=
          pow_le_pow_left₀ (norm_nonneg _) (arch.hX_bd u) 2
        calc symmetricSplitCoarsePerturb .tanh _ _ _ _ _ _
            ≤ |symmetricSplitCoarsePerturb .tanh _ _ _ _ _ _| := le_abs_self _
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                ‖arch.Δw_of s θ‖ ^ 2 * ‖vanillaDatasetInputEuclid setting u‖ ^ 2 := hb
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                (arch.r_split s) ^ 2 * arch.R_x ^ 2 := by
              have hnn : 0 ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| := by positivity
              have hm1 := mul_le_mul_of_nonneg_left h1 hnn
              exact mul_le_mul hm1 h2 (sq_nonneg _) (by positivity)
      calc ∑ u : Fin setting.data.n_samples, _
          ≤ ∑ _u : Fin setting.data.n_samples,
              ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2) :=
            Finset.sum_le_sum fun u _ => hpt u
        _ = ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * (arch.r_split s) ^ 2 * arch.R_x ^ 2) *
              (setting.data.n_samples : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
    | relu =>
      have hpt : ∀ u : Fin setting.data.n_samples,
          symmetricSplitCoarsePerturb .relu (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s) (arch.Δv s)
            (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u) ≤
            (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x := by
        intro u
        have hb0 := (Paper.Math.Splitting.Multistage.relu_symmetric_split_coarse_interference_bound
          (arch.w_bar s) (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)
          (arch.u_coarse s) (arch.v₀ s) (arch.Δv s) (arch.horth_split s)).2.1
        have hind : (if |inner ℝ (arch.w_bar s) (vanillaDatasetInputEuclid setting u)| <
            |inner ℝ (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)| then (1 : ℝ) else 0) ≤ 1 := by
          split_ifs <;> norm_num
        have hb : |symmetricSplitCoarsePerturb .relu (arch.w_bar s) (arch.u_coarse s) (arch.v₀ s)
            (arch.Δv s) (arch.Δw_of s θ) (vanillaDatasetInputEuclid setting u)| ≤
            (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
              ‖arch.Δw_of s θ‖ * ‖vanillaDatasetInputEuclid setting u‖ :=
          hb0.trans (mul_le_of_le_one_right (by positivity) hind)
        calc symmetricSplitCoarsePerturb .relu _ _ _ _ _ _
            ≤ |symmetricSplitCoarsePerturb .relu _ _ _ _ _ _| := le_abs_self _
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                ‖arch.Δw_of s θ‖ * ‖vanillaDatasetInputEuclid setting u‖ := hb
          _ ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| *
                arch.r_split s * arch.R_x := by
              have hnn : 0 ≤ (1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| := by positivity
              have hm1 := mul_le_mul_of_nonneg_left hdw hnn
              exact mul_le_mul hm1 (arch.hX_bd u) (norm_nonneg _) (mul_nonneg hnn (arch.hr_split_nn s))
      calc ∑ u : Fin setting.data.n_samples, _
          ≤ ∑ _u : Fin setting.data.n_samples,
              ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x) :=
            Finset.sum_le_sum fun u _ => hpt u
        _ = ((1 / 2 : ℝ) * |inner ℝ (arch.u_coarse s) (arch.v₀ s)| * arch.r_split s * arch.R_x) *
              (setting.data.n_samples : ℝ) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_comm]
  exact (add_le_add hself hcoarse).trans (le_max_right _ _)

end
end
end Paper.CoherentFitting
